// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/dataloader.py (missing: pinned memory, datapipes, and in Rust what only the Python package has: IterableDataset, timeout, worker_init_fn, multiprocessing_context, prefetch_factor, persistent_workers, in_order, worker processes, check_worker_number_rationality)
//   merged  torch/csrc/api/include/torch/data/dataloader.h
//   merged  torch/csrc/api/include/torch/data/dataloader/base.h
//   merged  torch/csrc/api/include/torch/data/dataloader/stateless.h
//   partial torch/csrc/api/include/torch/data/dataloader_options.h (missing: max_jobs, timeout, enforce_ordering)
//   merged  torch/csrc/api/include/torch/data/iterator.h
//   merged  torch/csrc/api/include/torch/data/detail/data_shuttle.h
//   merged  torch/csrc/api/include/torch/data/detail/queue.h
//   merged  torch/csrc/api/include/torch/data/detail/sequencers.h

//! The loader: it takes the items of a dataset in the order of a sampler and puts them into batches,
//! on the calling thread or on workers.

use crate::collate::{CollateFn, DefaultCollate};
use crate::dataset::Dataset;
use crate::fetch::{Index, MapDatasetFetcher};
use crate::sampler::{
    BatchSampler, RandomSampler, RandomSamplerOpts, Sampler, SamplerIter, SequentialSampler,
    draw_seed,
};
use crate::worker::{WorkerInfo, worker_loop};
use std::collections::VecDeque;
use std::iter::FusedIterator;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{Builder, JoinHandle};
use torch2rust_aten::Generator;
use torch2rust_c10::{Error, Result, torch_check_value, torch_error};

/// How many batches per worker are prepared before anybody asks for them.
#[doc(hidden)]
pub const PREFETCH_FACTOR: usize = 2;

/// The options of [`DataLoader::new`].
///
/// ```
/// use torch2rust_data::{DataLoader, DataLoaderOpts, List};
///
/// let words = List(vec!["a", "few", "words"]);
/// let opts = DataLoaderOpts { batch_size: Some(2), ..Default::default() };
/// let batches: Vec<Vec<&str>> = DataLoader::new(words.clone(), opts).iter().collect();
/// assert_eq!(batches, [vec!["a", "few"], vec!["words"]]);
///
/// // The type of the options contains that of `collate_fn`, so one of your own comes first.
/// let count = |words: Vec<&'static str>| Ok(words.concat().len());
/// let opts = DataLoaderOpts { batch_size: Some(2), ..DataLoaderOpts::with_collate_fn(count) };
/// let lengths: Vec<usize> = DataLoader::new(words, opts).iter().collect();
/// assert_eq!(lengths, [4, 5]);
/// ```
#[derive(Clone)]
pub struct DataLoaderOpts<C = DefaultCollate> {
    /// The items per batch, 1 by default. With `None`, every step gives one item without a
    /// dimension for the batch.
    pub batch_size: Option<usize>,
    /// Whether every epoch has another random order.
    pub shuffle: bool,
    /// The order of the items, instead of `shuffle`.
    pub sampler: Option<Arc<dyn Sampler>>,
    /// The items of each batch, instead of `batch_size`, `shuffle`, `sampler` and `drop_last`.
    pub batch_sampler: Option<Arc<dyn Sampler<Vec<usize>>>>,
    /// The threads that make the batches. With 0, the thread that asks for a batch makes it.
    pub num_workers: usize,
    /// Makes a batch of the items.
    pub collate_fn: C,
    /// Whether items at the end that do not fill a batch are left out.
    pub drop_last: bool,
    /// The generator of `shuffle` and of the seeds of the workers, instead of the default one.
    pub generator: Option<Generator>,
}

impl Default for DataLoaderOpts {
    fn default() -> Self {
        DataLoaderOpts::from_collate_fn(DefaultCollate)
    }
}

impl<C> DataLoaderOpts<C> {
    /// The defaults with a function that makes a batch of a vector of items.
    pub fn with_collate_fn<T, B>(collate_fn: C) -> DataLoaderOpts<C>
    where
        C: Fn(Vec<T>) -> Result<B>,
    {
        DataLoaderOpts::from_collate_fn(collate_fn)
    }

    fn from_collate_fn(collate_fn: C) -> DataLoaderOpts<C> {
        DataLoaderOpts {
            batch_size: Some(1),
            shuffle: false,
            sampler: None,
            batch_sampler: None,
            num_workers: 0,
            collate_fn,
            drop_last: false,
            generator: None,
        }
    }
}

/// Gives a dataset in batches, in a new order for every epoch if wanted.
///
/// ```
/// use torch2rust_aten::{Tensor, manual_seed};
/// use torch2rust_c10::ScalarType;
/// use torch2rust_data::{DataLoader, DataLoaderOpts, TensorDataset};
///
/// # torch2rust_cpu::register();
/// let images = Tensor::from_vec(vec![128u8; 10 * 4], [10, 4]);
/// let labels = Tensor::from_vec((0..10i64).collect(), [10]);
/// let loader = DataLoader::new(
///     TensorDataset::new([images, labels]),
///     DataLoaderOpts { batch_size: Some(4), shuffle: true, num_workers: 2, ..Default::default() },
/// );
/// manual_seed(0);
/// for epoch in 0..2 {
///     let mut num_items = 0;
///     for [x, y] in &loader {
///         let x = x.to(ScalarType::Float);
///         assert_eq!(x.sizes()[0], y.sizes()[0]);
///         num_items += y.numel();
///     }
///     assert_eq!(num_items, 10, "epoch {epoch}");
/// }
/// ```
///
/// # Order
///
/// With the same seeds, the batches are those of PyTorch, and so are the random numbers that the
/// loader leaves to the rest of the program. The number of workers does not change the batches.
///
/// # Workers
///
/// Every iterator starts its own threads. They prepare at most two batches each in advance. When the
/// iterator ends or is dropped, it stops them and waits until they are gone, which takes no longer
/// than the item, or the batch from [`Dataset::get_batch`] or [`Dataset::get_items`], that a worker
/// is fetching.
///
/// # Errors
///
/// An error of the dataset comes at the place of its batch. `for batch in &loader` panics with it, and
/// [`DataLoader::try_iter`] returns it and can go on with the next batch. A panic of the dataset on a
/// worker becomes an error of the kind `Internal`.
pub struct DataLoader<D, C = DefaultCollate> {
    fetcher: MapDatasetFetcher<D, C>,
    index_sampler: IndexSampler,
    batch_size: Option<usize>,
    drop_last: bool,
    num_workers: usize,
    generator: Option<Generator>,
}

/// Refuses options about the order of the items that exclude each other. `given` says whether there is a
/// sampler, and whether there is one for batches.
#[doc(hidden)]
pub fn check_sampling(
    batch_size: Option<usize>,
    shuffle: bool,
    given: (bool, bool),
    drop_last: bool,
) -> Result<()> {
    let (has_sampler, has_batch_sampler) = given;
    torch_check_value!(
        !(has_sampler && shuffle),
        "sampler option is mutually exclusive with shuffle"
    );
    if has_batch_sampler {
        torch_check_value!(
            batch_size == Some(1) && !shuffle && !has_sampler && !drop_last,
            "batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and \
             drop_last"
        );
    } else {
        torch_check_value!(
            batch_size.is_some() || !drop_last,
            "batch_size=None option disables auto-batching and is mutually exclusive with drop_last"
        );
    }
    Ok(())
}

/// The sampler whose steps are those of the loader.
#[derive(Clone)]
enum IndexSampler {
    Batches(Arc<dyn Sampler<Vec<usize>>>),
    Items(Arc<dyn Sampler>),
}

/// The order of an epoch. An error ends it.
struct Indices {
    steps: Option<SamplerIter<Index>>,
}

impl IndexSampler {
    fn iter(&self) -> Indices {
        let steps: SamplerIter<Index> = match self {
            IndexSampler::Batches(sampler) => {
                Box::new(sampler.iter().map(|step| step.map(Index::Batch)))
            }
            IndexSampler::Items(sampler) => {
                Box::new(sampler.iter().map(|step| step.map(Index::Item)))
            }
        };
        Indices { steps: Some(steps) }
    }

    fn len(&self) -> Option<usize> {
        match self {
            IndexSampler::Batches(sampler) => sampler.len(),
            IndexSampler::Items(sampler) => sampler.len(),
        }
    }
}

impl Iterator for Indices {
    type Item = Result<Index>;

    fn next(&mut self) -> Option<Result<Index>> {
        let step = self.steps.as_mut()?.next();
        if !matches!(step, Some(Ok(_))) {
            self.steps = None;
        }
        step
    }
}

/// How many cores this process may run on, as `torch._utils.cpu_count` counts them. The standard library also
/// looks at the share of time that a container has.
fn cpu_count() -> Option<usize> {
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(mask) = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed:"))
    {
        let digits = mask.chars().filter_map(|digit| digit.to_digit(16));
        return Some(digits.map(|digit| digit.count_ones() as usize).sum());
    }
    std::thread::available_parallelism().ok().map(Into::into)
}

#[doc(hidden)]
pub fn check_worker_number_rationality(num_workers: usize) {
    if num_workers == 0 {
        return;
    }
    let suggestion = if let Some(cores) = cpu_count() {
        if num_workers <= cores {
            return;
        }
        let note =
            if cfg!(target_os = "linux") { "" } else { " (`cpuset` is not taken into account)" };
        format!(
            "Our suggested max number of worker in current system is {cores}{note}, which is smaller \
             than what this DataLoader is going to create."
        )
    } else {
        "DataLoader is not able to compute a suggested max number of worker in current system."
            .to_owned()
    };
    torch2rust_c10::torch_warn!(
        "This DataLoader will create {num_workers} worker processes in total. {suggestion} Please be \
         aware that excessive worker creation might get DataLoader running slow or even freeze, lower \
         the worker number to avoid potential slowness/freeze if necessary."
    );
}

impl<D: Dataset, C: CollateFn<D::Item>> DataLoader<D, C> {
    #[track_caller]
    pub fn new(dataset: D, opts: DataLoaderOpts<C>) -> DataLoader<D, C> {
        DataLoader::try_new(dataset, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`DataLoader::new`], but returns the error: `Value` for options that exclude each other.
    pub fn try_new(dataset: D, opts: DataLoaderOpts<C>) -> Result<DataLoader<D, C>> {
        let DataLoaderOpts { mut batch_size, shuffle, sampler, batch_sampler, .. } = opts;
        let DataLoaderOpts { num_workers, collate_fn, drop_last, generator, .. } = opts;
        let given = (sampler.is_some(), batch_sampler.is_some());
        check_sampling(batch_size, shuffle, given, drop_last)?;
        if batch_sampler.is_some() {
            batch_size = None;
        }
        let num_items = dataset.len();
        let sampler: Arc<dyn Sampler> = match sampler {
            Some(sampler) => sampler,
            None if shuffle => {
                let opts = RandomSamplerOpts { generator: generator.clone(), ..Default::default() };
                Arc::new(RandomSampler::try_new(num_items, opts)?)
            }
            None => Arc::new(SequentialSampler::new(num_items)),
        };
        let index_sampler = match (batch_sampler, batch_size) {
            (Some(batches), _) => IndexSampler::Batches(batches),
            (None, Some(batch_size)) => {
                let batches = BatchSampler::try_new(sampler, batch_size, drop_last)?;
                IndexSampler::Batches(Arc::new(batches))
            }
            (None, None) => IndexSampler::Items(sampler),
        };
        let fetcher =
            MapDatasetFetcher { dataset: Arc::new(dataset), collate_fn: Arc::new(collate_fn) };
        check_worker_number_rationality(num_workers);
        Ok(DataLoader { fetcher, index_sampler, batch_size, drop_last, num_workers, generator })
    }

    pub fn dataset(&self) -> &D {
        &self.fetcher.dataset
    }

    /// The items per batch; `None` with a `batch_sampler`, and when there are no batches.
    pub fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    pub fn drop_last(&self) -> bool {
        self.drop_last
    }

    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// The number of batches in an epoch.
    #[track_caller]
    #[allow(clippy::len_without_is_empty, reason = "the dataset says whether it is empty")]
    pub fn len(&self) -> usize {
        self.try_len().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`DataLoader::len`], but returns the error: `Type` if the sampler does not know it.
    pub fn try_len(&self) -> Result<usize> {
        let len = self.index_sampler.len();
        len.ok_or_else(|| torch_error!(Type, "the sampler of this DataLoader has no len()"))
    }
}

impl<D: Dataset + 'static, C: CollateFn<D::Item>> DataLoader<D, C> {
    /// Starts an epoch whose errors are panics. `for batch in &loader` calls it.
    #[track_caller]
    pub fn iter(&self) -> Iter<D, C> {
        Iter(self.try_iter().unwrap_or_else(|error| panic!("{error}")))
    }

    /// Starts an epoch in which every batch is a `Result`. Fails if the seed cannot be drawn or a
    /// thread cannot be started.
    ///
    /// ```
    /// use torch2rust_data::{DataLoader, List};
    ///
    /// # fn main() -> torch2rust_c10::Result<()> {
    /// for batch in DataLoader::new(List(vec![1i64, 2, 3]), Default::default()).try_iter()? {
    ///     let numbers = batch?;
    ///     assert_eq!(numbers.numel(), 1);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_iter(&self) -> Result<TryIter<D, C>> {
        // The original starts the sampler twice when it has workers. One that draws its order in `iter`
        // then gives another order than without workers, which must not happen here.
        let indices = self.index_sampler.iter();
        let base_seed = draw_seed(self.generator.as_ref())?;
        Ok(TryIter(if self.num_workers == 0 {
            Source::SingleThread { fetcher: self.fetcher.clone(), indices }
        } else {
            check_worker_number_rationality(self.num_workers);
            Source::Workers(Workers::start(&self.fetcher, indices, self.num_workers, base_seed)?)
        }))
    }
}

impl<D: Dataset + 'static, C: CollateFn<D::Item>> IntoIterator for &DataLoader<D, C> {
    type Item = C::Batch;
    type IntoIter = Iter<D, C>;

    #[track_caller]
    fn into_iter(self) -> Iter<D, C> {
        self.iter()
    }
}

/// The batches of an epoch. Panics where [`TryIter`] returns an error.
pub struct Iter<D: Dataset, C: CollateFn<D::Item>>(TryIter<D, C>);

impl<D: Dataset, C: CollateFn<D::Item>> Iterator for Iter<D, C> {
    type Item = C::Batch;

    #[track_caller]
    fn next(&mut self) -> Option<C::Batch> {
        self.0.next().map(|batch| batch.unwrap_or_else(|error| panic!("{error}")))
    }
}

impl<D: Dataset, C: CollateFn<D::Item>> FusedIterator for Iter<D, C> {}

/// The batches of an epoch, each of them a `Result`. After an error of the dataset, the next batch
/// follows; an error of the sampler is the end.
pub struct TryIter<D: Dataset, C: CollateFn<D::Item>>(Source<D, C>);

enum Source<D: Dataset, C: CollateFn<D::Item>> {
    SingleThread { fetcher: MapDatasetFetcher<D, C>, indices: Indices },
    Workers(Workers<C::Batch>),
}

impl<D: Dataset, C: CollateFn<D::Item>> Iterator for TryIter<D, C> {
    type Item = Result<C::Batch>;

    fn next(&mut self) -> Option<Result<C::Batch>> {
        match &mut self.0 {
            Source::SingleThread { fetcher, indices } => match indices.next()? {
                Ok(index) => fetcher.fetch(index, || false),
                Err(error) => Some(Err(error)),
            },
            Source::Workers(workers) => workers.next(),
        }
    }
}

impl<D: Dataset, C: CollateFn<D::Item>> FusedIterator for TryIter<D, C> {}

/// The main thread's side of the workers (`_MultiProcessingDataLoaderIter`).
///
/// Batch `i` goes to worker `i % num_workers`, which has a queue of its own. The batches come back in
/// one common queue in any order.
struct Workers<B> {
    indices: Indices,
    index_queues: Vec<Sender<(usize, Index)>>,
    data_queue: Receiver<(usize, Result<B>)>,
    is_done: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
    /// The batches that were sent and not yet returned, from the next one on. Those that are not
    /// finished are `None`.
    pending: VecDeque<Option<Result<B>>>,
    /// How many batches were returned. The first pending one has this number.
    num_returned: usize,
}

impl<B: Send + 'static> Workers<B> {
    fn start<D, C>(
        fetcher: &MapDatasetFetcher<D, C>,
        indices: Indices,
        num_workers: usize,
        base_seed: u64,
    ) -> Result<Workers<B>>
    where
        D: Dataset + 'static,
        C: CollateFn<D::Item, Batch = B>,
    {
        let (data_sender, data_queue) = channel();
        let mut workers = Workers {
            indices,
            index_queues: Vec::new(),
            data_queue,
            is_done: Arc::new(AtomicBool::new(false)),
            threads: Vec::new(),
            pending: VecDeque::new(),
            num_returned: 0,
        };
        for id in 0..num_workers {
            let info = WorkerInfo { id, num_workers, seed: base_seed + id as u64 };
            let (index_sender, index_queue) = channel();
            let (fetcher, data_queue) = (fetcher.clone(), data_sender.clone());
            let is_done = Arc::clone(&workers.is_done);
            let work = move || worker_loop(fetcher, info, index_queue, data_queue, &is_done);
            // If this fails, dropping `workers` stops those that run already.
            let thread = Builder::new().name("pt_data_worker".to_owned()).spawn(work)?;
            workers.index_queues.push(index_sender);
            workers.threads.push(thread);
        }
        for _ in 0..PREFETCH_FACTOR * num_workers {
            workers.try_put_index();
        }
        Ok(workers)
    }

    /// Sends the next step to its worker. The original raises an error of the sampler here, which is
    /// up to two rounds early. Here it waits for its turn, as without workers.
    fn try_put_index(&mut self) {
        let Some(step) = self.indices.next() else { return };
        let number = self.num_returned + self.pending.len();
        self.pending.push_back(match step {
            Ok(index) => {
                let queue = &self.index_queues[number % self.index_queues.len()];
                queue.send((number, index)).err().map(|_| Err(worker_is_gone()))
            }
            Err(error) => Some(Err(error)),
        });
    }

    fn next(&mut self) -> Option<Result<B>> {
        while let Some(None) = self.pending.front() {
            match self.data_queue.recv() {
                Ok((number, data)) => self.pending[number - self.num_returned] = Some(data),
                Err(_) => self.pending[0] = Some(Err(worker_is_gone())),
            }
        }
        let Some(data) = self.pending.pop_front().flatten() else {
            self.shut_down();
            return None;
        };
        self.num_returned += 1;
        // Before the batch is returned, because the original takes the numbers of the sampler here.
        self.try_put_index();
        Some(data)
    }
}

fn worker_is_gone() -> Error {
    torch_error!(Runtime, "a DataLoader worker exited unexpectedly")
}

impl<B> Workers<B> {
    /// Stops the threads and waits for their end. A worker that waits for an index wakes up because
    /// its queue is gone, and one that fetches items looks at `is_done`.
    fn shut_down(&mut self) {
        self.is_done.store(true, Ordering::Relaxed);
        self.index_queues.clear();
        for thread in self.threads.drain(..) {
            // The workers catch the panics of datasets, and there is nobody left to tell.
            let _ = thread.join();
        }
    }
}

impl<B> Drop for Workers<B> {
    fn drop(&mut self) {
        self.shut_down();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    /// Item 5 of every batch of 100 takes until the workers are told to stop.
    #[derive(Default)]
    struct Slow {
        num_waiting: AtomicUsize,
        num_fetched: AtomicUsize,
        is_done: OnceLock<Arc<AtomicBool>>,
    }

    fn wait_until(is_true: impl Fn() -> bool) {
        let start = Instant::now();
        while !is_true() {
            assert!(start.elapsed() < Duration::from_secs(30), "nothing happens");
            std::thread::yield_now();
        }
    }

    impl Dataset for Slow {
        type Item = usize;

        fn len(&self) -> usize {
            10_000
        }

        fn get(&self, index: usize) -> Result<usize> {
            if index % 100 == 5 {
                self.num_waiting.fetch_add(1, Ordering::SeqCst);
                wait_until(|| self.is_done.get().is_some_and(|flag| flag.load(Ordering::SeqCst)));
            }
            self.num_fetched.fetch_add(1, Ordering::SeqCst);
            Ok(index)
        }
    }

    #[test]
    fn dropping_waits_for_the_item_and_not_for_the_batch() {
        for num_workers in [1, 2, 7] {
            let opts = DataLoaderOpts {
                batch_size: Some(100),
                num_workers,
                ..DataLoaderOpts::with_collate_fn(|items: Vec<usize>| Ok(items))
            };
            let loader = DataLoader::new(Slow::default(), opts);
            let batches = loader.try_iter().unwrap();
            let Source::Workers(workers) = &batches.0 else { panic!("there are workers") };
            wait_until(|| loader.dataset().num_waiting.load(Ordering::SeqCst) == num_workers);
            assert!(loader.dataset().is_done.set(Arc::clone(&workers.is_done)).is_ok());
            drop(batches);
            assert_eq!(loader.dataset().num_fetched.load(Ordering::SeqCst), 6 * num_workers);
            assert_eq!(Arc::strong_count(&loader.fetcher.dataset), 1, "no worker is left");
        }
    }
}
