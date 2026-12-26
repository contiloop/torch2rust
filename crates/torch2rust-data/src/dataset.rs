// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/dataset.py (missing: StackDataset, ConcatDataset, ChainDataset, and in Rust IterableDataset)
//   partial torch/csrc/api/include/torch/data/datasets/base.h (missing: BatchDataset, StreamDataset, map)
//   merged  torch/csrc/api/include/torch/data/datasets/tensor.h
//   merged  torch/csrc/api/include/torch/data/example.h

//! Datasets, which give an item for each index.

use crate::collate::Collate;
use std::sync::Arc;
use torch2rust_aten::distributions_helper::randperm;
use torch2rust_aten::{Generator, Tensor, with_cpu_generator};
use torch2rust_c10::{Result, torch_check_type, torch_check_value, torch_check_with, torch_error};

/// Items that are found by a number from 0 to `len() - 1`.
///
/// ```
/// use torch2rust_c10::Result;
/// use torch2rust_data::{DataLoader, Dataset};
///
/// /// The numbers from 0 on, with their squares.
/// struct Squares(usize);
///
/// impl Dataset for Squares {
///     type Item = (i64, f64);
///
///     fn len(&self) -> usize {
///         self.0
///     }
///
///     fn get(&self, index: usize) -> Result<(i64, f64)> {
///         Ok((index as i64, (index * index) as f64))
///     }
/// }
///
/// let loader = DataLoader::new(Squares(3), Default::default());
/// for (numbers, squares) in &loader {
///     assert_eq!(numbers.to_vec::<i64>()[0].pow(2) as f64, squares.to_vec::<f64>()[0]);
/// }
/// ```
///
/// # Threads
///
/// The worker threads of a `DataLoader` call the same dataset at the same time. In the original,
/// each worker process has a copy.
///
/// # Random numbers
///
/// An item that needs random numbers, for example to crop an image, should make a generator from a
/// seed of the dataset, the epoch and the index. Then it is the same for every number of workers.
///
/// The default generator belongs to the whole program: worker threads draw from it in an order that
/// nobody knows, and the training loop gets other numbers too. In the original every worker process
/// has a default generator of its own, with the seed that `get_worker_info` tells, so there too the
/// items depend on the number of workers.
///
/// ```
/// use std::sync::Arc;
/// use std::sync::atomic::{AtomicU64, Ordering};
/// use torch2rust_aten::Generator;
/// use torch2rust_c10::Result;
/// use torch2rust_data::{DataLoader, DataLoaderOpts, Dataset, draw_seed};
///
/// struct Noise {
///     seed: u64,
///     epoch: AtomicU64,
/// }
///
/// impl Dataset for Noise {
///     type Item = i64;
///
///     fn len(&self) -> usize {
///         100
///     }
///
///     fn get(&self, index: usize) -> Result<i64> {
///         let first = self.epoch.load(Ordering::Relaxed) * self.len() as u64;
///         let generator = Generator::new().manual_seed(self.seed + first + index as u64);
///         // `generator` serves for every operator that takes one.
///         Ok(draw_seed(Some(&generator))? as i64)
///     }
/// }
///
/// # torch2rust_cpu::register();
/// let dataset = Arc::new(Noise { seed: 1, epoch: AtomicU64::new(0) });
/// let opts = DataLoaderOpts { num_workers: 2, ..Default::default() };
/// let loader = DataLoader::new(Arc::clone(&dataset), opts);
/// for epoch in 0..2 {
///     // Before the loop, because the workers start at once.
///     dataset.epoch.store(epoch, Ordering::Relaxed);
///     for (index, batch) in loader.iter().enumerate() {
///         assert_eq!(batch.to_vec::<i64>(), [dataset.get(index).unwrap()]);
///     }
/// }
/// ```
pub trait Dataset: Send + Sync {
    type Item;

    /// The number of items. A `DataLoader` asks for it once, when it is made.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The item with this index (`__getitem__`).
    fn get(&self, index: usize) -> Result<Self::Item>;

    /// Several items at once (`__getitems__`), for datasets that can do it faster than one after
    /// the other, such as a file or database with one request. `None` if it cannot.
    fn get_items(&self, _indices: &[usize]) -> Option<Result<Vec<Self::Item>>> {
        None
    }

    /// What `default_collate` makes of these items, for datasets that have a faster way to it than
    /// through the single items. `None` if it has none. Not called with another `collate_fn`.
    ///
    /// An implementation repeats the type of the result as it is written here, without the `where`.
    fn get_batch(&self, _indices: &[usize]) -> Option<Result<<Self::Item as Collate>::Batch>>
    where
        Self::Item: Collate,
    {
        None
    }
}

/// Lets several loaders and the rest of the program use one dataset.
impl<D: Dataset + ?Sized> Dataset for Arc<D> {
    type Item = D::Item;

    fn len(&self) -> usize {
        (**self).len()
    }

    fn get(&self, index: usize) -> Result<D::Item> {
        (**self).get(index)
    }

    fn get_items(&self, indices: &[usize]) -> Option<Result<Vec<D::Item>>> {
        (**self).get_items(indices)
    }

    fn get_batch(&self, indices: &[usize]) -> Option<Result<<D::Item as Collate>::Batch>>
    where
        D::Item: Collate,
    {
        (**self).get_batch(indices)
    }
}

/// A list that serves as a dataset, a sampler or a `batch_sampler`, which every list does in Python.
///
/// A vector itself does not, because the traits would hide its own `get` and `iter`.
#[derive(Debug, Clone)]
pub struct List<T>(pub Vec<T>);

impl<T: Clone + Send + Sync> Dataset for List<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, index: usize) -> Result<T> {
        element(&self.0, index)
    }
}

fn element<T: Clone>(list: &[T], index: usize) -> Result<T> {
    let element = list.get(index).cloned();
    element.ok_or_else(|| {
        torch_error!(Index, "index {index} is out of range for a list of {} items", list.len())
    })
}

/// Tensors whose first dimension counts the items. An item has one part of each tensor, which
/// shares its memory with the whole.
///
/// ```
/// use torch2rust_aten::Tensor;
/// use torch2rust_data::{DataLoader, DataLoaderOpts, TensorDataset};
///
/// # torch2rust_cpu::register();
/// let images = Tensor::from_vec(vec![0.5f32; 6 * 4], [6, 4]);
/// let labels = Tensor::from_slice(&[0i64, 1, 2, 0, 1, 2], [6]);
/// let dataset = TensorDataset::new([images, labels]);
/// let opts = DataLoaderOpts { batch_size: Some(3), ..Default::default() };
/// for [images, labels] in &DataLoader::new(dataset, opts) {
///     assert_eq!((&images.sizes()[..], &labels.sizes()[..]), (&[3, 4][..], &[3][..]));
/// }
/// ```
#[derive(Debug, Clone)]
pub struct TensorDataset<const N: usize> {
    tensors: [Tensor; N],
    len: usize,
}

impl<const N: usize> TensorDataset<N> {
    #[track_caller]
    pub fn new(tensors: [Tensor; N]) -> TensorDataset<N> {
        TensorDataset::try_new(tensors).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`TensorDataset::new`], but returns the error: `Assertion` for tensors with different
    /// numbers of items, and `Index` for a tensor without dimensions.
    pub fn try_new(tensors: [Tensor; N]) -> Result<TensorDataset<N>> {
        const { assert!(N > 0, "a dataset without tensors has no length") };
        let len = tensors[0].try_size(0)?;
        for tensor in &tensors {
            torch_check_with!(
                Assertion,
                tensor.try_size(0)? == len,
                "Size mismatch between tensors"
            );
        }
        Ok(TensorDataset { tensors, len: len as usize })
    }

    pub fn tensors(&self) -> &[Tensor; N] {
        &self.tensors
    }
}

impl<const N: usize> Dataset for TensorDataset<N> {
    type Item = [Tensor; N];

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<[Tensor; N]> {
        try_map(self.tensors.each_ref(), |tensor| tensor.try_select(0, index as i64))
    }

    /// Copies the items of a tensor with one operator.
    fn get_batch(&self, indices: &[usize]) -> Option<Result<<Self::Item as Collate>::Batch>> {
        if indices.is_empty() {
            return None;
        }
        Some(self.index_select(indices))
    }
}

impl<const N: usize> TensorDataset<N> {
    fn index_select(&self, indices: &[usize]) -> Result<[Tensor; N]> {
        let indices: Vec<i64> = indices.iter().map(|index| *index as i64).collect();
        let index = Tensor::try_from_slice(&indices, [indices.len() as i64])?;
        try_map(self.tensors.each_ref(), |tensor| {
            if tensor.is_cpu() {
                return tensor.try_index_select(0, &index);
            }
            tensor.try_index_select(0, &index.try_to(tensor.device())?)
        })
    }
}

/// `<[T; N]>::try_map`, which is not stable yet.
pub(crate) fn try_map<T, R, const N: usize>(
    values: [T; N],
    f: impl FnMut(T) -> Result<R>,
) -> Result<[R; N]> {
    let results: Vec<R> = values.into_iter().map(f).collect::<Result<_>>()?;
    Ok(results.try_into().unwrap_or_else(|_| unreachable!("every value has a result")))
}

/// The items of another dataset with the given indices.
#[derive(Debug, Clone)]
pub struct Subset<D> {
    pub dataset: D,
    pub indices: Vec<usize>,
}

impl<D: Dataset> Subset<D> {
    pub fn new(dataset: D, indices: Vec<usize>) -> Subset<D> {
        Subset { dataset, indices }
    }

    /// The indices in the whole dataset.
    fn translate(&self, indices: &[usize]) -> Result<Vec<usize>> {
        indices.iter().map(|index| element(&self.indices, *index)).collect()
    }
}

impl<D: Dataset> Dataset for Subset<D> {
    type Item = D::Item;

    fn len(&self) -> usize {
        self.indices.len()
    }

    fn get(&self, index: usize) -> Result<D::Item> {
        self.dataset.get(element(&self.indices, index)?)
    }

    fn get_items(&self, indices: &[usize]) -> Option<Result<Vec<D::Item>>> {
        match self.translate(indices) {
            Ok(indices) => self.dataset.get_items(&indices),
            Err(error) => Some(Err(error)),
        }
    }

    fn get_batch(&self, indices: &[usize]) -> Option<Result<<D::Item as Collate>::Batch>>
    where
        D::Item: Collate,
    {
        match self.translate(indices) {
            Ok(indices) => self.dataset.get_batch(&indices),
            Err(error) => Some(Err(error)),
        }
    }
}

/// How [`random_split`] divides a dataset: into parts with these numbers of items, or with these
/// fractions of all items. Arrays, slices and vectors of `usize` or `f64` become one.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitLengths {
    Counts(Vec<usize>),
    Fractions(Vec<f64>),
}

macro_rules! split_lengths {
    ($($number:ty => $kind:ident,)*) => { $(
        impl<const N: usize> From<[$number; N]> for SplitLengths {
            fn from(lengths: [$number; N]) -> SplitLengths {
                SplitLengths::$kind(lengths.into())
            }
        }

        impl From<&[$number]> for SplitLengths {
            fn from(lengths: &[$number]) -> SplitLengths {
                SplitLengths::$kind(lengths.into())
            }
        }

        impl From<Vec<$number>> for SplitLengths {
            fn from(lengths: Vec<$number>) -> SplitLengths {
                SplitLengths::$kind(lengths)
            }
        }
    )* };
}

split_lengths! {
    usize => Counts,
    f64 => Fractions,
}

impl SplitLengths {
    /// The number of items in each part of a dataset with `len` items.
    fn resolve(self, len: usize) -> Result<Vec<usize>> {
        const MISMATCH: &str =
            "Sum of input lengths does not equal the length of the input dataset!";
        let lengths = match self {
            // The original cannot tell these from fractions, so `[1]` is the whole dataset.
            SplitLengths::Counts(counts) if counts.iter().sum::<usize>() == 1 => {
                distribute(len, &counts.iter().map(|count| *count as f64).collect::<Vec<_>>())?
            }
            SplitLengths::Counts(counts) => counts,
            SplitLengths::Fractions(fractions) => {
                let sum = compensated_sum(&fractions);
                if !(is_close_to_one(sum) && sum <= 1.0) {
                    torch_check_value!(sum == len as f64, "{MISMATCH}");
                    torch_check_type!(
                        fractions.is_empty(),
                        "lengths that are no fractions must be integers"
                    );
                    return Ok(Vec::new());
                }
                distribute(len, &fractions)?
            }
        };
        torch_check_value!(lengths.iter().sum::<usize>() == len, "{MISMATCH}");
        Ok(lengths)
    }
}

/// Divides `len` items by fractions. Those that are left over after rounding down go to the parts
/// from the first one on, one each.
fn distribute(len: usize, fractions: &[f64]) -> Result<Vec<usize>> {
    let mut lengths = Vec::with_capacity(fractions.len());
    for (i, fraction) in fractions.iter().enumerate() {
        torch_check_value!(
            (0.0..=1.0).contains(fraction),
            "Fraction at index {i} is not between 0 and 1"
        );
        lengths.push((len as f64 * fraction).floor() as usize);
    }
    let remainder = len.saturating_sub(lengths.iter().sum());
    let num_parts = lengths.len();
    for i in 0..remainder {
        lengths[i % num_parts] += 1;
    }
    for (i, &length) in lengths.iter().enumerate() {
        if length == 0 {
            torch2rust_c10::torch_warn!(
                "Length of split at index {i} is 0. This might result in an empty dataset."
            );
        }
    }
    Ok(lengths)
}

/// `math.isclose(x, 1)`.
fn is_close_to_one(x: f64) -> bool {
    (x - 1.0).abs() <= 1e-9 * x.abs().max(1.0)
}

/// `sum` of Python, which corrects the rounding errors of the additions since version 3.12. It
/// decides whether fractions such as 0.33, 0.56 and 0.11 give more than 1.
fn compensated_sum(values: &[f64]) -> f64 {
    let (mut sum, mut correction) = (0.0f64, 0.0f64);
    for value in values {
        let next = sum + value;
        correction +=
            if sum.abs() >= value.abs() { (sum - next) + value } else { (value - next) + sum };
        sum = next;
    }
    if correction.is_finite() { sum + correction } else { sum }
}

/// The optional arguments of [`random_split_opts`].
#[derive(Clone, Copy, Default)]
pub struct RandomSplitOpts<'a> {
    /// By default, the numbers come from the default generator.
    pub generator: Option<&'a Generator>,
}

/// Divides a dataset at random into parts without common items.
///
/// ```
/// use torch2rust_data::{Dataset, List, random_split};
///
/// let items: List<i64> = List((0..10).collect());
/// let lengths = |parts: &[_]| parts.iter().map(Dataset::len).collect::<Vec<_>>();
/// assert_eq!(lengths(&random_split(items.clone(), [7, 3])), [7, 3]);
/// // The part that rounding leaves over goes to the first ones.
/// assert_eq!(lengths(&random_split(items, [0.25, 0.75])), [3, 7]);
/// ```
///
/// As in the original, whole numbers with the sum 1 count as fractions: `[1, 0]` gives all items to
/// the first part.
#[track_caller]
pub fn random_split<D: Dataset>(
    dataset: D,
    lengths: impl Into<SplitLengths>,
) -> Vec<Subset<Arc<D>>> {
    random_split_opts(dataset, lengths, RandomSplitOpts::default())
}

/// Like [`random_split`], but returns the error: `Value` for lengths that do not fit the dataset,
/// and `Type` for numbers of items that are not of an integer type.
pub fn try_random_split<D: Dataset>(
    dataset: D,
    lengths: impl Into<SplitLengths>,
) -> Result<Vec<Subset<Arc<D>>>> {
    try_random_split_opts(dataset, lengths, RandomSplitOpts::default())
}

/// [`random_split`] with a generator.
#[track_caller]
pub fn random_split_opts<D: Dataset>(
    dataset: D,
    lengths: impl Into<SplitLengths>,
    opts: RandomSplitOpts,
) -> Vec<Subset<Arc<D>>> {
    try_random_split_opts(dataset, lengths, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`random_split_opts`], but returns the error.
pub fn try_random_split_opts<D: Dataset>(
    dataset: D,
    lengths: impl Into<SplitLengths>,
    opts: RandomSplitOpts,
) -> Result<Vec<Subset<Arc<D>>>> {
    let len = dataset.len();
    let lengths = lengths.into().resolve(len)?;
    let order = with_cpu_generator(opts.generator, |generator| randperm(len, generator))?;
    let mut order = order.into_iter().map(|index| index as usize);
    let dataset = Arc::new(dataset);
    let part = |length| Subset::new(Arc::clone(&dataset), order.by_ref().take(length).collect());
    Ok(lengths.into_iter().map(part).collect())
}
