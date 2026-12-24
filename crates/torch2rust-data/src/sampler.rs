// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/utils/data/sampler.py
//   partial torch/csrc/api/include/torch/data/samplers/base.h (missing: reset with a new size, save, load)
//   partial torch/csrc/api/include/torch/data/samplers/random.h (missing: reset with a new size, save, load)
//   partial torch/csrc/api/include/torch/data/samplers/sequential.h (missing: reset with a new size, save, load)
//   merged  torch/csrc/api/src/data/samplers/random.cpp
//   merged  torch/csrc/api/src/data/samplers/sequential.cpp

//! The order in which the items of a dataset are used.
//!
//! Samplers know nothing about datasets and threads. They need only the number of items, which the
//! original asks its `data_source` for.

use crate::dataset::List;
use std::iter::from_fn;
use std::sync::Arc;
use torch2rust_aten::cpu_generator_impl::create_cpu_generator;
use torch2rust_aten::distributions_helper::{UniformIntFromToDistribution, randperm, uniform_int};
use torch2rust_aten::options::MultinomialOpts;
use torch2rust_aten::{Tensor, with_cpu_generator};
use torch2rust_c10::{Result, SharedGenerator, torch_check, torch_check_value};

/// The steps of one epoch. An error ends the epoch: nobody asks for a step after it.
pub type SamplerIter<I = usize> = Box<dyn Iterator<Item = Result<I>> + Send>;

/// Gives the indices of the items in the order of an epoch, or whole batches of them with
/// `I = Vec<usize>`. A [`List`] is a sampler that gives its elements in every epoch.
#[allow(clippy::len_without_is_empty, reason = "nobody asks a sampler whether it is empty")]
pub trait Sampler<I = usize>: Send + Sync {
    /// Starts an epoch. The loader calls this once per epoch.
    ///
    /// The samplers of this crate draw their random numbers when the first step is asked for, as
    /// the generator functions of Python do.
    fn iter(&self) -> SamplerIter<I>;

    /// The number of steps of an epoch, if it is known. Only `DataLoader::len` needs it.
    fn len(&self) -> Option<usize> {
        None
    }
}

impl<I: Clone + Send + Sync + 'static> Sampler<I> for List<I> {
    fn iter(&self) -> SamplerIter<I> {
        Box::new(self.0.clone().into_iter().map(Ok))
    }

    fn len(&self) -> Option<usize> {
        Some(self.0.len())
    }
}

/// A number from the generator, or from the default one, that serves as the seed of others
/// (`torch.empty((), dtype=torch.int64).random_(generator=generator).item()`).
pub fn draw_seed(generator: Option<&SharedGenerator>) -> Result<u64> {
    let seed: i64 = with_cpu_generator(generator, uniform_int)?;
    Ok(seed as u64)
}

/// Makes a list of indices when its first one is asked for.
fn late(draw: impl FnOnce() -> Result<Vec<i64>> + Send + 'static) -> SamplerIter {
    late_blocks(std::iter::once_with(draw))
}

/// Makes each list when the list before it is used up.
fn late_blocks(blocks: impl Iterator<Item = Result<Vec<i64>>> + Send + 'static) -> SamplerIter {
    Box::new(blocks.flat_map(|block| {
        let (indices, error) = match block {
            Ok(indices) => (indices, None),
            Err(error) => (Vec::new(), Some(error)),
        };
        indices.into_iter().map(|index| Ok(index as usize)).chain(error.map(Err))
    }))
}

/// Every index in ascending order.
#[derive(Debug, Clone, Copy)]
pub struct SequentialSampler {
    num_items: usize,
}

impl SequentialSampler {
    pub fn new(num_items: usize) -> SequentialSampler {
        SequentialSampler { num_items }
    }
}

impl Sampler for SequentialSampler {
    fn iter(&self) -> SamplerIter {
        Box::new((0..self.num_items).map(Ok))
    }

    fn len(&self) -> Option<usize> {
        Some(self.num_items)
    }
}

/// The options of [`RandomSampler::new`].
#[derive(Clone, Default)]
pub struct RandomSamplerOpts {
    /// Whether the same item can come again before all others had their turn.
    pub replacement: bool,
    /// The steps of an epoch; by default as many as there are items. Without replacement, larger
    /// numbers give several shuffled rounds.
    pub num_samples: Option<usize>,
    /// By default, every epoch has a generator of its own, whose seed comes from the default one.
    pub generator: Option<SharedGenerator>,
}

/// The indices in random order.
#[derive(Clone)]
pub struct RandomSampler {
    num_items: usize,
    num_samples: usize,
    replacement: bool,
    generator: Option<SharedGenerator>,
}

impl RandomSampler {
    #[track_caller]
    pub fn new(num_items: usize, opts: RandomSamplerOpts) -> RandomSampler {
        RandomSampler::try_new(num_items, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`RandomSampler::new`], but returns the error: `Value` if an epoch has no steps.
    pub fn try_new(num_items: usize, opts: RandomSamplerOpts) -> Result<RandomSampler> {
        let RandomSamplerOpts { replacement, num_samples, generator } = opts;
        let num_samples = num_samples.unwrap_or(num_items);
        check_num_samples(num_samples)?;
        Ok(RandomSampler { num_items, num_samples, replacement, generator })
    }
}

fn check_num_samples(num_samples: usize) -> Result<()> {
    torch_check_value!(
        num_samples > 0,
        "num_samples should be a positive integer value, but got num_samples={num_samples}"
    );
    Ok(())
}

/// How many numbers are drawn at a time with replacement.
const REPLACEMENT_BLOCK: usize = 32;

impl Sampler for RandomSampler {
    fn iter(&self) -> SamplerIter {
        let RandomSampler { num_items, num_samples, replacement, .. } = *self;
        let mut generator = self.generator.clone();
        let block_size = if replacement { REPLACEMENT_BLOCK } else { num_items };
        let num_full_blocks = num_samples.checked_div(block_size).unwrap_or(0);
        late_blocks((0..=num_full_blocks).map(move |block| {
            // Without replacement the original divides by zero here, for which there is no kind.
            torch_check!(num_items > 0, "cannot take samples from a data source without items");
            let generator = match &generator {
                Some(generator) => generator,
                None => generator.insert(create_cpu_generator(draw_seed(None)?)),
            };
            // The last block is drawn even when nothing of it is needed. That changes a generator
            // that the rest of the program uses too.
            let size = if block < num_full_blocks { block_size } else { num_samples % block_size };
            with_cpu_generator(Some(generator), |generator| {
                if replacement {
                    let indices = UniformIntFromToDistribution::new(num_items as u64, 0);
                    (0..size).map(|_| indices.sample(generator)).collect()
                } else {
                    let mut indices = randperm(num_items, generator);
                    indices.truncate(size);
                    indices
                }
            })
        }))
    }

    fn len(&self) -> Option<usize> {
        Some(self.num_samples)
    }
}

/// The given indices in random order.
#[derive(Clone)]
pub struct SubsetRandomSampler {
    indices: Arc<[usize]>,
    generator: Option<SharedGenerator>,
}

impl SubsetRandomSampler {
    /// Without a generator, the numbers come from the default one.
    pub fn new(
        indices: impl Into<Arc<[usize]>>,
        generator: Option<SharedGenerator>,
    ) -> SubsetRandomSampler {
        SubsetRandomSampler { indices: indices.into(), generator }
    }
}

impl Sampler for SubsetRandomSampler {
    fn iter(&self) -> SamplerIter {
        let SubsetRandomSampler { indices, generator } = self.clone();
        let num_indices = indices.len();
        let order =
            late(move || with_cpu_generator(generator.as_ref(), |g| randperm(num_indices, g)));
        Box::new(order.map(move |place| Ok(indices[place?])))
    }

    fn len(&self) -> Option<usize> {
        Some(self.indices.len())
    }
}

/// The options of [`WeightedRandomSampler::new`].
#[derive(Clone)]
pub struct WeightedRandomSamplerOpts {
    /// Whether an item can come more than once in an epoch. The default is `true`.
    pub replacement: bool,
    /// By default, the numbers come from the default generator.
    pub generator: Option<SharedGenerator>,
}

impl Default for WeightedRandomSamplerOpts {
    fn default() -> Self {
        WeightedRandomSamplerOpts { replacement: true, generator: None }
    }
}

/// Indices that are drawn with a probability in proportion to their weight.
///
/// Without replacement, and for a single sample, the order is that of PyTorch on a Mac. Builds of
/// PyTorch with MKL, such as those for x86, draw other numbers there.
#[derive(Clone)]
pub struct WeightedRandomSampler {
    weights: Arc<[f64]>,
    num_samples: usize,
    opts: WeightedRandomSamplerOpts,
}

impl WeightedRandomSampler {
    #[track_caller]
    pub fn new(
        weights: impl Into<Arc<[f64]>>,
        num_samples: usize,
        opts: WeightedRandomSamplerOpts,
    ) -> WeightedRandomSampler {
        WeightedRandomSampler::try_new(weights, num_samples, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`WeightedRandomSampler::new`], but returns the error: `Value` if an epoch has no steps.
    /// Weights that cannot be used fail when an epoch starts.
    pub fn try_new(
        weights: impl Into<Arc<[f64]>>,
        num_samples: usize,
        opts: WeightedRandomSamplerOpts,
    ) -> Result<WeightedRandomSampler> {
        check_num_samples(num_samples)?;
        Ok(WeightedRandomSampler { weights: weights.into(), num_samples, opts })
    }
}

impl Sampler for WeightedRandomSampler {
    fn iter(&self) -> SamplerIter {
        let WeightedRandomSampler { weights, num_samples, opts } = self.clone();
        late(move || {
            let weights = Tensor::try_from_slice(&weights, [weights.len() as i64])?;
            let WeightedRandomSamplerOpts { replacement, generator } = &opts;
            let opts = MultinomialOpts { replacement: *replacement, generator: generator.as_ref() };
            weights.try_multinomial_opts(num_samples as i64, opts)?.try_to_vec()
        })
    }

    fn len(&self) -> Option<usize> {
        Some(self.num_samples)
    }
}

/// Puts the indices of another sampler into batches.
#[derive(Clone)]
pub struct BatchSampler {
    sampler: Arc<dyn Sampler>,
    batch_size: usize,
    drop_last: bool,
}

impl BatchSampler {
    /// With `drop_last`, indices at the end that do not fill a batch are left out.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use torch2rust_data::{BatchSampler, Sampler, SequentialSampler};
    ///
    /// let batches = BatchSampler::new(Arc::new(SequentialSampler::new(5)), 2, false);
    /// let batches: Vec<Vec<usize>> = batches.iter().map(Result::unwrap).collect();
    /// assert_eq!(batches, [vec![0, 1], vec![2, 3], vec![4]]);
    /// ```
    #[track_caller]
    pub fn new(sampler: Arc<dyn Sampler>, batch_size: usize, drop_last: bool) -> BatchSampler {
        BatchSampler::try_new(sampler, batch_size, drop_last)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`BatchSampler::new`], but returns the error: `Value` for the batch size 0.
    pub fn try_new(
        sampler: Arc<dyn Sampler>,
        batch_size: usize,
        drop_last: bool,
    ) -> Result<BatchSampler> {
        torch_check_value!(
            batch_size > 0,
            "batch_size should be a positive integer value, but got batch_size={batch_size}"
        );
        Ok(BatchSampler { sampler, batch_size, drop_last })
    }
}

impl Sampler<Vec<usize>> for BatchSampler {
    fn iter(&self) -> SamplerIter<Vec<usize>> {
        let BatchSampler { sampler, batch_size, drop_last } = self.clone();
        // The other sampler starts with the first batch, in case it draws numbers right away.
        let mut indices = None;
        Box::new(from_fn(move || {
            let indices = indices.get_or_insert_with(|| sampler.iter().fuse());
            let batch: Result<Vec<usize>> = indices.take(batch_size).collect();
            match batch {
                Ok(batch) if batch.is_empty() || (drop_last && batch.len() < batch_size) => None,
                batch => Some(batch),
            }
        }))
    }

    fn len(&self) -> Option<usize> {
        let num_indices = self.sampler.len()?;
        Some(if self.drop_last {
            num_indices / self.batch_size
        } else {
            num_indices.div_ceil(self.batch_size)
        })
    }
}
