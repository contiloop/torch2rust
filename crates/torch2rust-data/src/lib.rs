// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/__init__.py (missing: what the headers of the other files miss)

//! Dataset, samplers and DataLoader.
//!
//! - A [`Dataset`] gives an item for an index. [`TensorDataset`] takes its items from tensors,
//!   [`Subset`] and [`random_split`] choose some of the items of another dataset, and a [`List`]
//!   has them in a vector.
//! - A [`Sampler`] gives the indices in the order of an epoch, and [`BatchSampler`] makes batches of
//!   them. They work without the rest of the crate.
//! - [`default_collate`] turns the items of a batch into tensors.
//! - [`DataLoader`] puts these together, with worker threads if wanted.
//!
//! With the same seeds, everything random is the same as in PyTorch.
//!
//! Not here yet: `IterableDataset`, `pin_memory`, `timeout`, `persistent_workers`, `prefetch_factor`
//! as an option, `worker_init_fn`, samplers for distributed training, and datapipes.
#![forbid(unsafe_code)]

#[path = "_utils/mod.rs"]
mod utils;

pub mod dataloader;
pub mod dataset;
pub mod sampler;

pub(crate) use utils::fetch;
pub use utils::{collate, worker};

pub use collate::{Collate, CollateFn, DefaultCollate, default_collate, try_default_collate};
pub use dataloader::{DataLoader, DataLoaderOpts};
pub use dataset::{
    Dataset, List, RandomSplitOpts, SplitLengths, Subset, TensorDataset, random_split,
    random_split_opts, try_random_split, try_random_split_opts,
};
pub use sampler::{
    BatchSampler, RandomSampler, RandomSamplerOpts, Sampler, SamplerIter, SequentialSampler,
    SubsetRandomSampler, WeightedRandomSampler, WeightedRandomSamplerOpts, draw_seed,
};
pub use worker::{WorkerInfo, get_worker_info};
