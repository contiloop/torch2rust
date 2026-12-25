// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/_utils/fetch.py (missing: in Rust _IterableDatasetFetcher, which only the Python package has)

//! Fetches the items of one step from a dataset.

use crate::collate::CollateFn;
use crate::dataset::Dataset;
use std::sync::Arc;
use torch2rust_c10::Result;

/// What a sampler gives for one step.
pub(crate) enum Index {
    /// The items of a batch.
    Batch(Vec<usize>),
    /// A single item, when the loader makes no batches.
    Item(usize),
}

pub(crate) struct MapDatasetFetcher<D, C> {
    pub dataset: Arc<D>,
    pub collate_fn: Arc<C>,
}

/// By hand, because `derive` would ask the dataset for `Clone`.
impl<D, C> Clone for MapDatasetFetcher<D, C> {
    fn clone(&self) -> Self {
        MapDatasetFetcher {
            dataset: Arc::clone(&self.dataset),
            collate_fn: Arc::clone(&self.collate_fn),
        }
    }
}

impl<D: Dataset, C: CollateFn<D::Item>> MapDatasetFetcher<D, C> {
    /// `None` if `is_stopped` held before everything was fetched. It is asked before each item, so
    /// that stopping never waits for a whole batch of slow items.
    pub fn fetch(&self, index: Index, is_stopped: impl Fn() -> bool) -> Option<Result<C::Batch>> {
        if is_stopped() {
            return None;
        }
        let indices = match index {
            Index::Item(index) => {
                let item = self.dataset.get(index);
                return Some(item.and_then(|item| self.collate_fn.convert(item)));
            }
            Index::Batch(indices) => indices,
        };
        if let Some(batch) = self.collate_fn.get_batch(&*self.dataset, &indices) {
            return Some(batch);
        }
        let items = match self.dataset.get_items(&indices) {
            Some(items) => items,
            None => {
                let mut items = Vec::with_capacity(indices.len());
                for index in indices {
                    if is_stopped() {
                        return None;
                    }
                    match self.dataset.get(index) {
                        Ok(item) => items.push(item),
                        Err(error) => return Some(Err(error)),
                    }
                }
                Ok(items)
            }
        };
        Some(items.and_then(|items| self.collate_fn.collate(items)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counting(AtomicUsize);

    impl Dataset for Counting {
        type Item = usize;

        fn len(&self) -> usize {
            100
        }

        fn get(&self, index: usize) -> Result<usize> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(index)
        }
    }

    #[test]
    fn no_item_is_fetched_after_the_stop() {
        let fetcher = MapDatasetFetcher {
            dataset: Arc::new(Counting(AtomicUsize::new(0))),
            collate_fn: Arc::new(|items: Vec<usize>| Ok(items)),
        };
        let num_fetched = || fetcher.dataset.0.load(Ordering::Relaxed);
        let batch = || Index::Batch((0..100).collect());
        assert!(fetcher.fetch(batch(), || num_fetched() == 3).is_none());
        assert_eq!(num_fetched(), 3);
        assert!(fetcher.fetch(Index::Item(0), || true).is_none());
        assert_eq!(num_fetched(), 3);
        assert_eq!(fetcher.fetch(batch(), || false).unwrap().unwrap().len(), 100);
    }
}
