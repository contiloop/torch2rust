// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/utils/data/_utils/fetch.py

//! Fetches a batch from a dataset.

use crate::binding::Object;
use crate::utils::data::dataset::{get_items, tensor_batch};
use pyo3::prelude::*;
use pyo3::types::PyList;

/// How a loader makes a batch. It goes to the workers.
pub struct Recipe<'py> {
    pub dataset: Object<'py>,
    pub is_iterable: bool,
    /// Whether an index is a list of numbers, whose items `collate_fn` puts together.
    pub auto_collation: bool,
    pub collate_fn: Object<'py>,
    pub drop_last: bool,
}

/// Makes batches in one process.
pub struct Fetcher {
    dataset: Py<PyAny>,
    /// The iterator of an `IterableDataset`, and whether it has ended.
    items: Option<(Py<PyAny>, bool)>,
    auto_collation: bool,
    collate_fn: Py<PyAny>,
    drop_last: bool,
}

impl Fetcher {
    pub fn new(recipe: &Recipe) -> PyResult<Fetcher> {
        let items = match recipe.is_iterable {
            true => Some((recipe.dataset.try_iter()?.into_any().unbind(), false)),
            false => None,
        };
        Ok(Fetcher {
            dataset: recipe.dataset.clone().unbind(),
            items,
            auto_collation: recipe.auto_collation,
            collate_fn: recipe.collate_fn.clone().unbind(),
            drop_last: recipe.drop_last,
        })
    }

    /// The batch for an index. `None` is the end of an `IterableDataset`.
    pub fn fetch<'py>(&mut self, index: &Bound<'py, PyAny>) -> PyResult<Option<Object<'py>>> {
        let py = index.py();
        let collate_fn = self.collate_fn.bind(py);
        let Some((items, has_ended)) = &mut self.items else {
            let dataset = self.dataset.bind(py);
            if !self.auto_collation {
                return collate_fn.call1((dataset.get_item(index)?,)).map(Some);
            }
            let default = py.import("torch2rust._C._data")?.getattr("default_collate")?;
            if collate_fn.is(&default)
                && let Some(batch) = tensor_batch(dataset, index)?
            {
                return Ok(Some(batch));
            }
            return collate_fn.call1((get_items(dataset, index)?,)).map(Some);
        };
        if *has_ended {
            return Ok(None);
        }
        let mut items = items.bind(py).try_iter()?;
        if !self.auto_collation {
            return items.next().map(|item| collate_fn.call1((item?,))).transpose();
        }
        let size = index.len()?;
        let batch = items.by_ref().take(size).collect::<PyResult<Vec<_>>>()?;
        *has_ended = batch.len() < size;
        if batch.is_empty() || (self.drop_last && batch.len() < size) {
            return Ok(None);
        }
        collate_fn.call1((PyList::new(py, batch)?,)).map(Some)
    }
}
