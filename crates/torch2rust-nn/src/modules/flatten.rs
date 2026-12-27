// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/flatten.py (missing: named tensor execution)

//! Joining dimensions.

use super::module::Forward;
use crate::Module;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Result;

/// Joins the dimensions from `start_dim` to `end_dim` into one. By default these are all but the first,
/// which stands for the samples of a batch.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Flatten {
    pub start_dim: i64,
    pub end_dim: i64,
}

/// Optional arguments of [`Flatten::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlattenOpts {
    pub start_dim: i64,
    pub end_dim: i64,
}

impl Default for FlattenOpts {
    fn default() -> FlattenOpts {
        FlattenOpts { start_dim: 1, end_dim: -1 }
    }
}

impl Flatten {
    pub fn new() -> Flatten {
        Flatten::default()
    }

    pub fn new_opts(opts: FlattenOpts) -> Flatten {
        Flatten { start_dim: opts.start_dim, end_dim: opts.end_dim }
    }

    fn extra_repr(&self) -> String {
        format!("start_dim={}, end_dim={}", self.start_dim, self.end_dim)
    }
}

impl Default for Flatten {
    fn default() -> Flatten {
        Flatten::new_opts(FlattenOpts::default())
    }
}

impl Forward<&Tensor> for Flatten {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        ops::flatten::call(input, self.start_dim, self.end_dim)
    }
}

/// Splits one dimension into a sequence of dimensions.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Unflatten {
    pub dim: i64,
    pub unflattened_size: Vec<i64>,
}

impl Unflatten {
    pub fn new(dim: i64, unflattened_size: impl Into<Vec<i64>>) -> Self {
        Self { dim, unflattened_size: unflattened_size.into() }
    }

    fn extra_repr(&self) -> String {
        format!(
            "dim={}, unflattened_size={}",
            self.dim,
            super::utils::python_tuple(&self.unflattened_size)
        )
    }
}

impl Forward<&Tensor> for Unflatten {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        ops::unflatten::call(input, self.dim, &self.unflattened_size)
    }
}
