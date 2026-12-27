// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/modules/fold.py

//! Sliding blocks of an image.

use super::module::Forward;
use crate::{Module, Size, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

pub use functional::{FoldOpts, UnfoldOpts};

/// Extracts sliding blocks into columns.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Unfold {
    pub kernel_size: Size<2>,
    pub dilation: Size<2>,
    pub padding: Size<2>,
    pub stride: Size<2>,
}

impl Unfold {
    pub fn new(kernel_size: impl Into<Size<2>>) -> Self {
        Self::new_opts(kernel_size, UnfoldOpts::default())
    }

    pub fn new_opts(kernel_size: impl Into<Size<2>>, opts: UnfoldOpts) -> Self {
        Self {
            kernel_size: kernel_size.into(),
            dilation: opts.dilation,
            padding: opts.padding,
            stride: opts.stride,
        }
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, dilation={}, padding={}, stride={}",
            self.kernel_size, self.dilation, self.padding, self.stride
        )
    }
}

impl Forward<&Tensor> for Unfold {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts =
            UnfoldOpts { dilation: self.dilation, padding: self.padding, stride: self.stride };
        functional::try_unfold_opts(input, self.kernel_size, opts)
    }
}

/// Sums the contributions of overlapping blocks into an image.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Fold {
    pub output_size: Size<2>,
    pub kernel_size: Size<2>,
    pub dilation: Size<2>,
    pub padding: Size<2>,
    pub stride: Size<2>,
}

impl Fold {
    pub fn new(output_size: impl Into<Size<2>>, kernel_size: impl Into<Size<2>>) -> Self {
        Self::new_opts(output_size, kernel_size, FoldOpts::default())
    }

    pub fn new_opts(
        output_size: impl Into<Size<2>>,
        kernel_size: impl Into<Size<2>>,
        opts: FoldOpts,
    ) -> Self {
        Self {
            output_size: output_size.into(),
            kernel_size: kernel_size.into(),
            dilation: opts.dilation,
            padding: opts.padding,
            stride: opts.stride,
        }
    }

    fn extra_repr(&self) -> String {
        format!(
            "output_size={}, kernel_size={}, dilation={}, padding={}, stride={}",
            self.output_size, self.kernel_size, self.dilation, self.padding, self.stride
        )
    }
}

impl Forward<&Tensor> for Fold {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = FoldOpts { dilation: self.dilation, padding: self.padding, stride: self.stride };
        functional::try_fold_opts(input, self.output_size, self.kernel_size, opts)
    }
}
