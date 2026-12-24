// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/pooling.py (missing: poolings over one and three dimensions, MaxUnpool, FractionalMaxPool, LPPool, AdaptiveMaxPool, return_indices)
//   merged  torch/csrc/api/include/torch/nn/modules/pooling.h
//   merged  torch/csrc/api/include/torch/nn/options/pooling.h
//   merged  torch/csrc/api/src/nn/modules/pooling.cpp
//   merged  torch/csrc/api/src/nn/options/pooling.cpp

//! Poolings, which make images smaller.

use super::module::Forward;
use super::python_bool;
use super::utils::{OutputSize, Size};
use crate::{Module, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

/// The largest element in each window of an image. The input has the shape `(N, C, H, W)` or `(C, H, W)`.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, MaxPool2d, MaxPool2dOpts};
///
/// let x = randn([20, 16, 50, 32]);
/// assert_eq!(MaxPool2d::new(2).forward(&x).shape()[..], [20, 16, 25, 16]);
/// // nn.MaxPool2d((3, 2), stride=(2, 1))
/// let opts = MaxPool2dOpts { stride: Some([2, 1].into()), ..Default::default() };
/// assert_eq!(MaxPool2d::new_opts([3, 2], opts).forward(&x).shape()[..], [20, 16, 24, 31]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct MaxPool2d {
    pub kernel_size: Size<2>,
    pub stride: Size<2>,
    pub padding: Size<2>,
    pub dilation: Size<2>,
    pub ceil_mode: bool,
}

/// Optional arguments of [`MaxPool2d::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2dOpts {
    /// How far the window moves for the next element of the output. `None` is the size of the window.
    pub stride: Option<Size<2>>,
    /// How far the first window begins before the image.
    pub padding: Size<2>,
    /// The distance between neighbours in the window.
    pub dilation: Size<2>,
    /// Whether windows may end behind the image.
    pub ceil_mode: bool,
}

impl Default for MaxPool2dOpts {
    fn default() -> MaxPool2dOpts {
        MaxPool2dOpts {
            stride: None,
            padding: Size::All(0),
            dilation: Size::All(1),
            ceil_mode: false,
        }
    }
}

impl MaxPool2d {
    pub fn new(kernel_size: impl Into<Size<2>>) -> MaxPool2d {
        MaxPool2d::new_opts(kernel_size, MaxPool2dOpts::default())
    }

    pub fn new_opts(kernel_size: impl Into<Size<2>>, opts: MaxPool2dOpts) -> MaxPool2d {
        let kernel_size = kernel_size.into();
        let MaxPool2dOpts { stride, padding, dilation, ceil_mode } = opts;
        let stride = stride.unwrap_or(kernel_size);
        MaxPool2d { kernel_size, stride, padding, dilation, ceil_mode }
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, stride={}, padding={}, dilation={}, ceil_mode={}",
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            python_bool(self.ceil_mode)
        )
    }
}

impl Forward<&Tensor> for MaxPool2d {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::MaxPool2dOpts {
            stride: self.stride.each().into(),
            padding: self.padding.each().into(),
            dilation: self.dilation.each().into(),
            ceil_mode: self.ceil_mode,
        };
        functional::try_max_pool2d_opts(input, self.kernel_size.each(), opts)
    }
}

/// The mean of each window of an image. The input has the shape `(N, C, H, W)` or `(C, H, W)`.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::Tensor;
/// use torch2rust_nn::{AvgPool2d, Forward};
///
/// let x = Tensor::from_slice(&[1f32, 2.0, 3.0, 6.0], [1, 2, 2]);
/// assert_eq!(AvgPool2d::new(2).forward(&x).to_vec::<f32>(), [3.0]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct AvgPool2d {
    pub kernel_size: Size<2>,
    pub stride: Size<2>,
    pub padding: Size<2>,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    pub divisor_override: Option<i64>,
}

/// Optional arguments of [`AvgPool2d::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPool2dOpts {
    /// How far the window moves for the next element of the output. `None` is the size of the window.
    pub stride: Option<Size<2>>,
    /// How far the first window begins before the image.
    pub padding: Size<2>,
    /// Whether windows may end behind the image.
    pub ceil_mode: bool,
    /// Whether the zeros of the padding count as elements.
    pub count_include_pad: bool,
    /// Takes the place of the number of elements by which the sum is divided.
    pub divisor_override: Option<i64>,
}

impl Default for AvgPool2dOpts {
    fn default() -> AvgPool2dOpts {
        AvgPool2dOpts {
            stride: None,
            padding: Size::All(0),
            ceil_mode: false,
            count_include_pad: true,
            divisor_override: None,
        }
    }
}

impl AvgPool2d {
    pub fn new(kernel_size: impl Into<Size<2>>) -> AvgPool2d {
        AvgPool2d::new_opts(kernel_size, AvgPool2dOpts::default())
    }

    pub fn new_opts(kernel_size: impl Into<Size<2>>, opts: AvgPool2dOpts) -> AvgPool2d {
        let kernel_size = kernel_size.into();
        let AvgPool2dOpts { stride, padding, ceil_mode, count_include_pad, divisor_override } =
            opts;
        let stride = stride.unwrap_or(kernel_size);
        AvgPool2d { kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override }
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, stride={}, padding={}",
            self.kernel_size, self.stride, self.padding
        )
    }
}

impl Forward<&Tensor> for AvgPool2d {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::AvgPool2dOpts {
            stride: self.stride.each().into(),
            padding: self.padding.each().into(),
            ceil_mode: self.ceil_mode,
            count_include_pad: self.count_include_pad,
            divisor_override: self.divisor_override,
        };
        functional::try_avg_pool2d_opts(input, self.kernel_size.each(), opts)
    }
}

/// The means of as many windows as the output shall have elements, whatever size the images have.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{AdaptiveAvgPool2d, Forward};
///
/// let x = randn([1, 64, 10, 9]);
/// assert_eq!(AdaptiveAvgPool2d::new([5, 7]).forward(&x).shape()[..], [1, 64, 5, 7]);
/// // nn.AdaptiveAvgPool2d((None, 7))
/// let pool = AdaptiveAvgPool2d::new([None, Some(7)]);
/// assert_eq!(pool.forward(&x).shape()[..], [1, 64, 10, 7]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct AdaptiveAvgPool2d {
    pub output_size: OutputSize,
}

impl AdaptiveAvgPool2d {
    pub fn new(output_size: impl Into<OutputSize>) -> AdaptiveAvgPool2d {
        AdaptiveAvgPool2d { output_size: output_size.into() }
    }

    fn extra_repr(&self) -> String {
        format!("output_size={}", self.output_size)
    }
}

impl Forward<&Tensor> for AdaptiveAvgPool2d {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        functional::try_adaptive_avg_pool2d(input, self.output_size)
    }
}
