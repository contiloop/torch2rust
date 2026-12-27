// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/nn/modules/pooling.py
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

macro_rules! max_pool_layer {
    ($(#[$doc:meta])* $layer:ident, $options:ident, $call:ident, $n:literal) => {
        $(#[$doc])*
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $layer {
            pub kernel_size: Size<$n>,
            pub stride: Size<$n>,
            pub padding: Size<$n>,
            pub dilation: Size<$n>,
            pub ceil_mode: bool,
        }

        /// Options for a maximum pooling layer.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $options {
            /// How far the window moves for the next element of the output. `None` is the size of the window.
            pub stride: Option<Size<$n>>,
            /// How far the first window begins before the image.
            pub padding: Size<$n>,
            /// The distance between neighbours in the window.
            pub dilation: Size<$n>,
            /// Whether windows may end behind the image.
            pub ceil_mode: bool,
        }

        impl Default for $options {
            fn default() -> $options {
                $options {
                    stride: None,
                    padding: Size::All(0),
                    dilation: Size::All(1),
                    ceil_mode: false,
                }
            }
        }

        impl $layer {
            pub fn new(kernel_size: impl Into<Size<$n>>) -> $layer {
                $layer::new_opts(kernel_size, $options::default())
            }

            pub fn new_opts(kernel_size: impl Into<Size<$n>>, opts: $options) -> $layer {
                let kernel_size = kernel_size.into();
                let $options { stride, padding, dilation, ceil_mode } = opts;
                let stride = stride.unwrap_or(kernel_size);
                $layer { kernel_size, stride, padding, dilation, ceil_mode }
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

        impl Forward<&Tensor> for $layer {
            type Output = Tensor;

            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                let opts = functional::$options {
                    stride: self.stride.each().into(),
                    padding: self.padding.each().into(),
                    dilation: self.dilation.each().into(),
                    ceil_mode: self.ceil_mode,
                };
                functional::$call(input, self.kernel_size.each(), opts)
            }
        }
    };
}
max_pool_layer!(MaxPool3d, MaxPool3dOpts, try_max_pool3d_opts, 3);
max_pool_layer!(MaxPool1d, MaxPool1dOpts, try_max_pool1d_opts, 1);
max_pool_layer!(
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
MaxPool2d, MaxPool2dOpts, try_max_pool2d_opts, 2);

/// Average pooling over a signal.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct AvgPool1d {
    pub kernel_size: Size<1>,
    pub stride: Size<1>,
    pub padding: Size<1>,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

/// Optional arguments of [`AvgPool1d::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPool1dOpts {
    /// How far the window moves for the next element of the output. `None` is the size of the window.
    pub stride: Option<Size<1>>,
    /// How far the first window begins before the image.
    pub padding: Size<1>,
    /// Whether windows may end behind the image.
    pub ceil_mode: bool,
    /// Whether the zeros of the padding count as elements.
    pub count_include_pad: bool,
}

impl Default for AvgPool1dOpts {
    fn default() -> AvgPool1dOpts {
        AvgPool1dOpts {
            stride: None,
            padding: Size::All(0),
            ceil_mode: false,
            count_include_pad: true,
        }
    }
}

impl AvgPool1d {
    pub fn new(kernel_size: impl Into<Size<1>>) -> AvgPool1d {
        AvgPool1d::new_opts(kernel_size, AvgPool1dOpts::default())
    }

    pub fn new_opts(kernel_size: impl Into<Size<1>>, opts: AvgPool1dOpts) -> AvgPool1d {
        let kernel_size = Size::Each(kernel_size.into().each());
        let AvgPool1dOpts { stride, padding, ceil_mode, count_include_pad } = opts;
        let stride = Size::Each(stride.unwrap_or(kernel_size).each());
        let padding = Size::Each(padding.each());
        AvgPool1d { kernel_size, stride, padding, ceil_mode, count_include_pad }
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, stride={}, padding={}",
            self.kernel_size, self.stride, self.padding
        )
    }
}

impl Forward<&Tensor> for AvgPool1d {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::AvgPool1dOpts {
            stride: self.stride.each().into(),
            padding: self.padding.each().into(),
            ceil_mode: self.ceil_mode,
            count_include_pad: self.count_include_pad,
        };
        functional::try_avg_pool1d_opts(input, self.kernel_size.each(), opts)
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

/// The mean of each window of a volume.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct AvgPool3d {
    pub kernel_size: Size<3>,
    pub stride: Size<3>,
    pub padding: Size<3>,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    pub divisor_override: Option<i64>,
}

/// Optional arguments of [`AvgPool3d::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPool3dOpts {
    /// How far the window moves for the next element of the output. `None` is the size of the window.
    pub stride: Option<Size<3>>,
    /// How far the first window begins before the image.
    pub padding: Size<3>,
    /// Whether windows may end behind the image.
    pub ceil_mode: bool,
    /// Whether the zeros of the padding count as elements.
    pub count_include_pad: bool,
    /// Takes the place of the number of elements by which the sum is divided.
    pub divisor_override: Option<i64>,
}

impl Default for AvgPool3dOpts {
    fn default() -> AvgPool3dOpts {
        AvgPool3dOpts {
            stride: None,
            padding: Size::All(0),
            ceil_mode: false,
            count_include_pad: true,
            divisor_override: None,
        }
    }
}

impl AvgPool3d {
    pub fn new(kernel_size: impl Into<Size<3>>) -> AvgPool3d {
        AvgPool3d::new_opts(kernel_size, AvgPool3dOpts::default())
    }

    pub fn new_opts(kernel_size: impl Into<Size<3>>, opts: AvgPool3dOpts) -> AvgPool3d {
        let kernel_size = kernel_size.into();
        let AvgPool3dOpts { stride, padding, ceil_mode, count_include_pad, divisor_override } =
            opts;
        let stride = stride.unwrap_or(kernel_size);
        AvgPool3d { kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override }
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, stride={}, padding={}",
            self.kernel_size, self.stride, self.padding
        )
    }
}

impl Forward<&Tensor> for AvgPool3d {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::AvgPool3dOpts {
            stride: self.stride.each().into(),
            padding: self.padding.each().into(),
            ceil_mode: self.ceil_mode,
            count_include_pad: self.count_include_pad,
            divisor_override: self.divisor_override,
        };
        functional::try_avg_pool3d_opts(input, self.kernel_size.each(), opts)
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

macro_rules! adaptive_layer {
    ($layer:ident, $n:literal, $call:ident) => {
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $layer {
            pub output_size: OutputSize<$n>,
        }
        impl $layer {
            pub fn new(size: impl Into<OutputSize<$n>>) -> Self {
                Self { output_size: size.into() }
            }
            fn extra_repr(&self) -> String {
                format!("output_size={}", self.output_size)
            }
        }
        impl Forward<&Tensor> for $layer {
            type Output = Tensor;
            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                functional::$call(input, self.output_size)
            }
        }
    };
}
adaptive_layer!(AdaptiveAvgPool1d, 1, adaptive_average_signal);
adaptive_layer!(AdaptiveAvgPool3d, 3, adaptive_average_volume);
adaptive_layer!(AdaptiveMaxPool1d, 1, try_adaptive_max_pool1d);
adaptive_layer!(AdaptiveMaxPool2d, 2, try_adaptive_max_pool2d);
adaptive_layer!(AdaptiveMaxPool3d, 3, try_adaptive_max_pool3d);

macro_rules! unpool_layer {
    ($name:ident,$n:literal) => {
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub kernel_size: Size<$n>,
            pub stride: Size<$n>,
            pub padding: Size<$n>,
        }
        impl $name {
            pub fn new(kernel_size: impl Into<Size<$n>>) -> Self {
                Self::new_opts(kernel_size.into(), None, 0.into())
            }
            pub fn new_opts(kernel: Size<$n>, stride: Option<Size<$n>>, padding: Size<$n>) -> Self {
                Self {
                    kernel_size: kernel.each().into(),
                    stride: stride.unwrap_or(kernel).each().into(),
                    padding: padding.each().into(),
                }
            }
            pub fn try_forward_size(
                &self,
                x: &Tensor,
                i: &Tensor,
                size: Option<&[i64]>,
            ) -> Result<Tensor> {
                functional::try_max_unpool(
                    x,
                    i,
                    self.kernel_size.each(),
                    self.stride.each(),
                    self.padding.each(),
                    size,
                )
            }
            fn extra_repr(&self) -> String {
                format!(
                    "kernel_size={}, stride={}, padding={}",
                    self.kernel_size, self.stride, self.padding
                )
            }
        }
        impl Forward<(&Tensor, &Tensor)> for $name {
            type Output = Tensor;
            fn try_forward(&self, (x, i): (&Tensor, &Tensor)) -> Result<Tensor> {
                self.try_forward_size(x, i, None)
            }
        }
    };
}
unpool_layer!(MaxUnpool1d, 1);
unpool_layer!(MaxUnpool2d, 2);
unpool_layer!(MaxUnpool3d, 3);

macro_rules! fractional_layer {
    ($name:ident,$n:literal) => {
        #[derive(Debug, Module)]
        pub struct $name {
            pub kernel_size: Size<$n>,
            pub output_size: Option<Size<$n>>,
            #[module(skip)]
            pub output_ratio: Option<functional::ScaleFactor>,
            pub return_indices: bool,
            pub _random_samples: Option<crate::Buffer>,
        }
        impl $name {
            pub fn new(kernel: impl Into<Size<$n>>, output: impl Into<Size<$n>>) -> Self {
                Self::try_new_opts(kernel.into(), Some(output.into()), None, false, None)
                    .unwrap_or_else(|e| panic!("{e}"))
            }
            pub fn try_new_opts(
                kernel: Size<$n>,
                size: Option<Size<$n>>,
                ratio: Option<functional::ScaleFactor>,
                return_indices: bool,
                samples: Option<crate::Buffer>,
            ) -> Result<Self> {
                torch2rust_c10::torch_check_value!(
                    size.is_some() || ratio.is_some(),
                    "{} requires specifying either an output size, or a pooling ratio",
                    stringify!($name)
                );
                torch2rust_c10::torch_check_value!(
                    size.is_none() || ratio.is_none(),
                    "only one of output_size and output_ratio may be specified"
                );
                let output_ratio = if let Some(ratio) = ratio {
                    let values = functional::pool_ratios::<$n>(&ratio)?;
                    torch2rust_c10::torch_check_value!(
                        values.iter().all(|&v| v > 0.0 && v < 1.0),
                        "output_ratio must be between 0 and 1 (got {values:?})"
                    );
                    Some(values.into())
                } else {
                    None
                };
                Ok(Self {
                    kernel_size: kernel.each().into(),
                    output_size: size.map(|v| v.each().into()),
                    output_ratio,
                    return_indices,
                    _random_samples: samples,
                })
            }
            pub fn try_forward_with_indices(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
                let samples = self._random_samples.as_ref().map(crate::Buffer::get);
                functional::try_fractional_max_pool(
                    x,
                    self.kernel_size,
                    self.output_size,
                    self.output_ratio.as_ref(),
                    samples.as_ref(),
                )
            }
        }
        impl Forward<&Tensor> for $name {
            type Output = Tensor;
            fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
                self.try_forward_with_indices(x).map(|p| p.0)
            }
        }
    };
}
fractional_layer!(FractionalMaxPool2d, 2);
fractional_layer!(FractionalMaxPool3d, 3);

macro_rules! lp_layer {
    ($name:ident,$n:literal) => {
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub norm_type: f64,
            pub kernel_size: Size<$n>,
            pub stride: Option<Size<$n>>,
            pub ceil_mode: bool,
        }
        impl $name {
            pub fn new(norm_type: f64, kernel_size: impl Into<Size<$n>>) -> Self {
                Self { norm_type, kernel_size: kernel_size.into(), stride: None, ceil_mode: false }
            }
            fn extra_repr(&self) -> String {
                let stride = self.stride.map_or_else(|| "None".to_owned(), |s| s.to_string());
                format!(
                    "norm_type={}, kernel_size={}, stride={stride}, ceil_mode={}",
                    super::python_float(self.norm_type),
                    self.kernel_size,
                    python_bool(self.ceil_mode)
                )
            }
        }
        impl Forward<&Tensor> for $name {
            type Output = Tensor;
            fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
                functional::try_lp_pool(
                    x,
                    self.norm_type,
                    self.kernel_size,
                    self.stride,
                    self.ceil_mode,
                )
            }
        }
    };
}
lp_layer!(LPPool1d, 1);
lp_layer!(LPPool2d, 2);
lp_layer!(LPPool3d, 3);
