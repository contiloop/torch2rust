// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/conv.py (missing: the lazy modules)
//   merged  torch/csrc/api/include/torch/nn/modules/conv.h
//   merged  torch/csrc/api/include/torch/nn/options/conv.h
//   merged  torch/csrc/api/src/nn/modules/conv.cpp
//   merged  torch/csrc/api/src/nn/options/conv.cpp

//! Convolutions.

use super::module::{Forward, Member, ModuleField};
use super::utils::{Size, python_tuple};
use crate::{Module, Parameter, functional, init};
use std::str::FromStr;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{
    Device, Error, Result, ScalarType, torch_check, torch_check_not_implemented, torch_check_value,
    torch_error,
};

/// How many zeros a convolution adds around its input.
///
/// ```
/// use torch2rust_nn::Padding;
///
/// let one: Padding<2> = 1.into();
/// assert_eq!(one, Padding::Each([1, 1]));
/// assert_eq!(Padding::from([0, 2]), Padding::Each([0, 2]));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Padding<const N: usize> {
    /// So many on both sides of each dimension.
    Each([i64; N]),
    /// So many that the output has the size of the input, for a stride of 1 (`padding='same'`).
    Same,
    /// None (`padding='valid'`).
    Valid,
}

impl<const N: usize> From<i64> for Padding<N> {
    fn from(padding: i64) -> Self {
        Padding::Each([padding; N])
    }
}

impl<const N: usize> From<[i64; N]> for Padding<N> {
    fn from(padding: [i64; N]) -> Self {
        Padding::Each(padding)
    }
}

/// What a convolution adds around its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaddingMode {
    #[default]
    Zeros,
    /// The elements next to the border, mirrored at it.
    Reflect,
    /// The element at the border again and again.
    Replicate,
    /// The elements from the other end.
    Circular,
}

impl FromStr for PaddingMode {
    type Err = Error;

    fn from_str(name: &str) -> Result<PaddingMode> {
        const MODES: [PaddingMode; 4] = [
            PaddingMode::Zeros,
            PaddingMode::Reflect,
            PaddingMode::Replicate,
            PaddingMode::Circular,
        ];
        MODES.into_iter().find(|mode| mode.name() == name).ok_or_else(|| {
            let names = MODES.map(PaddingMode::name);
            torch_error!(
                Value,
                "padding_mode must be one of {names:?}, but got padding_mode='{name}'"
            )
        })
    }
}

impl PaddingMode {
    /// The name in Python.
    pub fn name(self) -> &'static str {
        match self {
            PaddingMode::Zeros => "zeros",
            PaddingMode::Reflect => "reflect",
            PaddingMode::Replicate => "replicate",
            PaddingMode::Circular => "circular",
        }
    }

    /// The element of a dimension with `size` elements that stands at `place`, which can be before the
    /// first one or after the last.
    fn source(self, place: i64, size: i64) -> i64 {
        match self {
            PaddingMode::Zeros => unreachable!("the operator adds zeros itself"),
            PaddingMode::Reflect if place < 0 => -place,
            PaddingMode::Reflect if place >= size => 2 * (size - 1) - place,
            PaddingMode::Reflect => place,
            PaddingMode::Replicate => place.clamp(0, size - 1),
            PaddingMode::Circular => place.rem_euclid(size),
        }
    }

    /// Adds elements before and after those of each of the last dimensions (`F.pad`).
    fn pad<const N: usize>(self, input: &Tensor, counts: [[i64; 2]; N]) -> Result<Tensor> {
        // The original pads before it looks at the dimensions of the convolution.
        torch_check_not_implemented!(
            (N as i64 + 1..=N as i64 + 2).contains(&input.dim()),
            "the mode '{}' pads tensors with {} or {} dimensions, but got {}",
            self.name(),
            N + 1,
            N + 2,
            input.dim()
        );
        let mut padded = input.shallow_clone();
        for (i, [before, after]) in counts.into_iter().enumerate() {
            let dim = i as i64 - N as i64;
            let size = input.try_size(dim)?;
            // Each element occurs at most twice, except in `Replicate`.
            let most = match self {
                PaddingMode::Reflect => size - 1,
                PaddingMode::Circular => size,
                _ => i64::MAX,
            };
            torch_check!(
                before.max(after) <= most && (size > 0 || before.max(after) == 0),
                "the padding ({before}, {after}) of the mode '{}' is too large for dimension {dim} of \
                 an input of size {:?}",
                self.name(),
                input.sizes()
            );
            let places: Vec<i64> =
                (-before..size + after).map(|place| self.source(place, size)).collect();
            let index = Tensor::from_slice(&places, [places.len() as i64]);
            let index = index.try_to(input.device())?;
            padded = ops::index_select::call(&padded, dim, &index)?;
        }
        Ok(padded)
    }
}

impl<const N: usize> ModuleField for Padding<N> {
    fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
}

impl ModuleField for PaddingMode {
    fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
}

/// Checks the settings that both modules share.
fn check_settings<const N: usize>(
    in_channels: i64,
    out_channels: i64,
    groups: i64,
    padding: Padding<N>,
    stride: [i64; N],
) -> Result<()> {
    torch_check_value!(groups > 0, "groups must be a positive integer");
    torch_check_value!(in_channels % groups == 0, "in_channels must be divisible by groups");
    torch_check_value!(out_channels % groups == 0, "out_channels must be divisible by groups");
    torch_check_value!(
        padding != Padding::Same || stride == [1; N],
        "padding='same' is not supported for strided convolutions"
    );
    Ok(())
}

macro_rules! convolutions {
    ($(
        $(#[$doc:meta])*
        $name:ident, $opts:ident, $dims:literal, $try_function:ident $(, $output_padding:ident)?;
    )*) => { $(
        $(#[$doc])*
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub in_channels: i64,
            pub out_channels: i64,
            pub kernel_size: [i64; $dims],
            pub stride: [i64; $dims],
            pub padding: Padding<$dims>,
            $(pub $output_padding: [i64; $dims],)?
            pub dilation: [i64; $dims],
            pub groups: i64,
            pub padding_mode: PaddingMode,
            /// Transposed filters store the input channel first.
            pub weight: Parameter,
            pub bias: Option<Parameter>,
        }

        #[doc = concat!("Optional arguments of [`", stringify!($name), "::new`].")]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $opts {
            /// How far the kernel moves for the next element of the output.
            pub stride: Size<$dims>,
            pub padding: Padding<$dims>,
            $(pub $output_padding: Size<$dims>,)?
            /// The distance between the elements of the input under neighbours in the kernel.
            pub dilation: Size<$dims>,
            /// Into how many parts the channels are divided. Each part of the output depends on one of the
            /// input.
            pub groups: i64,
            pub bias: bool,
            pub padding_mode: PaddingMode,
            pub device: Option<Device>,
            pub dtype: Option<ScalarType>,
        }

        impl Default for $opts {
            fn default() -> $opts {
                $opts {
                    stride: Size::All(1),
                    padding: Padding::Each([0; $dims]),
                    $($output_padding: Size::All(0),)?
                    dilation: Size::All(1),
                    groups: 1,
                    bias: true,
                    padding_mode: PaddingMode::Zeros,
                    device: None,
                    dtype: None,
                }
            }
        }

        impl $name {
            #[track_caller]
            pub fn new(
                in_channels: i64,
                out_channels: i64,
                kernel_size: impl Into<Size<$dims>>,
            ) -> $name {
                $name::new_opts(in_channels, out_channels, kernel_size, $opts::default())
            }

            #[doc = concat!("Like [`", stringify!($name), "::new`], but returns the error.")]
            pub fn try_new(
                in_channels: i64,
                out_channels: i64,
                kernel_size: impl Into<Size<$dims>>,
            ) -> Result<$name> {
                $name::try_new_opts(in_channels, out_channels, kernel_size, $opts::default())
            }

            #[track_caller]
            pub fn new_opts(
                in_channels: i64,
                out_channels: i64,
                kernel_size: impl Into<Size<$dims>>,
                opts: $opts,
            ) -> $name {
                $name::try_new_opts(in_channels, out_channels, kernel_size, opts)
                    .unwrap_or_else(|error| panic!("{error}"))
            }

            #[doc = concat!("Like [`", stringify!($name), "::new_opts`], but returns the error.")]
            pub fn try_new_opts(
                in_channels: i64,
                out_channels: i64,
                kernel_size: impl Into<Size<$dims>>,
                opts: $opts,
            ) -> Result<$name> {
                let module = $name::try_uninit_opts(in_channels, out_channels, kernel_size, opts)?;
                module.try_reset_parameters()?;
                Ok(module)
            }

            #[doc = concat!(
                "A layer whose parameters have no values yet. [`", stringify!($name),
                "::try_reset_parameters`] draws them."
            )]
            pub fn try_uninit_opts(
                in_channels: i64,
                out_channels: i64,
                kernel_size: impl Into<Size<$dims>>,
                opts: $opts,
            ) -> Result<$name> {
                let (kernel_size, stride) = (kernel_size.into().each(), opts.stride.each());
                let $opts { padding, groups, padding_mode, device, dtype, .. } = opts;
                check_settings(in_channels, out_channels, groups, padding, stride)?;
                let parameter = |size: &[i64]| {
                    Parameter::try_new(ops::empty::call(size, dtype, None, device, None, None)?)
                };
                let mut size = vec![out_channels, in_channels / groups];
                $(
                    let $output_padding = opts.$output_padding.each();
                    torch_check_value!(padding_mode == PaddingMode::Zeros,
                        "Only 'zeros' padding mode is supported for transposed convolutions");
                    size[0] = in_channels;
                    size[1] = out_channels / groups;
                )?
                size.extend(kernel_size);
                let weight = parameter(&size)?;
                let bias = if opts.bias { Some(parameter(&[out_channels])?) } else { None };
                Ok($name {
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                    padding,
                    $($output_padding,)?
                    dilation: opts.dilation.each(),
                    groups,
                    padding_mode,
                    weight,
                    bias,
                })
            }

            /// Draws new weights.
            #[track_caller]
            pub fn reset_parameters(&self) {
                self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
            }

            #[doc = concat!(
                "Like [`", stringify!($name), "::reset_parameters`], but returns the error."
            )]
            pub fn try_reset_parameters(&self) -> Result<()> {
                init::reset_weight_and_bias(&self.weight, self.bias.as_ref())
            }

            $(
                /// Apply this layer with a requested spatial or full output shape.
                #[track_caller]
                pub fn forward_size(&self, input: &Tensor, size: &[i64]) -> Tensor {
                    self.try_forward_size(input, size).unwrap_or_else(|error| panic!("{error}"))
                }

                /// Resolve an explicit spatial or full output shape as in PyTorch's _output_padding.
                pub fn try_forward_size(&self, input: &Tensor, size: &[i64]) -> Result<Tensor> {
                    let rank = input.dim() as usize;
                    torch_check!(rank == $dims + 1 || rank == $dims + 2, "invalid input rank");
                    let size = if size.len() == rank { &size[rank-$dims..] } else { size };
                    torch_check_value!(size.len() == $dims, "invalid output_size length");
                    let Padding::Each(padding) = self.padding else {
                        return Err(torch_error!(Type, "transposed convolution requires numeric padding"));
                    };
                    let mut extra = [0; $dims];
                    for i in 0..$dims {
                        let n = input.try_size((rank-$dims+i) as i64)?;
                        let min = i128::from(n-1) * i128::from(self.stride[i])
                            - 2 * i128::from(padding[i]) + 1
                            + i128::from(self.dilation[i]) * i128::from(self.kernel_size[i]-1);
                        let delta = i128::from(size[i]) - min;
                        torch_check_value!((0..i128::from(self.stride[i])).contains(&delta),
                            "requested an output size of {size:?} outside the valid range");
                        extra[i] = delta as i64;
                    }
                    functional::$try_function(input, &self.weight, functional::$opts {
                        bias: self.bias.as_deref(), stride: self.stride.into(), padding: self.padding,
                        $output_padding: extra.into(), dilation: self.dilation.into(), groups: self.groups,
                    })
                }
            )?

            /// How many elements come before and after those of each dimension.
            fn padding_on_both_sides(&self) -> [[i64; 2]; $dims] {
                std::array::from_fn(|i| match self.padding {
                    Padding::Each(padding) => [padding[i]; 2],
                    Padding::Valid => [0; 2],
                    Padding::Same => {
                        let total = self.dilation[i] * (self.kernel_size[i] - 1);
                        [total / 2, total - total / 2]
                    }
                })
            }

            fn extra_repr(&self) -> String {
                let tuple = |values: &[i64]| python_tuple(values);
                let mut text = format!(
                    "{}, {}, kernel_size={}, stride={}",
                    self.in_channels,
                    self.out_channels,
                    tuple(&self.kernel_size),
                    tuple(&self.stride)
                );
                match self.padding {
                    Padding::Each(padding) if padding == [0; $dims] => {}
                    Padding::Each(padding) => text += &format!(", padding={}", tuple(&padding)),
                    Padding::Same => text += ", padding=same",
                    Padding::Valid => text += ", padding=valid",
                }
                if self.dilation != [1; $dims] {
                    text += &format!(", dilation={}", tuple(&self.dilation));
                }
                $(
                    if self.$output_padding != [0; $dims] {
                        text += &format!(", output_padding={}", tuple(&self.$output_padding));
                    }
                )?
                if self.groups != 1 {
                    text += &format!(", groups={}", self.groups);
                }
                if self.bias.is_none() {
                    text += ", bias=False";
                }
                if self.padding_mode != PaddingMode::Zeros {
                    text += &format!(", padding_mode={}", self.padding_mode.name());
                }
                text
            }
        }

        impl Forward<&Tensor> for $name {
            type Output = Tensor;

            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                let mut opts = functional::$opts {
                    bias: self.bias.as_deref(),
                    stride: self.stride.into(),
                    padding: self.padding,
                    $($output_padding: self.$output_padding.into(),)?
                    dilation: self.dilation.into(),
                    groups: self.groups,
                };
                if self.padding_mode == PaddingMode::Zeros {
                    return functional::$try_function(input, &self.weight, opts);
                }
                let input = self.padding_mode.pad(input, self.padding_on_both_sides())?;
                opts.padding = 0.into();
                functional::$try_function(&input, &self.weight, opts)
            }
        }
    )* };
}

convolutions! {
    /// Computes each element of the output from a window of a signal. The input has the shape `(N,
    /// in_channels, L)` or `(in_channels, L)`.
    ///
    /// The weights are drawn from a uniform distribution between `-1 / sqrt(k)` and `1 / sqrt(k)`, where
    /// `k = in_channels / groups * kernel_size`.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_aten::functions::randn;
    /// use torch2rust_nn::{Conv1d, Conv1dOpts, Forward};
    ///
    /// let opts = Conv1dOpts { stride: 2.into(), ..Default::default() };
    /// let layer = Conv1d::new_opts(16, 33, 3, opts);
    /// assert_eq!(layer.forward(&randn([20, 16, 50])).shape()[..], [20, 33, 24]);
    /// ```
    Conv1d, Conv1dOpts, 1, try_conv1d_opts;

    /// Computes each element of the output from a window of an image. The input has the shape `(N,
    /// in_channels, H, W)` or `(in_channels, H, W)`.
    ///
    /// The weights are drawn from a uniform distribution between `-1 / sqrt(k)` and `1 / sqrt(k)`, where
    /// `k = in_channels / groups * kernel_size[0] * kernel_size[1]`.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_aten::functions::randn;
    /// use torch2rust_nn::{Conv2d, Conv2dOpts, Forward, Padding};
    ///
    /// let x = randn([20, 16, 50, 100]);
    /// assert_eq!(Conv2d::new(16, 33, 3).forward(&x).shape()[..], [20, 33, 48, 98]);
    /// // nn.Conv2d(16, 33, (3, 5), stride=(2, 1), padding=(4, 2), dilation=(3, 1))
    /// let opts = Conv2dOpts {
    ///     stride: [2, 1].into(),
    ///     padding: [4, 2].into(),
    ///     dilation: [3, 1].into(),
    ///     ..Default::default()
    /// };
    /// let layer = Conv2d::new_opts(16, 33, [3, 5], opts);
    /// assert_eq!(layer.forward(&x).shape()[..], [20, 33, 26, 100]);
    /// // nn.Conv2d(16, 16, 3, padding='same')
    /// let opts = Conv2dOpts { padding: Padding::Same, ..Default::default() };
    /// assert_eq!(Conv2d::new_opts(16, 16, 3, opts).forward(&x).shape()[..], [20, 16, 50, 100]);
    /// ```
    Conv2d, Conv2dOpts, 2, try_conv2d_opts;
    /// Convolution over the depth, height and width of a volume.
    Conv3d, Conv3dOpts, 3, try_conv3d_opts;
    /// Transposed convolution over a signal.
    ConvTranspose1d, ConvTranspose1dOpts, 1, try_conv_transpose1d_opts, output_padding;
    /// Transposed convolution over an image.
    ConvTranspose2d, ConvTranspose2dOpts, 2, try_conv_transpose2d_opts, output_padding;
    /// Transposed convolution over a volume.
    ConvTranspose3d, ConvTranspose3dOpts, 3, try_conv_transpose3d_opts, output_padding;
}
