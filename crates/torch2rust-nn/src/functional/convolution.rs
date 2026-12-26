// SPDX-License-Identifier: BSD-3-Clause

pub use torch2rust_aten::options::{AvgPool2dOpts, MaxPool2dOpts, MaxPool2dWithIndicesOpts};

pub use torch2rust_aten::functions::{
    avg_pool2d, avg_pool2d_opts, max_pool2d, max_pool2d_opts, max_pool2d_with_indices,
    max_pool2d_with_indices_opts, try_avg_pool2d, try_avg_pool2d_opts, try_max_pool2d,
    try_max_pool2d_opts, try_max_pool2d_with_indices, try_max_pool2d_with_indices_opts,
};

// Convolutions.

macro_rules! convolutions {
    ($(
        $(#[$doc:meta])*
        $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident, $opts:ident, $dims:literal,
        $same_op:ident;
    )*) => { $(
        #[doc = concat!("Optional arguments of [`", stringify!($name), "`].")]
        #[derive(Debug, Clone, Copy)]
        pub struct $opts<'a> {
            /// Has an element for each channel of the output.
            pub bias: Option<&'a Tensor>,
            pub stride: Size<$dims>,
            pub padding: Padding<$dims>,
            pub dilation: Size<$dims>,
            pub groups: i64,
        }

        impl Default for $opts<'_> {
            fn default() -> Self {
                $opts {
                    bias: None,
                    stride: Size::All(1),
                    padding: Padding::Each([0; $dims]),
                    dilation: Size::All(1),
                    groups: 1,
                }
            }
        }

        functions! {
            $(#[$doc])*
            fn $name, $try_name, $name_opts, $try_name_opts(
                input: &Tensor, weight: &Tensor; opts: $opts
            ) {
                let $opts { bias, stride, padding, dilation, groups } = opts;
                let (stride, dilation) = (stride.each(), dilation.each());
                let padding = match padding {
                    Padding::Each(padding) => {
                        return ops::$name::call(
                            input, weight, bias, &stride, &padding, &dilation, groups,
                        );
                    }
                    Padding::Same => "same",
                    Padding::Valid => "valid",
                };
                ops::$same_op::call(input, weight, bias, &stride, padding, &dilation, groups)
            }
        }
    )* };
}

convolutions! {
    /// Moves the weight over a signal. See [`crate::Conv1d`].
    conv1d, try_conv1d, conv1d_opts, try_conv1d_opts, Conv1dOpts, 1, conv1d_padding;
    /// Moves the weight over an image. See [`crate::Conv2d`].
    conv2d, try_conv2d, conv2d_opts, try_conv2d_opts, Conv2dOpts, 2, conv2d_padding;
}

// Pooling.

/// The means of as many windows as the output shall have elements. See [`crate::AdaptiveAvgPool2d`].
#[track_caller]
pub fn adaptive_avg_pool2d(input: &Tensor, output_size: impl Into<OutputSize>) -> Tensor {
    try_adaptive_avg_pool2d(input, output_size).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`adaptive_avg_pool2d`], but returns the error.
pub fn try_adaptive_avg_pool2d(
    input: &Tensor,
    output_size: impl Into<OutputSize>,
) -> Result<Tensor> {
    let (output_size, sizes) = (output_size.into(), input.sizes());
    let is_known = matches!(output_size, OutputSize::All(_));
    torch_check_value!(is_known || sizes.len() > 2, "Input dimension should be at least 3");
    let [height, width] = output_size.each();
    let own = |dim: usize| sizes[sizes.len() - dim];
    let size = [height.unwrap_or_else(|| own(2)), width.unwrap_or_else(|| own(1))];
    ops::adaptive_avg_pool2d::call(input, &size)
}
