// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/grad.py

//! Input and weight derivatives of convolutions.

use crate::Size;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, torch_error};

#[derive(Debug, Clone, Copy)]
pub struct ConvGradOpts<const N: usize> {
    pub stride: Size<N>,
    pub padding: Size<N>,
    pub dilation: Size<N>,
    pub groups: i64,
}

impl<const N: usize> Default for ConvGradOpts<N> {
    fn default() -> Self {
        Self { stride: Size::All(1), padding: Size::All(0), dilation: Size::All(1), groups: 1 }
    }
}

// Only the missing operand's shape is needed by the requested derivative.
fn gradient<const N: usize>(
    size: &[i64],
    other: &Tensor,
    grad: &Tensor,
    opts: ConvGradOpts<N>,
    input_grad: bool,
) -> Result<Tensor> {
    let scalar = ops::new_empty::call(grad, &[1], None, None, None, None)?;
    let missing = ops::expand::call(&scalar, size, false)?;
    let (input, weight) = if input_grad { (&missing, other) } else { (other, &missing) };
    let (dx, dw, _) = ops::convolution_backward::call(
        grad,
        input,
        weight,
        None,
        &opts.stride.each(),
        &opts.padding.each(),
        &opts.dilation.each(),
        false,
        &[0],
        opts.groups,
        [input_grad, !input_grad, false],
    )?;
    dx.or(dw).ok_or_else(|| {
        torch_error!(Runtime, "convolution_backward did not return the requested gradient")
    })
}

macro_rules! gradients {
    ($($n:literal, $name:ident, $try_name:ident, $opts:ident, $try_opts:ident, $a:ident: $ta:ty, $b:ident: $tb:ty, $size:ident, $other:ident, $input:literal;)*) => { $(
        #[track_caller]
        pub fn $name($a: $ta, $b: $tb, grad_output: &Tensor) -> Tensor {
            $opts($a, $b, grad_output, ConvGradOpts::default())
        }
        pub fn $try_name($a: $ta, $b: $tb, grad_output: &Tensor) -> Result<Tensor> {
            $try_opts($a, $b, grad_output, ConvGradOpts::default())
        }
        #[track_caller]
        pub fn $opts($a: $ta, $b: $tb, grad_output: &Tensor, opts: ConvGradOpts<$n>) -> Tensor {
            $try_opts($a, $b, grad_output, opts).unwrap_or_else(|error| panic!("{error}"))
        }
        pub fn $try_opts($a: $ta, $b: $tb, grad_output: &Tensor, opts: ConvGradOpts<$n>) -> Result<Tensor> {
            gradient($size, $other, grad_output, opts, $input)
        }
    )* };
}

gradients! {
    1, conv1d_input, try_conv1d_input, conv1d_input_opts, try_conv1d_input_opts, input_size: &[i64], weight: &Tensor, input_size, weight, true;
    1, conv1d_weight, try_conv1d_weight, conv1d_weight_opts, try_conv1d_weight_opts, input: &Tensor, weight_size: &[i64], weight_size, input, false;
    2, conv2d_input, try_conv2d_input, conv2d_input_opts, try_conv2d_input_opts, input_size: &[i64], weight: &Tensor, input_size, weight, true;
    2, conv2d_weight, try_conv2d_weight, conv2d_weight_opts, try_conv2d_weight_opts, input: &Tensor, weight_size: &[i64], weight_size, input, false;
    3, conv3d_input, try_conv3d_input, conv3d_input_opts, try_conv3d_input_opts, input_size: &[i64], weight: &Tensor, input_size, weight, true;
    3, conv3d_weight, try_conv3d_weight, conv3d_weight_opts, try_conv3d_weight_opts, input: &Tensor, weight_size: &[i64], weight_size, input, false;
}
