// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial  aten/src/ATen/native/Convolution.cpp (missing: cuDNN settings)
//   partial  aten/src/ATen/native/ConvUtils.h (missing: conv_input_size, conv_weight_size, what belongs to other libraries)
//   replaced aten/src/ATen/native/utils/ParamUtils.h

//! Convolutions.
//!
//! Every form ends in the operator `convolution`, whose gradient is `convolution_backward`. The original
//! then chooses between the libraries of a device. Here each backend has one implementation. It fills
//! the fields `convolution_overrideable` and `convolution_backward_overrideable`, which the original
//! has for backends from outside, with the functions of the same name here and its two kernels.
//!
//! A kernel only knows two dimensions, which a convolution over one becomes with images of height 1.

use crate::native::pool::pooling_same_mode_padding_lr;
use crate::{Tensor, ops};
use torch2rust_c10::{
    DimVector, MemoryFormat, Result, TensorOptions, promote_types, torch_check,
    torch_check_not_implemented, torch_error,
};

/// The arguments of a convolution, with a value for each dimension of the images.
#[derive(Debug, Clone)]
struct ConvParams {
    stride: DimVector,
    padding: DimVector,
    dilation: DimVector,
    transposed: bool,
    output_padding: DimVector,
    groups: i64,
}

/// `expand_param_if_needed`: one value stands for all dimensions.
fn expand_param(list: &[i64], name: &str, dim: usize) -> Result<DimVector> {
    match list {
        [value] => Ok(DimVector::from_elem(*value, dim)),
        _ if list.len() == dim => Ok(list.into()),
        _ => Err(torch_error!(
            Runtime,
            "expected {name} to be a single integer value or a list of {dim} values to match the \
             convolution dimensions, but got {name}={list:?}"
        )),
    }
}

impl ConvParams {
    fn new(
        weight: &Tensor,
        [stride, padding, dilation]: [&[i64]; 3],
        transposed: bool,
        output_padding: &[i64],
        groups: i64,
    ) -> Result<ConvParams> {
        torch_check!(weight.dim() > 2, "weight should have at least three dimensions");
        let dim = weight.dim() as usize - 2;
        Ok(ConvParams {
            stride: expand_param(stride, "stride", dim)?,
            padding: expand_param(padding, "padding", dim)?,
            dilation: expand_param(dilation, "dilation", dim)?,
            transposed,
            output_padding: expand_param(output_padding, "output_padding", dim)?,
            groups,
        })
    }

    fn view1d_as_2d(&mut self) {
        self.stride.insert(0, 1);
        self.padding.insert(0, 0);
        self.dilation.insert(0, 1);
        self.output_padding.insert(0, 0);
    }

    /// The length of the input with its padding and that of the kernel with its gaps, for each
    /// dimension.
    fn lengths(&self, input: &[i64], weight: &[i64]) -> Result<Vec<[i64; 2]>> {
        let length = |i: usize| {
            let padded = self.padding[i].checked_mul(2)?.checked_add(input[i + 2])?;
            let kernel = self.dilation[i].checked_mul(weight[i + 2] - 1)?.checked_add(1)?;
            Some([padded, kernel])
        };
        (0..self.stride.len())
            .map(|i| {
                length(i).ok_or_else(|| {
                    torch_error!(
                        Runtime,
                        "Given padding={} and dilation={} at dimension {i}, expected them to be at \
                         most {}",
                        self.padding[i],
                        self.dilation[i],
                        i64::MAX / 2
                    )
                })
            })
            .collect()
    }

    /// `check_shape_forward`.
    fn check_shape(&self, input: &[i64], weight: &[i64], bias: Option<&Tensor>) -> Result<()> {
        let ConvParams { stride, padding, dilation, transposed, output_padding, groups } = self;
        let is_negative = |list: &[i64]| list.iter().any(|value| *value < 0);
        torch_check!(!is_negative(padding), "negative padding is not supported");
        torch_check!(!is_negative(output_padding), "negative output_padding is not supported");
        torch_check!(stride.iter().all(|s| *s > 0), "non-positive stride is not supported");
        torch_check!(!is_negative(dilation), "dilation should be greater than zero");
        torch_check!(*groups > 0, "expected groups to be greater than 0, but got groups={groups}");
        torch_check!(
            weight.len() == input.len(),
            "Expected {0}-dimensional input for {0}-dimensional weight {weight:?}, but got \
             {1}-dimensional input of size {input:?} instead",
            weight.len(),
            input.len()
        );
        torch_check!(
            weight[0] >= *groups,
            "Given groups={groups}, expected weight to be at least {groups} at dimension 0, but got \
             weight of size {weight:?} instead"
        );
        torch_check!(
            weight[0] % groups == 0,
            "Given groups={groups}, expected weight to be divisible by {groups} at dimension 0, but \
             got weight of size {weight:?} instead"
        );
        // The channels that the input and the bias must have.
        let (channels, bias_size) = if *transposed {
            (
                weight[0],
                weight[1]
                    .checked_mul(*groups)
                    .ok_or_else(|| torch_error!(Runtime, "channel count overflow"))?,
            )
        } else {
            (
                weight[1]
                    .checked_mul(*groups)
                    .ok_or_else(|| torch_error!(Runtime, "channel count overflow"))?,
                weight[0],
            )
        };
        torch_check!(
            input[1] == channels,
            "Given groups={groups}, weight of size {weight:?}, expected input{input:?} to have \
             {channels} channels, but got {} channels instead",
            input[1]
        );
        if let Some(bias) = bias {
            torch_check!(
                *bias.sizes() == [bias_size],
                "Given weight of size {weight:?}, expected bias to be 1-dimensional with {bias_size} \
                 elements, but got bias of size {:?} instead",
                bias.sizes()
            );
        }
        if *transposed || weight.len() == 5 {
            torch_check!(
                weight[2..].iter().all(|&k| k > 0),
                "kernel size should be greater than zero"
            );
            torch_check!(dilation.iter().all(|&d| d > 0), "dilation should be greater than zero");
        }
        let lengths = self.lengths(input, weight)?;
        if *transposed {
            for i in 0..stride.len() {
                torch_check!(
                    output_padding[i] < stride[i].max(dilation[i]),
                    "output padding must be smaller than either stride or dilation"
                );
            }
        } else {
            let join = |which: usize| {
                let lengths: Vec<String> = lengths.iter().map(|l| l[which].to_string()).collect();
                lengths.join(" x ")
            };
            torch_check!(
                lengths.iter().all(|[input, kernel]| input >= kernel),
                "Calculated padded input size per channel: ({}). Kernel size: ({}). Kernel size can't \
                 be greater than actual input size",
                join(0),
                join(1)
            );
        }
        Ok(())
    }

    /// `conv_output_size`. The sizes have been checked.
    fn output_size(&self, input: &[i64], weight: &[i64]) -> Result<DimVector> {
        if self.transposed {
            let mut size = DimVector::from_slice(&[input[0], weight[1] * self.groups]);
            for (i, [_, kernel]) in self.lengths(input, weight)?.into_iter().enumerate() {
                let n = i128::from(input[i + 2] - 1) * i128::from(self.stride[i])
                    - 2 * i128::from(self.padding[i])
                    + i128::from(kernel)
                    + i128::from(self.output_padding[i]);
                torch_check!(
                    n > 0 && n <= i128::from(i64::MAX),
                    "invalid transposed convolution output size {n}"
                );
                size.push(n as i64);
            }
            return Ok(size);
        }
        let channels = if input[1] == 0 { 0 } else { weight[0] };
        let mut size = DimVector::from_slice(&[input[0], channels]);
        for ([padded, kernel], stride) in self.lengths(input, weight)?.iter().zip(&self.stride) {
            size.push((padded - kernel) / stride + 1);
        }
        Ok(size)
    }

    // When output_padding >= stride (allowed for dilated filters), the regular
    // convolution has extra rows. Their upstream derivative is zero.
    fn pad_adjoint(&self, input: &Tensor) -> Result<Tensor> {
        let counts: Vec<_> =
            self.output_padding.iter().zip(&self.stride).map(|(o, s)| o / s).collect();
        pad_right(input, &counts)
    }

    fn check_kernel(&self) -> Result<()> {
        torch_check_not_implemented!(
            !self.transposed,
            "expected a regular convolution in the 2D kernel"
        );
        torch_check_not_implemented!(
            self.stride.len() <= 2,
            "torch2rust supports convolutions over one and two dimensions, but got {}",
            self.stride.len()
        );
        Ok(())
    }
}

fn check_input_same_type_as_parameters(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<()> {
    let name = |tensor: &Tensor| format!("{} on {}", tensor.dtype(), tensor.device());
    let is_same =
        |other: &Tensor| input.dtype() == other.dtype() && input.device() == other.device();
    torch_check!(
        is_same(weight),
        "Input type ({}) and weight type ({}) should be the same",
        name(input),
        name(weight)
    );
    if let Some(bias) = bias {
        check_bias_type(input, bias, is_same(bias))?;
    }
    Ok(())
}

fn check_bias_type(input: &Tensor, bias: &Tensor, is_same: bool) -> Result<()> {
    torch_check!(
        is_same,
        "Input type ({} on {}) and bias type ({} on {}) should be the same",
        input.dtype(),
        input.device(),
        bias.dtype(),
        bias.device()
    );
    Ok(())
}

/// The input with a dimension for the batch, and whether it had one.
fn batchify(input: &Tensor, num_spatial_dims: i64, function: &str) -> Result<(Tensor, bool)> {
    let without_batch = num_spatial_dims + 1;
    let is_batched = input.dim() == without_batch + 1;
    torch_check!(
        is_batched || input.dim() == without_batch,
        "Expected {without_batch}D (unbatched) or {}D (batched) input to {function}, but got input of \
         size: {:?}",
        without_batch + 1,
        input.sizes()
    );
    let input = if is_batched { input.shallow_clone() } else { ops::unsqueeze::call(input, 0)? };
    Ok((input, is_batched))
}

fn unbatchify(output: Tensor, is_batched: bool) -> Result<Tensor> {
    if is_batched { Ok(output) } else { ops::squeeze_dim::call(&output, 0) }
}

/// Gauss's three real convolutions. All component operations remain visible to autograd.
fn complex_convolution(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    conv: impl Fn(&Tensor, &Tensor, Option<&Tensor>) -> Result<Tensor>,
) -> Result<Tensor> {
    check_input_same_type_as_parameters(x, w, bias)?;
    let parts = |t: &Tensor| -> Result<_> {
        let t = t.try_resolve_conj()?;
        Ok((ops::real::call(&t)?, ops::imag::call(&t)?))
    };
    let (xr, xi) = parts(x)?;
    let (wr, wi) = parts(w)?;
    let b = bias.map(parts).transpose()?;
    let a = conv(&xr, &wr, b.as_ref().map(|v| &v.0))?;
    let d = conv(&xi, &wi, None)?;
    let sum = b.as_ref().map(|(r, i)| r.try_add(i)).transpose()?;
    let c = conv(&xr.try_add(&xi)?, &wr.try_add(&wi)?, sum.as_ref())?;
    ops::complex::call(&a.try_sub(&d)?, &c.try_sub(&a)?.try_sub(&d)?)
}

#[allow(clippy::too_many_arguments)]
fn conv_nd(
    name: &str,
    dims: i64,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    if let Some(bias) = bias {
        check_bias_type(input, bias, bias.dtype() == input.dtype())?;
    }
    let (input, is_batched) = batchify(input, dims, name)?;
    if input.is_complex() {
        let y = complex_convolution(&input, weight, bias, |x, w, b| {
            ops::convolution::call(x, w, b, stride, padding, dilation, false, &[0], groups)
        })?;
        return unbatchify(y, is_batched);
    }
    let output = ops::convolution::call(
        &input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        false,
        &[0],
        groups,
    )?;
    unbatchify(output, is_batched)
}

pub fn conv1d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    conv_nd("conv1d", 1, input, weight, bias, stride, padding, dilation, groups)
}

pub fn conv2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    conv_nd("conv2d", 2, input, weight, bias, stride, padding, dilation, groups)
}

pub fn conv3d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    conv_nd("conv3d", 3, input, weight, bias, stride, padding, dilation, groups)
}

fn bias_gradient(grad: &Tensor, needed: bool) -> Result<Option<Tensor>> {
    let dims: Vec<_> = (0..grad.dim()).filter(|&d| d != 1).collect();
    needed.then(|| ops::sum_dim_intlist::call(grad, Some(&dims), false, None)).transpose()
}

macro_rules! transposed {
    ($($name:ident, $rank:literal;)*) => { $(
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            input: &Tensor, weight: &Tensor, bias: Option<&Tensor>,
            stride: &[i64], padding: &[i64], output_padding: &[i64],
            groups: i64, dilation: &[i64],
        ) -> Result<Tensor> {
            let (x, batched) = batchify(input, $rank, stringify!($name))?;
            let conv = |x: &Tensor, w: &Tensor, b: Option<&Tensor>| {
                ops::convolution::call(x, w, b, stride, padding, dilation, true, output_padding, groups)
            };
            let y = if x.is_complex() {
                complex_convolution(&x, weight, bias, conv)?
            } else {
                conv(&x, weight, bias)?
            };
            unbatchify(y, batched)
        }
    )* };
}

transposed! {
    conv_transpose1d, 1;
    conv_transpose2d, 2;
    conv_transpose3d, 3;
}

/// The input with `counts[i]` zeros behind the elements of dimension `i + 2`.
fn pad_right(input: &Tensor, counts: &[i64]) -> Result<Tensor> {
    let mut padded = input.shallow_clone();
    for (i, count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
        let mut sizes = padded.sizes();
        sizes[i + 2] = *count;
        let format = Some(padded.suggest_memory_format());
        let (dtype, device) = (Some(padded.dtype()), Some(padded.device()));
        let zeros = ops::empty::call(&sizes, dtype, None, device, None, format)?;
        ops::zero_::call(&zeros)?;
        padded = ops::cat::call(&[padded, zeros], i as i64 + 2)?;
    }
    Ok(padded)
}

fn convolution_same(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    let (weight_sizes, input_sizes) = (weight.sizes(), input.sizes());
    let k = weight_sizes.len();
    torch_check!(k > 2, "weight should have at least three dimensions");
    torch_check!(groups > 0, "non-positive groups is not supported");
    torch_check!(
        k == input_sizes.len(),
        "Expected {k}-dimensional input for {k}-dimensional weight{weight_sizes:?}, but got \
         {}-dimensional input of size {input_sizes:?} instead",
        input_sizes.len()
    );
    let dim = k - 2;
    for (name, list) in [("stride", stride), ("dilation", dilation)] {
        torch_check!(
            list.len() == dim || list.len() == 1,
            "{name} cannot broadcast to {dim} dimensions"
        );
    }
    torch_check!(
        stride.iter().all(|stride| *stride == 1),
        "padding='same' is not supported for strided convolutions"
    );
    let dilation = expand_param(dilation, "dilation", dim)?;
    let (mut left, mut difference) = (DimVector::new(), DimVector::new());
    for i in 0..dim {
        let (before, after) =
            pooling_same_mode_padding_lr(input_sizes[i + 2], weight_sizes[i + 2], 1, dilation[i])?;
        left.push(before);
        // Never less than zero.
        difference.push(after - before);
    }
    if difference.iter().any(|&n| n != 0) {
        torch2rust_c10::torch_warn_once!(
            "Using padding='same' with even kernel lengths and odd dilation may require a zero-padded \
             copy of the input be created"
        );
    }
    let input = pad_right(input, &difference)?;
    ops::convolution::call(&input, weight, bias, stride, &left, &dilation, false, &[0], groups)
}

pub fn _convolution_mode(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &str,
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    if input.is_complex() {
        return complex_convolution(input, weight, bias, |x, w, b| {
            _convolution_mode(x, w, b, stride, padding, dilation, groups)
        });
    }
    match padding {
        "same" => convolution_same(input, weight, bias, stride, dilation, groups),
        "valid" => {
            ops::convolution::call(input, weight, bias, stride, &[0], dilation, false, &[0], groups)
        }
        _ => Err(torch_error!(Runtime, "Invalid padding string: '{padding}'")),
    }
}

pub fn conv1d_padding(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &str,
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    let (input, is_batched) = batchify(input, 1, "conv1d")?;
    let output =
        ops::_convolution_mode::call(&input, weight, bias, stride, padding, dilation, groups)?;
    unbatchify(output, is_batched)
}

pub fn conv2d_padding(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &str,
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    let (input, is_batched) = batchify(input, 2, "conv2d")?;
    let output =
        ops::_convolution_mode::call(&input, weight, bias, stride, padding, dilation, groups)?;
    unbatchify(output, is_batched)
}

pub fn conv3d_padding(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &str,
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    let (input, is_batched) = batchify(input, 3, "conv3d")?;
    let output =
        ops::_convolution_mode::call(&input, weight, bias, stride, padding, dilation, groups)?;
    unbatchify(output, is_batched)
}

// A volume convolution sums 2D convolutions over the filter depth. The
// backward pass visits exactly the same pairs of planes, including at edges.
impl ConvParams {
    fn planes(
        &self,
        input: &Tensor,
        weight: &Tensor,
        depth: i64,
        mut visit: impl FnMut(i64, i64, i64, &Tensor, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let n = input.try_size(2)?;
        for k in 0..weight.try_size(2)? {
            let w = weight.try_select(2, k)?;
            for z in 0..depth {
                let i = z * self.stride[0] + k * self.dilation[0] - self.padding[0];
                if (0..n).contains(&i) {
                    visit(i, k, z, &input.try_select(2, i)?, &w)?;
                }
            }
        }
        Ok(())
    }

    // ConvolutionMM3d and NaiveDilatedConvolution reduce the entire patch before
    // storing a half or bfloat16 value. A separate store per depth plane loses bits.
    // Arrange the patch as channels of a 1x1 convolution, preserving batch and groups.
    fn volume_windows(&self, input: &Tensor, weight: &Tensor) -> Result<(Tensor, Tensor)> {
        let pad: Vec<_> = self.padding.iter().rev().flat_map(|&p| [p, p]).collect();
        let padded = ops::constant_pad_nd::call(input, &pad, 0.into())?;
        let mut windows = padded.shallow_clone();
        for (i, [_, span]) in self.lengths(&input.sizes(), &weight.sizes())?.into_iter().enumerate()
        {
            windows = ops::unfold::call(&windows, 2 + i as i64, span, self.stride[i])?;
            windows = ops::slice::call(&windows, -1, None, None, self.dilation[i])?;
        }
        Ok((padded, ops::permute::call(&windows, &[0, 1, 5, 6, 7, 2, 3, 4])?))
    }

    fn volume_columns(&self, input: &Tensor, weight: &Tensor) -> Result<(Tensor, Tensor)> {
        let (_, windows) = self.volume_windows(input, weight)?;
        let columns = ops::flatten::call(&windows, 1, 4)?;
        let filter = ops::reshape::call(weight, &[weight.try_size(0)?, -1, 1, 1])?;
        Ok((ops::flatten::call(&columns, 2, 3)?, filter))
    }

    // Unfold3d accumulates overlapping patches in kernel order. Each fixed
    // kernel offset selects distinct destinations, so each add can use a view.
    fn fold_volume(&self, columns: &Tensor, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let zeros = ops::zeros::call(
            &input.sizes(),
            Some(input.dtype()),
            None,
            Some(input.device()),
            None,
        )?;
        let (mut result, windows) = self.volume_windows(&zeros, weight)?;
        let patches = ops::reshape::call(columns, &windows.sizes())?;
        for d in 0..weight.try_size(2)? {
            for h in 0..weight.try_size(3)? {
                for w in 0..weight.try_size(4)? {
                    let plane = |t: &Tensor| t.try_select(2, d)?.try_select(2, h)?.try_select(2, w);
                    ops::add_::call(&plane(&windows)?, &plane(&patches)?, 1.into())?;
                }
            }
        }
        for dim in 2..5 {
            result = ops::narrow::call(
                &result,
                dim,
                self.padding[dim as usize - 2],
                input.try_size(dim)?,
            )?;
        }
        contiguous(&result)
    }

    fn volume(&self, input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        check_input_same_type_as_parameters(input, weight, bias)?;
        let size = self.output_size(&input.sizes(), &weight.sizes())?;
        if input.device().is_cpu() && input.dtype().is_reduced_floating_type() {
            let (columns, filter) = self.volume_columns(input, weight)?;
            let out = ops::convolution::call(
                &columns,
                &filter,
                bias,
                &[1],
                &[0],
                &[1],
                false,
                &[0],
                self.groups,
            )?;
            return ops::reshape::call(&out, &size);
        }
        let out = ops::zeros::call(&size, Some(input.dtype()), None, Some(input.device()), None)?;
        self.planes(input, weight, size[2], |_, _, z, x, w| {
            let y = ops::convolution::call(
                x,
                w,
                None,
                &self.stride[1..],
                &self.padding[1..],
                &self.dilation[1..],
                false,
                &[0],
                self.groups,
            )?;
            ops::add_::call(&out.try_select(2, z)?, &y, 1.into())?;
            Ok(())
        })?;
        if let Some(b) = bias {
            ops::add_::call(&out, &ops::reshape::call(b, &[1, -1, 1, 1, 1])?, 1.into())?;
        }
        Ok(out)
    }

    fn volume_bias_gradient(&self, grad: &Tensor, needed: bool) -> Result<Option<Tensor>> {
        // NaiveDilatedConvolution stores each image's spatial sum and rounds
        // again after adding it to the running bias. ConvolutionMM3d sums once.
        if needed
            && grad.device().is_cpu()
            && grad.dtype().is_reduced_floating_type()
            && self.dilation.iter().any(|&d| d > 1)
        {
            let bias = ops::zeros::call(
                &[grad.try_size(1)?],
                Some(grad.dtype()),
                None,
                Some(grad.device()),
                None,
            )?;
            for n in 0..grad.try_size(0)? {
                let image = grad.try_select(0, n)?;
                let sum = ops::sum_dim_intlist::call(&image, Some(&[1, 2, 3]), false, None)?;
                ops::add_::call(&bias, &sum, 1.into())?;
            }
            return Ok(Some(bias));
        }
        bias_gradient(grad, needed)
    }

    fn volume_backward(
        &self,
        grad: &Tensor,
        input: &Tensor,
        weight: &Tensor,
        mask: [bool; 3],
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        check_input_same_type_as_parameters(input, weight, None)?;
        check_input_same_type_as_parameters(input, grad, None)?;
        let size = self.output_size(&input.sizes(), &weight.sizes())?;
        torch_check!(*grad.sizes() == *size, "expected grad_output of size {size:?}");
        if input.device().is_cpu()
            && input.dtype().is_reduced_floating_type()
            && (mask[0] || mask[1])
        {
            let (columns, filter) = self.volume_columns(input, weight)?;
            let (dx, dw, _) = ops::convolution_backward_overrideable::call(
                &ops::flatten::call(grad, 2, 3)?,
                &columns,
                &filter,
                &[1],
                &[0],
                &[1],
                false,
                &[0],
                self.groups,
                [mask[0], mask[1], false],
            )?;
            return Ok((
                dx.map(|x| self.fold_volume(&x, input, weight)).transpose()?,
                dw.map(|w| ops::reshape::call(&w, &weight.sizes())).transpose()?,
                self.volume_bias_gradient(grad, mask[2])?,
            ));
        }
        let zeros = |t: &Tensor| {
            ops::zeros::call(&t.sizes(), Some(t.dtype()), None, Some(t.device()), None)
        };
        let dx = mask[0].then(|| zeros(input)).transpose()?;
        let dw = mask[1].then(|| zeros(weight)).transpose()?;
        if mask[0] || mask[1] {
            self.planes(input, weight, size[2], |i, k, z, x, w| {
                let (gx, gw, _) = ops::convolution_backward_overrideable::call(
                    &grad.try_select(2, z)?,
                    x,
                    w,
                    &self.stride[1..],
                    &self.padding[1..],
                    &self.dilation[1..],
                    false,
                    &[0],
                    self.groups,
                    [mask[0], mask[1], false],
                )?;
                for (dst, plane, value) in [(&dx, i, gx), (&dw, k, gw)] {
                    if let (Some(dst), Some(value)) = (dst, value) {
                        ops::add_::call(&dst.try_select(2, plane)?, &value, 1.into())?;
                    }
                }
                Ok(())
            })?;
        }
        Ok((dx, dw, self.volume_bias_gradient(grad, mask[2])?))
    }
}

/// The last four arguments of `_convolution` are settings of cuDNN.
#[allow(clippy::too_many_arguments)]
pub fn convolution(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
) -> Result<Tensor> {
    _convolution(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        false,
        false,
        true,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn _convolution_deprecated(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    benchmark: bool,
    deterministic: bool,
    cudnn_enabled: bool,
) -> Result<Tensor> {
    ops::_convolution::call(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        benchmark,
        deterministic,
        cudnn_enabled,
        true,
    )
}

/// Whether there is nothing to compute. A tensor whose images have no pixels is an error instead.
fn is_empty(input: &Tensor) -> Result<bool> {
    let sizes = input.sizes();
    if sizes[0] == 0 || sizes[1] == 0 {
        return Ok(true);
    }
    torch_check!(
        input.numel() > 0,
        "Only zero batch or zero channel inputs are supported, but got input shape: {sizes:?}"
    );
    Ok(false)
}

fn view4d(tensor: &Tensor) -> Result<Tensor> {
    ops::unsqueeze::call(tensor, 2)
}

fn view3d(tensor: &Tensor) -> Result<Tensor> {
    ops::squeeze_dim::call(tensor, 2)
}

#[allow(clippy::too_many_arguments)]
pub fn _convolution(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    _benchmark: bool,
    _deterministic: bool,
    _cudnn_enabled: bool,
    _allow_tf32: bool,
) -> Result<Tensor> {
    let mut params =
        ConvParams::new(weight, [stride, padding, dilation], transposed, output_padding, groups)?;
    let (input_sizes, weight_sizes) = (input.sizes(), weight.sizes());
    params.check_shape(&input_sizes, &weight_sizes, bias)?;
    if transposed {
        check_input_same_type_as_parameters(input, weight, bias)?;
        is_empty(input)?;
        let size = params.output_size(&input_sizes, &weight_sizes)?;
        // The transpose is the input derivative of the corresponding regular convolution.
        let domain =
            ops::zeros::call(&size, Some(input.dtype()), None, Some(input.device()), None)?;
        let padded = params.pad_adjoint(input)?;
        params.transposed = false;
        params.output_padding.fill(0);
        params.check_shape(&size, &weight_sizes, None)?;
        let (out, _, _) =
            regular_backward(&padded, &domain, weight, None, params, [true, false, false])?;
        let output = out.ok_or_else(|| torch_error!(Runtime, "missing input gradient"))?;
        let output = in_memory_format(output, result_memory_format(input, weight))?;
        if let Some(b) = bias {
            let mut shape = DimVector::from_elem(1, size.len());
            shape[1] = size[1];
            return output.try_add(&ops::reshape::call(b, &shape)?);
        }
        return Ok(output);
    }
    if is_empty(input)? {
        let size = params.output_size(&input_sizes, &weight_sizes)?;
        let dtype = promote_types(input.dtype(), weight.dtype())?;
        if *size == *input_sizes {
            return ops::empty_like::call(input, Some(dtype), None, None, None, None);
        }
        return ops::empty::call(&size, Some(dtype), None, Some(input.device()), None, None);
    }
    if weight_sizes.len() == 5 {
        return params.volume(input, weight, bias);
    }
    let is_1d = weight_sizes.len() == 3;
    let views;
    let (input, weight) = if is_1d {
        params.view1d_as_2d();
        // Otherwise its strides could look like those of images with the channels last.
        let input = ops::contiguous::call(input, MemoryFormat::Contiguous)?;
        views = (view4d(&input)?, view4d(weight)?);
        (&views.0, &views.1)
    } else {
        (input, weight)
    };
    let ConvParams { stride, padding, dilation, transposed, output_padding, groups } = &params;
    let output = ops::convolution_overrideable::call(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        *transposed,
        output_padding,
        *groups,
    )?;
    if is_1d { view3d(&output) } else { Ok(output) }
}

#[allow(clippy::too_many_arguments)]
pub fn convolution_backward(
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    bias_sizes: Option<&[i64]>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let params =
        ConvParams::new(weight, [stride, padding, dilation], transposed, output_padding, groups)?;
    params.check_shape(&input.sizes(), &weight.sizes(), None)?;
    torch_check!(
        input.dim() == grad_output.dim(),
        "Expected input and grad_output to have the same number of dimensions, but got: {} and {}",
        input.dim(),
        grad_output.dim()
    );
    torch_check!(
        transposed || params.output_padding.iter().all(|padding| *padding == 0),
        "output_padding is not supported for non-transposed convolutions; got: {output_padding:?}"
    );
    if transposed {
        check_input_same_type_as_parameters(input, weight, None)?;
        let size = params.output_size(&input.sizes(), &weight.sizes())?;
        torch_check!(*grad_output.sizes() == *size, "expected grad_output of size {size:?}");
        let dx = || {
            let mut g = ops::convolution::call(
                grad_output,
                weight,
                None,
                stride,
                padding,
                dilation,
                false,
                &[0],
                groups,
            )?;
            for d in 2..input.dim() {
                if g.try_size(d)? != input.try_size(d)? {
                    g = ops::narrow::call(&g, d, 0, input.try_size(d)?)?;
                }
            }
            ops::contiguous::call(&g, result_memory_format(input, weight))
        };
        let dw = if output_mask[1] {
            ops::convolution_backward::call(
                &params.pad_adjoint(input)?,
                grad_output,
                weight,
                None,
                stride,
                padding,
                dilation,
                false,
                &[0],
                groups,
                [false, true, false],
            )?
            .1
        } else {
            None
        };
        return Ok((
            output_mask[0].then(dx).transpose()?,
            dw,
            bias_gradient(grad_output, output_mask[2])?,
        ));
    }
    // The CPU transpose uses integer products, but the ordinary undilated
    // convolution's public backward operator does not accept Long.
    torch_check_not_implemented!(
        !(input.device().is_cpu()
            && input.dtype() == torch2rust_c10::ScalarType::Long
            && params.dilation.iter().all(|&d| d == 1)
            && input.numel() != 0),
        "convolution backward is not implemented for 'Long'"
    );
    regular_backward(grad_output, input, weight, bias_sizes, params, output_mask)
}

fn regular_backward(
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    bias_sizes: Option<&[i64]>,
    mut params: ConvParams,
    output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let [needs_input, needs_weight, needs_bias] = output_mask;
    if is_empty(input)? {
        let zeros = |like: &Tensor| ops::zeros_like::call(like, None, None, None, None, None);
        let bias = || {
            let sizes = bias_sizes.ok_or_else(|| {
                torch_error!(Runtime, "the gradient of the bias needs the argument bias_sizes")
            })?;
            let (dtype, device) = (Some(weight.dtype()), Some(weight.device()));
            ops::zeros::call(sizes, dtype, None, device, None)
        };
        return Ok((
            needs_input.then(|| zeros(input)).transpose()?,
            needs_weight.then(|| zeros(weight)).transpose()?,
            needs_bias.then(bias).transpose()?,
        ));
    }
    if input.device().is_cuda() && !needs_input && weight.numel() == 0 {
        // CUDA accepts a weight without elements if nobody asks for the gradient of the input.
        let dims: Vec<_> = (0..grad_output.dim()).filter(|&d| d != 1).collect();
        let bias = || ops::sum_dim_intlist::call(grad_output, Some(&dims), false, None);
        let weight_grad = || new_result(&weight.sizes(), weight);
        return Ok((
            None,
            needs_weight.then(weight_grad).transpose()?,
            needs_bias.then(bias).transpose()?,
        ));
    }
    if weight.dim() == 5 {
        return params.volume_backward(grad_output, input, weight, output_mask);
    }
    let is_1d = weight.dim() == 3;
    let views;
    let (grad_output, input, weight) = if is_1d {
        params.view1d_as_2d();
        let input = ops::contiguous::call(input, MemoryFormat::Contiguous)?;
        views = (view4d(grad_output)?, view4d(&input)?, view4d(weight)?);
        (&views.0, &views.1, &views.2)
    } else {
        (grad_output, input, weight)
    };
    let ConvParams { stride, padding, dilation, transposed, output_padding, groups } = &params;
    let (grad_input, grad_weight, grad_bias) = ops::convolution_backward_overrideable::call(
        grad_output,
        input,
        weight,
        stride,
        padding,
        dilation,
        *transposed,
        output_padding,
        *groups,
        output_mask,
    )?;
    let view = |tensor: Option<Tensor>| match tensor {
        Some(tensor) if is_1d => view3d(&tensor).map(Some),
        other => Ok(other),
    };
    Ok((view(grad_input)?, view(grad_weight)?, grad_bias))
}

/// The gradients of `convolution_backward`, for the gradients `gg_i`, `gg_w` and `gg_b` of its three
/// results: those of `grad_output`, `input` and `weight`.
///
/// A convolution is linear in the image and in the weight. The original writes the last two gradients
/// as further convolutions, one of which is transposed. They are also gradients of a convolution, whose
/// kernels know groups and every stride, so these are used here.
#[allow(clippy::too_many_arguments)]
pub fn _convolution_double_backward(
    gg_i: Option<&Tensor>,
    gg_w: Option<&Tensor>,
    gg_b: Option<&Tensor>,
    g_o: &Tensor,
    weight: &Tensor,
    self_: &Tensor,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    _output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let has_elements = self_.numel() != 0;
    let convolution = |input: &Tensor, weight: &Tensor| {
        ops::convolution::call(
            input,
            weight,
            None,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
    };
    let backward = |input: &Tensor, weight: &Tensor, output_mask| {
        ops::convolution_backward::call(
            g_o,
            input,
            weight,
            None,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            output_mask,
        )
    };
    let add = |sum: Option<Tensor>, term: Tensor| match sum {
        Some(sum) => ops::add::call(&sum, &term, 1.into()),
        None => Ok(term),
    };

    let mut gg_o = None;
    let (mut g_i, mut g_w) = (None, None);
    if let Some(gg_i) = gg_i.filter(|_| has_elements) {
        gg_o = Some(convolution(gg_i, weight)?);
        g_w = if gg_i.dtype().is_reduced_floating_type() {
            // Like the original, sum over the batch inside the convolution.
            // A weight backward would store a reduced result after each image.
            // For a transposed forward operation gO supplies the image and ggI the filter.
            let (image, kernel) = if transposed { (g_o, gg_i) } else { (gg_i, g_o) };
            let image = ops::transpose::call(image, 0, 1)?;
            let kernel = ops::transpose::call(kernel, 0, 1)?;
            let group = |x: &Tensor, index| {
                let count = x.try_size(0)? / groups;
                ops::narrow::call(x, 0, index * count, count)
            };
            let mut parts = Vec::new();
            for index in 0..groups {
                parts.push(ops::convolution::call(
                    &group(&image, index)?,
                    &group(&kernel, index)?,
                    None,
                    dilation,
                    padding,
                    stride,
                    false,
                    output_padding,
                    1,
                )?);
            }
            let mut result = ops::transpose::call(&ops::cat::call(&parts, 1)?, 0, 1)?;
            for dim in 2..weight.dim() {
                let size = weight.try_size(dim)?;
                if result.try_size(dim)? > size {
                    result = ops::narrow::call(&result, dim, 0, size)?;
                }
            }
            Some(result)
        } else {
            backward(gg_i, weight, [false, true, false])?.1
        };
    }
    if let Some(gg_w) = gg_w.filter(|_| has_elements) {
        gg_o = Some(add(gg_o, convolution(self_, gg_w)?)?);
        g_i = backward(self_, gg_w, [true, false, false])?.0;
    }
    if let Some(gg_b) = gg_b {
        let mut size = DimVector::from_elem(1, g_o.dim() as usize);
        size[1] = -1;
        let gg_b = ops::reshape::call(gg_b, &size)?;
        gg_o = Some(add(gg_o, ops::expand::call(&gg_b, &g_o.sizes(), false)?)?);
    }
    Ok((gg_o, g_i, g_w))
}

/// A convolution over images as a kernel sees it. The values are for the height and then the width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dParams {
    pub stride: [i64; 2],
    pub padding: [i64; 2],
    pub dilation: [i64; 2],
    pub groups: i64,
}

impl Conv2dParams {
    /// Checks everything on which the memory accesses of a kernel depend. Also returns the size of the
    /// output.
    fn new(
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: &ConvParams,
    ) -> Result<(Conv2dParams, DimVector)> {
        params.check_kernel()?;
        let (input_sizes, weight_sizes) = (input.sizes(), weight.sizes());
        params.check_shape(&input_sizes, &weight_sizes, bias)?;
        check_input_same_type_as_parameters(input, weight, bias)?;
        torch_check!(
            weight_sizes[2..].iter().all(|size| *size > 0),
            "kernel size should be greater than zero, but got {:?}",
            &weight_sizes[2..]
        );
        torch_check!(
            params.dilation.iter().all(|dilation| *dilation > 0),
            "dilation should be greater than zero, but got {:?}",
            params.dilation
        );
        let pair = |list: &DimVector| -> Result<[i64; 2]> {
            list[..].try_into().map_err(|_| {
                torch_error!(Runtime, "expected an image with two dimensions, but got {list:?}")
            })
        };
        let result = Conv2dParams {
            stride: pair(&params.stride)?,
            padding: pair(&params.padding)?,
            dilation: pair(&params.dilation)?,
            groups: params.groups,
        };
        Ok((result, params.output_size(&input_sizes, &weight_sizes)?))
    }
}

/// The memory format of the results: that with the channels last if the input or the weight has it.
///
/// On the CPU, the original gives a large batch to NNPACK, whose result is always contiguous.
fn result_memory_format(input: &Tensor, weight: &Tensor) -> MemoryFormat {
    // The CUDA backend uses contiguous results for double precision even
    // when the input or the filter uses channels-last storage.
    if input.device().is_cuda() && input.dtype() == torch2rust_c10::ScalarType::Double {
        return MemoryFormat::Contiguous;
    }
    let formats = [input, weight].map(Tensor::suggest_memory_format);
    if formats.contains(&MemoryFormat::ChannelsLast) {
        MemoryFormat::ChannelsLast
    } else {
        MemoryFormat::Contiguous
    }
}

fn contiguous(tensor: &Tensor) -> Result<Tensor> {
    ops::contiguous::call(tensor, MemoryFormat::Contiguous)
}

/// The result of a kernel in the memory format that the operator returns.
pub(crate) fn in_memory_format(result: Tensor, format: MemoryFormat) -> Result<Tensor> {
    if result.is_contiguous(format) {
        // The strides of dimensions with one element can differ nevertheless.
        result.as_impl().update_meta(|meta| meta.empty_tensor_restride(format))?;
        return Ok(result);
    }
    ops::contiguous::call(&result, format)
}

/// A new tensor for the result of a kernel, which only writes contiguous ones.
fn new_result(size: &[i64], like: &Tensor) -> Result<Tensor> {
    let TensorOptions { dtype_opt, device_opt, .. } = like.options();
    ops::empty::call(size, dtype_opt, None, device_opt, None, None)
}

/// The operator of this name for a backend. Its kernel gets the settings, the input, the weight, the
/// bias and the output, which are all contiguous and have at least one element.
#[allow(clippy::too_many_arguments)]
pub fn convolution_overrideable(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    kernel: impl FnOnce(&Conv2dParams, &Tensor, &Tensor, Option<&Tensor>, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let params =
        ConvParams::new(weight, [stride, padding, dilation], transposed, output_padding, groups)?;
    let (params, size) = Conv2dParams::new(input, weight, bias, &params)?;
    let output = new_result(&size, input)?;
    if output.numel() > 0 {
        let bias = bias.map(contiguous).transpose()?;
        kernel(&params, &contiguous(input)?, &contiguous(weight)?, bias.as_ref(), &output)?;
    }
    in_memory_format(output, result_memory_format(input, weight))
}

/// The gradients that the kernel of a backward pass computes, each of which may not be needed.
pub struct ConvolutionGrads<'a> {
    pub input: Option<&'a Tensor>,
    pub weight: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
}

/// The operator of this name for a backend. Its kernel gets the settings, the gradient of the output,
/// the input, the weight and what to compute, all contiguous and with at least one element.
#[allow(clippy::too_many_arguments)]
pub fn convolution_backward_overrideable(
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    output_mask: [bool; 3],
    kernel: impl FnOnce(&Conv2dParams, &Tensor, &Tensor, &Tensor, &ConvolutionGrads) -> Result<()>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let params =
        ConvParams::new(weight, [stride, padding, dilation], transposed, output_padding, groups)?;
    let (params, size) = Conv2dParams::new(input, weight, None, &params)?;
    torch_check!(
        *grad_output.sizes() == *size,
        "Expected grad_output to have the size {size:?} of the output, but got {:?}",
        grad_output.sizes()
    );
    torch_check!(
        grad_output.dtype() == input.dtype() && grad_output.device() == input.device(),
        "Input type ({}) and grad_output type ({}) should be the same",
        input.dtype(),
        grad_output.dtype()
    );
    let bias_size = [weight.try_size(0)?];
    let sizes = [&input.sizes()[..], &weight.sizes()[..], &bias_size[..]];
    let mut grads = [None, None, None];
    for ((grad, size), is_needed) in grads.iter_mut().zip(sizes).zip(output_mask) {
        *grad = is_needed.then(|| new_result(size, input)).transpose()?;
    }
    if input.numel() == 0 {
        for grad in grads.iter().flatten() {
            ops::zero_::call(grad)?;
        }
    } else if output_mask.contains(&true) {
        let [input_grad, weight_grad, bias_grad] = &grads;
        let grads = ConvolutionGrads {
            input: input_grad.as_ref(),
            weight: weight_grad.as_ref(),
            bias: bias_grad.as_ref(),
        };
        let [grad_output, input, weight] = [grad_output, input, weight].map(contiguous);
        kernel(&params, &grad_output?, &input?, &weight?, &grads)?;
    }
    let format = result_memory_format(input, weight);
    let in_format =
        |grad: Option<Tensor>| grad.map(|grad| in_memory_format(grad, format)).transpose();
    let [input_grad, weight_grad, bias_grad] = grads;
    // cuDNN takes the layout of this gradient from the input as the kernel got it. That is not
    // copied if it has one channel and so both layouts at once.
    let is_ambiguous = format == MemoryFormat::ChannelsLast && input.is_contiguous(format);
    let weight_format = if input.device().is_cuda() && is_ambiguous {
        input.suggest_memory_format()
    } else {
        format
    };
    let weight_grad = weight_grad.map(|grad| in_memory_format(grad, weight_format)).transpose()?;
    Ok((in_format(input_grad)?, weight_grad, bias_grad))
}

// Native entry points share the convolution geometry and backend primitives above.
#[path = "ConvolutionMM3d.rs"]
pub mod slow;
