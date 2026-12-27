// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Pool.h
//   merged  aten/src/ATen/native/AdaptivePooling.h

//! The sizes of poolings, and what their kernels get.

use crate::tensor_utils::check_dim_size;
use crate::{Tensor, ops};
use torch2rust_c10::{DimVector, MemoryFormat, Result, TensorOptions, torch_check, torch_error};

/// The arguments of a pooling. The values are for the depth, if there is one, the height and the width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolParams<const N: usize> {
    pub kernel: [i64; N],
    pub stride: [i64; N],
    pub padding: [i64; N],
    pub dilation: [i64; N],
}

pub type Pool2dParams = PoolParams<2>;

/// The last three dimensions of a list for the last `N`, with `missing` for the others.
pub fn in_three_dims<T: Copy, const N: usize>(values: [T; N], missing: T) -> [T; 3] {
    std::array::from_fn(|dim| (dim + N).checked_sub(3).map_or(missing, |dim| values[dim]))
}

/// `safe_downcast<int>`: the original computes with 32 bits.
fn to_int(value: i64) -> Result<i64> {
    torch_check!(i32::try_from(value).is_ok(), "integer out of range");
    Ok(value)
}

/// One value stands for all dimensions.
fn expand<const N: usize>(function: &str, name: &str, list: &[i64]) -> Result<[i64; N]> {
    let mut values = [0; N];
    match *list {
        [value] => values = [to_int(value)?; N],
        _ if list.len() == N => {
            for (to, value) in values.iter_mut().zip(list) {
                *to = to_int(*value)?;
            }
        }
        _ => {
            return Err(torch_error!(
                Runtime,
                "{function}: {name} must either be a single int, or a tuple of {} ints",
                if N == 2 { "two" } else { "three" }
            ));
        }
    }
    Ok(values)
}

impl<const N: usize> PoolParams<N> {
    /// Reads the lists that a user gives. An empty `stride` is that of windows side by side.
    pub fn new(
        function: &str,
        kernel_size: &[i64],
        stride: &[i64],
        padding: &[i64],
        dilation: &[i64],
    ) -> Result<PoolParams<N>> {
        let kernel = expand(function, "kernel_size", kernel_size)?;
        Ok(PoolParams {
            kernel,
            stride: if stride.is_empty() { kernel } else { expand(function, "stride", stride)? },
            padding: expand(function, "padding", padding)?,
            dilation: expand(function, "dilation", dilation)?,
        })
    }
}

impl Pool2dParams {
    /// Checks the arguments (`pool2d_shape_check`), and returns the size of the output.
    pub(crate) fn output_size(&self, input: &Tensor, ceil_mode: bool) -> Result<DimVector> {
        let Pool2dParams { kernel, stride, padding, dilation } = *self;
        let sizes = input.sizes();
        let rank = sizes.len();
        let is_channels_last = input.suggest_memory_format() == MemoryFormat::ChannelsLast;
        torch_check!(
            rank == 4 || (rank == 3 && !is_channels_last),
            "non-empty 3D or 4D (batch mode) tensor expected for input"
        );
        let mut output = sizes.clone();
        for i in 0..2 {
            output[rank - 2 + i] = pooling_output_shape(
                sizes[rank - 2 + i],
                kernel[i],
                padding[i],
                stride[i],
                dilation[i],
                ceil_mode,
            )?;
        }
        torch_check!(
            kernel.iter().all(|size| *size > 0),
            "kernel size should be greater than zero, but got kH: {} kW: {}",
            kernel[0],
            kernel[1]
        );
        torch_check!(
            stride.iter().all(|stride| *stride > 0),
            "stride should be greater than zero, but got dH: {} dW: {}",
            stride[0],
            stride[1]
        );
        torch_check!(
            dilation.iter().all(|dilation| *dilation > 0),
            "dilation should be greater than zero, but got dilationH: {} dilationW: {}",
            dilation[0],
            dilation[1]
        );
        torch_check!(
            sizes[rank - 3..].iter().all(|size| *size != 0),
            "Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for input, but \
             got:{sizes:?}"
        );
        torch_check!(
            (0..2).all(|i| kernel[i] / 2 >= padding[i]),
            "pad should be smaller than or equal to half of kernel size, but got padW = {}, padH = \
             {}, kW = {}, kH = {}",
            padding[1],
            padding[0],
            kernel[1],
            kernel[0]
        );
        torch_check!(
            output[rank - 2..].iter().all(|size| *size >= 1),
            "Given input size: ({:?}). Calculated output size: ({:?}). Output size is too small",
            &sizes[rank - 3..],
            &output[rank - 3..]
        );
        Ok(output)
    }
}

/// Checks that a gradient or the indices have the size of the output, whose rank is that of the input.
pub(crate) fn check_output_size(tensor: &Tensor, size: &[i64]) -> Result<()> {
    (0..size.len())
        .rev()
        .try_for_each(|dim| check_dim_size(tensor, size.len() as i64, dim, size[dim]))
}

/// `pooling_output_shape`: how many windows fit.
fn pooling_output_shape(
    input: i64,
    kernel: i64,
    pad: i64,
    stride: i64,
    dilation: i64,
    ceil_mode: bool,
) -> Result<i64> {
    torch_check!(stride != 0, "stride should not be zero");
    torch_check!(pad >= 0, "pad must be non-negative, but got pad: {pad}");
    // The arguments have 32 bits, so nothing overflows.
    let extent = dilation * (kernel - 1);
    torch_check!(
        pad <= (extent + 1) / 2,
        "pad should be at most half of effective kernel size, but got pad={pad}, \
         kernel_size={kernel} and dilation={dilation}"
    );
    let rounding = if ceil_mode { stride - 1 } else { 0 };
    let mut output = (input + 2 * pad - extent - 1 + rounding).div_euclid(stride) + 1;
    // The last window has to start inside the image or the padding before it.
    if ceil_mode && (output - 1) * stride >= input + pad {
        output -= 1;
    }
    Ok(output)
}

/// The padding on both sides that keeps the size of an image (`pooling_same_mode_padding_lr`).
pub(crate) fn pooling_same_mode_padding_lr(
    input: i64,
    kernel: i64,
    stride: i64,
    dilation: i64,
) -> Result<(i64, i64)> {
    let mut total = dilation
        .checked_mul(kernel - 1)
        .ok_or_else(|| torch_error!(Runtime, "the dilation {dilation} is too large"))?;
    // With a stride, the size of the output leaves some room to make both sides equal.
    if stride > 2 && total % 2 == 1 && input % stride > 1 {
        total -= 1;
    }
    let left = total / 2;
    Ok((left, total - left))
}

/// The elements of a row or a column that a window of an average covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub start: i64,
    /// Behind the last one.
    pub end: i64,
    /// By how many the sum is divided, which can include elements of the padding.
    pub count: i64,
}

/// Which elements an average pooling adds up for each element of its output, and by what it divides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Averages<const N: usize = 2> {
    /// `avg_pool2d` and `avg_pool3d`
    Fixed {
        params: PoolParams<N>,
        count_include_pad: bool,
        /// Takes the place of the number of elements.
        divisor: Option<i64>,
    },
    /// `adaptive_avg_pool2d` and `adaptive_avg_pool3d`: the windows together cover the image.
    Adaptive,
}

impl<const N: usize> Averages<N> {
    /// What the sums are divided by instead of the number of elements.
    pub fn divisor(&self) -> Option<i64> {
        match self {
            Averages::Fixed { divisor, .. } => *divisor,
            Averages::Adaptive => None,
        }
    }

    /// The windows along one of the last dimensions of an image, whose number of them is `N`.
    ///
    /// The divisor of an element of the output is the product of the counts of its windows, unless
    /// [`Averages::Fixed`] has its own.
    pub fn windows(&self, dim: usize, input: i64, output: i64) -> Vec<Window> {
        let window = |i: i64| match self {
            Averages::Adaptive => {
                let start = (i / output) * input + ((i % output) * input) / output;
                let end = 1 + ((i + 1) * input - 1) / output;
                Window { start, end, count: end - start }
            }
            Averages::Fixed { params, count_include_pad, .. } => {
                let padding = params.padding[dim];
                let first = i * params.stride[dim] - padding;
                let last = (first + params.kernel[dim]).min(input + padding);
                let (start, end) = (first.max(0), last.min(input));
                let count = if *count_include_pad { last - first } else { end - start };
                Window { start, end: end.max(start), count }
            }
        };
        (0..output).map(window).collect()
    }
}

/// Runs a kernel that only knows contiguous tensors, with copies of those inputs and outputs that are
/// not.
pub(crate) fn with_contiguous<const N: usize>(
    inputs: [&Tensor; N],
    outputs: &[&Tensor],
    kernel: impl FnOnce([&Tensor; N], &[&Tensor]) -> Result<()>,
) -> Result<()> {
    let format = MemoryFormat::Contiguous;
    let mut contiguous = Vec::with_capacity(N);
    for input in inputs {
        contiguous.push(ops::contiguous::call(input, format)?);
    }
    let mut results = Vec::with_capacity(outputs.len());
    for output in outputs {
        results.push(if output.is_contiguous(format) {
            output.shallow_clone()
        } else {
            let TensorOptions { dtype_opt, device_opt, .. } = output.options();
            ops::empty::call(&output.sizes(), dtype_opt, None, device_opt, None, None)?
        });
    }
    let results: Vec<&Tensor> = results.iter().collect();
    kernel(std::array::from_fn(|i| &contiguous[i]), &results)?;
    for (output, result) in outputs.iter().zip(results) {
        if !output.is_same(result) {
            ops::copy_::call(output, result, false)?;
        }
    }
    Ok(())
}

/// AdaptiveAveragePooling3d.cpp and UpSampleBicubic2d.cpp index the result
/// as a dense array starting at its storage offset, even for a strided out.
/// Reproduce the visible values in private storage, without touching holes
/// in the caller's view. Only backward zeroes the view before writing.
pub(crate) fn with_dense_writes(
    out: &Tensor,
    backward: bool,
    kernel: impl FnOnce(&Tensor) -> Result<()>,
) -> Result<()> {
    if out.is_contiguous(MemoryFormat::Contiguous) || out.numel() == 0 {
        return kernel(out);
    }
    let size = out.sizes();
    let opts = out.options();
    let scratch = ops::empty_strided::call(
        &size,
        &out.strides(),
        opts.dtype_opt,
        None,
        opts.device_opt,
        None,
    )?;
    if backward {
        ops::zero_::call(&scratch)?;
    } else {
        ops::copy_::call(&scratch, out, false)?;
    }
    let strides = torch2rust_c10::strides::contiguous_strides(&size)?;
    let dense = ops::as_strided::call(&scratch, &size, &strides, None)?;
    kernel(&dense)?;
    ops::copy_::call(out, &scratch, false)?;
    Ok(())
}

impl PoolParams<3> {
    pub(crate) fn volume_size(
        &self,
        input: &Tensor,
        ceil: bool,
        average: bool,
    ) -> Result<DimVector> {
        let sizes = input.sizes();
        let rank = sizes.len();
        torch_check!(
            matches!(rank, 4 | 5),
            "Expected 4D or 5D tensor for input, but got: {sizes:?}"
        );
        torch_check!(
            sizes[rank - 4..].iter().all(|&d| d > 0),
            "Expected non-batch dimensions to have positive length, but got {sizes:?}"
        );
        let mut result = sizes.clone();
        for i in 0..3 {
            let d = rank - 3 + i;
            let k = self.kernel[i];
            torch_check!(
                k > 0 && self.stride[i] > 0 && self.dilation[i] > 0,
                "kernel size, stride and dilation should be greater than zero"
            );
            torch_check!(
                !average || sizes[d] >= k,
                "input image {sizes:?} smaller than kernel size {:?}",
                self.kernel
            );
            torch_check!(
                self.padding[i] <= k / 2,
                "pad should be smaller than or equal to half of kernel size"
            );
            result[d] = pooling_output_shape(
                sizes[d],
                k,
                self.padding[i],
                self.stride[i],
                self.dilation[i],
                ceil,
            )?;
            torch_check!(result[d] > 0, "Given input size: {sizes:?}. Output size is too small");
        }
        Ok(result)
    }
}
