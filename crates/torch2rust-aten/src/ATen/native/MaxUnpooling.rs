// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/MaxUnpooling.cpp
//   replaced aten/src/ATen/native/cpu/MaxUnpoolKernel.cpp
//   replaced aten/src/ATen/native/cuda/MaxUnpooling.cu

//! Scatter into a zeroed spatial plane. Duplicate indices select one writer.
//! The derivative gathers at every source index, including duplicates.
use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check};

pub fn unpool<const N: usize>(
    x: &Tensor,
    i: &Tensor,
    size: &[i64],
    stride: &[i64],
    padding: &[i64],
) -> Result<Tensor> {
    let mut shape = x.sizes();
    let rank = shape.len();
    torch_check!(i.dtype() == ScalarType::Long, "elements in indices should be type int64");
    torch_check!(i.device() == x.device(), "expected input and indices on the same device");
    torch_check!(
        size.len() == N && (rank == N + 1 || rank == N + 2),
        "max_unpool{N}d: invalid input or output dimensions"
    );
    torch_check!(
        N == 2 || (stride.len() == N && padding.len() == N && stride.iter().all(|&s| s > 0)),
        "strides should be greater than zero, but got stride: {stride:?}"
    );
    torch_check!(
        shape == i.sizes(),
        "Expected shape of indices to be same as that of the input tensor ({shape:?}) but got indices tensor with shape: {:?}",
        i.sizes()
    );
    torch_check!(
        shape[1..].iter().all(|&s| s > 0),
        "Expected input to have non-zero size for non-batch dimensions"
    );
    shape[rank - N..].copy_from_slice(size);
    let format = (N == 2 && rank == 4).then(|| x.suggest_memory_format());
    let out = ops::empty::call(&shape, Some(x.dtype()), None, Some(x.device()), None, format)?;
    if x.is_meta() || out.numel() == 0 {
        return Ok(out);
    }
    if !x.is_floating_point() {
        return Err(crate::dispatch_macros::dtype_not_implemented("max_unpool", x.dtype()));
    }
    ops::zero_::call(&out)?;
    let flat = |t: &Tensor| ops::flatten::call(t, -(N as i64), -1);
    let values = ops::scatter::call(&flat(&out)?, -1, &flat(i)?, &flat(x)?)?;
    ops::copy_::call(&out, &ops::reshape::call(&values, &shape)?, false)
}

pub fn write(value: Tensor, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        out.device() == value.device() && out.dtype() == value.dtype(),
        "max_unpool: expected output on input device with matching dtype"
    );
    super::resize::resize_output(out, &value.sizes())?;
    ops::copy_::call(out, &value, false)
}
