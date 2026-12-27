// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/TensorUtils.h (missing: checks with TensorGeometryArg, symbolic sizes)
//   partial aten/src/ATen/TensorUtils.cpp (missing: checks with TensorGeometryArg, symbolic sizes, _unpack_dual)

//! Strides of views, and checks that several operators share.

use crate::Tensor;
use torch2rust_c10::{Device, DimVector, Result, torch_check};

/// Compares concrete devices, including the ordinal of each GPU.
#[inline]
pub fn check_same_device(device: Device, other: Device) -> Result<()> {
    torch_check!(
        device == other,
        "Expected all tensors to be on the same device, but found at least two devices, \
         {device} and {other}!"
    );
    Ok(())
}

/// CUDA checks these arguments before even an empty operation can resize an output or return.
pub(crate) fn check_cuda_device(input: &Tensor, others: &[Option<&Tensor>]) -> Result<()> {
    let device = input.device();
    for tensor in others.iter().flatten() {
        let other = tensor.device();
        if device.is_cuda() || other.is_cuda() {
            check_same_device(device, other)?;
        }
    }
    Ok(())
}

/// The strides with which a tensor can be seen in another shape without moving its elements, or
/// `None` if that is impossible.
pub fn compute_stride(
    old_shape: &[i64],
    old_strides: &[i64],
    new_shape: &[i64],
) -> Option<DimVector> {
    if old_shape.is_empty() {
        return Some(DimVector::from_elem(1, new_shape.len()));
    }
    let numel: i64 = old_shape.iter().product();
    if numel == 0 && old_shape == new_shape {
        return Some(DimVector::from_slice(old_strides));
    }
    let mut new_strides = DimVector::from_elem(0, new_shape.len());
    if numel == 0 {
        // Any strides will do; these are the ones that `resize_` would give.
        let mut step = 1;
        for (length, stride) in new_shape.iter().zip(&mut new_strides).rev() {
            *stride = step;
            step *= (*length).max(1);
        }
        return Some(new_strides);
    }

    // The dimensions of the old shape fall into chunks that are contiguous in themselves. Each new
    // dimension must lie within one chunk.
    let mut view_dims = (0..new_shape.len()).rev().peekable();
    let mut chunk_stride = old_strides[old_strides.len() - 1];
    let (mut tensor_numel, mut view_numel) = (1, 1);
    for dim in (0..old_shape.len()).rev() {
        tensor_numel *= old_shape[dim];
        let ends_chunk = dim == 0
            || (old_shape[dim - 1] != 1 && old_strides[dim - 1] != tensor_numel * chunk_stride);
        if !ends_chunk {
            continue;
        }
        while let Some(&view_dim) = view_dims.peek() {
            if view_numel >= tensor_numel && new_shape[view_dim] != 1 {
                break;
            }
            new_strides[view_dim] = view_numel * chunk_stride;
            view_numel *= new_shape[view_dim];
            view_dims.next();
        }
        if view_numel != tensor_numel {
            return None;
        }
        if dim > 0 {
            chunk_stride = old_strides[dim - 1];
            (tensor_numel, view_numel) = (1, 1);
        }
    }
    view_dims.next().is_none().then_some(new_strides)
}

pub fn check_dim_size(tensor: &Tensor, dim: i64, dim_size: usize, size: i64) -> Result<()> {
    let sizes = tensor.sizes();
    torch_check!(
        sizes.len() as i64 == dim && sizes[dim_size] == size,
        "Expected a tensor of dimension {dim} and tensor.size[{dim_size}] == {size}, but got: \
         dimension {} and sizes {sizes:?}",
        sizes.len()
    );
    Ok(())
}

/// `checkSameSize`: the arguments are described by their name and position.
pub fn check_same_size(
    function: &str,
    (a, a_name): (&Tensor, &str),
    (b, b_name): (&Tensor, &str),
) -> Result<()> {
    torch_check!(
        a.is_same_size(b),
        "Expected tensor for {a_name} to have same size as tensor for {b_name}; but {:?} does not \
         equal {:?} (while checking arguments for {function})",
        a.sizes(),
        b.sizes()
    );
    Ok(())
}
