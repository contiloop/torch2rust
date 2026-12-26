// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/TensorTransformations.h
//   partial aten/src/ATen/native/TensorTransformations.cpp (missing: rot90, fliplr, flipud, atleast_1d and its kin, chalf)

//! Elements in another order.

use crate::wrap_dim_utils::dim_list_to_bitset;
use crate::{Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check};

/// `flip` with a kernel of a backend that copies the input of the iterator to its output. The
/// output runs backwards: its strides are negative in the dimensions that are turned around.
pub fn flip(
    self_: &Tensor,
    dims: &[i64],
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let is_flipped = dim_list_to_bitset(dims, self_.dim())?;
    let result = ops::empty_like::call(self_, None, None, None, None, None)?;
    let sizes = self_.sizes();
    let mut strides = self_.strides();
    let mut count = 0;
    for dim in 0..sizes.len() {
        if is_flipped.has(dim) && sizes[dim] > 1 && strides[dim] != 0 {
            strides[dim] = 0;
            count += 1;
        }
    }
    if count == 0 || self_.numel() <= 1 {
        return ops::copy_::call(&result, self_, false);
    }
    // An operand with stride 0 where the output is turned keeps the iterator from joining those
    // dimensions with others, and shows where they are afterwards.
    let marker = ops::as_strided::call(self_, &sizes, &strides, None)?;
    let mut iter = TensorIteratorConfig::new()
        .check_mem_overlap(false)
        .add_output(&result)
        .add_const_input(self_)
        .add_const_input(&marker)
        .build()?;
    if !iter.is_meta() {
        let nest = iter.nest_mut();
        let mut start = nest.data_ptr(0);
        let mut strides = nest.strides(0).to_vec();
        for (dim, stride) in strides.iter_mut().enumerate() {
            if nest.strides(2)[dim] == 0 && nest.strides(1)[dim] != 0 {
                start = start.byte_offset(*stride * (nest.shape()[dim] - 1));
                *stride = -*stride;
            }
        }
        nest.set_operand(0, start, &strides);
    }
    iter.run(kernel)?;
    Ok(result)
}

/// `roll` for every backend: two parts change places.
pub fn roll(self_: &Tensor, shifts: &[i64], dims: &[i64]) -> Result<Tensor> {
    torch_check!(!shifts.is_empty(), "`shifts` required");
    if dims.is_empty() && shifts.len() == 1 {
        let flat = ops::contiguous::call(self_, MemoryFormat::Contiguous)?;
        let flat = ops::view::call(&flat, &[self_.numel()])?;
        return ops::view::call(&roll(&flat, shifts, &[0])?, &self_.sizes());
    }
    torch_check!(
        shifts.len() == dims.len(),
        "shifts and dimensions must align. shifts: {}, dims:{}",
        shifts.len(),
        dims.len()
    );
    let mut result = self_.shallow_clone();
    for (shift, dim) in shifts.iter().zip(dims) {
        if self_.numel() == 0 {
            let format = self_.device().is_cuda().then_some(MemoryFormat::Contiguous);
            return ops::clone::call(self_, format);
        }
        let size = result.try_size(*dim)?;
        let start = (size - shift).rem_euclid(size);
        let parts = [
            ops::narrow::call(&result, *dim, start, size - start)?,
            ops::narrow::call(&result, *dim, 0, start)?,
        ];
        result = ops::cat::call(&parts, *dim)?;
        // CUDA roll always allocates in row-major order, even for singleton axes.
        if self_.device().is_cuda()
            && result.strides() != torch2rust_c10::strides::contiguous_strides(&result.sizes())?
        {
            result = ops::clone::call(&result, Some(MemoryFormat::Contiguous))?;
        }
    }
    Ok(result)
}
