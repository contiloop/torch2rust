// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/MaxPoolKernel.cpp (missing: 3d pooling, half precision, loops for channels last)

//! The largest element in each window of an image.

use super::loops::grain;
use crate::engine::parallel_for;
use std::ops::Range;
use std::sync::atomic::{AtomicI64, Ordering};
use torch2rust_aten::native::pool::Pool2dParams;
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_all_types, at_dispatch_floating_types};
use torch2rust_c10::{Access, Element, Result, TensorMeta, torch_check};

/// The number of images, whatever dimensions they are in, and the height and the width of one.
pub(super) fn images(meta: &TensorMeta) -> (usize, [usize; 2]) {
    let (outer, image) = meta.sizes().split_at(meta.sizes().len() - 2);
    (outer.iter().product::<i64>() as usize, [image[0] as usize, image[1] as usize])
}

/// Which elements of the kernel lie on the image for a position along the height or the width, and the
/// place under the first of them.
fn covered(params: &Pool2dParams, dim: usize, position: usize, size: usize) -> (usize, usize) {
    let [kernel, stride, padding, dilation] =
        [params.kernel, params.stride, params.padding, params.dilation]
            .map(|values| values[dim] as usize);
    let start = position * stride;
    // The padding is at most half of a kernel, so that it never covers all of it.
    let before = padding.saturating_sub(start).div_ceil(dilation);
    let first = start + before * dilation - padding;
    let count = (kernel - before).min((size - first).div_ceil(dilation));
    (first, count)
}

/// Whether an element takes the place of the largest one so far. NaN stays, and a later one wins.
#[inline(always)]
#[allow(clippy::eq_op, reason = "only NaN differs from itself")]
fn is_larger<T: Element + PartialOrd>(value: T, largest: T) -> bool {
    value > largest || value != value
}

pub fn max_pool2d_kernel_impl(
    params: &Pool2dParams,
    input: &Tensor,
    out: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let operands = KernelOperands::new([
        (input, Access::Read),
        (out, Access::Write),
        (indices, Access::Write),
    ]);
    let locked = operands.lock()?;
    let (_, [in_height, in_width]) = images(operands.meta(0));
    let (count, [height, width]) = images(operands.meta(1));
    let [vertical, horizontal] = params.dilation.map(|dilation| dilation as usize);
    let rows: Vec<_> = (0..height).map(|y| covered(params, 0, y, in_height)).collect();
    let columns: Vec<_> = (0..width).map(|x| covered(params, 1, x, in_width)).collect();
    let work = height * width * (params.kernel[0] * params.kernel[1]) as usize;
    let ptrs = [0, 1, 2].map(|arg| locked.ptr(arg));
    at_dispatch_all_types!(operands.meta(0).dtype(), "max_pool2d", T => {
        parallel_for(0..count, grain::SIMPLE.div_ceil(work), |range| {
            for image in range {
                // SAFETY: the operands are locked and contiguous, and this image belongs to this thread.
                // The windows lie inside of it.
                unsafe {
                    let input = ptrs[0].get().cast::<T>().add(image * in_height * in_width);
                    let out = ptrs[1].get().cast::<T>().add(image * height * width);
                    let indices = ptrs[2].get().cast::<i64>().add(image * height * width);
                    for (y, (row, num_rows)) in rows.iter().enumerate() {
                        for (x, (column, num_columns)) in columns.iter().enumerate() {
                            let start = row * in_width + column;
                            let (mut largest, mut place) = (*input.add(start), start);
                            for i in 0..*num_rows {
                                let line = start + i * vertical * in_width;
                                for j in 0..*num_columns {
                                    let candidate = line + j * horizontal;
                                    let value = *input.add(candidate);
                                    // The compiler makes this a selection without a jump.
                                    let is_larger = is_larger(value, largest);
                                    largest = if is_larger { value } else { largest };
                                    place = if is_larger { candidate } else { place };
                                }
                            }
                            *out.add(y * width + x) = largest;
                            *indices.add(y * width + x) = place as i64;
                        }
                    }
                }
            }
        });
        Ok(())
    })
}

pub fn max_pool2d_backward_kernel_impl(
    grad_output: &Tensor,
    indices: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let operands = KernelOperands::new([
        (grad_output, Access::Read),
        (indices, Access::Read),
        (grad_input, Access::Write),
    ]);
    let locked = operands.lock()?;
    let (_, [height, width]) = images(operands.meta(0));
    let (count, [in_height, in_width]) = images(operands.meta(2));
    let (area, in_area) = (height * width, in_height * in_width);
    let ptrs = [0, 1, 2].map(|arg| locked.ptr(arg));
    // An index outside of its image.
    let wrong = AtomicI64::new(0);
    at_dispatch_floating_types!(operands.meta(0).dtype(), "max_pool2d_backward", T => {
        let add = |range: Range<usize>| {
            for image in range {
                // SAFETY: the operands are locked and contiguous, and this image belongs to this thread.
                let (grad, indices, out) = unsafe {
                    (
                        std::slice::from_raw_parts(ptrs[0].get().cast::<T>().add(image * area), area),
                        std::slice::from_raw_parts(ptrs[1].get().cast::<i64>().add(image * area), area),
                        std::slice::from_raw_parts_mut(
                            ptrs[2].get().cast::<T>().add(image * in_area),
                            in_area,
                        ),
                    )
                };
                out.fill(T::default());
                for (value, index) in grad.iter().zip(indices) {
                    match usize::try_from(*index).ok().and_then(|index| out.get_mut(index)) {
                        Some(place) => *place += *value,
                        None => wrong.store(if *index == 0 { -1 } else { *index }, Ordering::Relaxed),
                    }
                }
            }
        };
        parallel_for(0..count, grain::SIMPLE.div_ceil(in_area), add);
        Ok(())
    })?;
    let wrong = wrong.into_inner();
    torch_check!(
        wrong == 0,
        "Found an invalid max index: {wrong} (output volumes are of size {in_height}x{in_width})"
    );
    Ok(())
}
