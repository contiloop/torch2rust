// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/MaxPoolKernel.cpp (missing: 3d pooling, half precision, loops for channels last)

//! The largest element in each window of an image.

use super::loops::grain;
use super::vec::{Isa, Kernel, with_isa};
use crate::engine::parallel_for;
use std::array::from_fn;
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

/// The windows of some neighbours in a row of the output, all of which lie on the image.
struct Whole<'a, T> {
    /// The first element of an image.
    input: *const T,
    /// The place in the image of the first element of the first window.
    start: usize,
    /// The distance between windows.
    stride: usize,
    /// The rows of a window, the elements in each, and the distances between them.
    rows: [usize; 2],
    columns: [usize; 2],
    out: &'a mut [T],
    indices: &'a mut [i64],
}

impl<T: Element + PartialOrd> Kernel for Whole<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        // With a known distance, the compiler finds the instructions that load every second element.
        match self.stride {
            1 => self.compute::<1>(),
            2 => self.compute::<2>(),
            _ => self.compute::<0>(),
        }
    }
}

impl<T: Element + PartialOrd> Whole<'_, T> {
    /// `STRIDE` is the distance between windows, or 0 for any.
    #[inline(always)]
    fn compute<const STRIDE: usize>(self) {
        /// Windows whose elements are compared at the same time.
        const LANES: usize = 8;
        let Whole { input, start, stride, rows, columns, out, indices } = self;
        let stride = if STRIDE == 0 { stride } else { STRIDE };
        let at = |place: usize, lane: usize| {
            // SAFETY: `max_pool2d_kernel_impl` vouches for the windows.
            unsafe { *input.add(place + lane * stride) }
        };
        let (blocks, rest) = out.as_chunks_mut::<LANES>();
        let (index_blocks, index_rest) = indices.as_chunks_mut::<LANES>();
        let num_blocks = blocks.len();
        for (block, (out, indices)) in blocks.iter_mut().zip(index_blocks).enumerate() {
            let start = start + block * LANES * stride;
            let mut largest: [T; LANES] = from_fn(|lane| at(start, lane));
            // The places relative to the window. 32 bits are as many as `f32` has.
            let mut places = [0u32; LANES];
            for i in 0..rows[0] {
                for j in 0..columns[0] {
                    let distance = i * rows[1] + j * columns[1];
                    let values: [T; LANES] = from_fn(|lane| at(start + distance, lane));
                    for lane in 0..LANES {
                        let is_larger = is_larger(values[lane], largest[lane]);
                        largest[lane] = if is_larger { values[lane] } else { largest[lane] };
                        places[lane] = if is_larger { distance as u32 } else { places[lane] };
                    }
                }
            }
            *out = largest;
            *indices = from_fn(|lane| (start + lane * stride + places[lane] as usize) as i64);
        }
        for (x, (out, index)) in rest.iter_mut().zip(index_rest).enumerate() {
            let start = start + (num_blocks * LANES + x) * stride;
            // SAFETY: as above.
            (*out, *index) = unsafe { largest_in_window(input, start, rows, columns) };
        }
    }
}

/// The largest element of a window and its place in the image.
///
/// # Safety
/// The window lies on the image.
#[inline(always)]
unsafe fn largest_in_window<T: Element + PartialOrd>(
    input: *const T,
    start: usize,
    [num_rows, vertical]: [usize; 2],
    [num_columns, horizontal]: [usize; 2],
) -> (T, i64) {
    // SAFETY: passed on.
    unsafe {
        let (mut largest, mut place) = (*input.add(start), start);
        for i in 0..num_rows {
            for j in 0..num_columns {
                let candidate = start + i * vertical + j * horizontal;
                let value = *input.add(candidate);
                // The compiler makes this a selection without a jump.
                let is_larger = is_larger(value, largest);
                largest = if is_larger { value } else { largest };
                place = if is_larger { candidate } else { place };
            }
        }
        (largest, place as i64)
    }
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
    // The windows in the middle have all columns. They follow each other, as only the borders cut some off.
    let is_whole = |(_, count): &(usize, usize)| *count == params.kernel[1] as usize;
    let first = columns.iter().position(is_whole).unwrap_or(width);
    let count_whole = columns[first..].iter().take_while(|column| is_whole(column)).count();
    // `Whole` counts the places in a window with 32 bits.
    let is_small = u32::try_from(params.kernel[0] as usize * vertical * in_width).is_ok();
    let whole = first..first + if is_small { count_whole } else { 0 };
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
                        let rows = [*num_rows, vertical * in_width];
                        let line = y * width;
                        for x in (0..whole.start).chain(whole.end..width) {
                            let (column, num_columns) = columns[x];
                            let start = row * in_width + column;
                            let columns = [num_columns, horizontal];
                            let (largest, place) = largest_in_window(input, start, rows, columns);
                            *out.add(line + x) = largest;
                            *indices.add(line + x) = place;
                        }
                        if whole.is_empty() {
                            continue;
                        }
                        let first = line + whole.start;
                        with_isa(Whole {
                            input,
                            start: row * in_width + columns[whole.start].0,
                            stride: params.stride[1] as usize,
                            rows,
                            columns: [params.kernel[1] as usize, horizontal],
                            out: std::slice::from_raw_parts_mut(out.add(first), whole.len()),
                            indices: std::slice::from_raw_parts_mut(indices.add(first), whole.len()),
                        });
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
