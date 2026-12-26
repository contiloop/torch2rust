// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/MaxPoolKernel.cpp (missing: 3d pooling, loops for channels last)

//! The largest element in each window of an image.

use super::loops::grain;
use super::vec::{Isa, Kernel, MAX_SIZE, Real, Vectorized, with_isa};
use crate::engine::parallel_for;
use std::ops::Range;
use std::sync::atomic::{AtomicI64, Ordering};
use torch2rust_aten::native::pool::Pool2dParams;
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_all_types, at_dispatch_opmath};
use torch2rust_c10::{Access, Element, Result, SharedPtr, TensorMeta, torch_check};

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
struct Whole<T> {
    /// The first element of an image.
    input: *const T,
    /// The place in the image of the first element of the first window.
    start: usize,
    /// The distance between windows.
    stride: usize,
    /// The rows of a window, the elements in each, and the distances between them.
    rows: [usize; 2],
    columns: [usize; 2],
    /// Room for the largest element and its place in the image for each window.
    out: *mut T,
    indices: *mut i64,
    len: usize,
}

impl<T: Real> Kernel for Whole<T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let (size, len) = (T::Vec::<I>::SIZE, self.len);
        // SAFETY: `max_pool2d_kernel_impl` vouches for the windows, and all places are below `len`.
        unsafe {
            if len < size || !matches!((self.stride, self.columns[0]), (1, _) | (2, 2..)) {
                for x in 0..len {
                    let start = self.start + x * self.stride;
                    let own = largest_in_window(self.input, start, self.rows, self.columns);
                    self.out.add(x).write(own.0);
                    self.indices.add(x).write(own.1);
                }
                return;
            }
            // The last vector begins earlier if the length is no multiple.
            let mut x = 0;
            loop {
                self.compute::<T::Vec<I>>(x);
                if x + size == len {
                    return;
                }
                x = (x + size).min(len - size);
            }
        }
    }
}

impl<T: Real> Whole<T> {
    /// The elements in a column of the windows, the first of which is at `place`.
    ///
    /// # Safety
    /// As for [`Whole::compute`].
    #[inline(always)]
    unsafe fn load<V: Vectorized<Element = T>>(&self, place: usize, column: usize) -> V {
        // SAFETY: all these elements are in the windows. If each window begins two elements after the
        // last, the elements between them are in the first or the second column.
        unsafe {
            let from = self.input.add(place);
            if self.stride == 1 {
                return V::loadu(from);
            }
            let is_odd = usize::from(column > 0);
            let from = from.sub(is_odd);
            V::deinterleave2(V::loadu(from), V::loadu(from.add(V::SIZE)))[is_odd]
        }
    }

    /// Computes as many windows as a vector has lanes, from the window `x` on.
    ///
    /// # Safety
    /// These windows exist. They follow each other, or begin at every second element and have at least two
    /// columns.
    #[inline(always)]
    unsafe fn compute<V: Vectorized<Element = T>>(&self, x: usize) {
        let Whole { stride, rows, columns, .. } = *self;
        let start = self.start + x * stride;
        // SAFETY: passed on.
        let mut largest = unsafe { self.load::<V>(start, 0) };
        // The places relative to the window.
        let mut places = V::zero();
        for i in 0..rows[0] {
            for j in 0..columns[0] {
                let distance = i * rows[1] + j * columns[1];
                // SAFETY: passed on.
                let value = unsafe { self.load::<V>(start + distance, j) };
                // As `is_larger`.
                let is_larger = largest.lt(value) | value.isnan();
                largest = V::select(is_larger, value, largest);
                places = V::select(is_larger, V::splat(T::from_index(distance as u32)), places);
            }
        }
        let mut lanes = [T::ZERO; MAX_SIZE];
        // SAFETY: a vector has at most so many lanes, and the caller vouches for the windows.
        unsafe {
            largest.storeu(self.out.add(x));
            places.storeu(lanes.as_mut_ptr());
            for (lane, place) in lanes[..V::SIZE].iter().enumerate() {
                let index = start + lane * stride + place.to_index() as usize;
                self.indices.add(x + lane).write(index as i64);
            }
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
                let is_larger = is_larger(value, largest);
                largest = if is_larger { value } else { largest };
                place = if is_larger { candidate } else { place };
            }
        }
        (largest, place as i64)
    }
}

/// Images and the windows on them.
struct Images {
    count: usize,
    input: [usize; 2],
    output: [usize; 2],
    /// Where the windows of each row and column begin, and how many elements they have there.
    rows: Vec<(usize, usize)>,
    columns: Vec<(usize, usize)>,
    dilation: [usize; 2],
}

impl Images {
    /// Computes all images. `compute` gets the windows of the columns `whole` in each row.
    fn for_each<T: Element + PartialOrd>(
        &self,
        ptrs: [SharedPtr; 3],
        whole: Range<usize>,
        stride: usize,
        compute: impl Fn(Whole<T>) + Sync,
    ) {
        let ([_, in_width], [height, width]) = (self.input, self.output);
        let [vertical, horizontal] = self.dilation;
        let elements = |windows: &[(usize, usize)]| windows.iter().map(|w| w.1).sum::<usize>();
        let work = (elements(&self.rows) * elements(&self.columns)).max(1);
        parallel_for(0..self.count, grain::SIMPLE.div_ceil(work), |range| {
            for image in range {
                // SAFETY: the operands are locked and contiguous, and this image belongs to this thread.
                // The windows lie inside of it.
                unsafe {
                    let input = ptrs[0].get().cast::<T>().add(image * self.input[0] * in_width);
                    let out = ptrs[1].get().cast::<T>().add(image * height * width);
                    let indices = ptrs[2].get().cast::<i64>().add(image * height * width);
                    for (y, (row, num_rows)) in self.rows.iter().enumerate() {
                        let rows = [*num_rows, vertical * in_width];
                        let (out, indices) = (out.add(y * width), indices.add(y * width));
                        for x in (0..whole.start).chain(whole.end..width) {
                            let (column, num_columns) = self.columns[x];
                            let (start, columns) =
                                (row * in_width + column, [num_columns, horizontal]);
                            let (largest, place) = largest_in_window(input, start, rows, columns);
                            out.add(x).write(largest);
                            indices.add(x).write(place);
                        }
                        if whole.is_empty() {
                            continue;
                        }
                        let (column, num_columns) = self.columns[whole.start];
                        compute(Whole {
                            input,
                            start: row * in_width + column,
                            stride,
                            rows,
                            columns: [num_columns, horizontal],
                            out: out.add(whole.start),
                            indices: indices.add(whole.start),
                            len: whole.len(),
                        });
                    }
                }
            }
        });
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
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let (_, input) = images(operands.meta(0));
    let (count, output) = images(operands.meta(1));
    let windows = |dim: usize| -> Vec<(usize, usize)> {
        (0..output[dim]).map(|position| covered(params, dim, position, input[dim])).collect()
    };
    let dilation = params.dilation.map(|dilation| dilation as usize);
    let (kernel, stride) = (params.kernel.map(|size| size as usize), params.stride[1] as usize);
    let images = Images { count, input, output, rows: windows(0), columns: windows(1), dilation };
    let ptrs = [0, 1, 2].map(|arg| locked.ptr(arg));
    let dtype = super::opmath::dtype(operands.meta(0).dtype());
    // `Whole` counts the places in a window with 32 bits.
    let is_small = u32::try_from(kernel[0] * dilation[0] * input[1]).is_ok();
    if dtype.is_floating_type() && is_small {
        // The windows in the middle have all columns. They follow each other, as only the borders cut
        // some off.
        let is_whole = |window: &(usize, usize)| window.1 == kernel[1];
        let first = images.columns.iter().position(is_whole).unwrap_or(output[1]);
        let count = images.columns[first..].iter().take_while(|window| is_whole(window)).count();
        return at_dispatch_opmath!(dtype, "max_pool2d", T => {
            images.for_each::<T>(ptrs, first..first + count, stride, with_isa);
            Ok(())
        });
    }
    at_dispatch_all_types!(dtype, "max_pool2d", T => {
        images.for_each::<T>(ptrs, 0..0, stride, |_| {});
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
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let (_, [height, width]) = images(operands.meta(0));
    let (count, [in_height, in_width]) = images(operands.meta(2));
    let (area, in_area) = (height * width, in_height * in_width);
    let ptrs = [0, 1, 2].map(|arg| locked.ptr(arg));
    // An index outside of its image.
    let wrong = AtomicI64::new(0);
    at_dispatch_opmath!(operands.meta(0).dtype(), "max_pool2d_backward", T => {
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
