// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported   aten/src/ATen/native/cpu/UpSampleKernel.cpp
//   ported   aten/src/ATen/native/cpu/UpSampleMoreKernel.cpp
//   replaced aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h
//   replaced aten/src/ATen/native/cpu/UpSampleKernelNEONAntialias.h

//! Interpolation of images.
//!
//! The weights of all modes are products of a weight for each dimension ([`Weights`]). A row of the output
//! is a sum of rows of the input, and then of elements in that sum. The gradient is the same computation
//! with the transposed weights, so every row belongs to one thread there as well.

use super::loops::grain;
use super::opmath::{self, MathOperands};
use super::vec::functional::{inlined, map};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::parallel_for;
use std::ops::Range;
use torch2rust_aten::dispatch_macros::dtype_not_implemented;
use torch2rust_aten::native::up_sample::{
    Rules, UpsampleMode, Upsampling, Weights, with_upsample_layout,
};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_floating_types};
use torch2rust_c10::{Access, MemoryFormat, Result, ScalarType, SharedPtr};

/// Images whose rows a kernel visits.
struct Images {
    /// Images times channels, or images if the channels come last.
    outer: usize,
    /// The numbers at a pixel: 1, or the channels if they come last.
    pixel: usize,
    /// The depth, the height and the width.
    input: [usize; 3],
    output: [usize; 3],
}

impl Images {
    fn new(from: &[i64], to: &[i64], format: MemoryFormat) -> Images {
        let (count, channels) = (from[0] as usize, from[1] as usize);
        let is_last = format != MemoryFormat::Contiguous;
        let (outer, pixel) = if is_last { (count, channels) } else { (count * channels, 1) };
        let missing = 5 - from.len();
        let size = |sizes: &[i64]| {
            std::array::from_fn(
                |dim| if dim < missing { 1 } else { sizes[dim + 2 - missing] as usize },
            )
        };
        Images { outer, pixel, input: size(from), output: size(to) }
    }

    fn row_len(&self, image: [usize; 3]) -> usize {
        image[2] * self.pixel
    }

    fn rows(&self) -> usize {
        self.outer * self.output[0] * self.output[1]
    }

    /// The image, the depth and the height of a row of the output.
    fn place(&self, row: usize) -> [usize; 3] {
        let [_, height, _] = self.output;
        let (rest, y) = (row / height, row % height);
        [rest / self.output[0], rest % self.output[0], y]
    }

    /// Where a row of the input starts.
    fn input_row(&self, outer: usize, z: usize, y: usize) -> usize {
        ((outer * self.input[0] + z) * self.input[1] + y) * self.row_len(self.input)
    }
}

/// Copies whole pixels, for the modes that only choose one.
fn copy_pixels<T: Copy + Send + Sync>(
    images: &Images,
    weights: &[Weights; 3],
    ptrs: [SharedPtr; 2],
) {
    let [depth, height, width] = weights.each_ref().map(|weights| &weights.indices[..]);
    let (len, from_len) = (images.row_len(images.output), images.row_len(images.input));
    let is_same_width = width.iter().copied().eq(0..images.input[2]);
    parallel_for(0..images.rows(), grain::SIMPLE.div_ceil(len), |rows| {
        for row in rows.clone() {
            let [outer, z, y] = images.place(row);
            // SAFETY: the tensors are locked and dense. The row of the output belongs to this thread, and
            // so does the one before it unless that is another part.
            let (from, to) = unsafe {
                let to = ptrs[1].get().cast::<T>().add(row * len);
                if row > rows.start && y > 0 && height[y] == height[y - 1] {
                    std::ptr::copy_nonoverlapping(to.sub(len), to, len);
                    continue;
                }
                let start = images.input_row(outer, depth[z], height[y]);
                let from = ptrs[0].get().cast::<T>().add(start);
                (
                    std::slice::from_raw_parts(from, from_len),
                    std::slice::from_raw_parts_mut(to, len),
                )
            };
            if is_same_width {
                to.copy_from_slice(from);
            } else if images.pixel == 1 {
                for (to, x) in to.iter_mut().zip(width) {
                    *to = from[*x];
                }
            } else {
                for (to, x) in to.chunks_exact_mut(images.pixel).zip(width) {
                    to.copy_from_slice(&from[x * images.pixel..][..images.pixel]);
                }
            }
        }
    });
}

/// Writes the weighted sum of some rows of equal length.
struct SumOfRows<'a, T> {
    rows: &'a [(*const T, T)],
    to: &'a mut [T],
}

impl<T: Real> Kernel for SumOfRows<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let SumOfRows { rows, to } = self;
        let (out, len) = (to.as_mut_ptr(), to.len());
        // SAFETY: every row has as many elements as the result, and none overlaps it.
        unsafe {
            for (i, part) in rows.chunks(4).enumerate() {
                let own = |k: usize| part.get(k).copied().unwrap_or((part[0].0, T::ZERO));
                let weights = [own(0), own(1), own(2), own(3)].map(|(_, w)| T::Vec::<I>::splat(w));
                let [a, b, c, d] = [own(0).0, own(1).0, own(2).0, own(3).0];
                let sum = out.cast_const();
                match (i, part.len()) {
                    (0, 1) => map(out, [a], len, inlined!(|[a]: [T::Vec<I>; 1]| a * weights[0])),
                    (0, 2) => map(
                        out,
                        [a, b],
                        len,
                        inlined!(|[a, b]: [T::Vec<I>; 2]| {
                            b.mul_add(weights[1], a * weights[0])
                        }),
                    ),
                    (0, 4) => map(
                        out,
                        [a, b, c, d],
                        len,
                        inlined!(|[a, b, c, d]: [T::Vec<I>; 4]| {
                            let sum = b.mul_add(weights[1], a * weights[0]);
                            d.mul_add(weights[3], c.mul_add(weights[2], sum))
                        }),
                    ),
                    (_, 4) => {
                        map(
                            out,
                            [sum, a, b, c, d],
                            len,
                            inlined!(|[s, a, b, c, d]: [T::Vec<I>; 5]| {
                                let sum = b.mul_add(weights[1], a.mul_add(weights[0], s));
                                d.mul_add(weights[3], c.mul_add(weights[2], sum))
                            }),
                        );
                    }
                    _ => {
                        for (k, (row, _)) in part.iter().enumerate() {
                            if i == 0 && k == 0 {
                                map(
                                    out,
                                    [*row],
                                    len,
                                    inlined!(|[a]: [T::Vec<I>; 1]| a * weights[0]),
                                );
                            } else {
                                map(
                                    out,
                                    [sum, *row],
                                    len,
                                    inlined!(|[s, a]: [T::Vec<I>; 2]| { a.mul_add(weights[k], s) }),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Writes the weighted sum of some pixels of a row for each pixel of the result.
struct SumOfPixels<'a, T> {
    from: &'a [T],
    to: &'a mut [T],
    pixel: usize,
    places: &'a Weights,
    /// Those of `places` as this type.
    weights: &'a [T],
}

impl<T: Real> SumOfPixels<'_, T> {
    /// `N` is the number of elements for each result, or 0 if that differs. `C` is the same for the numbers
    /// of a pixel.
    #[inline(always)]
    fn compute<const N: usize, const C: usize>(self) {
        let SumOfPixels { from, to, pixel, places, weights } = self;
        let pixel = if C > 0 { C } else { pixel };
        for (x, to) in to.chunks_exact_mut(pixel).enumerate() {
            let own = if N > 0 { x * N..(x + 1) * N } else { places.of(x) };
            let (indices, weights) = (&places.indices[own.clone()], &weights[own]);
            if C > 0 {
                let mut sums = [T::ZERO; C];
                for (index, weight) in indices.iter().zip(weights) {
                    let from = &from[index * C..][..C];
                    (0..C).for_each(|c| sums[c] = sums[c] + from[c] * *weight);
                }
                to.copy_from_slice(&sums);
            } else {
                to.fill(T::ZERO);
                for (index, weight) in indices.iter().zip(weights) {
                    let from = &from[index * pixel..][..pixel];
                    to.iter_mut().zip(from).for_each(|(to, from)| *to = *to + *from * *weight);
                }
            }
        }
    }
}

impl<T: Real> Kernel for SumOfPixels<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let results = self.places.len();
        let every = |n: usize| self.weights.len() == n * results && self.places.starts[1] == n;
        match (self.pixel, every(2), every(4)) {
            (1, true, _) => self.compute::<2, 1>(),
            (1, _, true) => self.compute::<4, 1>(),
            (1, ..) => self.compute::<0, 1>(),
            (3, true, _) => self.compute::<2, 3>(),
            (3, ..) => self.compute::<0, 3>(),
            (4, ..) => self.compute::<0, 4>(),
            _ => self.compute::<0, 0>(),
        }
    }
}

/// The weighted sums for all rows of the output.
fn weighted_sums<T: Real>(images: &Images, weights: &[Weights; 3], ptrs: [SharedPtr; 2]) {
    let [depth, height, width] = weights;
    let values = |weights: &Weights| -> Vec<T> {
        weights.weights.iter().map(|weight| T::from_f64(*weight)).collect()
    };
    let (own_depth, own_height, own_width) = (values(depth), values(height), values(width));
    let (len, from_len) = (images.row_len(images.output), images.row_len(images.input));
    let is_same_width = *width == Weights::identity(images.input[2]);
    // If few elements of the input are used, they are gathered first.
    let gathers_first = from_len > 4 * width.indices.len() * images.pixel;
    let average = |weights: &Weights| weights.indices.len().div_ceil(weights.len());
    let work = average(depth) * average(height) * from_len.min(4 * len) + average(width) * len;
    parallel_for(0..images.rows(), grain::SIMPLE.div_ceil(work), |rows| {
        let mut row = Vec::new();
        let mut gathered = Vec::new();
        let mut sum = vec![T::ZERO; if gathers_first || is_same_width { 0 } else { from_len }];
        for index in rows {
            let [outer, z, y] = images.place(index);
            // SAFETY: the tensors are locked and dense, and this row belongs to this thread.
            let to = unsafe {
                std::slice::from_raw_parts_mut(ptrs[1].get().cast::<T>().add(index * len), len)
            };
            row.clear();
            for i in depth.of(z) {
                for j in height.of(y) {
                    let start = images.input_row(outer, depth.indices[i], height.indices[j]);
                    // SAFETY: the row lies in the input.
                    let from = unsafe { ptrs[0].get().cast::<T>().add(start).cast_const() };
                    row.push((from, own_depth[i] * own_height[j]));
                }
            }
            let pixels = |from: &[T], to: &mut [T]| {
                let pixel = images.pixel;
                with_isa(SumOfPixels { from, to, pixel, places: width, weights: &own_width });
            };
            if row.is_empty() {
                to.fill(T::ZERO);
            } else if is_same_width {
                with_isa(SumOfRows { rows: &row, to });
            } else if gathers_first {
                gathered.resize(row.len() * len, T::ZERO);
                for ((from, _), to) in row.iter_mut().zip(gathered.chunks_exact_mut(len)) {
                    // SAFETY: the row has this length.
                    pixels(unsafe { std::slice::from_raw_parts(*from, from_len) }, to);
                    *from = to.as_ptr();
                }
                with_isa(SumOfRows { rows: &row, to });
            } else {
                with_isa(SumOfRows { rows: &row, to: &mut sum });
                pixels(&sum, to);
            }
        }
    });
}

/// A pass over one dimension of images of bytes.
struct BytePass<'a> {
    from: &'a [u8],
    to: &'a mut [u8],
    /// Elements from a value of the index to the next, and from the start of a group of results that have the
    /// same weights to the next.
    step: usize,
    places: &'a Weights,
    weights: &'a [i16],
    bits: u32,
}

impl Kernel for BytePass<'_> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        /// So many sums are computed side by side.
        const BLOCK: usize = 64;
        let BytePass { from, to, step, places, weights, bits } = self;
        for (result, to) in to.chunks_exact_mut(step).enumerate() {
            let own = places.of(result);
            for (block, to) in to.chunks_mut(BLOCK).enumerate() {
                let mut sums = [1i32 << (bits - 1); BLOCK];
                for (index, weight) in places.indices[own.clone()].iter().zip(&weights[own.clone()])
                {
                    let from = &from[index * step + block * BLOCK..][..to.len()];
                    for (sum, from) in sums.iter_mut().zip(from) {
                        *sum += i32::from(*from) * i32::from(*weight);
                    }
                }
                for (to, sum) in to.iter_mut().zip(&sums) {
                    *to = (sum >> bits).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// The modes for bytes, which use integers. Each pass rounds its results.
fn byte_images(images: &Images, [_, height, width]: [Weights; 3], ptrs: [SharedPtr; 2]) {
    let [_, in_height, in_width] = images.input;
    let [_, out_height, out_width] = images.output;
    let ((from_len, len), pixel) =
        ((images.row_len(images.input), images.row_len(images.output)), images.pixel);
    let (is_wide, is_high) = (in_width != out_width, in_height != out_height);
    let count = images.outer;
    let elements = width.indices.len() * pixel;
    let (width, own_width, width_bits) = width.fixed_point();
    let mut middle = vec![0u8; if is_wide && is_high { count * in_height * len } else { 0 }];
    let middle = SharedPtr::new(middle.as_mut_ptr().cast());
    if is_wide {
        let to = if is_high { middle } else { ptrs[1] };
        parallel_for(
            0..count * in_height,
            grain::SIMPLE.div_ceil(elements),
            |rows: Range<usize>| {
                for row in rows {
                    // SAFETY: the memory is locked or our own, and this row belongs to this thread.
                    let (from, to) = unsafe {
                        let from = ptrs[0].get().cast::<u8>().add(row * from_len);
                        let to = to.get().cast::<u8>().add(row * len);
                        (
                            std::slice::from_raw_parts(from, from_len),
                            std::slice::from_raw_parts_mut(to, len),
                        )
                    };
                    let (places, weights, bits) = (&width, &own_width[..], width_bits);
                    with_isa(BytePass { from, to, step: pixel, places, weights, bits });
                }
            },
        );
    }
    if !is_high {
        return;
    }
    let from = if is_wide { middle } else { ptrs[0] };
    let work = height.indices.len().div_ceil(out_height) * len;
    let (height, own_height, height_bits) = height.fixed_point();
    parallel_for(0..count * out_height, grain::SIMPLE.div_ceil(work), |rows| {
        for row in rows {
            let (outer, y) = (row / out_height, row % out_height);
            // SAFETY: as above.
            let (from, to) = unsafe {
                let from = from.get().cast::<u8>().add(outer * in_height * len);
                let to = ptrs[1].get().cast::<u8>().add(row * len);
                (
                    std::slice::from_raw_parts(from, in_height * len),
                    std::slice::from_raw_parts_mut(to, len),
                )
            };
            let own = height.of(y);
            let places = Weights {
                starts: vec![0, own.len()],
                indices: height.indices[own.clone()].to_vec(),
                weights: Vec::new(),
            };
            let (weights, bits) = (&own_height[own], height_bits);
            with_isa(BytePass { from, to, step: len, places: &places, weights, bits });
        }
    });
}

/// `_use_channels_last_kernel_2d` and `_3d`: for which images the original has loops of their own.
fn has_own_loops(input: &Tensor, output: &Tensor) -> bool {
    let is_last = |format| input.is_contiguous(format) && input.sizes()[1] > 3;
    let sizes = output.sizes();
    match sizes.len() {
        3 => false,
        4 => is_last(MemoryFormat::ChannelsLast) || sizes[2] + sizes[3] <= 128,
        _ => is_last(MemoryFormat::ChannelsLast3d),
    }
}

pub fn upsample_kernel(
    upsampling: &Upsampling,
    name: &str,
    input: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let (mode, dtype) = (upsampling.mode, input.dtype());
    let is_byte = dtype == ScalarType::Byte && (mode.is_nearest() || input.dim() == 4);
    let is_reduced = dtype.is_reduced_floating_type();
    if !(is_byte || dtype.is_floating_type()) || (is_reduced && mode.is_antialiased()) {
        return Err(dtype_not_implemented(name, dtype));
    }
    let is_double = dtype == ScalarType::Double;
    let has_own_loops = has_own_loops(input, output);
    let rules = Rules {
        is_double: is_double || (is_byte && !mode.is_nearest()),
        stored: match dtype {
            ScalarType::Byte => ScalarType::Double,
            _ if mode == UpsampleMode::Linear && has_own_loops => opmath::dtype(dtype),
            _ => dtype,
        },
        by_index: has_own_loops,
        skips_equal: true,
    };
    // Every size stays in the weights, so their dimensions are those of the images.
    let weights = upsampling.all_weights(&input.sizes(), &output.sizes(), rules);
    with_upsample_layout(input, output, true, |input, output, format| {
        let operands = KernelOperands::new([(input, Access::Read), (output, Access::Write)]);
        let images = Images::new(&operands.meta(0).sizes(), &operands.meta(1).sizes(), format);
        if mode.is_nearest() {
            let locked = operands.lock()?;
            let ptrs = [0, 1].map(|arg| locked.ptr(arg));
            match dtype.element_size() {
                1 => copy_pixels::<u8>(&images, &weights, ptrs),
                2 => copy_pixels::<u16>(&images, &weights, ptrs),
                4 => copy_pixels::<u32>(&images, &weights, ptrs),
                _ => copy_pixels::<u64>(&images, &weights, ptrs),
            }
            return Ok(());
        }
        if is_byte {
            let locked = operands.lock()?;
            if images.input == images.output {
                let len = images.rows() * images.row_len(images.output);
                // SAFETY: the tensors are locked, dense, of this length and do not overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(locked.ptr(0).get(), locked.ptr(1).get(), len)
                };
            } else {
                byte_images(&images, weights, [0, 1].map(|arg| locked.ptr(arg)));
            }
            return Ok(());
        }
        let locked = MathOperands::lock(&operands)?;
        let ptrs = [0, 1].map(|arg| locked.ptr(arg));
        at_dispatch_floating_types!(opmath::dtype(dtype), name, T => {
            weighted_sums::<T>(&images, &weights, ptrs);
            Ok(())
        })
    })
}

pub fn upsample_backward_kernel(
    upsampling: &Upsampling,
    name: &str,
    grad_output: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let (mode, dtype) = (upsampling.mode, grad_output.dtype());
    let is_reduced = dtype.is_reduced_floating_type();
    if !dtype.is_floating_type() || (is_reduced && mode.is_antialiased()) {
        return Err(dtype_not_implemented(name, dtype));
    }
    let (from, to) = (grad_output.sizes(), grad_input.sizes());
    let rules = Rules {
        is_double: dtype == ScalarType::Double,
        stored: opmath::dtype(dtype),
        by_index: true,
        skips_equal: false,
    };
    let weights = if mode == UpsampleMode::Cubic && from == to {
        std::array::from_fn(|dim| {
            Weights::identity(if dim == 0 { 1 } else { to[dim + 1] as usize })
        })
    } else {
        let weights = upsampling.all_weights(&to, &from, rules);
        let missing = 5 - to.len();
        let mut dim = 0;
        weights.map(|weights| {
            let len = if dim < missing { 1 } else { to[dim + 2 - missing] as usize };
            dim += 1;
            weights.transposed(len)
        })
    };
    with_upsample_layout(grad_output, grad_input, true, |grad_output, grad_input, format| {
        let operands =
            KernelOperands::new([(grad_output, Access::Read), (grad_input, Access::Write)]);
        let images = Images::new(&operands.meta(0).sizes(), &operands.meta(1).sizes(), format);
        let locked = MathOperands::lock(&operands)?;
        let ptrs = [0, 1].map(|arg| locked.ptr(arg));
        at_dispatch_floating_types!(opmath::dtype(dtype), name, T => {
            weighted_sums::<T>(&images, &weights, ptrs);
            Ok(())
        })
    })
}
