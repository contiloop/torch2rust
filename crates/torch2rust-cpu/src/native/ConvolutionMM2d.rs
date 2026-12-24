// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ConvolutionMM2d.cpp (missing: half precision)
//   partial aten/src/ATen/native/NaiveDilatedConvolution.cpp (missing: 3d convolutions)
//   replaced aten/src/ATen/native/DilatedConvolutionUtils.h
//   replaced aten/src/ATen/native/Unfold2d.cpp
//   replaced aten/src/ATen/native/Unfold2d.h
//   replaced aten/src/ATen/native/cpu/Unfold2d.cpp

//! Convolutions as products of matrices.
//!
//! For one image, the weight is a matrix with a row for each output channel and a column for each place
//! in a patch: an input channel, a row and a column of the kernel. Another matrix has these places as
//! its rows, and a column for each position of the kernel on the image (`im2col`). Their product is the
//! output:
//!
//! - forward: `output = weight * patches`
//! - gradient of the weight: `grad_weight = Σ grad_output * patchesᵀ` over all images
//! - gradient of the input: `weightᵀ * grad_output` has the shape of the patches, and each element is
//!   added to the pixel that it was taken from.
//!
//! The original writes the patches of an image to memory and gives them to BLAS. That is as large as the
//! image times the size of the kernel. Here the patches go directly into the panels that the kernels of
//! [`crate::gemm`] read, for a part of the image that fits into the cache.
//!
//! With groups, every group of an image is an image of its own. Convolutions with a single input channel
//! for each group have their own kernels in [`super::cpu::depthwise_conv_kernel`].

use super::cpu::depthwise_conv_kernel as depthwise;
use crate::engine::{divup, parallel_for};
use crate::gemm::driver::Buffer;
use crate::gemm::panels::{PanelKernel, Panels};
use crate::gemm::{Float, MatRef};
use crate::native::cpu::vec::Real;
use std::ops::Range;
use torch2rust_aten::native::convolution::{Conv2dParams, ConvolutionGrads};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_floating_types};
use torch2rust_c10::{Access, Result, SharedPtr};

/// Elements of packed patches that a thread works on at a time. They should stay in the cache that is
/// close to it.
const PATCH_ELEMENTS: usize = 128 << 10;

/// The sizes of a convolution, all of which are at least 1.
#[derive(Debug, Clone)]
pub(crate) struct Shape {
    pub batch: usize,
    pub groups: usize,
    /// Channels of a group.
    pub inputs: usize,
    pub outputs: usize,
    pub kernel: [usize; 2],
    pub image: [usize; 2],
    pub output: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
}

/// The positions along a row of the output at which a column of the kernel lies on the image.
#[derive(Debug, Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    /// The column of the image at `start`.
    column: usize,
}

impl Shape {
    fn new(params: &Conv2dParams, input: &Tensor, weight: &Tensor, output: &Tensor) -> Shape {
        let size = |tensor: &Tensor, dim: usize| tensor.sizes()[dim] as usize;
        let pair = |values: [i64; 2]| values.map(|value| value as usize);
        let groups = params.groups as usize;
        Shape {
            batch: size(input, 0),
            groups,
            inputs: size(weight, 1),
            outputs: size(weight, 0) / groups,
            kernel: [size(weight, 2), size(weight, 3)],
            image: [size(input, 2), size(input, 3)],
            output: [size(output, 2), size(output, 3)],
            stride: pair(params.stride),
            padding: pair(params.padding),
            dilation: pair(params.dilation),
        }
    }

    /// Images times groups.
    pub fn images(&self) -> usize {
        self.batch * self.groups
    }

    /// The pixels of a channel.
    pub fn area(&self) -> usize {
        self.image[0] * self.image[1]
    }

    /// The positions of the kernel on an image, which are the elements of a channel of the output.
    pub fn positions(&self) -> usize {
        self.output[0] * self.output[1]
    }

    /// The elements of the kernel for one channel.
    pub fn kernel_area(&self) -> usize {
        self.kernel[0] * self.kernel[1]
    }

    /// The places in a patch.
    fn places(&self) -> usize {
        self.inputs * self.kernel_area()
    }

    /// The number of multiplications.
    pub fn work(&self) -> usize {
        self.images() * self.outputs * self.positions() * self.places()
    }

    /// The row of the image under row `row` of the kernel at row `y` of the output, if there is one.
    fn image_row(&self, y: usize, row: usize) -> Option<usize> {
        let place = y * self.stride[0] + row * self.dilation[0];
        place.checked_sub(self.padding[0]).filter(|place| *place < self.image[0])
    }

    /// The [`Span`] of each column of the kernel.
    fn spans(&self) -> Vec<Span> {
        let (stride, width, positions) = (self.stride[1], self.image[1], self.output[1]);
        let span = |column: usize| {
            let (shift, padding) = (column * self.dilation[1], self.padding[1]);
            let start = divup(padding.saturating_sub(shift), stride).min(positions);
            // The positions whose column `x * stride + shift - padding` is below `width`.
            let end =
                divup((width + padding).saturating_sub(shift), stride).clamp(start, positions);
            Span { start, end, column: (start * stride + shift).saturating_sub(padding) }
        };
        (0..self.kernel[1]).map(span).collect()
    }

    /// Whether a patch is a single pixel, so that the patches are the image itself.
    fn is_pointwise(&self) -> bool {
        self.kernel == [1, 1] && self.stride == [1, 1] && self.padding == [0, 0]
    }

    /// The channel, the row and the column of the kernel for a place in the patch.
    fn place(&self, index: usize) -> (usize, usize, usize) {
        let (rest, column) = (index / self.kernel[1], index % self.kernel[1]);
        (rest / self.kernel[0], rest % self.kernel[0], column)
    }
}

/// Copies neighbours. For a few elements this is much faster than a call of `memcpy`.
///
/// # Safety
/// Both ranges have `len` elements and do not overlap, and nobody else uses those of `to`.
#[inline(always)]
unsafe fn copy_short<T: Copy>(from: *const T, to: *mut T, len: usize) {
    const BLOCK: usize = 8;
    // SAFETY: every block ends at `len` at the latest.
    unsafe {
        if len < BLOCK {
            for i in 0..len {
                *to.add(i) = *from.add(i);
            }
            return;
        }
        let copy = |i: usize| {
            let block = from.add(i).cast::<[T; BLOCK]>().read_unaligned();
            to.add(i).cast::<[T; BLOCK]>().write_unaligned(block);
        };
        (0..len - BLOCK + 1).step_by(BLOCK).for_each(copy);
        copy(len - BLOCK);
    }
}

/// Positions next to each other in a row of the output.
#[derive(Debug, Clone, Copy)]
struct Run {
    y: usize,
    x: usize,
    len: usize,
    /// How many positions of the part come before.
    offset: usize,
}

/// Divides positions, which count row by row, into runs.
fn runs(positions: Range<usize>, width: usize) -> impl Iterator<Item = Run> {
    let mut next = positions.start;
    std::iter::from_fn(move || {
        if next == positions.end {
            return None;
        }
        let (y, x) = (next / width, next % width);
        let len = (width - x).min(positions.end - next);
        let run = Run { y, x, len, offset: next - positions.start };
        next += len;
        Some(run)
    })
}

/// Reads patches from the channels of a group of an image, and adds to them.
struct Patches<'a> {
    shape: &'a Shape,
    spans: Vec<Span>,
}

impl Patches<'_> {
    /// Writes what lies under a place of the kernel at some positions of a row of the output: pixels,
    /// and zeros outside of the image.
    ///
    /// # Safety
    /// `image` is the first channel of a group of an image, and `to` has room for the run.
    #[inline(always)]
    unsafe fn read<T: Float>(&self, image: *const T, place: usize, run: Run, to: *mut T) {
        let (channel, row, column) = self.shape.place(place);
        let (area, width) = (self.shape.area(), self.shape.image[1]);
        // SAFETY: the spans stop at the borders of the image, and the caller vouches for `to`.
        unsafe {
            let zeros = |range: Range<usize>| range.for_each(|x| *to.add(x) = T::ZERO);
            let Some(row) = self.shape.image_row(run.y, row) else { return zeros(0..run.len) };
            let span = self.spans[column];
            let start = span.start.clamp(run.x, run.x + run.len);
            let end = span.end.clamp(start, run.x + run.len);
            zeros(0..start - run.x);
            zeros(end - run.x..run.len);
            if start == end {
                return;
            }
            let stride = self.shape.stride[1];
            let first = span.column + (start - span.start) * stride;
            let from = image.add(channel * area + row * width + first);
            let to = to.add(start - run.x);
            if stride == 1 {
                copy_short(from, to, end - start);
            } else {
                (0..end - start).for_each(|i| *to.add(i) = *from.add(i * stride));
            }
        }
    }

    /// The opposite of [`Patches::read`]: adds the values to the pixels.
    ///
    /// # Safety
    /// As there. Nobody else uses the channel.
    #[inline(always)]
    unsafe fn add<T: Float>(&self, image: *mut T, place: usize, run: Run, from: *const T) {
        let (channel, row, column) = self.shape.place(place);
        let (area, width) = (self.shape.area(), self.shape.image[1]);
        let Some(row) = self.shape.image_row(run.y, row) else { return };
        let span = self.spans[column];
        let start = span.start.clamp(run.x, run.x + run.len);
        let end = span.end.clamp(start, run.x + run.len);
        if start == end {
            return;
        }
        let stride = self.shape.stride[1];
        let first = span.column + (start - span.start) * stride;
        // SAFETY: the spans stop at the borders of the image, and the caller vouches for `from`.
        unsafe {
            let to = image.add(channel * area + row * width + first);
            let from = from.add(start - run.x);
            if stride == 1 {
                (0..end - start).for_each(|i| *to.add(i) += *from.add(i));
            } else {
                (0..end - start).for_each(|i| *to.add(i * stride) += *from.add(i));
            }
        }
    }

    /// Writes the patches at `positions` as panels with a lane for each position. `places` are the
    /// values of `k`.
    ///
    /// # Safety
    /// As for [`Patches::read`]. `to` has room for the panels.
    unsafe fn pack_positions<T: Float>(
        &self,
        image: *const T,
        positions: Range<usize>,
        places: Range<usize>,
        width: usize,
        mut to: *mut T,
    ) {
        for first in positions.clone().step_by(width) {
            let lanes = first..positions.end.min(first + width);
            for (k, place) in places.clone().enumerate() {
                for run in runs(lanes.clone(), self.shape.output[1]) {
                    // SAFETY: the run ends inside the lanes, of which each value of `k` has `width`.
                    unsafe { self.read(image, place, run, to.add(k * width + run.offset)) };
                }
            }
            to = to.wrapping_add(PanelKernel::<T>::packed_len(width, width, places.len()));
        }
    }
}

/// Writes lanes that are rows in memory into a panel.
///
/// # Safety
/// Every row has `len` elements. `to` has room for `len` values of `k`, each `width` elements after the
/// last.
#[inline(always)]
unsafe fn transpose_rows<T: Copy>(rows: &[*const T], len: usize, to: *mut T, width: usize) {
    // SAFETY: passed on.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        if size_of::<T>() == 4 {
            let mut lane = 0;
            while lane + 4 <= rows.len() {
                let four = [0, 1, 2, 3].map(|i| rows[lane + i].cast::<u32>());
                transpose_four(four, len, to.add(lane).cast(), width);
                lane += 4;
            }
            for (lane, row) in rows.iter().enumerate().skip(lane) {
                (0..len).for_each(|k| *to.add(k * width + lane) = *row.add(k));
            }
            return;
        }
        for k in 0..len {
            for (lane, row) in rows.iter().enumerate() {
                *to.add(k * width + lane) = *row.add(k);
            }
        }
    }
}

/// # Safety
/// As for [`transpose_rows`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose_four(rows: [*const u32; 4], len: usize, to: *mut u32, width: usize) {
    use std::arch::aarch64::*;
    // SAFETY: passed on. Every processor of this target has NEON.
    unsafe {
        let mut k = 0;
        while k + 4 <= len {
            let [a, b, c, d] = rows.map(|row| vld1q_u32(row.add(k)));
            let as_u64 = |x: uint32x4_t| vreinterpretq_u64_u32(x);
            let (ab0, ab1) = (as_u64(vtrn1q_u32(a, b)), as_u64(vtrn2q_u32(a, b)));
            let (cd0, cd1) = (as_u64(vtrn1q_u32(c, d)), as_u64(vtrn2q_u32(c, d)));
            let lines = [
                vtrn1q_u64(ab0, cd0),
                vtrn1q_u64(ab1, cd1),
                vtrn2q_u64(ab0, cd0),
                vtrn2q_u64(ab1, cd1),
            ];
            for (i, line) in lines.into_iter().enumerate() {
                vst1q_u32(to.add((k + i) * width), vreinterpretq_u32_u64(line));
            }
            k += 4;
        }
        for k in k..len {
            (0..4).for_each(|i| *to.add(k * width + i) = *rows[i].add(k));
        }
    }
}

/// The addresses of the operands of a kernel, which stay locked while threads use them.
#[derive(Clone, Copy)]
struct Memory(SharedPtr);

impl Memory {
    /// The element at `offset`.
    fn at<T>(self, offset: usize) -> *mut T {
        self.0.get().cast::<T>().wrapping_add(offset)
    }
}

/// `output = weight * patches + bias`
fn forward<T: Float>(
    shape: &Shape,
    input: Memory,
    weight: Memory,
    bias: Option<Memory>,
    out: Memory,
) -> Result<()> {
    let (places, positions) = (shape.places(), shape.positions());
    let kernel = PanelKernel::<T>::new(shape.outputs, positions, places);
    let k_block = kernel.k_block().min(places);
    // The weight of each group, packed for each block of `k`.
    let rows = kernel.rows();
    let packed_len = PanelKernel::<T>::packed_len(shape.outputs, rows, k_block);
    let blocks = places.div_ceil(k_block);
    let mut packed = Buffer::<T>::new(shape.groups * blocks * packed_len)?;
    let packed = Memory(SharedPtr::new(packed.as_mut_ptr().cast()));
    let block_of = |group: usize, block: usize| (group * blocks + block) * packed_len;
    let elements = shape.groups * shape.outputs * places;
    parallel_for(0..shape.groups, divup(PATCH_ELEMENTS, elements / shape.groups), |groups| {
        for (group, block) in groups.flat_map(|group| (0..blocks).map(move |b| (group, b))) {
            let first = block * k_block;
            let start = weight.at::<T>(group * shape.outputs * places + first);
            let k = k_block.min(places - first);
            // SAFETY: the weight is locked for reading, and has this many elements. The panels of each
            // group and block have a place of their own.
            unsafe {
                let part = MatRef::from_raw(start, shape.outputs, k, places as isize, 1);
                kernel.pack_a(part, packed.at(block_of(group, block)));
            }
        }
    });

    let patches = Patches { shape, spans: shape.spans() };
    let width = kernel.columns();
    let chunk = (PATCH_ELEMENTS / k_block / width).max(1) * width;
    let chunks = positions.div_ceil(chunk);
    let work = shape.work() + shape.images() * positions * places;
    kernel.for_each_task(work, shape.images() * chunks, |task| {
        let (image, first) = (task / chunks, task % chunks * chunk);
        let group = image % shape.groups;
        let part = first..positions.min(first + chunk);
        let from = input.at::<T>(image * shape.inputs * shape.area());
        let to = out.at::<T>(image * shape.outputs * positions + first);
        if let Some(bias) = bias {
            for channel in 0..shape.outputs {
                // SAFETY: the operands are locked, and the part of the output belongs to this task.
                unsafe {
                    let value = *bias.at::<T>(group * shape.outputs + channel);
                    let row = to.add(channel * positions);
                    (0..part.len()).for_each(|i| *row.add(i) = value);
                }
            }
        }
        let mut buffer =
            Buffer::<T>::new(PanelKernel::<T>::packed_len(part.len(), width, k_block))?;
        let buffer = buffer.as_mut_ptr();
        for block in 0..blocks {
            let first = block * k_block;
            let k = k_block.min(places - first);
            // SAFETY: the operands are locked, the buffer has room for the panels, and the part of the
            // output belongs to this task.
            unsafe {
                patches.pack_positions(from, part.clone(), first..first + k, width, buffer);
                kernel.multiply(
                    [shape.outputs, part.len(), k],
                    PanelKernel::packed(packed.at(block_of(group, block)), rows, k),
                    PanelKernel::packed(buffer, width, k),
                    block > 0 || bias.is_some(),
                    to,
                    positions,
                );
            }
        }
        Ok(())
    })
}

/// Adds `weightᵀ * grad_output` to the pixels.
fn backward_input<T: Float>(
    shape: &Shape,
    grad: Memory,
    weight: Memory,
    out: Memory,
) -> Result<()> {
    let (places, positions, area) = (shape.places(), shape.positions(), shape.area());
    // Only images and channels can be computed at the same time, because patches overlap.
    let parts = if shape.images() >= 16 { 1 } else { divup(16, shape.images()).min(shape.inputs) };
    let channels_per_part = divup(shape.inputs, parts);
    let parts = divup(shape.inputs, channels_per_part);
    let rows_per_part = channels_per_part * shape.kernel_area();
    let kernel = PanelKernel::<T>::new(rows_per_part, positions, shape.outputs);
    let (rows, columns, k_block) = (kernel.rows(), kernel.columns(), kernel.k_block());
    let is_direct = shape.is_pointwise();
    let chunk = (PATCH_ELEMENTS / rows_per_part / columns).max(1) * columns;
    let patches = Patches { shape, spans: shape.spans() };
    let work = shape.work() + shape.images() * positions * places;
    kernel.for_each_task(work, shape.images() * parts, |task| {
        let (image, first_channel) = (task / parts, task % parts * channels_per_part);
        let channels = channels_per_part.min(shape.inputs - first_channel);
        let first_place = first_channel * shape.kernel_area();
        let m = channels * shape.kernel_area();
        let from = grad.at::<T>(image * shape.outputs * positions);
        let weight = weight.at::<T>(image % shape.groups * shape.outputs * places + first_place);
        let to = out.at::<T>(image * shape.inputs * area);
        // SAFETY: the operands are locked, and these channels belong to this task.
        unsafe { to.add(first_channel * area).write_bytes(0, channels * area) };
        let mut buffer = Buffer::<T>::new(if is_direct { 0 } else { m * chunk })?;
        for first in (0..positions).step_by(chunk) {
            let n = chunk.min(positions - first);
            let (product, row) = if is_direct {
                (to.wrapping_add(first_channel * area + first), area)
            } else {
                (buffer.as_mut_ptr(), n)
            };
            for first_k in (0..shape.outputs).step_by(k_block) {
                // The rows of the transposed weight are neighbours, and so are the columns of the
                // gradient. So both are read in place.
                let a = Panels {
                    data: weight.wrapping_add(first_k * places).cast_const(),
                    k: places as isize,
                    panel: rows as isize,
                };
                let b = Panels {
                    data: from.wrapping_add(first_k * positions + first).cast_const(),
                    k: positions as isize,
                    panel: columns as isize,
                };
                let k = k_block.min(shape.outputs - first_k);
                // SAFETY: the operands are locked, and the product is either in the buffer or in the
                // channels of this task.
                unsafe { kernel.multiply([m, n, k], a, b, first_k > 0, product, row) };
            }
            if is_direct {
                continue;
            }
            for i in 0..m {
                for run in runs(first..first + n, shape.output[1]) {
                    // SAFETY: as above. The place is one of the channels of this task.
                    unsafe {
                        patches.add(to, first_place + i, run, product.add(i * n + run.offset))
                    };
                }
            }
        }
        Ok(())
    })
}

/// Neighbouring positions in a row of the output of an image. The gradient of the weight adds up the
/// products of all of them, so they are the values of `k`.
#[derive(Debug, Clone, Copy)]
struct Segment {
    image: usize,
    y: usize,
    x: usize,
    len: usize,
}

/// Adds up the products of the gradient and the patches.
struct WeightGradient<'a, T: 'static> {
    shape: &'a Shape,
    kernel: PanelKernel<T>,
    patches: Patches<'a>,
    grad: Memory,
    input: Memory,
    /// How many segments a row of the output has.
    pieces: usize,
}

impl<T: Float> WeightGradient<'_, T> {
    /// The most positions of a segment.
    fn piece(&self) -> usize {
        self.shape.output[1].div_ceil(self.pieces)
    }

    /// The segments of a group in all images.
    fn num_segments(&self) -> usize {
        self.shape.batch * self.shape.output[0] * self.pieces
    }

    fn segment(&self, group: usize, index: usize) -> Segment {
        let (row, piece) = (index / self.pieces, index % self.pieces);
        let (batch, y) = (row / self.shape.output[0], row % self.shape.output[0]);
        let x = (piece * self.piece()).min(self.shape.output[1]);
        let len = self.piece().min(self.shape.output[1] - x);
        Segment { image: batch * self.shape.groups + group, y, x, len }
    }

    /// Adds the products of some segments of a group to the rows `outputs` of its gradient, the first of
    /// which starts at `to`.
    ///
    /// # Safety
    /// The operands are locked, and nobody else uses these rows.
    unsafe fn add(
        &self,
        group: usize,
        segments: Range<usize>,
        outputs: Range<usize>,
        to: *mut T,
    ) -> Result<()> {
        let WeightGradient { shape, kernel, .. } = self;
        let (places, piece) = (shape.places(), self.piece());
        let per_block = (kernel.k_block() / piece).clamp(1, segments.len());
        let k = per_block * piece;
        let (a_width, b_width) = (kernel.rows(), kernel.columns());
        let a_len = PanelKernel::<T>::packed_len(outputs.len(), a_width, k);
        let b_len = PanelKernel::<T>::packed_len(b_width, b_width, k);
        // The last part is for pixels that are no neighbours in memory.
        let mut buffer = Buffer::<T>::new(a_len + b_len + b_width * piece)?;
        let a = buffer.as_mut_ptr();
        let (b, copies) = (a.wrapping_add(a_len), a.wrapping_add(a_len + b_len));
        let mut lines = [std::ptr::null(); MAX_LANES];
        for first in segments.clone().step_by(per_block) {
            let block = first..segments.end.min(first + per_block);
            let segments = || block.clone().map(|index| self.segment(group, index));
            let k = segments().map(|segment| segment.len).sum();
            for panel in (0..outputs.len()).step_by(a_width) {
                let lanes = a_width.min(outputs.len() - panel);
                let mut to = a.wrapping_add(PanelKernel::<T>::packed_len(panel, a_width, k));
                for Segment { image, y, x, len } in segments() {
                    let start = image * shape.outputs + outputs.start + panel;
                    for (lane, line) in lines[..lanes].iter_mut().enumerate() {
                        let row = (start + lane) * shape.output[0] + y;
                        *line = self.grad.at::<T>(row * shape.output[1] + x).cast_const();
                    }
                    // SAFETY: the gradient is locked, and the buffer has room for the panel.
                    unsafe { transpose_rows(&lines[..lanes], len, to, a_width) };
                    to = to.wrapping_add(len * a_width);
                }
            }
            for panel in (0..places).step_by(b_width) {
                let lanes = b_width.min(places - panel);
                let mut target = b;
                for segment in segments() {
                    for (lane, line) in lines[..lanes].iter_mut().enumerate() {
                        let copy = copies.wrapping_add(lane * piece);
                        // SAFETY: the input is locked, and the buffer has room for the copy.
                        *line = unsafe { self.line(segment, panel + lane, copy) };
                    }
                    // SAFETY: as above.
                    unsafe { transpose_rows(&lines[..lanes], segment.len, target, b_width) };
                    target = target.wrapping_add(segment.len * b_width);
                }
                // SAFETY: the panels are written, and the caller vouches for `to`.
                unsafe {
                    kernel.multiply(
                        [outputs.len(), lanes, k],
                        PanelKernel::packed(a, a_width, k),
                        PanelKernel::packed(b, b_width, k),
                        true,
                        to.add(panel),
                        places,
                    );
                }
            }
        }
        Ok(())
    }

    /// The pixels under a place of the kernel along a segment. They are copied if they are no neighbours,
    /// or if some lie outside of the image.
    ///
    /// # Safety
    /// The input is locked, and `copy` has room for the segment.
    #[inline(always)]
    unsafe fn line(&self, segment: Segment, place: usize, copy: *mut T) -> *const T {
        let (shape, Segment { image, y, x, len }) = (self.shape, segment);
        let image = self.input.at::<T>(image * shape.inputs * shape.area()).cast_const();
        let (channel, row, column) = shape.place(place);
        let span = self.patches.spans[column];
        let is_inside = span.start <= x && x + len <= span.end;
        if let (1, true, Some(row)) = (shape.stride[1], is_inside, shape.image_row(y, row)) {
            let place = (channel * shape.image[0] + row) * shape.image[1] + span.column;
            return image.wrapping_add(place + x - span.start);
        }
        // SAFETY: passed on.
        unsafe { self.patches.read(image, place, Run { y, x, len, offset: 0 }, copy) };
        copy
    }
}

/// The most lanes of a panel of any kernel.
const MAX_LANES: usize = 64;

/// `Σ grad_output * patchesᵀ`
fn backward_weight<T: Float>(
    shape: &Shape,
    grad: Memory,
    input: Memory,
    out: Memory,
) -> Result<()> {
    /// So many threads can work on a group at the same time. The parts do not depend on the number of
    /// threads, so that the sums do not either.
    const PARTS: usize = 16;
    let places = shape.places();
    let kernel = PanelKernel::<T>::new(shape.outputs, places, shape.batch * shape.positions());
    assert!(kernel.rows() <= MAX_LANES && kernel.columns() <= MAX_LANES);
    let len = shape.groups * shape.outputs * places;
    let of_group = shape.outputs * places;
    let work = shape.work() + shape.images() * shape.positions() * places;
    let patches = Patches { shape, spans: shape.spans() };
    let pieces = shape.output[1].div_ceil(kernel.k_block());
    let gradient = WeightGradient { shape, kernel, patches, grad, input, pieces };
    let segments = gradient.num_segments();

    // Either every part has its segments and a sum of its own, or its channels of the output.
    // The first way packs everything once, and needs memory, which should not be much more than what the
    // operands have.
    let activations =
        shape.images() * (shape.outputs * shape.positions()).max(shape.inputs * shape.area());
    if shape.groups < PARTS && segments >= PARTS && PARTS * len <= activations.max(1 << 20) {
        let mut sums = Buffer::<T>::new(PARTS * len)?;
        let sums = Memory(SharedPtr::new(sums.as_mut_ptr().cast()));
        gradient.kernel.for_each_task(work, PARTS, |part| {
            let sum = sums.at::<T>(part * len);
            // SAFETY: the sum has `len` elements and belongs to this part.
            unsafe { sum.write_bytes(0, len) };
            let own = part * segments / PARTS..(part + 1) * segments / PARTS;
            (0..shape.groups).try_for_each(|group| {
                let to = sum.wrapping_add(group * of_group);
                // SAFETY: as above, and the operands are locked.
                unsafe { gradient.add(group, own.clone(), 0..shape.outputs, to) }
            })
        })?;
        parallel_for(0..len, divup(1 << 15, PARTS), |range| {
            const BLOCK: usize = 512;
            for first in range.clone().step_by(BLOCK) {
                let block = first..range.end.min(first + BLOCK);
                // SAFETY: the output is locked, and this range of it belongs to this thread.
                unsafe {
                    copy_short(sums.at::<T>(first), out.at(first), block.len());
                    for part in 1..PARTS {
                        for i in block.clone() {
                            *out.at::<T>(i) += *sums.at::<T>(part * len + i);
                        }
                    }
                }
            }
        });
        return Ok(());
    }
    let panels = shape.outputs.div_ceil(gradient.kernel.rows());
    let parts = divup(PARTS, shape.groups).min(panels);
    let outputs_per_part = panels.div_ceil(parts) * gradient.kernel.rows();
    let parts = shape.outputs.div_ceil(outputs_per_part);
    gradient.kernel.for_each_task(work, shape.groups * parts, |task| {
        let (group, first) = (task / parts, task % parts * outputs_per_part);
        let outputs = first..shape.outputs.min(first + outputs_per_part);
        let to = out.at::<T>(group * of_group + first * places);
        // SAFETY: the operands are locked, and these rows of the output belong to this task.
        unsafe {
            to.write_bytes(0, outputs.len() * places);
            gradient.add(group, 0..segments, outputs, to)
        }
    })
}

/// The gradient of the bias: the sum of each channel of `grad_output`, computed in `f64`.
fn backward_bias<T: Float + Real>(shape: &Shape, grad: Memory, out: Memory) {
    let (channels, positions) = (shape.groups * shape.outputs, shape.positions());
    let grain = divup(1 << 15, shape.batch * positions);
    parallel_for(0..channels, grain, |range| {
        for channel in range {
            let mut sum = 0f64;
            for image in 0..shape.batch {
                let start = grad.at::<T>((image * channels + channel) * positions);
                // SAFETY: the gradient is locked and has these elements.
                let row = unsafe { std::slice::from_raw_parts(start, positions) };
                sum += sum_f64(row);
            }
            // SAFETY: the output is locked, and this element belongs to this thread.
            unsafe { *out.at::<T>(channel) = T::from_f64(sum) };
        }
    });
}

/// Several sums at the same time are as fast as one.
fn sum_f64<T: Real>(values: &[T]) -> f64 {
    const LANES: usize = 16;
    let (chunks, rest) = values.as_chunks::<LANES>();
    let mut sums = [0f64; LANES];
    for chunk in chunks {
        sums.iter_mut().zip(chunk).for_each(|(sum, value)| *sum += value.to_f64());
    }
    sums.iter().sum::<f64>() + rest.iter().map(|value| value.to_f64()).sum::<f64>()
}

pub fn convolution_kernel(
    params: &Conv2dParams,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    let shape = Shape::new(params, input, weight, out);
    let operands = [(out, Access::Write), (input, Access::Read), (weight, Access::Read)];
    let operands =
        KernelOperands::new(operands.into_iter().chain(bias.map(|bias| (bias, Access::Read))));
    let locked = operands.lock()?;
    let [out, input, weight] = [0, 1, 2].map(|arg| Memory(locked.ptr(arg)));
    let bias = bias.map(|_| Memory(locked.ptr(3)));
    at_dispatch_floating_types!(operands.meta(0).dtype(), "convolution", T => {
        if depthwise::suits(&shape) {
            depthwise::forward::<T>(&shape, input.0, weight.0, bias.map(|bias| bias.0), out.0);
            return Ok(());
        }
        forward::<T>(&shape, input, weight, bias, out)
    })
}

pub fn convolution_backward_kernel(
    params: &Conv2dParams,
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    grads: &ConvolutionGrads,
) -> Result<()> {
    let shape = Shape::new(params, input, weight, grad_output);
    let mut operands =
        vec![(grad_output, Access::Read), (input, Access::Read), (weight, Access::Read)];
    let outputs = [grads.input, grads.weight, grads.bias];
    operands.extend(outputs.into_iter().flatten().map(|grad| (grad, Access::Write)));
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let [grad_output, input, weight] = [0, 1, 2].map(|arg| Memory(locked.ptr(arg)));
    let mut next = 3..;
    let mut output = |grad: Option<&Tensor>| {
        grad.map(|_| Memory(locked.ptr(next.next().expect("the range has no end"))))
    };
    let (to_input, to_weight, to_bias) =
        (output(grads.input), output(grads.weight), output(grads.bias));
    at_dispatch_floating_types!(operands.meta(0).dtype(), "convolution_backward", T => {
        let is_depthwise = depthwise::suits(&shape);
        if let Some(out) = to_input {
            if is_depthwise {
                depthwise::backward_input::<T>(&shape, grad_output.0, weight.0, out.0);
            } else {
                backward_input::<T>(&shape, grad_output, weight, out)?;
            }
        }
        if let Some(out) = to_weight {
            if is_depthwise {
                depthwise::backward_weight::<T>(&shape, grad_output.0, input.0, out.0);
            } else {
                backward_weight::<T>(&shape, grad_output, input, out)?;
            }
        }
        if let Some(out) = to_bias {
            backward_bias::<T>(&shape, grad_output, out);
        }
        Ok(())
    })
}
