// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported   aten/src/ATen/native/ConvolutionMM2d.cpp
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
use super::cpu::transpose::transpose_rows;
use super::cpu::vec::functional::{inlined, map};
use super::cpu::vec::{Isa, Kernel, with_isa};
use crate::engine::{divup, parallel_for};
use crate::gemm::driver::Buffer;
use crate::gemm::panels::{PanelKernel, Panels};
use crate::gemm::{Float, MatRef};
use crate::native::cpu::vec::Real;
use std::ops::Range;
use torch2rust_aten::native::convolution::{Conv2dParams, ConvolutionGrads};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_opmath};
use torch2rust_c10::{Access, Result, SharedPtr};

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

    fn is_padded(&self) -> bool {
        self.padding != [0, 0]
    }

    /// The rows of the padded image under some rows of the output, which are at least one.
    fn rows_under(&self, rows: &Range<usize>) -> Range<usize> {
        let last = (rows.end - 1) * self.stride[0] + (self.kernel[0] - 1) * self.dilation[0];
        rows.start * self.stride[0]..last + 1
    }

    /// Whether a patch is a single pixel, so that the patches are the image itself.
    fn is_pointwise(&self) -> bool {
        self.kernel == [1, 1] && self.stride == [1, 1] && self.padding == [0, 0]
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
        if !len.is_multiple_of(BLOCK) {
            copy(len - BLOCK);
        }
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

/// Where the pixels of the patches lie in the channels of a group of an image.
///
/// With padding, these are not the channels themselves but a copy of some of their rows with the zeros
/// around them, so that every patch lies inside.
struct Patches<'a> {
    shape: &'a Shape,
    /// The elements from the first pixel of a patch to that of each place.
    offsets: Vec<usize>,
    /// The elements from a row to the next, and from a channel to the next.
    row: usize,
    channel: usize,
}

impl<'a> Patches<'a> {
    /// For patches at up to `rows` rows of the output at a time.
    fn new(shape: &'a Shape, rows: usize) -> Patches<'a> {
        let row = shape.image[1] + 2 * shape.padding[1];
        let channel =
            if shape.is_padded() { shape.rows_under(&(0..rows)).len() * row } else { shape.area() };
        let [height, width] = shape.kernel;
        let offset = |place: usize| {
            let (rest, x) = (place / width, place % width);
            let (c, y) = (rest / height, rest % height);
            c * channel + y * shape.dilation[0] * row + x * shape.dilation[1]
        };
        Patches { shape, offsets: (0..shape.places()).map(offset).collect(), row, channel }
    }

    /// The elements of the copy.
    fn copy_len(&self) -> usize {
        if self.shape.is_padded() { self.shape.inputs * self.channel } else { 0 }
    }

    /// The elements from the first pixel of a patch to that of the patch at another position. `y` and `x`
    /// say how far apart these are.
    fn distance(&self, y: usize, x: usize) -> usize {
        y * self.shape.stride[0] * self.row + x * self.shape.stride[1]
    }

    /// The first pixel of the first patch at some rows of the output.
    ///
    /// # Safety
    /// `image` is the first channel of a group of an image, and `copy` has room for
    /// [`Patches::copy_len`] elements, which nobody else uses.
    unsafe fn load<T: Float>(
        &self,
        image: *const T,
        rows: &Range<usize>,
        copy: *mut T,
    ) -> *const T {
        let shape = self.shape;
        if !shape.is_padded() {
            return image.wrapping_add(self.distance(rows.start, 0));
        }
        let ([above, left], width) = (shape.padding, shape.image[1]);
        for channel in 0..shape.inputs {
            let from = image.wrapping_add(channel * shape.area());
            for (i, row) in shape.rows_under(rows).enumerate() {
                // SAFETY: the row lies in the copy, and its middle in the image unless it is padding.
                unsafe {
                    let to = copy.add(channel * self.channel + i * self.row);
                    if (above..above + shape.image[0]).contains(&row) {
                        to.write_bytes(0, left);
                        let from = from.add((row - above) * width);
                        std::ptr::copy_nonoverlapping(from, to.add(left), width);
                        to.add(left + width).write_bytes(0, left);
                    } else {
                        to.write_bytes(0, self.row);
                    }
                }
            }
        }
        copy
    }

    /// Writes some channels of a copy, which begins with the first row, to the image. The last rows of
    /// the image may be in no patch and then get zeros.
    ///
    /// # Safety
    /// As for [`Patches::load`]. Nobody else uses these channels of the image.
    unsafe fn store<T: Float>(&self, copy: *const T, channels: Range<usize>, image: *mut T) {
        let ([above, left], [height, width]) = (self.shape.padding, self.shape.image);
        for channel in channels {
            let from = copy.wrapping_add(channel * self.channel + above * self.row + left);
            let to = image.wrapping_add(channel * self.shape.area());
            for y in 0..height {
                let to = to.wrapping_add(y * width);
                // SAFETY: the row lies in the image, and in the copy if that has so many rows.
                unsafe {
                    if (above + y + 1) * self.row <= self.channel {
                        std::ptr::copy_nonoverlapping(from.add(y * self.row), to, width);
                    } else {
                        to.write_bytes(0, width);
                    }
                }
            }
        }
    }
}

/// Whether [`PackPositions`] writes a whole value of `k` before the next one. Otherwise it writes all values
/// of `k` for the positions in a row of the output, and then goes to the next row. The first way made a
/// convolution 4 to 9 % faster on an M4 Pro, whose matrix unit reads what the core has just written, and 5 to
/// 10 % slower on a Xeon 6973P.
const IS_BY_PLACE: bool = cfg!(target_arch = "aarch64");

/// Writes patches as panels with a lane for each position.
struct PackPositions<'a, T> {
    patches: &'a Patches<'a>,
    /// The patch at the position 0.
    first: *const T,
    positions: Range<usize>,
    /// The values of `k`.
    places: Range<usize>,
    /// The lanes of a panel.
    width: usize,
    to: *mut T,
}

impl<T: Float> Kernel for PackPositions<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let PackPositions { patches, first, positions, places, width, mut to } = self;
        let stride = patches.shape.stride[1];
        let offsets = &patches.offsets[places];
        let mut starts = Vec::new();
        for start in positions.clone().step_by(width) {
            let lanes = start..positions.end.min(start + width);
            if IS_BY_PLACE && stride == 1 {
                starts.clear();
                starts.extend(
                    runs(lanes, patches.shape.output[1])
                        .map(|run| (first.wrapping_add(patches.distance(run.y, run.x)), run)),
                );
                for (k, offset) in offsets.iter().enumerate() {
                    for (from, run) in &starts {
                        // SAFETY: as below.
                        unsafe {
                            copy_short(from.add(*offset), to.add(k * width + run.offset), run.len);
                        }
                    }
                }
                to = to.wrapping_add(PanelKernel::<T>::packed_len(width, width, offsets.len()));
                continue;
            }
            for run in runs(lanes, patches.shape.output[1]) {
                let from = first.wrapping_add(patches.distance(run.y, run.x));
                let to = to.wrapping_add(run.offset);
                // SAFETY: `forward` vouches for the patches and for the room of the panels, of which each
                // value of `k` has `width` elements.
                unsafe {
                    if stride == 1 && run.len == 16 {
                        // The usual length with AVX2.
                        for (k, offset) in offsets.iter().enumerate() {
                            copy_short(from.add(*offset), to.add(k * width), 16);
                        }
                    } else if stride == 1 {
                        for (k, offset) in offsets.iter().enumerate() {
                            copy_short(from.add(*offset), to.add(k * width), run.len);
                        }
                    } else {
                        for (k, offset) in offsets.iter().enumerate() {
                            let (from, to) = (from.add(*offset), to.add(k * width));
                            (0..run.len).for_each(|i| *to.add(i) = *from.add(i * stride));
                        }
                    }
                }
            }
            to = to.wrapping_add(PanelKernel::<T>::packed_len(width, width, offsets.len()));
        }
    }
}

/// Adds rows of numbers, one for each place, to the pixels of the patches.
struct AddPatches<'a, T> {
    dtype: torch2rust_c10::ScalarType,
    patches: &'a Patches<'a>,
    /// The patch at the position 0.
    first: *mut T,
    positions: Range<usize>,
    places: Range<usize>,
    /// The rows have a number for each of the positions and follow each other.
    from: *const T,
}

impl<T: Float + Real> Kernel for AddPatches<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let AddPatches { dtype, patches, first, positions, places, from } = self;
        let stride = patches.shape.stride[1];
        let runs: Vec<Run> = runs(positions.clone(), patches.shape.output[1]).collect();
        for (i, offset) in patches.offsets[places].iter().enumerate() {
            let from = from.wrapping_add(i * positions.len());
            for run in &runs {
                let to = first.wrapping_add(patches.distance(run.y, run.x) + offset);
                let from = from.wrapping_add(run.offset);
                // SAFETY: `backward_input` vouches for the patches and the rows.
                unsafe {
                    if dtype.is_reduced_floating_type() {
                        // The original writes the product to fgrad_input, then
                        // Unfold2d adds each overlapping patch in storage precision.
                        use super::cpu::opmath::round;
                        for i in 0..run.len {
                            let dst = to.add(i * stride);
                            *dst = round(*dst + round(*from.add(i), dtype), dtype);
                        }
                    } else if stride == 1 {
                        let both = [to.cast_const(), from];
                        map(to, both, run.len, inlined!(|[a, b]: [T::Vec<I>; 2]| a + b));
                    } else {
                        (0..run.len).for_each(|i| *to.add(i * stride) += *from.add(i));
                    }
                }
            }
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

/// Elements of the weight that are worth a thread when it is packed.
const WEIGHT_ELEMENTS: usize = 128 << 10;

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
    let k_block = places.div_ceil(places.div_ceil(kernel.k_block()));
    // The weight of each group, packed for each block of `k`.
    let rows_of_panel = kernel.rows();
    let packed_len = PanelKernel::<T>::packed_len(shape.outputs, rows_of_panel, k_block);
    let blocks = places.div_ceil(k_block);
    let mut packed = Buffer::<T>::new(shape.groups * blocks * packed_len)?;
    let packed = Memory(SharedPtr::new(packed.as_mut_ptr().cast()));
    let block_of = |group: usize, block: usize| (group * blocks + block) * packed_len;
    let elements = shape.groups * shape.outputs * places;
    parallel_for(0..shape.groups, divup(WEIGHT_ELEMENTS, elements / shape.groups), |groups| {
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

    let width = kernel.columns();
    let chunk = (kernel.packed_elements() / k_block / width).max(1) * width;
    let work = shape.work() + shape.images() * positions * places;
    // A task is some rows of an output. If there are few images, each has several.
    let [height, row] = shape.output;
    let bands = divup(4 * kernel.threads(work), shape.images());
    let band = height.div_ceil(bands).max(divup(4 * width, row)).min(height);
    let bands = height.div_ceil(band);
    let patches = Patches::new(shape, band);
    let is_direct = shape.is_pointwise() && !kernel.is_far(shape.area(), k_block);
    kernel.for_each_task(work, shape.images() * bands, |task| {
        let (image, first_row) = (task / bands, task % bands * band);
        let group = image % shape.groups;
        let rows = first_row..height.min(first_row + band);
        let from = input.at::<T>(image * shape.inputs * shape.area());
        let to = out.at::<T>(image * shape.outputs * positions + first_row * row);
        let lanes = if is_direct { 0 } else { chunk.min(band * row) };
        let packed_len = PanelKernel::<T>::packed_len(lanes, width, k_block);
        let mut buffer = Buffer::<T>::new(packed_len + patches.copy_len())?;
        let buffer = buffer.as_mut_ptr();
        // SAFETY: the operands are locked, and the buffer has room for the copy.
        let patch = unsafe { patches.load(from, &rows, buffer.add(packed_len)) };
        for first in (0..rows.len() * row).step_by(chunk) {
            let part = first..(rows.len() * row).min(first + chunk);
            let to = to.wrapping_add(first);
            if let Some(bias) = bias {
                for channel in 0..shape.outputs {
                    // SAFETY: the operands are locked, and the part of the output belongs to this task.
                    unsafe {
                        let value = *bias.at::<T>(group * shape.outputs + channel);
                        std::slice::from_raw_parts_mut(to.add(channel * positions), part.len())
                            .fill(value);
                    }
                }
            }
            for block in 0..blocks {
                let start = block * k_block;
                let k = k_block.min(places - start);
                let b = if is_direct {
                    // The patches are the channels, whose pixels are neighbours.
                    let data = patch.wrapping_add(start * shape.area() + first);
                    Panels { data, k: shape.area() as isize, panel: width as isize }
                } else {
                    with_isa(PackPositions {
                        patches: &patches,
                        first: patch,
                        positions: part.clone(),
                        places: start..start + k,
                        width,
                        to: buffer,
                    });
                    PanelKernel::packed(buffer, width, k)
                };
                // SAFETY: the panels are written, and the part of the output belongs to this task.
                unsafe {
                    kernel.multiply(
                        [shape.outputs, part.len(), k],
                        PanelKernel::packed(packed.at(block_of(group, block)), rows_of_panel, k),
                        b,
                        block > 0 || bias.is_some(),
                        to,
                        positions,
                    );
                }
            }
        }
        Ok(())
    })
}

/// Adds `weightᵀ * grad_output` to the pixels.
fn backward_input<T: Float + Real>(
    dtype: torch2rust_c10::ScalarType,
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
    let k_block = shape.outputs.div_ceil(shape.outputs.div_ceil(k_block));
    let is_direct = shape.is_pointwise();
    let is_grad_far = kernel.is_far(positions, k_block);
    let chunk = (kernel.packed_elements() / rows_per_part / columns).max(1) * columns;
    let patches = Patches::new(shape, shape.output[0]);
    let work = shape.work() + shape.images() * positions * places;
    kernel.for_each_task(work, shape.images() * parts, |task| {
        let (image, first_channel) = (task / parts, task % parts * channels_per_part);
        let channels = first_channel..shape.inputs.min(first_channel + channels_per_part);
        let first_place = first_channel * shape.kernel_area();
        let m = channels.len() * shape.kernel_area();
        let from = grad.at::<T>(image * shape.outputs * positions);
        let weight = weight.at::<T>(image % shape.groups * shape.outputs * places + first_place);
        let to = out.at::<T>(image * shape.inputs * area);
        let product_len = if is_direct { 0 } else { m * chunk.min(positions) };
        // The sums with the padding around them. They have all channels, so that the places of the
        // patches are those that `forward` uses.
        let lanes = if is_grad_far { chunk.min(positions) } else { 0 };
        let grad_len = PanelKernel::<T>::packed_len(lanes, columns, k_block);
        let mut buffer = Buffer::<T>::new(product_len + patches.copy_len() + grad_len)?;
        let buffer = buffer.as_mut_ptr();
        let packed_grad = buffer.wrapping_add(product_len + patches.copy_len());
        let sums = if shape.is_padded() { buffer.wrapping_add(product_len) } else { to };
        // SAFETY: the operands are locked, and these channels belong to this task.
        unsafe {
            let own = sums.add(first_channel * patches.channel);
            own.write_bytes(0, channels.len() * patches.channel);
        }
        for first in (0..positions).step_by(chunk) {
            let n = chunk.min(positions - first);
            let (product, row) = if is_direct {
                (to.wrapping_add(first_channel * area + first), area)
            } else {
                (buffer, n)
            };
            for first_k in (0..shape.outputs).step_by(k_block) {
                // The rows of the transposed weight are neighbours, and so are the columns of the
                // gradient. So both can be read in place.
                let a = Panels {
                    data: weight.wrapping_add(first_k * places).cast_const(),
                    k: places as isize,
                    panel: rows as isize,
                };
                let k = k_block.min(shape.outputs - first_k);
                let own = from.wrapping_add(first_k * positions + first).cast_const();
                let b = if is_grad_far {
                    // SAFETY: the gradient is locked, and the buffer has room for the panels.
                    unsafe {
                        let own = MatRef::from_raw(own, k, n, positions as isize, 1);
                        kernel.pack_b(own, packed_grad);
                    }
                    PanelKernel::packed(packed_grad, columns, k)
                } else {
                    Panels { data: own, k: positions as isize, panel: columns as isize }
                };
                // SAFETY: the operands are locked, and the product is either in the buffer or in the
                // channels of this task.
                unsafe { kernel.multiply([m, n, k], a, b, first_k > 0, product, row) };
            }
            if !is_direct {
                with_isa(AddPatches {
                    dtype,
                    patches: &patches,
                    first: sums,
                    positions: first..first + n,
                    places: first_place..first_place + m,
                    from: product,
                });
            }
        }
        if shape.is_padded() {
            // SAFETY: as above.
            unsafe { patches.store(sums, channels, to) };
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
    /// How many segments are added up at a time.
    per_block: usize,
}

impl<T: Float> WeightGradient<'_, T> {
    /// The most positions of a segment.
    fn piece(&self) -> usize {
        self.shape.output[1].div_ceil(self.pieces)
    }

    /// The most images to which the segments of a block belong.
    fn images_per_block(&self) -> usize {
        let rows = (self.per_block - 1).div_ceil(self.pieces) + 1;
        (rows - 1).div_ceil(self.shape.output[0]) + 1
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
        let WeightGradient { shape, kernel, patches, .. } = self;
        let (places, piece) = (shape.places(), self.piece());
        let per_block = self.per_block.min(segments.len());
        let k = per_block * piece;
        let (a_width, b_width) = (kernel.rows(), kernel.columns());
        let a_len = PanelKernel::<T>::packed_len(outputs.len(), a_width, k);
        let b_len = PanelKernel::<T>::packed_len(b_width, b_width, k);
        // The third part is for pixels that are no neighbours in memory, and the last one for the rows
        // of the images of a block with their padding.
        let lines_len = b_width * piece;
        let copies_len = self.images_per_block() * patches.copy_len();
        let mut buffer = Buffer::<T>::new(a_len + b_len + lines_len + copies_len)?;
        let a = buffer.as_mut_ptr();
        let (b, gathered) = (a.wrapping_add(a_len), a.wrapping_add(a_len + b_len));
        let copies = gathered.wrapping_add(lines_len);
        let mut lines = [std::ptr::null(); MAX_LANES];
        let mut block = Vec::with_capacity(per_block);
        let mut patch = Vec::with_capacity(per_block);
        for first in segments.clone().step_by(per_block) {
            let indices = first..segments.end.min(first + per_block);
            block.clear();
            block.extend(indices.map(|index| self.segment(group, index)));
            let k = block.iter().map(|segment| segment.len).sum();
            // The first pixel of the first patch of each segment.
            patch.clear();
            for (i, own) in block.chunk_by(|a, b| a.image == b.image).enumerate() {
                let image = self.input.at::<T>(own[0].image * shape.inputs * shape.area());
                let rows = own[0].y..own[own.len() - 1].y + 1;
                let copy = copies.wrapping_add(i * patches.copy_len());
                // SAFETY: the input is locked, and the buffer has room for a copy of each image.
                let start = unsafe { patches.load(image, &rows, copy) };
                let of = |segment: &Segment| {
                    start.wrapping_add(patches.distance(segment.y - rows.start, segment.x))
                };
                patch.extend(own.iter().map(of));
            }
            for panel in (0..outputs.len()).step_by(a_width) {
                let lanes = a_width.min(outputs.len() - panel);
                let mut to = a.wrapping_add(PanelKernel::<T>::packed_len(panel, a_width, k));
                for &Segment { image, y, x, len } in &block {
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
                let offsets = &patches.offsets[panel..panel + lanes];
                for (Segment { len, .. }, patch) in block.iter().zip(&patch) {
                    for (lane, (line, offset)) in lines.iter_mut().zip(offsets).enumerate() {
                        *line = patch.wrapping_add(*offset);
                        let stride = shape.stride[1];
                        if stride != 1 {
                            let own = gathered.wrapping_add(lane * piece);
                            // SAFETY: the pixels belong to the patches, and the buffer has room for them.
                            (0..*len).for_each(|x| unsafe { *own.add(x) = *line.add(x * stride) });
                            *line = own;
                        }
                    }
                    // SAFETY: as above.
                    unsafe { transpose_rows(&lines[..lanes], *len, target, b_width) };
                    target = target.wrapping_add(len * b_width);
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
}

/// The most lanes of a panel of any kernel.
const MAX_LANES: usize = 64;

/// `Σ grad_output * patchesᵀ`
fn backward_weight<T: Float + Real>(
    dtype: torch2rust_c10::ScalarType,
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
    let pieces = shape.output[1].div_ceil(kernel.k_block());
    let per_block = (kernel.k_block() / shape.output[1].div_ceil(pieces)).max(1);
    // So many rows can belong to a block of segments that follow each other.
    let rows = ((per_block - 1).div_ceil(pieces) + 1).min(shape.output[0]);
    let patches = Patches::new(shape, rows);
    let gradient = WeightGradient { shape, kernel, patches, grad, input, pieces, per_block };
    let segments = gradient.num_segments();

    // Either every part has its segments and a sum of its own, or its channels of the output.
    // The first way packs everything once, and needs memory, which should not be much more than what the
    // operands have.
    let activations =
        shape.images() * (shape.outputs * shape.positions()).max(shape.inputs * shape.area());
    if !dtype.is_reduced_floating_type()
        && shape.groups < PARTS
        && segments >= PARTS
        && PARTS * len <= activations.max(1 << 20)
    {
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
            if dtype.is_reduced_floating_type() {
                // slow_conv2d_backward_weight_frame writes the running
                // gradient once per image, with beta=1.
                let per_image = shape.output[0] * pieces;
                for image in 0..shape.batch {
                    let first = image * per_image;
                    gradient.add(group, first..first + per_image, outputs.clone(), to)?;
                    for i in 0..outputs.len() * places {
                        *to.add(i) = super::cpu::opmath::round(*to.add(i), dtype);
                    }
                }
                Ok(())
            } else {
                gradient.add(group, 0..segments, outputs, to)
            }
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
                sum += with_isa(WideSum(row));
            }
            // SAFETY: the output is locked, and this element belongs to this thread.
            unsafe { *out.at::<T>(channel) = T::from_f64(sum) };
        }
    });
}

/// The sum of all numbers. Several sums at the same time are as fast as one.
struct WideSum<'a, T>(&'a [T]);

impl<T: Real> Kernel for WideSum<'_, T> {
    type Output = f64;

    #[inline(always)]
    fn run<I: Isa>(self) -> f64 {
        const LANES: usize = 16;
        let (chunks, rest) = self.0.as_chunks::<LANES>();
        let mut sums = [0f64; LANES];
        for chunk in chunks {
            for (sum, value) in sums.iter_mut().zip(chunk) {
                *sum += value.to_f64();
            }
        }
        sums.iter().sum::<f64>() + rest.iter().map(|value| value.to_f64()).sum::<f64>()
    }
}

/// Visits the contributions to each output in channel and kernel order.
/// The integer kernels use wrapping arithmetic in both directions.
fn integer_products(shape: &Shape, mut visit: impl FnMut(usize, usize, usize)) {
    let [height, width] = shape.image;
    for image in 0..shape.images() {
        for channel in 0..shape.outputs {
            let filter = (image % shape.groups) * shape.outputs + channel;
            for pos in 0..shape.positions() {
                let row = pos / shape.output[1] * shape.stride[0];
                let col = pos % shape.output[1] * shape.stride[1];
                let out = (image * shape.outputs + channel) * shape.positions() + pos;
                for c in 0..shape.inputs {
                    for ky in 0..shape.kernel[0] {
                        let y = (row + ky * shape.dilation[0]).wrapping_sub(shape.padding[0]);
                        if y >= height { continue; }
                        for kx in 0..shape.kernel[1] {
                            let x = (col + kx * shape.dilation[1]).wrapping_sub(shape.padding[1]);
                            if x >= width { continue; }
                            let input = (image * shape.inputs + c) * shape.area() + y * width + x;
                            let weight = (filter * shape.inputs + c) * shape.kernel_area()
                                + ky * shape.kernel[1] + kx;
                            visit(out, input, weight);
                        }
                    }
                }
            }
        }
    }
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
    let dtype = input.dtype();
    if !dtype.is_floating_type() {
        if shape.dilation != [1, 1] && dtype != torch2rust_c10::ScalarType::Long {
            return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented("slow_conv_dilated<>",dtype));
        }
        return torch2rust_aten::at_dispatch_integral_types!(dtype, "slow_conv2d_cpu", T => {
            let mut locked = operands.lock()?;
            let x = locked.slice::<T>(1)?;
            let w = locked.slice::<T>(2)?;
            let b = bias.map(|_| locked.slice::<T>(3)).transpose()?;
            let mut result = vec![T::default(); shape.images() * shape.outputs * shape.positions()];
            if let Some(b) = b {
                for (i, value) in result.iter_mut().enumerate() {
                    *value = b[i / shape.positions() % b.len()];
                }
            }
            integer_products(&shape, |i,j,k| result[i] = result[i].wrapping_add(x[j].wrapping_mul(w[k])));
            locked.slice_mut::<T>(0)?.copy_from_slice(&result);
            Ok(())
        });
    }
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let [out, input, weight] = [0, 1, 2].map(|arg| Memory(locked.ptr(arg)));
    let bias = bias.map(|_| Memory(locked.ptr(3)));
    at_dispatch_opmath!(operands.meta(0).dtype(), "convolution", T => {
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
    if input.dtype() == torch2rust_c10::ScalarType::Long && shape.dilation != [1, 1] {
        let mut locked = operands.lock()?;
        let grad = locked.slice::<i64>(0)?;
        let x = locked.slice::<i64>(1)?;
        let w = locked.slice::<i64>(2)?;
        let mut dx = grads.input.map(|_| vec![0i64; x.len()]);
        let mut dw = grads.weight.map(|_| vec![0i64; w.len()]);
        integer_products(&shape, |i,j,k| {
            if let Some(dx) = &mut dx { dx[j] = dx[j].wrapping_add(grad[i].wrapping_mul(w[k])); }
            if let Some(dw) = &mut dw { dw[k] = dw[k].wrapping_add(grad[i].wrapping_mul(x[j])); }
        });
        let db = grads.bias.map(|_| {
            let mut db = vec![0i64; shape.groups * shape.outputs];
            for (i, &v) in grad.iter().enumerate() {
                let channel = i / shape.positions() % db.len();
                db[channel] = db[channel].wrapping_add(v);
            }
            db
        });
        for (index, values) in [dx,dw,db].into_iter().flatten().enumerate() {
            locked.slice_mut::<i64>(3+index)?.copy_from_slice(&values);
        }
        return Ok(());
    }
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let [grad_output, input, weight] = [0, 1, 2].map(|arg| Memory(locked.ptr(arg)));
    let mut next = 3..;
    let mut output = |grad: Option<&Tensor>| {
        grad.map(|_| Memory(locked.ptr(next.next().expect("the range has no end"))))
    };
    let (to_input, to_weight, to_bias) =
        (output(grads.input), output(grads.weight), output(grads.bias));
    at_dispatch_opmath!(operands.meta(0).dtype(), "convolution_backward", T => {
        let is_depthwise = !operands.meta(0).dtype().is_reduced_floating_type() && depthwise::suits(&shape);
        if let Some(out) = to_input {
            if is_depthwise {
                depthwise::backward_input::<T>(&shape, grad_output.0, weight.0, out.0);
            } else {
                backward_input::<T>(operands.meta(0).dtype(), &shape, grad_output, weight, out)?;
            }
        }
        if let Some(out) = to_weight {
            if is_depthwise {
                depthwise::backward_weight::<T>(&shape, grad_output.0, input.0, out.0);
            } else {
                backward_weight::<T>(operands.meta(0).dtype(), &shape, grad_output, input, out)?;
            }
        }
        if let Some(out) = to_bias {
            backward_bias::<T>(&shape, grad_output, out);
        }
        Ok(())
    })
}
