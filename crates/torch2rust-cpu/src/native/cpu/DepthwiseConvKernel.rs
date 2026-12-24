// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cpu/DepthwiseConvKernel.cpp
//   replaced aten/src/ATen/native/cpu/DepthwiseConvKernel.h

//! Convolutions in which each channel of the output depends on a single one of the input.
//!
//! A patch has so few pixels that a product of matrices would mostly copy. Here every row of the output is
//! the weighted sum of some rows of the input, for as many neighbours at a time as fit into vectors.
//!
//! The original has a kernel for 3x3 with the Winograd method, only without gradients. Otherwise it
//! computes each channel with a call of its own.

use super::vec::functional::{inlined, map, reduce_all};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::{divup, parallel_for};
use crate::native::convolution_mm2d::Shape;
use torch2rust_c10::SharedPtr;

/// The multiplications that are worth a thread.
const GRAIN: usize = 1 << 16;

/// Whether these kernels are faster than a product of matrices.
pub(crate) fn suits(shape: &Shape) -> bool {
    shape.inputs == 1 && shape.outputs <= 4
}

/// A channel of an image with zeros around it, so that every patch lies inside.
struct Plane<T> {
    /// Empty if the channel needs no zeros.
    copy: Vec<T>,
    padding: [usize; 2],
    image: [usize; 2],
    width: usize,
}

impl<T: Real> Plane<T> {
    fn new(shape: &Shape) -> Plane<T> {
        let [height, width] = [0, 1].map(|dim| shape.image[dim] + 2 * shape.padding[dim]);
        let len = if shape.padding == [0, 0] { 0 } else { height * width };
        Plane { copy: vec![T::ZERO; len], padding: shape.padding, image: shape.image, width }
    }

    /// The rows of the image with the same rows in the copy.
    fn rows(&self) -> impl Iterator<Item = (usize, usize)> + use<T> {
        let (image, padding, width) = (self.image, self.padding, self.width);
        (0..image[0]).map(move |y| (y * image[1], (y + padding[0]) * width + padding[1]))
    }

    /// The channel at `from` with the zeros.
    ///
    /// # Safety
    /// The channel can be read.
    unsafe fn load(&mut self, from: *const T) -> *const T {
        if self.copy.is_empty() {
            return from;
        }
        for (row, place) in self.rows() {
            // SAFETY: the caller vouches for the channel.
            let row = unsafe { std::slice::from_raw_parts(from.add(row), self.image[1]) };
            self.copy[place..place + row.len()].copy_from_slice(row);
        }
        self.copy.as_ptr()
    }

    /// A channel of zeros to add to, whose inner part [`Plane::store`] writes to `to`.
    ///
    /// # Safety
    /// The channel can be written, and nobody else uses it.
    unsafe fn clear(&mut self, to: *mut T) -> *mut T {
        if self.copy.is_empty() {
            // SAFETY: passed on. The bytes of a zero are 0.
            unsafe { to.write_bytes(0, self.image[0] * self.image[1]) };
            return to;
        }
        self.copy.fill(T::ZERO);
        self.copy.as_mut_ptr()
    }

    /// # Safety
    /// As for [`Plane::clear`].
    unsafe fn store(&self, to: *mut T) {
        if self.copy.is_empty() {
            return;
        }
        for (row, place) in self.rows() {
            // SAFETY: the caller vouches for the channel.
            let row = unsafe { std::slice::from_raw_parts_mut(to.add(row), self.image[1]) };
            row.copy_from_slice(&self.copy[place..place + row.len()]);
        }
    }
}

/// Where the pixels under each element of the kernel lie, from that under the first one, in a plane.
fn offsets(shape: &Shape, width: usize) -> Vec<usize> {
    let [rows, columns] = shape.kernel;
    let place = |(y, x)| y * shape.dilation[0] * width + x * shape.dilation[1];
    (0..rows).flat_map(|y| (0..columns).map(move |x| (y, x))).map(place).collect()
}

/// Which row to compute, for a row of the output and the plane under it.
#[derive(Clone, Copy)]
enum Step<T> {
    /// `out = Σ weight * plane + bias`
    Forward { out: *mut T, plane: *const T, bias: T },
    /// `plane += weight * grad`
    BackwardInput { grad: *const T, plane: *mut T },
}

/// Computes a row with every element of the kernel. `weight` and `offsets` have as many elements as it.
struct Row<'a, T> {
    step: Step<T>,
    weight: &'a [T],
    offsets: &'a [usize],
    len: usize,
    /// The distance between the pixels under neighbours of the output.
    stride: usize,
}

impl<T: Real> Kernel for Row<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Row { step, weight, offsets, len, stride } = self;
        // SAFETY: the functions below pass rows that are locked, with `len` positions for which every
        // offset stays inside the plane.
        unsafe {
            match step {
                Step::Forward { out, plane, bias } if stride == 1 => {
                    weighted_sum::<T::Vec<I>>(out, plane, bias, weight, offsets, len);
                }
                Step::Forward { out, plane, bias } => {
                    for x in 0..len {
                        let mut sum = bias;
                        for (weight, offset) in weight.iter().zip(offsets) {
                            sum = sum + *weight * *plane.add(x * stride + offset);
                        }
                        *out.add(x) = sum;
                    }
                }
                Step::BackwardInput { grad, plane } => {
                    for (weight, offset) in weight.iter().zip(offsets) {
                        let to = plane.add(*offset);
                        if stride == 1 {
                            let factor = T::Vec::<I>::splat(*weight);
                            map(
                                to,
                                [to.cast_const(), grad],
                                len,
                                inlined!(|[sum, grad]: [T::Vec<I>; 2]| grad.mul_add(factor, sum)),
                            );
                            continue;
                        }
                        for x in 0..len {
                            let to = to.add(x * stride);
                            *to = *to + *weight * *grad.add(x);
                        }
                    }
                }
            }
        }
    }
}

/// # Safety
/// `out` has `len` elements, and so has the plane from each offset.
#[inline(always)]
unsafe fn weighted_sum<V: Vectorized>(
    out: *mut V::Element,
    plane: *const V::Element,
    bias: V::Element,
    weight: &[V::Element],
    offsets: &[usize],
    len: usize,
) {
    /// Vectors that are computed at the same time.
    const GROUP: usize = 4;
    // SAFETY: the loops stay below `len`.
    unsafe {
        let mut x = 0;
        while x + GROUP * V::SIZE <= len {
            let mut sums = [V::splat(bias); GROUP];
            for (weight, offset) in weight.iter().zip(offsets) {
                let (from, weight) = (plane.add(x + offset), V::splat(*weight));
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum = V::loadu(from.add(i * V::SIZE)).mul_add(weight, *sum);
                }
            }
            for (i, sum) in sums.into_iter().enumerate() {
                sum.storeu(out.add(x + i * V::SIZE));
            }
            x += GROUP * V::SIZE;
        }
        while x < len {
            let count = V::SIZE.min(len - x);
            let mut sum = V::splat(bias);
            for (weight, offset) in weight.iter().zip(offsets) {
                let from = plane.add(x + offset);
                let from =
                    if count == V::SIZE { V::loadu(from) } else { V::loadu_first(from, count) };
                sum = from.mul_add(V::splat(*weight), sum);
            }
            sum.storeu_first(out.add(x), count);
            x += count;
        }
    }
}

/// The inner product of a row of the gradient with the pixels under each element of the kernel.
struct Products<'a, T> {
    grad: *const T,
    plane: *const T,
    offsets: &'a [usize],
    len: usize,
    stride: usize,
    sums: &'a mut [f64],
}

impl<T: Real> Kernel for Products<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Products { grad, plane, offsets, len, stride, sums } = self;
        for (sum, offset) in sums.iter_mut().zip(offsets) {
            // SAFETY: as in `Row`.
            unsafe {
                let plane = plane.add(*offset);
                if stride == 1 {
                    let add = |sum: T::Vec<I>, [a, b]: [T::Vec<I>; 2]| a.mul_add(b, sum);
                    let start = T::Vec::<I>::zero();
                    let total = reduce_all([grad, plane], len, start, add, |a, b| a + b);
                    *sum += total.reduce(|a, b| a + b).to_f64();
                } else {
                    for x in 0..len {
                        *sum += (*grad.add(x) * *plane.add(x * stride)).to_f64();
                    }
                }
            }
        }
    }
}

/// `output = Σ weight * pixel + bias`. The operands are locked and have the sizes of the shape.
pub(crate) fn forward<T: Real>(
    shape: &Shape,
    input: SharedPtr,
    weight: SharedPtr,
    bias: Option<SharedPtr>,
    out: SharedPtr,
) {
    let (positions, kernel) = (shape.positions(), shape.kernel_area());
    let grain = divup(GRAIN, shape.outputs * positions * kernel);
    parallel_for(0..shape.images(), grain, |images| {
        let mut plane = Plane::<T>::new(shape);
        let offsets = offsets(shape, plane.width);
        for image in images {
            // SAFETY: the operands are locked, and this image belongs to this thread.
            unsafe {
                let from = plane.load(input.get().cast::<T>().add(image * shape.area()));
                for output in 0..shape.outputs {
                    let channel = image % shape.groups * shape.outputs + output;
                    let weight = weight.get().cast::<T>().add(channel * kernel);
                    let bias = bias.map_or(T::ZERO, |bias| *bias.get().cast::<T>().add(channel));
                    let out = out.get().cast::<T>();
                    let out = out.add((image * shape.outputs + output) * positions);
                    for y in 0..shape.output[0] {
                        let out = out.add(y * shape.output[1]);
                        let plane = from.add(y * shape.stride[0] * plane.width);
                        with_isa(Row {
                            step: Step::Forward { out, plane, bias },
                            weight: std::slice::from_raw_parts(weight, kernel),
                            offsets: &offsets,
                            len: shape.output[1],
                            stride: shape.stride[1],
                        });
                    }
                }
            }
        }
    });
}

/// Adds the gradient of each element of the output, times the weights, to the pixels under them.
pub(crate) fn backward_input<T: Real>(
    shape: &Shape,
    grad: SharedPtr,
    weight: SharedPtr,
    out: SharedPtr,
) {
    let (positions, kernel) = (shape.positions(), shape.kernel_area());
    let grain = divup(GRAIN, shape.outputs * positions * kernel);
    parallel_for(0..shape.images(), grain, |images| {
        let mut plane = Plane::<T>::new(shape);
        let (offsets, width) = (offsets(shape, plane.width), plane.width);
        for image in images {
            // SAFETY: as in `forward`.
            unsafe {
                let out = out.get().cast::<T>().add(image * shape.area());
                let to = plane.clear(out);
                for output in 0..shape.outputs {
                    let channel = image % shape.groups * shape.outputs + output;
                    let weight = weight.get().cast::<T>().add(channel * kernel);
                    let grad = grad.get().cast::<T>();
                    let grad = grad.add((image * shape.outputs + output) * positions);
                    for y in 0..shape.output[0] {
                        let grad = grad.add(y * shape.output[1]).cast_const();
                        let plane = to.add(y * shape.stride[0] * width);
                        with_isa(Row {
                            step: Step::BackwardInput { grad, plane },
                            weight: std::slice::from_raw_parts(weight, kernel),
                            offsets: &offsets,
                            len: shape.output[1],
                            stride: shape.stride[1],
                        });
                    }
                }
                plane.store(out);
            }
        }
    });
}

/// Adds up the products of the gradient and the pixels for each weight.
pub(crate) fn backward_weight<T: Real>(
    shape: &Shape,
    grad: SharedPtr,
    input: SharedPtr,
    out: SharedPtr,
) {
    let (positions, kernel) = (shape.positions(), shape.kernel_area());
    let grain = divup(GRAIN, shape.batch * shape.outputs * positions * kernel);
    parallel_for(0..shape.groups, grain, |groups| {
        let mut plane = Plane::<T>::new(shape);
        let (offsets, width) = (offsets(shape, plane.width), plane.width);
        let mut sums = vec![0f64; shape.outputs * kernel];
        for group in groups {
            sums.fill(0.0);
            for batch in 0..shape.batch {
                let image = batch * shape.groups + group;
                // SAFETY: the operands are locked.
                unsafe {
                    let from = plane.load(input.get().cast::<T>().add(image * shape.area()));
                    for (output, sums) in sums.chunks_mut(kernel).enumerate() {
                        let grad = grad.get().cast::<T>();
                        let grad = grad.add((image * shape.outputs + output) * positions);
                        for y in 0..shape.output[0] {
                            with_isa(Products {
                                grad: grad.add(y * shape.output[1]),
                                plane: from.add(y * shape.stride[0] * width),
                                offsets: &offsets,
                                len: shape.output[1],
                                stride: shape.stride[1],
                                sums,
                            });
                        }
                    }
                }
            }
            for (i, sum) in sums.iter().enumerate() {
                // SAFETY: the output is locked, and this group belongs to this thread.
                unsafe {
                    *out.get().cast::<T>().add(group * sums.len() + i) = T::from_f64(*sum);
                }
            }
        }
    });
}
