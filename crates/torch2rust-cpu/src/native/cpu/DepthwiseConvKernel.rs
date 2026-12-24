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

use super::vec::functional::{from_fn, inlined, map};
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
    fn new(image: [usize; 2], padding: [usize; 2]) -> Plane<T> {
        let [height, width] = [0, 1].map(|dim| image[dim] + 2 * padding[dim]);
        let len = if padding == [0, 0] { 0 } else { height * width };
        Plane { copy: vec![T::ZERO; len], padding, image, width }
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
    /// `out = Σ weight * plane + bias`, or `out += Σ weight * plane` without a bias.
    Forward { out: *mut T, plane: *const T, bias: Option<T> },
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
                        let mut sum = bias.unwrap_or(*out.add(x));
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
    bias: Option<V::Element>,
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
            let mut sums = match bias {
                Some(bias) => [V::splat(bias); GROUP],
                None => from_fn(inlined!(|i| V::loadu(out.add(x + i * V::SIZE)))),
            };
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
            let mut sum = match bias {
                Some(bias) => V::splat(bias),
                None => V::loadu_first(out.add(x), count),
            };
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

/// The inner products of the gradient with the pixels under each element of the kernel, for an image.
struct Products<'a, T> {
    grad: *const T,
    plane: *const T,
    /// The rows, and the distances between them in the gradient and in the plane.
    rows: usize,
    steps: [usize; 2],
    offsets: &'a [usize],
    len: usize,
    stride: usize,
    sums: &'a mut [f64],
}

/// Elements of the kernel for which the products are added up at the same time. With the vector of the
/// gradient, their sums fit into the registers.
const PRODUCTS: usize = 9;

impl<T: Real> Kernel for Products<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(mut self) {
        // SAFETY: as in `Row`.
        unsafe {
            if self.stride != 1 {
                return self.one_by_one();
            }
            let all = self.offsets.len();
            let mut first = 0;
            macro_rules! add_group {
                ($($count:literal)*) => {
                    match PRODUCTS.min(all - first) {
                        $($count => self.add::<T::Vec<I>, $count>(first),)*
                        _ => unreachable!("a group has at most {PRODUCTS} products"),
                    }
                };
            }
            while first < all {
                add_group!(1 2 3 4 5 6 7 8 9);
                first += PRODUCTS;
            }
        }
    }
}

impl<T: Real> Products<'_, T> {
    /// Adds the products for `N` elements of the kernel. Each row is added up in the type of the
    /// elements, and the rows in `f64`.
    ///
    /// # Safety
    /// The rows and the pixels under them can be read, and the stride is 1.
    #[inline(always)]
    unsafe fn add<V: Vectorized<Element = T>, const N: usize>(&mut self, first: usize) {
        let offsets: [usize; N] = std::array::from_fn(|i| self.offsets[first + i]);
        let mut totals = [[V::Double::zero(); 2]; N];
        for y in 0..self.rows {
            let grad = self.grad.wrapping_add(y * self.steps[0]);
            let plane = self.plane.wrapping_add(y * self.steps[1]);
            let mut sums = [V::zero(); N];
            // SAFETY: the loop stays below the length of a row.
            unsafe {
                let mut x = 0;
                while x + V::SIZE <= self.len {
                    let factor = V::loadu(grad.add(x));
                    for (sum, offset) in sums.iter_mut().zip(offsets) {
                        *sum = V::loadu(plane.add(offset + x)).mul_add(factor, *sum);
                    }
                    x += V::SIZE;
                }
                if x < self.len {
                    let left = self.len - x;
                    let factor = V::loadu_first(grad.add(x), left);
                    for (sum, offset) in sums.iter_mut().zip(offsets) {
                        let pixels = V::loadu_first(plane.add(offset + x), left);
                        *sum = pixels.mul_add(factor, *sum);
                    }
                }
            }
            for (total, sum) in totals.iter_mut().zip(&sums) {
                let [low, high] = sum.widen();
                *total = [total[0] + low, total[1] + high];
            }
        }
        // The halves of a vector of `f64` are both the whole vector.
        let is_double = V::Double::SIZE == V::SIZE;
        for (sum, [low, high]) in self.sums[first..first + N].iter_mut().zip(&totals) {
            let total = if is_double { *low } else { *low + *high };
            *sum += total.reduce(|a, b| a + b);
        }
    }

    /// The same for any stride.
    ///
    /// # Safety
    /// The rows and the pixels under them can be read.
    unsafe fn one_by_one(&mut self) {
        for y in 0..self.rows {
            let grad = self.grad.wrapping_add(y * self.steps[0]);
            for (sum, offset) in self.sums.iter_mut().zip(self.offsets) {
                let plane = self.plane.wrapping_add(y * self.steps[1] + offset);
                for x in 0..self.len {
                    // SAFETY: passed on.
                    *sum += unsafe { *grad.add(x) * *plane.add(x * self.stride) }.to_f64();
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
        let mut plane = Plane::<T>::new(shape.image, shape.padding);
        let offsets = offsets(shape, plane.width);
        for image in images {
            // SAFETY: the operands are locked, and this image belongs to this thread.
            unsafe {
                let from = plane.load(input.get().cast::<T>().add(image * shape.area()));
                for output in 0..shape.outputs {
                    let channel = image % shape.groups * shape.outputs + output;
                    let weight = weight.get().cast::<T>().add(channel * kernel);
                    let bias = bias.map_or(T::ZERO, |bias| *bias.get().cast::<T>().add(channel));
                    let bias = Some(bias);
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

/// The gradient of the input for strides of 1. Each pixel gets the weighted sum of the elements of the
/// output that depend on it, which is again a convolution: with the kernel turned around, and with zeros
/// around the gradient.
fn backward_input_by_pixel<T: Real>(
    shape: &Shape,
    grad: SharedPtr,
    weight: SharedPtr,
    out: SharedPtr,
) {
    let (positions, kernel) = (shape.positions(), shape.kernel_area());
    let extent = [0, 1].map(|dim| (shape.kernel[dim] - 1) * shape.dilation[dim]);
    let grain = divup(GRAIN, shape.outputs * positions * kernel);
    parallel_for(0..shape.images(), grain, |images| {
        let mut plane = Plane::<T>::new(shape.output, extent);
        let width = plane.width;
        // The pixel at the start of the image depends on the elements at these places from the first one
        // for which the kernel would cover it.
        let last = extent[0] * width + extent[1];
        let offsets: Vec<usize> = offsets(shape, width).into_iter().map(|at| last - at).collect();
        let first = shape.padding[0] * width + shape.padding[1];
        for image in images {
            for output in 0..shape.outputs {
                // SAFETY: as in `forward`. Row `y` of the image needs the rows of the plane up to
                // `y + padding + extent`, which exist, and so for the columns.
                unsafe {
                    let channel = image % shape.groups * shape.outputs + output;
                    let weight = weight.get().cast::<T>().add(channel * kernel);
                    let grad = grad.get().cast::<T>();
                    let from = plane.load(grad.add((image * shape.outputs + output) * positions));
                    for y in 0..shape.image[0] {
                        let row = image * shape.area() + y * shape.image[1];
                        with_isa(Row {
                            step: Step::Forward {
                                out: out.get().cast::<T>().add(row),
                                plane: from.add(first + y * width),
                                bias: (output == 0).then_some(T::ZERO),
                            },
                            weight: std::slice::from_raw_parts(weight, kernel),
                            offsets: &offsets,
                            len: shape.image[1],
                            stride: 1,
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
    // The zeros around the gradient must not meet a weight whose product with them is no number.
    // SAFETY: the weight is locked, and has so many elements.
    let weights = unsafe {
        let len = shape.groups * shape.outputs * shape.kernel_area();
        std::slice::from_raw_parts(weight.get().cast::<T>(), len)
    };
    if shape.stride == [1, 1] && weights.iter().all(|weight| weight.to_f64().is_finite()) {
        return backward_input_by_pixel::<T>(shape, grad, weight, out);
    }
    let (positions, kernel) = (shape.positions(), shape.kernel_area());
    let grain = divup(GRAIN, shape.outputs * positions * kernel);
    parallel_for(0..shape.images(), grain, |images| {
        let mut plane = Plane::<T>::new(shape.image, shape.padding);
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
        let mut plane = Plane::<T>::new(shape.image, shape.padding);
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
                        with_isa(Products {
                            grad,
                            plane: from,
                            rows: shape.output[0],
                            steps: [shape.output[1], shape.stride[0] * width],
                            offsets: &offsets,
                            len: shape.output[1],
                            stride: shape.stride[1],
                            sums,
                        });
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
