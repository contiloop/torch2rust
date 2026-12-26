// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported   aten/src/ATen/native/cpu/group_norm_kernel.cpp
//   ported   aten/src/ATen/native/cpu/layer_norm_kernel.cpp
//   replaced aten/src/ATen/native/cpu/moments_utils.h

//! `native_layer_norm`, `native_group_norm`, and their gradients.
//!
//! Both normalize rows of neighbouring elements ([`Groups`]). In layer norm, every element of a row has a
//! weight of its own. In group norm, a row consists of channels, whose elements share one.

use super::loops::grain;
use super::vec::functional::{from_fn, inlined, load, load_first, map, sum_of_four};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::{parallel_for, parallel_for_balanced};
use std::ops::Range;
use torch2rust_aten::native::group_norm::{Groups, NormBackwardInputs, NormGrads, NormInputs};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_opmath};
use torch2rust_c10::{Access, Result, SharedPtr};

/// Numbers that are added in their own type before the sum goes on in `f64`. So the error does not grow
/// with the length of a row.
const CHUNK: usize = 1024;

/// The same for sums over the rows. Each lane of a vector then adds as many numbers as in a row.
const CHUNK_ROWS: usize = 64;

/// The sums of two functions of `N` inputs over `len` neighbouring places. For zeros, both must be zero.
///
/// # Safety
/// The inputs have `len` numbers.
#[inline(always)]
unsafe fn sums<V: Vectorized, const N: usize>(
    from: [*const V::Element; N],
    len: usize,
    f: impl Fn([V; N]) -> (V, V),
) -> (f64, f64) {
    let mut total = (0.0, 0.0);
    for start in (0..len).step_by(CHUNK) {
        let end = len.min(start + CHUNK);
        let mut sums = [(V::zero(), V::zero()); 4];
        let mut i = start;
        // SAFETY: the loops stay below `len`, for which the caller vouches.
        unsafe {
            while i + 4 * V::SIZE <= end {
                for (k, sum) in sums.iter_mut().enumerate() {
                    let (a, b) = f(load(from, i + k * V::SIZE));
                    *sum = (sum.0 + a, sum.1 + b);
                }
                i += 4 * V::SIZE;
            }
            while i + V::SIZE <= end {
                let (a, b) = f(load(from, i));
                sums[0] = (sums[0].0 + a, sums[0].1 + b);
                i += V::SIZE;
            }
            if i < end {
                let (a, b) = f(load_first(from, i, end - i));
                sums[1] = (sums[1].0 + a, sums[1].1 + b);
            }
        }
        total.0 += sum_of_four(from_fn(inlined!(|k| sums[k].0))).to_f64();
        total.1 += sum_of_four(from_fn(inlined!(|k| sums[k].1))).to_f64();
    }
    total
}

/// The mean and the variance of a row.
///
/// # Safety
/// The row has `len` numbers.
#[inline(always)]
unsafe fn moments<V: Vectorized>(x: *const V::Element, len: usize) -> (f64, f64) {
    // SAFETY: passed on.
    unsafe {
        let mean = sums::<V, 1>([x], len, inlined!(|[x]| (x, V::zero()))).0 / len as f64;
        // The distances from a number near the mean are small, so their sums are exact enough to correct
        // the mean itself.
        let mean = V::Element::from_f64(mean);
        let near = V::splat(mean);
        // The rest of the last vector is filled with zeros, whose distance from the mean must not count.
        let whole = len / V::SIZE * V::SIZE;
        let (mut sum, mut squares) =
            sums::<V, 1>([x], whole, inlined!(|[x]| (x - near, (x - near) * (x - near))));
        for i in whole..len {
            let distance = (*x.add(i)).to_f64() - mean.to_f64();
            sum += distance;
            squares += distance * distance;
        }
        let rest = sum / len as f64;
        (mean.to_f64() + rest, squares / len as f64 - rest * rest)
    }
}

/// The places of the operands, whose elements have the type `T`.
#[derive(Clone, Copy)]
struct Place<T>(*mut T);

// SAFETY: an address by itself gives access to nothing.
unsafe impl<T> Send for Place<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Place<T> {}

impl<T> Place<T> {
    fn new(ptr: SharedPtr) -> Place<T> {
        Place(ptr.get().cast())
    }

    fn at(self, index: usize) -> *mut T {
        self.0.wrapping_add(index)
    }
}

/// The sizes of [`Groups`].
#[derive(Clone, Copy)]
struct Rows {
    count: usize,
    len: usize,
    group: usize,
    /// The channels of a row, and the elements of each.
    channels: usize,
    hxw: usize,
}

impl Rows {
    fn new(groups: &Groups) -> Rows {
        Rows {
            count: groups.rows() as usize,
            len: groups.row_len() as usize,
            group: groups.group as usize,
            channels: groups.row_channels() as usize,
            hxw: groups.hxw as usize,
        }
    }

    /// The number of the first channel of a row.
    fn first_channel(&self, row: usize) -> usize {
        row % self.group * self.channels
    }

    /// How many rows are worth a thread.
    fn grain(&self) -> usize {
        (grain::DIVISION / self.len).max(1)
    }
}

/// Normalizes some rows.
struct Forward<T> {
    x: Place<T>,
    y: Place<T>,
    mean: Place<T>,
    rstd: Place<T>,
    weight: Option<Place<T>>,
    bias: Option<Place<T>>,
    eps: f64,
    rows: Rows,
    range: Range<usize>,
}

impl<T: Real> Kernel for Forward<T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Forward { x, y, mean, rstd, weight, bias, eps, rows, range } = self;
        for row in range {
            let start = row * rows.len;
            let (x, y) = (x.at(start).cast_const(), y.at(start));
            let first = rows.first_channel(row);
            // SAFETY: the kernel holds the locks of the operands, which have the sizes that `rows` says,
            // and each row belongs to one thread.
            unsafe {
                let (row_mean, variance) = moments::<T::Vec<I>>(x, rows.len);
                let row_rstd = 1.0 / (variance.max(0.0) + eps).sqrt();
                mean.at(row).write(T::from_f64(row_mean));
                rstd.at(row).write(T::from_f64(row_rstd));
                // Far from zero, the type of the elements cannot hold the mean well enough.
                let shift = T::from_f64(row_mean);
                let rest = T::Vec::<I>::constant(row_mean - shift.to_f64());
                let shift = T::Vec::<I>::splat(shift);
                let scale = T::Vec::<I>::constant(row_rstd);
                let normal = |x: T::Vec<I>| (x - shift - rest) * scale;
                if rows.hxw == 1 {
                    let own = |place: Place<T>| place.at(first).cast_const();
                    match (weight.map(own), bias.map(own)) {
                        (Some(w), Some(b)) => {
                            map(
                                y,
                                [x, w, b],
                                rows.len,
                                inlined!(|[x, w, b]| normal(x).mul_add(w, b)),
                            );
                        }
                        (Some(w), None) => {
                            map(y, [x, w], rows.len, inlined!(|[x, w]| normal(x) * w))
                        }
                        (None, Some(b)) => {
                            map(y, [x, b], rows.len, inlined!(|[x, b]| normal(x) + b))
                        }
                        (None, None) => map(y, [x], rows.len, inlined!(|[x]| normal(x))),
                    }
                    continue;
                }
                for channel in 0..rows.channels {
                    let own = |place: Option<Place<T>>, default: T| {
                        T::Vec::<I>::splat(
                            place.map_or(default, |place| *place.at(first + channel)),
                        )
                    };
                    let (w, b) = (own(weight, T::ONE), own(bias, T::ZERO));
                    let from = x.add(channel * rows.hxw);
                    let to = y.add(channel * rows.hxw);
                    map(to, [from], rows.hxw, inlined!(|[x]| normal(x).mul_add(w, b)));
                }
            }
        }
    }
}

/// Which operand is where. A missing one has no place.
fn places<T>(
    locked: &crate::native::cpu::opmath::MathOperands,
    present: impl IntoIterator<Item = bool>,
    first: usize,
) -> Vec<Option<Place<T>>> {
    let mut next = first;
    let place = |is_present: bool| {
        is_present.then(|| {
            next += 1;
            Place::new(locked.ptr(next - 1))
        })
    };
    present.into_iter().map(place).collect()
}

/// `native_layer_norm` and `native_group_norm`.
pub fn norm_kernel(
    inputs: &NormInputs,
    out: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    name: &str,
) -> Result<()> {
    let NormInputs { input, weight, bias, groups, eps } = inputs;
    let mut tensors = vec![(out, Access::Write), (mean, Access::Write), (rstd, Access::Write)];
    tensors.push((input, Access::Read));
    tensors.extend([weight, bias].into_iter().flatten().map(|tensor| (*tensor, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let rows = Rows::new(groups);
    at_dispatch_opmath!(input.dtype(), name, T => {
        let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
        let [y, mean, rstd, x] = std::array::from_fn(|arg| Place::<T>::new(locked.ptr(arg)));
        let parameters = places::<T>(&locked, [weight.is_some(), bias.is_some()], 4);
        let (weight, bias) = (parameters[0], parameters[1]);
        parallel_for_balanced(0..rows.count, rows.grain(), |range| {
            with_isa(Forward { x, y, mean, rstd, weight, bias, eps: *eps, rows, range });
        });
        Ok(())
    })
}

/// Computes the gradient of the input for some rows, and adds those of the parameters to two buffers.
struct Backward<T> {
    dtype: torch2rust_c10::ScalarType,
    dy: Place<T>,
    x: Place<T>,
    mean: Place<T>,
    rstd: Place<T>,
    weight: Option<Place<T>>,
    dx: Option<Place<T>>,
    /// With an element for each channel, or nothing if nobody wants these gradients.
    sums: Option<[Place<f64>; 2]>,
    rows: Rows,
    range: Range<usize>,
}

impl<T: Real> Kernel for Backward<T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Backward { rows, range, sums, .. } = &self;
        // SAFETY: the kernel holds the locks of the operands, which have the sizes that `rows` says. Each
        // row belongs to one thread, and so do the sums.
        unsafe {
            if rows.hxw > 1 {
                range.clone().for_each(|row| self.channels::<T::Vec<I>>(row));
                return;
            }
            let channels = rows.group * rows.channels;
            let mut partial = vec![T::ZERO; if sums.is_some() { 2 * channels } else { 0 }];
            let own = Place(partial.as_mut_ptr());
            let own = [own, Place(own.at(channels))];
            let chunk =
                if self.dtype.is_reduced_floating_type() { range.len().max(1) } else { CHUNK_ROWS };
            for start in range.clone().step_by(chunk) {
                for row in start..range.end.min(start + chunk) {
                    self.elements::<T::Vec<I>>(row, own);
                }
                for (sums, partial) in sums.iter().flatten().zip(partial.chunks_mut(channels)) {
                    for (channel, partial) in partial.iter_mut().enumerate() {
                        *sums.at(channel) += std::mem::replace(partial, T::ZERO).to_f64();
                    }
                }
            }
        }
    }
}

impl<T: Real> Backward<T> {
    /// A row whose elements have weights of their own. Adds to `partial` instead of the sums.
    ///
    /// # Safety
    /// See `run`.
    #[inline(always)]
    unsafe fn elements<V: Vectorized<Element = T>>(&self, row: usize, partial: [Place<T>; 2]) {
        let Backward { dy, x, mean, rstd, weight, dx, rows, .. } = *self;
        let (start, first, len) = (row * rows.len, rows.first_channel(row), rows.len);
        // SAFETY: passed on.
        unsafe {
            let (mean, scale) = (V::splat(*mean.at(row)), V::splat(*rstd.at(row)));
            let (dy, x) = (dy.at(start).cast_const(), x.at(start).cast_const());
            if self.sums.is_some() {
                let [dweight, dbias] = partial.map(|sum| sum.at(first));
                map(
                    dweight,
                    [dweight.cast_const(), dy, x],
                    len,
                    inlined!(|[sum, dy, x]: [V; 3]| dy.mul_add((x - mean) * scale, sum)),
                );
                map(dbias, [dbias.cast_const(), dy], len, inlined!(|[sum, dy]: [V; 2]| sum + dy));
                if self.dtype.is_reduced_floating_type() {
                    for ptr in [dweight, dbias] {
                        for i in 0..len {
                            *ptr.add(i) = super::opmath::round(*ptr.add(i), self.dtype);
                        }
                    }
                }
            }
            let Some(dx) = dx else { return };
            let dx = dx.at(start);
            match weight.map(|weight| weight.at(first).cast_const()) {
                Some(w) => {
                    let (sum, along) = sums::<V, 3>(
                        [dy, x, w],
                        len,
                        inlined!(|[dy, x, w]| {
                            let slope = dy * w;
                            (slope, slope * ((x - mean) * scale))
                        }),
                    );
                    let (average, along) = (sum / len as f64, along / len as f64);
                    let (average, along) = (V::constant(average), V::constant(along));
                    map(
                        dx,
                        [dy, x, w],
                        len,
                        inlined!(|[dy, x, w]| {
                            let normal = (x - mean) * scale;
                            along.neg_mul_add(normal, dy * w - average) * scale
                        }),
                    );
                }
                None => {
                    let (sum, along) = sums::<V, 2>(
                        [dy, x],
                        len,
                        inlined!(|[dy, x]| (dy, dy * ((x - mean) * scale))),
                    );
                    let (average, along) = (sum / len as f64, along / len as f64);
                    let (average, along) = (V::constant(average), V::constant(along));
                    map(
                        dx,
                        [dy, x],
                        len,
                        inlined!(|[dy, x]| {
                            let normal = (x - mean) * scale;
                            along.neg_mul_add(normal, dy - average) * scale
                        }),
                    );
                }
            }
        }
    }

    /// A row of channels whose elements share a weight.
    ///
    /// # Safety
    /// See `run`.
    #[inline(always)]
    unsafe fn channels<V: Vectorized<Element = T>>(&self, row: usize) {
        let Backward { dy, x, mean, rstd, weight, dx, sums: parameters, rows, .. } = *self;
        let (start, first) = (row * rows.len, rows.first_channel(row));
        // SAFETY: passed on.
        unsafe {
            let (mean, scale) = (V::splat(*mean.at(row)), V::splat(*rstd.at(row)));
            let own_weight = |channel: usize| weight.map_or(T::ONE, |w| *w.at(first + channel));
            let (mut average, mut along) = (0.0, 0.0);
            for channel in 0..rows.channels {
                let place = start + channel * rows.hxw;
                let from = [dy.at(place).cast_const(), x.at(place).cast_const()];
                let (sum, own_along) = sums::<V, 2>(
                    from,
                    rows.hxw,
                    inlined!(|[dy, x]| (dy, dy * ((x - mean) * scale))),
                );
                for (own, sum) in parameters.into_iter().flatten().zip([own_along, sum]) {
                    *own.at(first + channel) += sum;
                }
                let w = own_weight(channel).to_f64();
                average += sum * w / rows.len as f64;
                along += own_along * w / rows.len as f64;
            }
            let Some(dx) = dx else { return };
            let (average, along) = (V::constant(average), V::constant(along));
            for channel in 0..rows.channels {
                let place = start + channel * rows.hxw;
                let w = V::splat(own_weight(channel));
                let from = [dy.at(place).cast_const(), x.at(place).cast_const()];
                map(
                    dx.at(place),
                    from,
                    rows.hxw,
                    inlined!(|[dy, x]| {
                        let normal = (x - mean) * scale;
                        along.neg_mul_add(normal, dy * w - average) * scale
                    }),
                );
            }
        }
    }
}

/// How the rows are divided into blocks, each with sums of its own for the gradients of the parameters.
/// The number of threads has no influence, so that the result does not depend on it.
fn rows_per_block(rows: &Rows, channels: usize) -> usize {
    // Long sums would take longer to add up than the rows themselves.
    const LONG: usize = 1 << 14;
    let blocks = if channels > LONG { 8 } else { 16 };
    rows.count.div_ceil(blocks).max(rows.grain())
}

/// `native_layer_norm_backward` and `native_group_norm_backward`.
pub fn norm_backward_kernel(
    inputs: &NormBackwardInputs,
    grads: &NormGrads,
    name: &str,
) -> Result<()> {
    let NormBackwardInputs { grad_out, input, mean, rstd, weight, groups } = inputs;
    let mut tensors = vec![(*grad_out, Access::Read), (*input, Access::Read)];
    tensors.extend([(*mean, Access::Read), (*rstd, Access::Read)]);
    tensors.extend(weight.map(|weight| (weight, Access::Read)));
    let results = [&grads.input, &grads.weight, &grads.bias];
    tensors.extend(results.into_iter().flatten().map(|grad| (grad, Access::Write)));
    let operands = KernelOperands::new(tensors);
    let (rows, channels) = (Rows::new(groups), groups.c as usize);
    at_dispatch_opmath!(input.dtype(), name, T => {
        let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
        let [dy, x, mean, rstd] = std::array::from_fn(|arg| Place::<T>::new(locked.ptr(arg)));
        let present = [weight.is_some()].into_iter().chain(results.map(|grad| grad.is_some()));
        let more = places::<T>(&locked, present, 4);
        let (weight, dx) = (more[0], more[1]);
        let (dweight, dbias) = (more[2], more[3]);
        let has_sums = dweight.is_some() || dbias.is_some();
        // PyTorch stores a reduced partial gradient per worker. Use
        // the default CPU partition even if the pool is resized later.
        let per_block = if input.dtype().is_reduced_floating_type() && rows.hxw == 1 {
            rows.count.div_ceil(crate::engine::default_threads()).max(1)
        } else { rows_per_block(&rows, channels) };
        let blocks = rows.count.div_ceil(per_block);
        // The sums of the weights of each block, and then those of the biases.
        let mut buffer = vec![0f64; if has_sums { 2 * blocks * channels } else { 0 }];
        let buffer = Place(buffer.as_mut_ptr());
        parallel_for_balanced(0..blocks, 1, |own| {
            for block in own {
                let range = block * per_block..rows.count.min((block + 1) * per_block);
                let own = [block, blocks + block].map(|i| Place(buffer.at(i * channels)));
                let sums = has_sums.then_some(own);
                with_isa(Backward { dtype: operands.meta(1).dtype(), dy, x, mean, rstd, weight, dx, sums, rows, range });
            }
        });
        for (to, first) in [(dweight, 0), (dbias, blocks)] {
            let Some(to) = to else { continue };
            parallel_for(0..channels, (grain::SIMPLE / blocks).max(1), |range| {
                for channel in range {
                    let of_block = |block: usize| buffer.at((first + block) * channels + channel);
                    // SAFETY: the buffer has these sums, and each element belongs to one thread.
                    unsafe {
                        let sum = (0..blocks).map(|block| *of_block(block)).sum();
                        to.at(channel).write(T::from_f64(sum));
                    }
                }
            });
        }
        Ok(())
    })
}
