// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/ReduceOpsKernel.cpp (missing: logcumsumexp_cpu_kernel, xor_sum_kernel_impl, powsum_kernel_tensor_iterator_impl)
//   partial aten/src/ATen/native/SharedReduceOps.h (missing: NanSumOps, powsum, reductions of complex numbers)

//! Operators that combine the elements of dimensions.

use super::binary_ops_kernel::Integer;
use super::lines::{Lines, Run, nonempty};
use super::loops::{Stored, for_each, grain};
use super::reduce::{
    Fold, FoldSingle, FoldVec, for_each_part, for_each_result, foreach_reduced_elt, largest_dim,
    num_parts, reduce, reduce_nest,
};
use super::sum_kernel::{CascadeSum, Identity};
use super::transpose::transpose_2d;
use super::vec::functional::sum_of_four;
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::vec_op;
use std::array::from_fn;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_aten::{
    KernelOperands, LoopNest, Tensor, TensorIterator, at_dispatch_all_types,
    at_dispatch_floating_types, at_dispatch_integral_types, at_dispatch_stored_and_complex,
};
use torch2rust_c10::{Access, Result, Scalar, ScalarType, SharedPtr};

vec_op! {
    Mul: |[a, b]| a * b;
    Maximum: |[a, b]| a.maximum(b);
    Minimum: |[a, b]| a.minimum(b);
    MaximumOfAbs: |[a, b]| a.maximum(b.abs());
    MinimumOfAbs: |[a, b]| a.minimum(b.abs());
    Abs: |[x]| x.abs();
    Square: |[x]| x * x;
    IsNotZero: |[x]| V::select(x.eq(V::zero()), V::zero(), V::one());
    PowerOfAbs { order }: long |self, [x]| x.abs().pow(V::splat(self.order));
}

/// One float row per worker, including the accumulator. Only the final
/// result goes through the reduced format, even for a multi-part sum.
pub(super) fn reduced_rows(iter: &TensorIterator, f: impl Fn(&LoopNest) + Sync) -> Result<()> {
    let bf = iter.dtype(1) == ScalarType::BFloat16;
    let locked = iter.lock()?;
    foreach_reduced_elt(&locked, |row| {
        let mut values = vec![0.0f32; row.numel() as usize];
        let mut offset = 0;
        row.serial_for_each(0..row.numel(), |ptrs, strides, n, m| {
            for j in 0..m {
                let src = ptrs[1].wrapping_offset((j * strides[3]) as isize);
                let dst = &mut values[offset..offset + n as usize];
                if strides[1] == 2 {
                    // SAFETY: the locked iterator supplies a contiguous row of n reduced values.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(src.cast::<u16>(), n as usize) };
                    super::vec::reduced::widen(bytes, dst, bf);
                } else {
                    for (i, y) in dst.iter_mut().enumerate() {
                        // SAFETY: i lies inside this locked row.
                        let bits = unsafe {
                            src.offset(i as isize * strides[1] as isize).cast::<u16>().read()
                        };
                        *y = if bf {
                            f32::from_bits(u32::from(bits) << 16)
                        } else {
                            torch2rust_c10::f16::from_bits(bits).to_f32()
                        };
                    }
                }
                offset += n as usize;
            }
        });
        let mut value = [0.0f32];
        let out = SharedPtr::new(value.as_mut_ptr().cast());
        let input = SharedPtr::new(values.as_mut_ptr().cast());
        let mut line = LoopNest::line([(out, 4), (input, 4)], 1, row.numel());
        line.set_operand(0, out, &[0]);
        f(&line);
        let mut bits = [0u16];
        super::vec::reduced::narrow(&value, &mut bits, bf);
        // SAFETY: each locked row has one writable result.
        unsafe { row.data_ptr(0).get().cast::<u16>().write(bits[0]) };
    });
    Ok(())
}

/// The mean of `count` elements for each result.
pub fn mean_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        return torch2rust_aten::at_dispatch_complex_types!(iter.dtype(0),"mean_kernel_impl",T => {
 let identity = T::new(0.0,0.);
 let locked = iter.lock()?;
 super::reduce::reduce_nest::<T>(&locked,identity,super::sum_kernel::ComplexSum);
 let n=locked.numel()/locked.num_output_elements();
 let scale: T = torch2rust_c10::convert(n);
 finish::<T>(&locked,|v| T::new(v.re/scale.re,v.im/scale.re));
Ok(()) });
    }
    if iter.dtype(0).is_reduced_floating_type() {
        return reduced_rows(iter, |row| {
            reduce_nest::<f32>(row, 0.0, CascadeSum(Identity));
            finish::<f32>(row, |sum| sum / row.numel() as f32);
        });
    }
    at_dispatch_floating_types!(iter.dtype(0), "mean_cpu", T => {
        let locked = iter.lock()?;
        reduce_nest::<T>(&locked, 0.0, CascadeSum(Identity));
        let count = <T as Real>::from_f64((locked.numel() / locked.num_output_elements()) as f64);
        finish::<T>(&locked, |sum| sum / count);
        Ok(())
    })
}

/// Applies a function to every result.
fn finish<T: Copy>(nest: &LoopNest, f: impl Fn(T) -> T) {
    for_each_result(nest, |place| {
        let place = place.cast::<T>();
        // SAFETY: this is a result that was written before, and it is locked.
        unsafe { place.write(f(place.read())) };
    });
}

pub fn prod_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        return torch2rust_aten::at_dispatch_complex_types!(iter.dtype(0),"prod_kernel_impl",T => {
 let identity = T::new(1.0,0.);
 let locked = iter.lock()?;
 super::reduce::reduce_nest::<T>(&locked,identity,FoldSingle {identity,f: |a:T,b:T| a * b});
Ok(()) });
    }
    let dtype = iter.dtype(0);
    if dtype == ScalarType::Bool {
        return reduce(iter, true, FoldSingle { identity: true, f: |a: bool, b: bool| a & b });
    }
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype, "prod_out_cpu", T => {
            reduce(iter, 1, FoldSingle { identity: 1, f: <T as Integer>::wrapping_mul })
        });
    }
    if dtype.is_reduced_floating_type() {
        return reduced_rows(iter, |row| {
            reduce_nest::<f32>(row, 1.0, FoldVec { identity: 1.0, op: Mul })
        });
    }
    at_dispatch_floating_types!(dtype, "prod_out_cpu", T => {
        reduce::<T>(iter, 1.0, FoldVec { identity: 1.0, op: Mul })
    })
}

pub fn norm_kernel_tensor_iterator_impl(iter: &mut TensorIterator, order: f64) -> Result<()> {
    if iter.dtype(1).is_reduced_floating_type() {
        return reduced_rows(iter, |row| norm_row::<f32>(row, order));
    }
    at_dispatch_floating_types!(iter.dtype(1), "norm_cpu", T => {
        let locked = iter.lock()?;
        let nest: &LoopNest = &locked;
        norm_row::<T>(nest, order);
        Ok(())
    })
}

pub fn and_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(0) == ScalarType::Byte {
        let f = |a: u8, b: u8| u8::from((a != 0) & (b != 0));
        return reduce(iter, 1, FoldSingle { identity: 1, f });
    }
    reduce(iter, true, FoldSingle { identity: true, f: |a: bool, b: bool| a & b })
}

pub fn or_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(0) == ScalarType::Byte {
        let f = |a: u8, b: u8| u8::from((a != 0) | (b != 0));
        return reduce(iter, 0, FoldSingle { identity: 0, f });
    }
    reduce(iter, false, FoldSingle { identity: false, f: |a: bool, b: bool| a | b })
}

/// Something that is done with the function for the largest or the smallest number of a type.
pub trait WithExtreme {
    type Output;
    fn run<T: Stored>(self, identity: T, fold: impl Fold<T>) -> Self::Output;
}

/// Finds the function for the largest number of a type, or for the smallest.
pub fn with_extreme<W: WithExtreme>(
    dtype: ScalarType,
    is_max: bool,
    name: &str,
    f: W,
) -> Result<W::Output> {
    if dtype == ScalarType::Bool {
        return Ok(if is_max {
            f.run(false, FoldSingle { identity: false, f: |a: bool, b: bool| a | b })
        } else {
            f.run(true, FoldSingle { identity: true, f: |a: bool, b: bool| a & b })
        });
    }
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype, name, T => Ok(if is_max {
            f.run(T::MIN, FoldSingle { identity: T::MIN, f: <T as Ord>::max })
        } else {
            f.run(T::MAX, FoldSingle { identity: T::MAX, f: <T as Ord>::min })
        }));
    }
    if dtype.is_reduced_floating_type() {
        return torch2rust_aten::at_dispatch!(dtype, name, [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
            let identity = if is_max { T::NEG_INFINITY } else { T::INFINITY };
            Ok(f.run(identity, FoldSingle { identity, f: move |a: T, b: T| if is_better(b, a, is_max) { b } else { a } }))
        });
    }
    at_dispatch_floating_types!(dtype, name, T => Ok(if is_max {
        let identity = -T::INFINITY;
        f.run::<T>(identity, FoldVec { identity, op: Maximum })
    } else {
        let identity = T::INFINITY;
        f.run::<T>(identity, FoldVec { identity, op: Minimum })
    }))
}

impl WithExtreme for &TensorIterator {
    type Output = Result<()>;

    fn run<T: Stored>(self, identity: T, fold: impl Fold<T>) -> Result<()> {
        reduce(self, identity, fold)
    }
}

pub fn max_values_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    with_extreme(iter.dtype(0), true, "max_values_cpu", &*iter)?
}

pub fn min_values_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    with_extreme(iter.dtype(0), false, "min_values_cpu", &*iter)?
}

/// Adds the numbers of a row and their squares in `f64`, after `center` was subtracted from each.
struct Moments<T> {
    from: *const T,
    stride: isize,
    len: usize,
    center: f64,
}

impl<T: Real> Kernel for Moments<T> {
    type Output = [f64; 2];

    #[inline(always)]
    fn run<I: Isa>(self) -> [f64; 2] {
        const CHUNK: usize = 256;
        type Wide<V> = <V as Vectorized>::Double;
        let size = T::Vec::<I>::SIZE;
        let zero = Wide::<T::Vec<I>>::zero();
        let center = Wide::<T::Vec<I>>::splat(self.center);
        let is_contiguous = self.stride == size_of::<T>() as isize;
        let mut sums = [[zero; 2]; 4];
        // Adds a vector to one of the four sums. `f64` has only one half.
        let add = |[sum, squares]: [Wide<T::Vec<I>>; 2], x: Wide<T::Vec<I>>| {
            let difference = x - center;
            [sum + difference, difference.mul_add(difference, squares)]
        };
        let mut buffer = [T::ZERO; CHUNK];
        let mut rest = [0.0; 2];
        for start in (0..self.len).step_by(CHUNK) {
            let len = CHUNK.min(self.len - start);
            let mut from = self.from.wrapping_byte_offset(start as isize * self.stride);
            if !is_contiguous {
                for (i, place) in buffer[..len].iter_mut().enumerate() {
                    // SAFETY: the caller holds the lock of the row.
                    *place = unsafe { *from.wrapping_byte_offset(i as isize * self.stride) };
                }
                from = buffer.as_ptr();
            }
            let mut i = 0;
            while i + 2 * size <= len {
                // SAFETY: as above.
                let [a, b] = [0, size].map(|k| unsafe { T::Vec::<I>::loadu(from.add(i + k)) });
                let ([a0, a1], [b0, b1]) = (a.widen(), b.widen());
                sums[0] = add(sums[0], a0);
                sums[1] = add(sums[1], b0);
                if size_of::<T>() < size_of::<f64>() {
                    sums[2] = add(sums[2], a1);
                    sums[3] = add(sums[3], b1);
                }
                i += 2 * size;
            }
            for i in i..len {
                // SAFETY: as above.
                let difference = unsafe { *from.add(i) }.to_f64() - self.center;
                rest[0] += difference;
                rest[1] += difference * difference;
            }
        }
        let [a, b, c, d] = sums;
        [
            rest[0] + sum_of_four([a[0], b[0], c[0], d[0]]),
            rest[1] + sum_of_four([a[1], b[1], c[1], d[1]]),
        ]
    }
}

/// The variance of the elements, or its square root, for each result.
///
/// The original updates a mean and a sum of squares with each element (`WelfordOps`). Two passes are
/// as exact, and the second one corrects the error of the mean.
pub fn std_var_kernel_impl(
    iter: &mut TensorIterator,
    correction: f64,
    take_sqrt: bool,
) -> Result<()> {
    if iter.dtype(1).is_reduced_floating_type() {
        return reduced_rows(iter, |row| std_row::<f32>(row, correction, take_sqrt));
    }
    at_dispatch_floating_types!(iter.dtype(1), "std_cpu", T => {
        let locked = iter.lock()?;
        foreach_reduced_elt(&locked, |nest| {
        std_row::<T>(nest, correction, take_sqrt);
        });
        Ok(())
    })
}

/// Whether a number comes before the best one so far: it is larger or smaller, or the first NaN.
#[inline(always)]
pub fn is_better<T: Stored + PartialOrd>(x: T, best: T, is_max: bool) -> bool {
    #[allow(clippy::eq_op)]
    let is_first_nan = x != x && best == best;
    (if is_max { x > best } else { x < best }) | is_first_nan
}

/// The first of the best numbers in a line and its place. The line has at least one element, and its
/// elements are `stride` elements apart.
///
/// # Safety
/// `len` elements can be read.
pub unsafe fn best_of_line<T: Stored + PartialOrd>(
    from: *const T::Memory,
    stride: isize,
    len: usize,
    is_max: bool,
) -> (T, usize) {
    // SAFETY: the caller vouches for all places below `len`.
    let at = |i: usize| T::read(unsafe { *from.offset(i as isize * stride) });
    const LANES: usize = 32;
    if stride != 1 || len < 2 * LANES {
        return (1..len).fold((at(0), 0), |(best, place), i| {
            let x = at(i);
            if is_better(x, best, is_max) { (x, i) } else { (best, place) }
        });
    }
    // SAFETY: as above.
    let elements = unsafe { std::slice::from_raw_parts(from, len) };
    // Finds the best number of each block first, and searches its place only in the first block that
    // has the best of all.
    const BLOCK: usize = 1024;
    let (mut best, mut block) = (at(0), 0);
    for (index, elements) in elements.chunks(BLOCK).enumerate() {
        let (chunks, rest) = elements.as_chunks::<LANES>();
        let mut lanes = [T::read(elements[0]); LANES];
        for chunk in chunks {
            for (lane, x) in lanes.iter_mut().zip(chunk) {
                let x = T::read(*x);
                *lane = if is_better(x, *lane, is_max) { x } else { *lane };
            }
        }
        let all = lanes.into_iter().chain(rest.iter().map(|x| T::read(*x)));
        let own = all.reduce(|a, b| if is_better(b, a, is_max) { b } else { a });
        let own = own.expect("a block has elements");
        if is_better(own, best, is_max) {
            (best, block) = (own, index);
        }
    }
    let start = block * BLOCK;
    #[allow(clippy::eq_op)]
    let is_best = |x: T| x == best || (x != x && best != best);
    let place = (start..len).find(|i| is_best(at(*i))).unwrap_or(0);
    (best, place)
}

/// The best numbers of neighbouring lines whose own elements have gaps, and their places. `best` and
/// `places` have one place for each line.
///
/// # Safety
/// The elements `row * stride + line` can be read, for `rows` rows and all lines.
#[inline(always)]
unsafe fn best_of_columns<T: Stored + PartialOrd>(
    from: *const T::Memory,
    stride: isize,
    rows: usize,
    best: &mut [T],
    places: &mut [u32],
    is_max: bool,
) {
    let lines = best.len();
    for index in 0..rows {
        // SAFETY: the caller vouches for the elements.
        let row =
            unsafe { std::slice::from_raw_parts(from.offset(index as isize * stride), lines) };
        if index == 0 {
            best.iter_mut().zip(row).for_each(|(best, x)| *best = T::read(*x));
            places.fill(0);
            continue;
        }
        for ((best, place), x) in best.iter_mut().zip(places.iter_mut()).zip(row) {
            let x = T::read(*x);
            let is_new = is_better(x, *best, is_max);
            *best = if is_new { x } else { *best };
            *place = if is_new { index as u32 } else { *place };
        }
    }
}

/// Lines that [`best_of_columns`] handles at a time.
const COLUMNS: usize = 256;

struct BestOfColumns<'a, T: Stored> {
    from: *const T::Memory,
    stride: isize,
    rows: usize,
    best: &'a mut [T],
    places: &'a mut [u32],
    is_max: bool,
}

impl<T: Stored + PartialOrd> Kernel for BestOfColumns<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let BestOfColumns { from, stride, rows, best, places, is_max } = self;
        // SAFETY: `best_of_lines` vouches for the elements.
        unsafe {
            if is_max {
                best_of_columns(from, stride, rows, best, places, true);
            } else {
                best_of_columns(from, stride, rows, best, places, false);
            }
        }
    }
}

struct BestOfLine<T: Stored>(*const T::Memory, isize, usize, bool);

impl<T: Stored + PartialOrd> Kernel for BestOfLine<T> {
    type Output = (T, usize);

    #[inline(always)]
    fn run<I: Isa>(self) -> (T, usize) {
        // SAFETY: `best_of_lines` vouches for the elements.
        unsafe { best_of_line(self.0, self.1, self.2, self.3) }
    }
}

/// The longest lines that [`best_of_lines`] turns around, and how many it takes at a time.
const SHORT: usize = 64;

/// Calls `write(line, best, place)` for each line of a run, whose operands end with the input.
///
/// # Safety
/// The `len` elements of each line, `stride` elements apart, can be read.
pub unsafe fn best_of_lines<T: Stored + PartialOrd, const N: usize>(
    from: SharedPtr,
    (stride, len): (isize, usize),
    run: Run<N>,
    is_max: bool,
    mut write: impl FnMut(isize, T, i64),
) {
    let from = from.get().cast_const().cast::<T::Memory>().wrapping_offset(run.offsets[N - 1]);
    if run.strides[N - 1] == 1 && stride != 1 && run.count > 1 && len <= u32::MAX as usize {
        let (mut best, mut places) = ([T::from_scalar(Scalar::Long(0)); COLUMNS], [0; COLUMNS]);
        for start in (0..run.count).step_by(COLUMNS) {
            let count = COLUMNS.min(run.count - start);
            let (best, places) = (&mut best[..count], &mut places[..count]);
            let from = from.wrapping_add(start);
            with_isa(BestOfColumns { from, stride, rows: len, best, places, is_max });
            for (i, (best, place)) in best.iter().zip(places).enumerate() {
                write((start + i) as isize, *best, i64::from(*place));
            }
        }
        return;
    }
    if stride == 1 && (2..=SHORT).contains(&len) && run.count >= 8 {
        // Whether the next number of a line is better is hard to predict. As columns, many lines are
        // searched at once without a branch.
        let mut turned = [const { MaybeUninit::<T::Memory>::uninit() }; SHORT * SHORT];
        let turned = turned.as_mut_ptr().cast::<T::Memory>();
        let (mut best, mut places) = ([T::from_scalar(Scalar::Long(0)); SHORT], [0; SHORT]);
        let row = (SHORT * size_of::<T>()) as isize;
        for start in (0..run.count).step_by(SHORT) {
            let count = SHORT.min(run.count - start);
            let (best, places) = (&mut best[..count], &mut places[..count]);
            let from = from.wrapping_offset(start as isize * run.strides[N - 1]);
            let line = run.strides[N - 1] * size_of::<T>() as isize;
            // SAFETY: the caller vouches for the elements, and the buffer has room for as many.
            unsafe { transpose_2d(from, line, turned, row, len, count) };
            let from = turned.cast_const();
            with_isa(BestOfColumns {
                from,
                stride: SHORT as isize,
                rows: len,
                best,
                places,
                is_max,
            });
            for (i, (best, place)) in best.iter().zip(places).enumerate() {
                write((start + i) as isize, *best, i64::from(*place));
            }
        }
        return;
    }
    for line in 0..run.count as isize {
        let from = from.wrapping_offset(line * run.strides[N - 1]);
        let (best, place) = with_isa(BestOfLine::<T>(from, stride, len, is_max));
        write(line, best, place as i64);
    }
}

fn arg_kernel(iter: &mut TensorIterator, is_max: bool, name: &str) -> Result<()> {
    at_dispatch_all_types!(iter.dtype(1), name, [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
        let locked = iter.lock()?;
        let nest: &LoopNest = &locked;
        let (out, from) = (nest.data_ptr(0), nest.data_ptr(1));
        let size = size_of::<T>() as i64;
        let in_elements = |stride: &i64| stride / size;
        // One dimension is reduced, and it is the first one. If the length is 1, nothing has to be
        // found in it.
        let len = nest.shape()[0] as usize;
        let stride = in_elements(&nest.strides(1)[0]) as isize;
        if nest.ndim() == 1 {
            // SAFETY: the operands are locked, and the loops stay inside them.
            let (_, place) = unsafe { arg_of_all::<T>(from, stride, len, is_max) };
            // SAFETY: as above.
            unsafe { out.get().cast::<i64>().write(place) };
            return Ok(());
        }
        let strides: Vec<i64> = nest.strides(1).iter().map(in_elements).collect();
        let outs: Vec<i64> = nest.strides(0).iter().map(|stride| stride / 8).collect();
        let lines = Lines::new(nest.shape(), 0, [&outs, &strides]);
        let grain_size = if super::loops::independent_results(nest) { grain::SIMPLE / len } else { usize::MAX };
        lines.parallel_for_each(grain_size, |run| {
            let out = out.get().cast::<i64>().wrapping_offset(run.offsets[0]);
            // SAFETY: as above. Every line has its own result.
            unsafe {
                best_of_lines::<T, 2>(from, (stride, len), run, is_max, |line, _, place| {
                    out.offset(line * run.strides[0]).write(place);
                });
            }
        });
        Ok(())
    })
}

/// The place of the best number of one line, which several threads search if it is long.
///
/// # Safety
/// The `len` elements, `stride` elements apart, can be read.
unsafe fn arg_of_all<T: Stored + PartialOrd>(
    from: SharedPtr,
    stride: isize,
    len: usize,
    is_max: bool,
) -> (T, i64) {
    const PART: usize = 32768;
    let part = |index: usize| {
        let start = index * PART;
        let from = from.get().cast_const().cast::<T::Memory>();
        let from = from.wrapping_offset(start as isize * stride);
        let part = BestOfLine::<T>(from, stride, PART.min(len - start), is_max);
        let (best, place) = with_isa(part);
        (best, (start + place) as i64)
    };
    let better = |a: (T, i64), b: (T, i64)| if is_better(b.0, a.0, is_max) { b } else { a };
    let ident = part(0);
    crate::engine::parallel_reduce(
        1..len.div_ceil(PART).max(1),
        1,
        ident,
        |parts, ident| parts.map(part).fold(ident, better),
        better,
    )
}

pub fn argmax_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    arg_kernel(iter, true, "argmax_cpu")
}

pub fn argmin_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    arg_kernel(iter, false, "argmin_cpu")
}

/// Writes for every element the sum or product of all up to it. Numbers of `f32` are added in `f64`,
/// as in the original.
fn cum_kernel<T: Stored, Sum: Copy + Send + Sync>(
    self_: &Tensor,
    dim: i64,
    out: &Tensor,
    start: Sum,
    f: impl Fn(Sum, T) -> Sum + Sync,
    convert: impl Fn(Sum) -> T + Sync,
) -> Result<()> {
    let operands = KernelOperands::new([(out, Access::Write), (self_, Access::Read)]);
    let locked = operands.lock()?;
    let dim = dim as usize;
    let ((sizes, to), (_, from)) = (nonempty(operands.meta(0)), nonempty(operands.meta(1)));
    let lines = Lines::new(&sizes, dim, [&to, &from]);
    let len = sizes[dim] as usize;
    let steps = [to[dim] as isize, from[dim] as isize];
    let ptrs = [locked.ptr(0), locked.ptr(1)];
    let grain_size =
        if super::loops::independent(&operands, 1) { grain::DIVISION / len } else { usize::MAX };
    lines.parallel_for_each(grain_size, |run| {
        let out = ptrs[0].get().cast::<T>().wrapping_offset(run.offsets[0]);
        let from = ptrs[1].get().cast_const().cast::<T::Memory>().wrapping_offset(run.offsets[1]);
        let step = |sum: Sum, line: usize, i: usize| {
            let place = |arg: usize| line as isize * run.strides[arg] + i as isize * steps[arg];
            // SAFETY: the operands are locked, and the loops stay inside them.
            unsafe {
                let sum = f(sum, T::read(*from.offset(place(1))));
                out.offset(place(0)).write(convert(sum));
                sum
            }
        };
        if grain_size == usize::MAX {
            // Writes from two lines can reach the same address. Complete each
            // line before starting the next one, as in the serial CPU kernel.
            for line in 0..run.count {
                (0..len).fold(start, |sum, i| step(sum, line, i));
            }
            return;
        }
        if run.strides == [1, 1] && steps != [1, 1] {
            // Lines next to each other are added together, a row at a time.
            for first in (0..run.count).step_by(COLUMNS) {
                let count = COLUMNS.min(run.count - first);
                let mut sums = [start; COLUMNS];
                for i in 0..len {
                    for (line, sum) in sums[..count].iter_mut().enumerate() {
                        *sum = step(*sum, first + line, i);
                    }
                }
            }
            return;
        }
        // Each sum waits for the one before it, so the processor has time for other lines.
        const LANES: usize = 8;
        let whole = run.count / LANES * LANES;
        for first in (0..whole).step_by(LANES) {
            let mut sums = [start; LANES];
            for i in 0..len {
                sums = from_fn(|line| step(sums[line], first + line, i));
            }
        }
        for line in whole..run.count {
            (0..len).fold(start, |sum, i| step(sum, line, i));
        }
    });
    Ok(())
}

macro_rules! cum_kernels {
    ($($kernel:ident, $name:literal, $start:literal, $integer:ident, |$a:ident, $b:ident| $f:expr;)*) => { $(
        pub fn $kernel(self_: &Tensor, dim: i64, out: &Tensor) -> Result<()> {
            let dtype = self_.dtype();
            if dtype.is_complex_type() {
                return torch2rust_aten::at_dispatch_complex_types!(dtype, $name,T => {
                    type Z = super::complex_kernel::Z;
                    cum_kernel(self_,dim,out,Z::new(f64::from($start),0.),|$a:Z,x:T| {
                        let $b:Z=torch2rust_c10::convert(x);
                        $f
                    },torch2rust_c10::convert::<T,Z>)
                });
            }
            if dtype.is_reduced_floating_type() {
                return torch2rust_aten::at_dispatch!(dtype, $name, [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
                    cum_kernel(self_, dim, out, $start as f32, |$a: f32, x: T| {
                        let $b = x.to_f32();
                        $f
                    }, T::from_f32)
                });
            }
            if dtype.is_floating_type() {
                return at_dispatch_floating_types!(dtype, $name, T => {
                    let f = |$a: f64, x: T| {
                        let $b = x.to_f64();
                        $f
                    };
                    cum_kernel(self_, dim, out, f64::from($start), f, <T as Real>::from_f64)
                });
            }
            at_dispatch_integral_types!(dtype, $name, T => {
                cum_kernel(self_, dim, out, $start as T, <T as Integer>::$integer, |sum| sum)
            })
        }
    )* };
}

cum_kernels! {
    cumsum_cpu_kernel, "cumsum_out_cpu", 0, wrapping_add, |a, b| a + b;
    cumprod_cpu_kernel, "cumprod_out_cpu", 1, wrapping_mul, |a, b| a * b;
}

pub fn std_kernel(iter: &mut TensorIterator, correction: f64) -> Result<()> {
    std_var_kernel_impl(iter, correction, true)
}

pub fn var_kernel(iter: &mut TensorIterator, correction: f64) -> Result<()> {
    std_var_kernel_impl(iter, correction, false)
}

/// Whether the elements of two operands are equal, which NaN never is (`cpu_equal`).
pub fn equal_kernel(iter: &mut TensorIterator) -> Result<bool> {
    if iter.common_dtype() == ScalarType::ComplexHalf {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "equal_cpu",
            ScalarType::ComplexHalf,
        ));
    }
    let locked = iter.lock()?;
    at_dispatch_stored_and_complex!(iter.common_dtype(), "equal_cpu", T => {
        type Memory = <T as Stored>::Memory;
        let differs = AtomicBool::new(false);
        for_each(&locked, grain::SIMPLE, &|ptrs, strides, size0, size1| {
            for j in 0..size1 {
                if differs.load(Ordering::Relaxed) {
                    return;
                }
                let place = |arg: usize| ptrs[arg].wrapping_offset((j * strides[2 + arg]) as isize);
                let at = |arg: usize, i: i64| {
                    let place = place(arg).wrapping_offset((i * strides[arg]) as isize);
                    // SAFETY: the operands are locked, and the loops stay inside them.
                    T::read(unsafe { *place.cast::<Memory>() })
                };
                // Looks at a block before it stops, so that the compiler can use vectors.
                for start in (0..size0).step_by(1024) {
                    let end = size0.min(start + 1024);
                    if !(start..end).fold(true, |equal, i| equal & (at(0, i) == at(1, i))) {
                        return differs.store(true, Ordering::Relaxed);
                    }
                }
            }
        });
        Ok(!differs.into_inner())
    })
}

fn norm_row<T: Real + Stored<Memory = T>>(nest: &LoopNest, order: f64) {
    if order == 0.0 {
        reduce_nest::<T>(nest, T::ZERO, CascadeSum(IsNotZero));
    } else if order == 1.0 {
        reduce_nest::<T>(nest, T::ZERO, CascadeSum(Abs));
    } else if order == 2.0 {
        reduce_nest::<T>(nest, T::ZERO, CascadeSum(Square));
        finish(nest, T::sqrt);
    } else if order == f64::INFINITY {
        reduce_nest::<T>(nest, T::ZERO, FoldVec { identity: T::ZERO, op: MaximumOfAbs });
    } else if order == f64::NEG_INFINITY {
        let identity = T::INFINITY;
        reduce_nest::<T>(nest, identity, FoldVec { identity, op: MinimumOfAbs });
    } else {
        let order = <T as Real>::from_f64(order);
        reduce_nest::<T>(nest, T::ZERO, CascadeSum(PowerOfAbs { order }));
        finish(nest, |sum| Real::powf(sum, T::ONE / order));
    }
}

fn std_row<T: Real>(nest: &LoopNest, correction: f64, take_sqrt: bool) {
    let count = nest.numel() as f64;
    let moments = |center: f64| {
        let dim = largest_dim(nest);
        let partial = Mutex::new(vec![[0.0; 2]; num_parts(nest, dim)]);
        for_each_part(nest, dim, |index, part| {
            let mut total = [0.0; 2];
            part.serial_for_each(0..part.numel(), |ptrs, strides, size0, size1| {
                for j in 0..size1 {
                    let from = ptrs[1].wrapping_offset((j * strides[3]) as isize).cast();
                    let (stride, len) = (strides[1] as isize, size0 as usize);
                    let row = with_isa(Moments::<T> { from, stride, len, center });
                    total = [total[0] + row[0], total[1] + row[1]];
                }
            });
            partial.lock().expect("no part panics")[index] = total;
        });
        let partial = partial.into_inner().expect("no part panics");
        partial.into_iter().fold([0.0; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    };
    let mean = moments(0.0)[0] / count;
    let [rest, squares] = moments(mean);
    let variance = (squares - rest * rest / count) / (count - correction).max(0.0);
    let result = if take_sqrt { variance.sqrt() } else { variance };
    // SAFETY: this is a result, which is locked for writing.
    unsafe { nest.data_ptr(0).get().cast::<T>().write(<T as Real>::from_f64(result)) };
}
