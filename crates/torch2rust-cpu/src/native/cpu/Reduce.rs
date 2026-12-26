// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cpu/Reduce.h
//   replaced aten/src/ATen/native/cpu/ReduceUtils.h
//   replaced aten/src/ATen/native/TensorIteratorReduce.cpp

//! The loops of kernels that combine the elements of dimensions.
//!
//! A kernel fills its output with the number that changes nothing, and then adds elements to it (or
//! takes the larger one, and so on) in any number of steps. [`reduce`] divides the elements into
//! steps and among threads, and [`Fold`] is what a step does to one result or to a row of them.
//!
//! Threads take different results if there are many. If there are few, the elements are divided into
//! parts with results of their own, which are combined in the end. The parts depend only on the
//! shape, so the result does not depend on the number of threads. In the original it does.

use super::loops::{Stored, VecOp, grain};
use super::vec::functional::{from_fn, inlined};
use super::vec::{Isa, Kernel, MAX_SIZE, Real, Vectorized, with_isa};
use crate::engine::parallel::available_threads;
use crate::engine::parallel_for_balanced;
use torch2rust_aten::{LoopNest, TensorIterator};
use torch2rust_c10::{DimVector, Element, Result, SharedPtr};

/// Elements in a part, if a few results are computed in parts.
const PART: usize = 32768;

/// The most results of which each part has its own copy.
const MAX_COPIED: usize = 64;

/// How a kernel combines elements.
pub trait Fold<T: Stored>: Copy + Send + Sync {
    /// Combines two results.
    fn combine(self, a: T, b: T) -> T;

    /// Combines the neighbouring elements from `from` on.
    ///
    /// # Safety
    /// `len` elements can be read.
    unsafe fn row<I: Isa>(self, from: *const T::Memory, len: usize) -> T;

    /// Combines each of the `columns` elements from `out` on with the elements of a column. The rows
    /// are `stride` bytes apart, and the elements of a row are neighbours.
    ///
    /// # Safety
    /// The elements can be read, and nobody else uses those of `out`.
    unsafe fn columns<I: Isa>(
        self,
        out: *mut T,
        from: *const T::Memory,
        stride: isize,
        rows: usize,
        columns: usize,
    );
}

/// The two loops of a step, with the reduced dimension first if there is one.
struct Step<'a, T, F> {
    fold: F,
    ptrs: &'a [*mut u8],
    strides: [isize; 4],
    sizes: [usize; 2],
    element: std::marker::PhantomData<T>,
}

impl<T: Stored, F: Fold<T>> Kernel for Step<'_, T, F> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let (out, from) = (self.ptrs[0], self.ptrs[1].cast_const());
        let [mut out0, mut from0, mut out1, mut from1] = self.strides;
        let [mut size0, mut size1] = self.sizes;
        if out0 != 0 && out1 == 0 {
            (out0, out1, from0, from1) = (out1, out0, from1, from0);
            (size0, size1) = (size1, size0);
        }
        // SAFETY: `reduce` holds the locks of the operands, whose elements are of this type, and the
        // loops stay inside them.
        unsafe {
            if out0 != 0 {
                // No dimension is reduced: each result gets one element.
                for j in 0..size1 as isize {
                    let (out, from) = (out.offset(j * out1), from.offset(j * from1));
                    block::<T, F, I>(self.fold, out, [out0, 0, from0], from, 1, size0);
                }
            } else {
                block::<T, F, I>(self.fold, out, [out1, from0, from1], from, size0, size1);
            }
        }
    }
}

/// Combines `rows` elements with each of `columns` results. The strides are those of the results, of
/// the rows and of the columns, in bytes.
///
/// # Safety
/// The elements can be read, and nobody else uses the results.
#[inline(always)]
unsafe fn block<T: Stored, F: Fold<T>, I: Isa>(
    fold: F,
    out: *mut u8,
    [out_stride, row_stride, column_stride]: [isize; 3],
    from: *const u8,
    rows: usize,
    columns: usize,
) {
    let size = size_of::<T>() as isize;
    // SAFETY: the places are those that the caller vouches for.
    unsafe {
        if row_stride != size && column_stride == size && out_stride == size {
            return fold.columns::<I>(out.cast(), from.cast(), row_stride, rows, columns);
        }
        for column in 0..columns as isize {
            let out = out.offset(column * out_stride).cast::<T>();
            let from = from.offset(column * column_stride);
            let old = T::read(*out.cast::<T::Memory>());
            if row_stride == size {
                out.write(fold.combine(old, fold.row::<I>(from.cast(), rows)));
            } else {
                out.write(spread_row::<T, F, I>(fold, old, from, row_stride, rows));
            }
        }
    }
}

/// Combines elements with gaps between them, which pass through a buffer.
///
/// # Safety
/// The elements can be read.
#[inline(always)]
unsafe fn spread_row<T: Stored, F: Fold<T>, I: Isa>(
    fold: F,
    mut result: T,
    from: *const u8,
    stride: isize,
    len: usize,
) -> T {
    const CHUNK: usize = 256;
    // SAFETY: the caller vouches for the elements, of which the first one exists.
    let mut buffer = [unsafe { *from.cast::<T::Memory>() }; CHUNK];
    for start in (0..len).step_by(CHUNK) {
        let len = CHUNK.min(len - start);
        for (i, place) in buffer[..len].iter_mut().enumerate() {
            // SAFETY: as above.
            *place = unsafe { *from.offset((start + i) as isize * stride).cast() };
        }
        // SAFETY: the buffer has these elements.
        result = fold.combine(result, unsafe { fold.row::<I>(buffer.as_ptr(), len) });
    }
    result
}

/// Combines the elements of the second operand into the first. `identity` changes nothing when it is
/// combined with a number.
pub fn reduce<T: Stored>(iter: &TensorIterator, identity: T, fold: impl Fold<T>) -> Result<()> {
    debug_assert_eq!([iter.dtype(0), iter.dtype(1)], [T::SCALAR_TYPE; 2]);
    let locked = iter.lock()?;
    reduce_nest(&locked, identity, fold);
    Ok(())
}

/// [`reduce`] for loops whose memory is locked already.
pub fn reduce_nest<T: Stored>(nest: &LoopNest, identity: T, fold: impl Fold<T>) {
    let step = |ptrs: &[*mut u8], strides: &[i64], size0: i64, size1: i64| {
        with_isa(Step {
            fold,
            ptrs,
            strides: from_fn(|i| strides[i] as isize),
            sizes: [size0 as usize, size1 as usize],
            element: std::marker::PhantomData,
        });
    };
    let (numel, results) = (nest.numel() as usize, nest.num_output_elements() as usize);
    let is_reduced = |dim: &usize| nest.strides(0)[*dim] == 0;
    let largest = |dims: &mut dyn Iterator<Item = usize>| dims.max_by_key(|dim| nest.shape()[*dim]);

    if numel / results.max(1) > PART && results <= MAX_COPIED {
        let dim = largest(&mut (0..nest.ndim()).filter(is_reduced)).expect("something is reduced");
        return reduce_in_parts(nest, dim, results, identity, &fold, &step);
    }
    fill_output(nest, identity);
    if numel > grain::SIMPLE
        && available_threads() > 1
        && super::loops::independent_results(nest)
        && let Some(dim) = largest(&mut (0..nest.ndim()).filter(|dim| !is_reduced(dim)))
    {
        let size = nest.shape()[dim] as usize;
        let grain_size = (grain::SIMPLE * size).div_ceil(numel);
        return parallel_for_balanced(0..size, grain_size, |range| {
            let mut part = nest.clone();
            part.narrow(dim, range.start as i64, range.len() as i64);
            part.serial_for_each(0..part.numel(), step);
        });
    }
    nest.serial_for_each(0..numel as i64, step);
}

/// The loops over the results.
fn output_dims(nest: &LoopNest) -> impl Iterator<Item = (i64, i64)> {
    let dims = nest.shape().iter().zip(nest.strides(0));
    dims.filter(|(_, stride)| **stride != 0).map(|(size, stride)| (*size, *stride))
}

/// Calls `f` with the place of each result.
pub fn for_each_result(nest: &LoopNest, mut f: impl FnMut(*mut u8)) {
    let dims: Vec<(i64, i64)> = output_dims(nest).collect();
    let start = nest.data_ptr(0);
    let results: i64 = dims.iter().map(|(size, _)| size).product();
    for index in 0..results {
        let mut rest = index;
        let offset = dims.iter().map(|(size, stride)| {
            let place = rest % size;
            rest /= size;
            place * stride
        });
        f(start.byte_offset(offset.sum()).get());
    }
}

fn fill_output<T: Element>(nest: &LoopNest, value: T) {
    // SAFETY: every place is a result, which is locked for writing.
    for_each_result(nest, |place| unsafe { place.cast::<T>().write(value) });
}

/// The dimension along which a reduction to one result is divided into parts.
pub fn largest_dim(nest: &LoopNest) -> usize {
    (0..nest.ndim()).max_by_key(|dim| nest.shape()[*dim]).unwrap_or(0)
}

/// The size of `dim`, and the length of the parts along it, so that each has about [`PART`] elements.
/// Loops without dimensions run once.
fn size_and_part(nest: &LoopNest, dim: usize) -> (usize, usize) {
    let size = nest.shape().get(dim).map_or(1, |size| *size as usize);
    (size, size.div_ceil((nest.numel() as usize).div_ceil(PART).clamp(1, size.max(1))).max(1))
}

/// How many parts [`for_each_part`] makes.
pub fn num_parts(nest: &LoopNest, dim: usize) -> usize {
    let (size, part_size) = size_and_part(nest, dim);
    size.div_ceil(part_size)
}

/// Calls `f` with the number and the loops of each part along `dim`, on several threads. The parts
/// depend only on the shape.
pub fn for_each_part(nest: &LoopNest, dim: usize, f: impl Fn(usize, &mut LoopNest) + Sync) {
    let (size, part_size) = size_and_part(nest, dim);
    parallel_for_balanced(0..num_parts(nest, dim), 1, |range| {
        for index in range {
            let start = index * part_size;
            let mut part = nest.clone();
            if part_size < size {
                part.narrow(dim, start as i64, part_size.min(size - start) as i64);
            }
            f(index, &mut part);
        }
    });
}

fn reduce_in_parts<T: Stored>(
    nest: &LoopNest,
    dim: usize,
    results: usize,
    identity: T,
    fold: &impl Fold<T>,
    step: &(impl Fn(&[*mut u8], &[i64], i64, i64) + Sync),
) {
    let parts = num_parts(nest, dim);
    // The results of a part are neighbours, in the order of `for_each_result`.
    let mut next = size_of::<T>() as i64;
    let strides: DimVector = (0..nest.ndim())
        .map(|dim| {
            let is_reduced = nest.strides(0)[dim] == 0;
            let stride = if is_reduced { 0 } else { next };
            next *= if is_reduced { 1 } else { nest.shape()[dim] };
            stride
        })
        .collect();
    let mut partial = vec![identity; parts * results];
    let place = SharedPtr::new(partial.as_mut_ptr().cast());
    for_each_part(nest, dim, |index, part| {
        let own = place.byte_offset((index * results * size_of::<T>()) as i64);
        part.set_operand(0, own, &strides);
        part.serial_for_each(0..part.numel(), step);
    });
    let mut index = 0;
    for_each_result(nest, |place| {
        let own = (0..parts).map(|part| partial[part * results + index]);
        let result = own.reduce(|a, b| fold.combine(a, b)).unwrap_or(identity);
        // SAFETY: this is a result, which is locked for writing.
        unsafe { place.cast::<T>().write(result) };
        index += 1;
    });
}

/// Combines numbers with a function of two vectors that does not care about the order, such as the
/// maximum.
#[derive(Clone, Copy)]
pub struct FoldVec<T, Op> {
    pub identity: T,
    pub op: Op,
}

impl<T: Real + Stored<Memory = T>, Op: VecOp<T, 2>> Fold<T> for FoldVec<T, Op> {
    #[inline(always)]
    fn combine(self, a: T, b: T) -> T {
        // Through the same function, whose results for NaN and zeros can differ from others.
        struct Pair<T, Op>(Op, T, T);
        impl<T: Real, Op: VecOp<T, 2>> Kernel for Pair<T, Op> {
            type Output = T;
            #[inline(always)]
            fn run<I: Isa>(self) -> T {
                let pair = [T::Vec::<I>::splat(self.1), T::Vec::<I>::splat(self.2)];
                self.0.call(pair).first()
            }
        }
        with_isa(Pair(self.op, a, b))
    }

    #[inline(always)]
    unsafe fn row<I: Isa>(self, from: *const T, len: usize) -> T {
        const VECTORS: usize = 8;
        let size = T::Vec::<I>::SIZE;
        let identity = T::Vec::<I>::splat(self.identity);
        let mut sums = [identity; VECTORS];
        let mut i = 0;
        // SAFETY: the loops stay below `len`, for which the caller vouches.
        unsafe {
            while i + VECTORS * size <= len {
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = self.op.call([*sum, T::Vec::<I>::loadu(from.add(i + k * size))]);
                }
                i += VECTORS * size;
            }
            while i + size <= len {
                sums[0] = self.op.call([sums[0], T::Vec::<I>::loadu(from.add(i))]);
                i += size;
            }
            if i < len {
                // The empty lanes get the identity.
                let mut rest = [self.identity; MAX_SIZE];
                std::ptr::copy_nonoverlapping(from.add(i), rest.as_mut_ptr(), len - i);
                sums[0] = self.op.call([sums[0], T::Vec::<I>::loadu(rest.as_ptr())]);
            }
        }
        for distance in [4, 2, 1] {
            for k in 0..distance {
                sums[k] = self.op.call([sums[k], sums[k + distance]]);
            }
        }
        sums[0].combine(inlined!(|a, b| self.op.call([a, b])))
    }

    #[inline(always)]
    unsafe fn columns<I: Isa>(
        self,
        out: *mut T,
        from: *const T,
        stride: isize,
        rows: usize,
        columns: usize,
    ) {
        let size = T::Vec::<I>::SIZE;
        for row in 0..rows as isize {
            let from = from.wrapping_byte_offset(row * stride);
            let mut i = 0;
            // SAFETY: the loops stay below `columns`, for which the caller vouches.
            unsafe {
                while i + size <= columns {
                    let (old, new) = (T::Vec::<I>::loadu(out.add(i)), from.add(i));
                    self.op.call([old, T::Vec::<I>::loadu(new)]).storeu(out.add(i));
                    i += size;
                }
                if i < columns {
                    let left = columns - i;
                    let old = T::Vec::<I>::loadu_first(out.add(i), left);
                    let new = T::Vec::<I>::loadu_first(from.add(i), left);
                    self.op.call([old, new]).storeu_first(out.add(i), left);
                }
            }
        }
    }
}

/// Combines elements of any type with a function that does not care about the order. The compiler
/// makes vectors of the loops.
#[derive(Clone, Copy)]
pub struct FoldSingle<T, F> {
    pub identity: T,
    pub f: F,
}

impl<T: Stored, F: Fn(T, T) -> T + Copy + Send + Sync> Fold<T> for FoldSingle<T, F> {
    #[inline(always)]
    fn combine(self, a: T, b: T) -> T {
        (self.f)(a, b)
    }

    #[inline(always)]
    unsafe fn row<I: Isa>(self, from: *const T::Memory, len: usize) -> T {
        const LANES: usize = 32;
        // SAFETY: the caller vouches for the elements.
        let elements = unsafe { std::slice::from_raw_parts(from, len) };
        let (chunks, rest) = elements.as_chunks::<LANES>();
        let mut results = [self.identity; LANES];
        for chunk in chunks {
            for (result, x) in results.iter_mut().zip(chunk) {
                *result = (self.f)(*result, T::read(*x));
            }
        }
        let rest = rest.iter().fold(self.identity, |a, x| (self.f)(a, T::read(*x)));
        results.into_iter().fold(rest, self.f)
    }

    #[inline(always)]
    unsafe fn columns<I: Isa>(
        self,
        out: *mut T,
        from: *const T::Memory,
        stride: isize,
        rows: usize,
        columns: usize,
    ) {
        // SAFETY: the results are written before they are combined, and nobody else uses them.
        let out = unsafe { std::slice::from_raw_parts_mut(out, columns) };
        for row in 0..rows as isize {
            // SAFETY: the caller vouches for the elements, which do not overlap the results.
            let row = unsafe {
                std::slice::from_raw_parts(from.wrapping_byte_offset(row * stride), columns)
            };
            for (result, x) in out.iter_mut().zip(row) {
                *result = (self.f)(*result, T::read(*x));
            }
        }
    }
}

/// Combines all neighbouring elements from `from` on, on several threads if there are many.
///
/// # Safety
/// `len` elements can be read, and at least one exists.
pub unsafe fn reduce_all<T: Stored>(
    from: SharedPtr,
    len: usize,
    identity: T,
    fold: impl Fold<T>,
) -> T {
    struct Row<T, F>(F, SharedPtr, usize, std::marker::PhantomData<T>);
    impl<T: Stored, F: Fold<T>> Kernel for Row<T, F> {
        type Output = T;
        #[inline(always)]
        fn run<I: Isa>(self) -> T {
            // SAFETY: the parts below lie inside the elements that the caller vouches for.
            unsafe { self.0.row::<I>(self.1.get().cast_const().cast(), self.2) }
        }
    }
    let row = |start: usize, len: usize| {
        let from = from.byte_offset((start * size_of::<T>()) as i64);
        with_isa(Row(fold, from, len, std::marker::PhantomData))
    };
    if len <= PART {
        return row(0, len);
    }
    let mut partial = vec![identity; len.div_ceil(PART)];
    let place = SharedPtr::new(partial.as_mut_ptr().cast());
    parallel_for_balanced(0..partial.len(), 1, |range| {
        for index in range {
            let start = index * PART;
            let result = row(start, PART.min(len - start));
            // SAFETY: the place of this part belongs to this thread alone.
            unsafe { place.get().cast::<T>().add(index).write(result) };
        }
    });
    partial.into_iter().reduce(|a, b| fold.combine(a, b)).unwrap_or(identity)
}

/// Calls `f` for each result with the loops over the elements that are reduced to it, on several
/// threads if there are many elements.
pub fn foreach_reduced_elt(nest: &LoopNest, f: impl Fn(&LoopNest) + Sync) {
    let results = nest.num_output_elements() as usize;
    if results == 1 {
        return f(nest);
    }
    let reduced = nest.num_reduce_dims();
    let elements = nest.numel() as usize / results.max(1);
    let grain_size = if super::loops::independent_results(nest) {
        grain::SIMPLE.div_ceil(elements.max(1))
    } else {
        usize::MAX
    };
    parallel_for_balanced(0..results, grain_size, |range| {
        for index in range {
            let mut rest = index as i64;
            let places: DimVector = nest.shape()[reduced..]
                .iter()
                .map(|size| {
                    let place = rest % size;
                    rest /= size;
                    place
                })
                .collect();
            let mut part = nest.clone();
            part.select_all_keeping_dim(reduced, &places);
            f(&part);
        }
    });
}
