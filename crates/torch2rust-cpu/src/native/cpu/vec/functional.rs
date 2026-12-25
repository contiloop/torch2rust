// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported   aten/src/ATen/cpu/vec/functional.h
//   ported   aten/src/ATen/cpu/vec/functional_base.h
//   replaced aten/src/ATen/cpu/vec/functional_bfloat16.h

//! Loops over neighbouring numbers, for kernels that make several passes over a row.
//!
//! The original has a function for every number of inputs (`map`, `map2`, `map2_reduce_all` and so
//! on). Here the number is a parameter.

use super::vec_base::{MAX_SIZE, Real, Vectorized};
use std::mem::MaybeUninit;

/// A closure that is always inlined, for the argument of a call. Rust has no such attribute for closures
/// in other places.
///
/// Any closure that computes with more than a few vectors needs it. The compiler may leave it as a function
/// of its own otherwise, which is compiled without the special instructions and calls each of them as a
/// function. `tests::no_instruction_is_a_function` finds such calls on x86.
macro_rules! inlined {
    ($($closure:tt)*) => {
        #[inline(always)]
        $($closure)*
    };
}
pub(crate) use inlined;

/// Like `std::array::from_fn`, for vectors. That one calls functions that are not always inlined, and
/// those are compiled without the special instructions.
#[inline(always)]
pub fn from_fn<T: Copy, const N: usize>(mut f: impl FnMut(usize) -> T) -> [T; N] {
    let mut array = [const { MaybeUninit::uninit() }; N];
    let mut i = 0;
    while i < N {
        array[i] = MaybeUninit::new(f(i));
        i += 1;
    }
    // SAFETY: the loop has written every element.
    unsafe { (&raw const array).cast::<[T; N]>().read() }
}

/// The sum of the lanes of four vectors.
#[inline(always)]
pub fn sum_of_four<V: Vectorized>([a, b, c, d]: [V; 4]) -> V::Element {
    ((a + b) + (c + d)).sum()
}

/// Writes `f` of the inputs to `len` neighbouring places.
///
/// # Safety
/// The inputs have `len` numbers, which are at the same places as those of `out` or do not overlap
/// them. Nobody else uses those of `out`.
#[inline(always)]
pub unsafe fn map<V: Vectorized, const N: usize>(
    out: *mut V::Element,
    from: [*const V::Element; N],
    len: usize,
    f: impl Fn([V; N]) -> V,
) {
    // SAFETY: passed on.
    unsafe {
        map_reduce(out, from, len, V::zero(), inlined!(|x, sum| (f(x), sum)), inlined!(|a, _| a));
    }
}

/// Combines `len` neighbouring numbers of the inputs. `f` adds vectors to a result that begins with
/// `start`, and `combine` joins two results.
///
/// # Safety
/// The inputs have `len` numbers.
#[inline(always)]
pub unsafe fn reduce_all<V: Vectorized, const N: usize>(
    from: [*const V::Element; N],
    len: usize,
    start: V,
    f: impl Fn(V, [V; N]) -> V,
    combine: impl Fn(V, V) -> V,
) -> V {
    let mut results = [start; 4];
    let mut i = 0;
    // SAFETY: the loops stay below `len`, for which the caller vouches.
    unsafe {
        while i + 4 * V::SIZE <= len {
            for (k, result) in results.iter_mut().enumerate() {
                *result = f(*result, load(from, i + k * V::SIZE));
            }
            i += 4 * V::SIZE;
        }
        while i + V::SIZE <= len {
            results[0] = f(results[0], load(from, i));
            i += V::SIZE;
        }
        if i < len {
            let left = len - i;
            let x = load_first(from, i, left);
            results[1] = V::select(lanes_below::<V>(left), f(results[1], x), results[1]);
        }
    }
    combine(combine(results[0], results[1]), combine(results[2], results[3]))
}

/// A vector of each input, from the place `i` on.
///
/// # Safety
/// The inputs have that many numbers.
#[inline(always)]
pub unsafe fn load<V: Vectorized, const N: usize>(
    from: [*const V::Element; N],
    i: usize,
) -> [V; N] {
    // SAFETY: passed on.
    from_fn(inlined!(|arg| unsafe { V::loadu(from[arg].add(i)) }))
}

/// The same for the first `count` lanes.
///
/// # Safety
/// As for [`load`]. `count` is between 1 and the size of a vector.
#[inline(always)]
pub unsafe fn load_first<V: Vectorized, const N: usize>(
    from: [*const V::Element; N],
    i: usize,
    count: usize,
) -> [V; N] {
    // SAFETY: passed on.
    from_fn(inlined!(|arg| unsafe { V::loadu_first(from[arg].add(i), count) }))
}

/// [`map`] that also combines what it writes, or anything else, into a result that begins with
/// `start`. `f` gets the inputs and the result so far.
///
/// # Safety
/// As for [`map`].
#[inline(always)]
pub unsafe fn map_reduce<V: Vectorized, const N: usize>(
    out: *mut V::Element,
    from: [*const V::Element; N],
    len: usize,
    start: V,
    f: impl Fn([V; N], V) -> (V, V),
    combine: impl Fn(V, V) -> V,
) -> V {
    let mut results = [start; 4];
    let mut i = 0;
    // SAFETY: the loops stay below `len`, for which the caller vouches.
    unsafe {
        while i + 4 * V::SIZE <= len {
            let pairs: [(V, V); 4] =
                from_fn(inlined!(|k| f(load(from, i + k * V::SIZE), results[k])));
            for (k, (value, result)) in pairs.iter().enumerate() {
                value.storeu(out.add(i + k * V::SIZE));
                results[k] = *result;
            }
            i += 4 * V::SIZE;
        }
        while i + V::SIZE <= len {
            let (value, result) = f(load(from, i), results[0]);
            value.storeu(out.add(i));
            results[0] = result;
            i += V::SIZE;
        }
        if i < len {
            let left = len - i;
            let (value, result) = f(load_first(from, i, left), results[1]);
            value.storeu_first(out.add(i), left);
            results[1] = V::select(lanes_below::<V>(left), result, results[1]);
        }
    }
    combine(combine(results[0], results[1]), combine(results[2], results[3]))
}

/// A mask for the first `count` lanes, which are at least one and not more than there are.
#[inline(always)]
pub fn lanes_below<V: Vectorized>(count: usize) -> V::Bits {
    let ones = [V::Element::ONE; MAX_SIZE];
    // SAFETY: the array is at least as long as a vector.
    unsafe { V::loadu_first(ones.as_ptr(), count) }.eq(V::one())
}
