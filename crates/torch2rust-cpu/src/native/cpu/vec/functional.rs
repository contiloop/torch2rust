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
use std::array::from_fn;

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
        map_reduce(out, from, len, V::zero(), |x, sum| (f(x), sum), |a, _| a);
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
    let load = |i: usize| -> [V; N] {
        // SAFETY: the loops stay below `len`, for which the caller vouches.
        from_fn(|arg| unsafe { V::loadu(from[arg].add(i)) })
    };
    let mut results = [start; 4];
    let mut i = 0;
    while i + 4 * V::SIZE <= len {
        results = from_fn(|k| f(results[k], load(i + k * V::SIZE)));
        i += 4 * V::SIZE;
    }
    while i + V::SIZE <= len {
        results[0] = f(results[0], load(i));
        i += V::SIZE;
    }
    if i < len {
        let left = len - i;
        // SAFETY: as above.
        let x = from_fn(|arg| unsafe { V::loadu_first(from[arg].add(i), left) });
        results[1] = V::select(lanes_below::<V>(left), f(results[1], x), results[1]);
    }
    combine(combine(results[0], results[1]), combine(results[2], results[3]))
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
        let load = |i: usize| -> [V; N] { from_fn(|arg| V::loadu(from[arg].add(i))) };
        while i + 4 * V::SIZE <= len {
            let pairs: [(V, V); 4] = from_fn(|k| f(load(i + k * V::SIZE), results[k]));
            for (k, (value, result)) in pairs.into_iter().enumerate() {
                value.storeu(out.add(i + k * V::SIZE));
                results[k] = result;
            }
            i += 4 * V::SIZE;
        }
        while i + V::SIZE <= len {
            let (value, result) = f(load(i), results[0]);
            value.storeu(out.add(i));
            results[0] = result;
            i += V::SIZE;
        }
        if i < len {
            let left = len - i;
            let x = from_fn(|arg| V::loadu_first(from[arg].add(i), left));
            let (value, result) = f(x, results[1]);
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
