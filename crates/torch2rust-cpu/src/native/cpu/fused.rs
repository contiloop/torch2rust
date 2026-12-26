// SPDX-License-Identifier: BSD-3-Clause

//! The loop of the kernels that update a parameter together with the state of its optimizer. The
//! original writes it out in every kernel.

use super::vec::functional::{from_fn, inlined, map};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::parallel_for_balanced;
use torch2rust_aten::KernelOperands;
use torch2rust_c10::Result;

/// Where the gradient is among the operands. It is only read.
const GRAD: usize = 1;

/// The new values of a parameter and its state.
pub trait Update<T: Real, const N: usize>: Copy + Send + Sync {
    /// Gets the old values and the gradient in the order of
    /// [`torch2rust_aten::native::foreach_utils::FusedKernels`], and returns the new ones at the same
    /// places. What it returns for the gradient is ignored. Mark it `#[inline(always)]`.
    fn call<V: Vectorized<Element = T>>(self, x: [V; N]) -> [V; N];
}

/// A part of the elements.
struct Part<U, T, const N: usize> {
    update: U,
    grad_scale: Option<T>,
    lines: [*mut T; N],
    len: usize,
}

impl<U: Update<T, N>, T: Real, const N: usize> Kernel for Part<U, T, N> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Part { update, grad_scale, lines, len } = self;
        // SAFETY: `update_parameter` holds the locks of the lines, which have `len` numbers from here on.
        unsafe {
            if let Some(scale) = grad_scale {
                let grad = lines[GRAD];
                map(
                    grad,
                    [grad.cast_const()],
                    len,
                    inlined!(|[x]: [T::Vec<I>; 1]| x / T::Vec::<I>::splat(scale)),
                );
            }
            update_lines::<T::Vec<I>, N>(lines, len, inlined!(|x| update.call(x)));
        }
    }
}

/// # Safety
/// The lines have `len` numbers and share none with each other, or each with the one at the same place.
/// Nobody else uses them, except that others may read the gradient.
#[inline(always)]
unsafe fn update_lines<V: Vectorized, const N: usize>(
    lines: [*mut V::Element; N],
    len: usize,
    f: impl Fn([V; N]) -> [V; N],
) {
    let is_written = |arg: &usize| *arg != GRAD;
    let mut i = 0;
    // SAFETY: the loops stay below `len`, for which the caller vouches.
    unsafe {
        while i + V::SIZE <= len {
            let old = from_fn(inlined!(|arg| V::loadu(lines[arg].add(i))));
            let new = f(old);
            for arg in (0..N).filter(is_written) {
                new[arg].storeu(lines[arg].add(i));
            }
            i += V::SIZE;
        }
        if i < len {
            let left = len - i;
            let old = from_fn(inlined!(|arg| V::loadu_first(lines[arg].add(i), left)));
            let new = f(old);
            for arg in (0..N).filter(is_written) {
                new[arg].storeu_first(lines[arg].add(i), left);
            }
        }
    }
}

/// Updates one parameter, on several threads if it has more than `grain_size` elements. The gradient is
/// first divided by `grad_scale` in its own memory.
pub fn update_parameter<T: Real, const N: usize>(
    operands: &KernelOperands,
    grad_scale: Option<f64>,
    grain_size: usize,
    update: impl Update<T, N>,
) -> Result<()> {
    let numel = operands.meta(0).numel() as usize;
    let locked = super::opmath::MathOperands::lock(operands)?;
    let starts: [_; N] = from_fn(|arg| locked.ptr(arg));
    let grad_scale = grad_scale.map(T::from_f64);
    let update_range = |begin: usize, len: usize| {
        let lines: [*mut T; N] = from_fn(|arg| starts[arg].get().cast::<T>().wrapping_add(begin));
        with_isa(Part { update, grad_scale, lines, len });
    };
    if numel <= grain_size {
        update_range(0, numel);
    } else {
        parallel_for_balanced(0..numel, grain_size, |range| update_range(range.start, range.len()));
    }
    Ok(())
}
