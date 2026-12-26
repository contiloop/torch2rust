// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/cpu/SoftMaxKernel.cpp
//   ported  aten/src/ATen/native/cpu/SoftmaxKernel.h
//   merged  aten/src/ATen/native/cpu/LogSoftmaxKernelImpl.h

//! `softmax`, its logarithm, and their gradients.
//!
//! A line whose elements are neighbours is computed by itself. Otherwise up to `COLUMNS` lines next
//! to each other are computed together, one row after the other.

use super::lines::{Lines, Run, nonempty};
use super::loops::grain;
use super::vec::functional::{self, inlined, map, map_reduce, reduce_all};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_opmath};
use torch2rust_c10::{Access, Result, ScalarType};

/// Lines that are computed together.
const COLUMNS: usize = 256;

/// What is computed from the inputs `x`, or `[grad, y]`, whose sums run over a line.
#[derive(Debug, Clone, Copy)]
enum Function {
    /// `e^x / sum(e^x)`
    Softmax,
    /// `x - log(sum(e^x))`
    LogSoftmax,
    /// `(grad - sum(grad * y)) * y`
    SoftmaxBackward,
    /// `grad - e^y * sum(grad)`
    LogSoftmaxBackward,
}

use Function::*;

/// The operands of a run, of which the first is the output.
struct Loops<T, const N: usize, const OPERANDS: usize> {
    function: Function,
    dtype: ScalarType,
    out: *mut T,
    from: [*const T; N],
    /// The strides along the dimension.
    steps: [isize; OPERANDS],
    len: usize,
    run: Run<OPERANDS>,
}

impl<T: Real, const N: usize, const OPERANDS: usize> Kernel for Loops<T, N, OPERANDS> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Loops { function, dtype, out, from, steps, len, run } = self;
        let first = |line: isize| {
            let at = |arg: usize| run.offsets[arg] + line * run.strides[arg];
            let inputs = std::array::from_fn(|i| from[i].wrapping_offset(at(i + 1)));
            (out.wrapping_offset(at(0)), inputs)
        };
        // SAFETY: `kernel` holds the locks of the operands, and the lines lie inside them.
        unsafe {
            if steps == [1; OPERANDS] {
                for line in 0..run.count as isize {
                    let (out, from) = first(line);
                    one_line::<T::LongVec<I>, N>(function, dtype, out, from, len);
                }
            } else if run.strides == [1; OPERANDS] {
                for line in (0..run.count).step_by(COLUMNS) {
                    let (out, from) = first(line as isize);
                    let columns = COLUMNS.min(run.count - line);
                    let steps = (steps[0], std::array::from_fn(|i| steps[i + 1]));
                    columns_together::<T::LongVec<I>, N>(
                        function, dtype, out, from, steps, len, columns,
                    );
                }
            } else {
                // An output with gaps, which only a user can give.
                let mut buffers = vec![T::ZERO; OPERANDS * len];
                for line in 0..run.count as isize {
                    let (out, from) = first(line);
                    for (arg, from) in from.iter().enumerate() {
                        for i in 0..len {
                            buffers[(arg + 1) * len + i] =
                                *from.wrapping_offset(i as isize * steps[arg + 1]);
                        }
                    }
                    let (result, inputs) = buffers.split_at_mut(len);
                    let inputs = std::array::from_fn(|i| inputs[i * len..].as_ptr());
                    one_line::<T::LongVec<I>, N>(function, dtype, result.as_mut_ptr(), inputs, len);
                    for (i, value) in result.iter().enumerate() {
                        out.wrapping_offset(i as isize * steps[0]).write(*value);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn add<V: Vectorized>(a: V, b: V) -> V {
    a + b
}

/// The sum of `f` over a line, added in `f64`. Gradients have both signs, so the sum of many can be much
/// smaller than its parts, and in `f32` it would lose digits that the result needs. `f` of zeros is
/// zero.
///
/// # Safety
/// The inputs have `len` numbers.
#[inline(always)]
unsafe fn wide_sum<V: Vectorized, const N: usize>(
    from: [*const V::Element; N],
    len: usize,
    f: impl Fn([V; N]) -> V,
) -> V::Element {
    let mut sums = [V::Double::zero(); 2];
    for i in (0..len).step_by(V::SIZE) {
        let count = V::SIZE.min(len - i);
        // SAFETY: the loop stays below `len`, for which the caller vouches.
        let x = functional::from_fn(inlined!(|arg| unsafe {
            if count == V::SIZE {
                V::loadu(from[arg].add(i))
            } else {
                V::loadu_first(from[arg].add(i), count)
            }
        }));
        let halves = f(x).widen();
        sums = [sums[0] + halves[0], sums[1] + halves[1]];
    }
    // The halves of a vector of `f64` are both the whole vector.
    let is_double = V::Double::SIZE == V::SIZE;
    let total = if is_double { sums[0] } else { sums[0] + sums[1] };
    V::Element::from_f64(total.sum())
}

/// # Safety
/// The inputs have `len` numbers, and nobody else uses those of `out`.
#[inline(always)]
unsafe fn one_line<V: Vectorized, const N: usize>(
    function: Function,
    dtype: ScalarType,
    out: *mut V::Element,
    from: [*const V::Element; N],
    len: usize,
) {
    // SAFETY: passed on.
    unsafe {
        match function {
            Softmax | LogSoftmax => {
                let x = [from[0]];
                let lowest = V::splat(-V::Element::INFINITY);
                let max =
                    reduce_all(x, len, lowest, inlined!(|max, [x]| x.maximum(max)), V::maximum);
                // Through a vector, because NaN has to stay.
                let max = V::splat(max.largest());
                if let Softmax = function {
                    let total = map_reduce(
                        out,
                        x,
                        len,
                        V::zero(),
                        inlined!(|[x], sum| {
                            let y = (x - max).exp();
                            (y, sum + y)
                        }),
                        add,
                    );
                    let scale = V::splat(V::Element::ONE / total.sum());
                    map(out, [out.cast_const()], len, inlined!(|[y]: [V; 1]| y * scale));
                } else {
                    let total = reduce_all(
                        x,
                        len,
                        V::zero(),
                        inlined!(|sum, [x]| sum + (x - max).exp()),
                        add,
                    );
                    // LogSoftmaxKernelImpl stores the row sum and its logarithm
                    // in scalar_t, even though the reduction itself is wider.
                    let total = if dtype.is_reduced_floating_type() {
                        let sum = super::opmath::round(total.sum(), dtype);
                        V::splat(super::opmath::round(V::splat(sum).log().first(), dtype))
                    } else {
                        V::splat(total.sum()).log()
                    };
                    map(out, x, len, inlined!(|[x]: [V; 1]| x - max - total));
                }
            }
            SoftmaxBackward => {
                let from = [from[0], from[N - 1]];
                let total = V::splat(wide_sum(from, len, inlined!(|[grad, y]: [V; 2]| grad * y)));
                map(out, from, len, inlined!(|[grad, y]: [V; 2]| (grad - total) * y));
            }
            LogSoftmaxBackward => {
                let from = [from[0], from[N - 1]];
                let total = V::splat(wide_sum([from[0]], len, inlined!(|[grad]: [V; 1]| grad)));
                map(out, from, len, inlined!(|[grad, y]: [V; 2]| y.exp().neg_mul_add(total, grad)));
            }
        }
    }
}

/// Computes lines whose elements are `steps` apart, while the lines are neighbours.
///
/// # Safety
/// As for [`one_line`], for each of the `columns` lines, of which there are at most [`COLUMNS`].
#[inline(always)]
unsafe fn columns_together<V: Vectorized, const N: usize>(
    function: Function,
    dtype: ScalarType,
    out: *mut V::Element,
    from: [*const V::Element; N],
    (out_step, from_steps): (isize, [isize; N]),
    len: usize,
    columns: usize,
) {
    let mut max = [-V::Element::INFINITY; COLUMNS];
    let mut total = [V::Element::ZERO; COLUMNS];
    let (max, total) = (max.as_mut_ptr(), total.as_mut_ptr());
    let out = |row: usize| out.wrapping_offset(row as isize * out_step);
    let input = |arg: usize, row: usize| from[arg].wrapping_offset(row as isize * from_steps[arg]);
    let (first, last) = (0, N - 1);
    // SAFETY: passed on. The buffers have room for all lines.
    unsafe {
        match function {
            Softmax | LogSoftmax => {
                for row in 0..len {
                    map(
                        max,
                        [max.cast_const(), input(first, row)],
                        columns,
                        inlined!(|[max, x]: [V; 2]| x.maximum(max)),
                    );
                }
                for row in 0..len {
                    // `softmax` keeps the powers for the last pass.
                    let from = [input(first, row), max.cast_const(), total.cast_const()];
                    if let Softmax = function {
                        map(
                            out(row),
                            from,
                            columns,
                            inlined!(|[x, max, _]: [V; 3]| (x - max).exp()),
                        );
                        let from = [total.cast_const(), out(row)];
                        map(total, from, columns, inlined!(|[a, b]: [V; 2]| a + b));
                    } else {
                        map(
                            total,
                            from,
                            columns,
                            inlined!(|[x, max, sum]: [V; 3]| sum + (x - max).exp()),
                        );
                    }
                }
                let sums = [total.cast_const()];
                if let Softmax = function {
                    map(total, sums, columns, inlined!(|[sum]: [V; 1]| sum.reciprocal()));
                } else {
                    map(total, sums, columns, inlined!(|[sum]: [V; 1]| sum.log()));
                }
                for row in 0..len {
                    if let Softmax = function {
                        let from = [out(row).cast_const(), total];
                        // The scalar tail of _vec_softmax stores each exponential in
                        // the input dtype, but keeps the denominator in float32.
                        let width = if cfg!(target_arch = "aarch64") { 8 } else { 16 };
                        if dtype.is_reduced_floating_type() && columns < width {
                            map(
                                out(row),
                                from,
                                columns,
                                inlined!(|[y, scale]: [V; 2]| y
                                    .map(|v| super::opmath::round(v, dtype))
                                    * scale),
                            );
                        } else {
                            map(out(row), from, columns, inlined!(|[y, scale]: [V; 2]| y * scale));
                        }
                    } else {
                        let from = [input(first, row), max, total];
                        map(
                            out(row),
                            from,
                            columns,
                            inlined!(|[x, max, sum]: [V; 3]| x - max - sum),
                        );
                    }
                }
            }
            SoftmaxBackward => {
                for row in 0..len {
                    let from = [input(first, row), input(last, row), total.cast_const()];
                    map(
                        total,
                        from,
                        columns,
                        inlined!(|[grad, y, sum]: [V; 3]| grad.mul_add(y, sum)),
                    );
                }
                for row in 0..len {
                    let from = [input(first, row), input(last, row), total.cast_const()];
                    map(
                        out(row),
                        from,
                        columns,
                        inlined!(|[grad, y, sum]: [V; 3]| (grad - sum) * y),
                    );
                }
            }
            LogSoftmaxBackward => {
                for row in 0..len {
                    let from = [input(first, row), total.cast_const()];
                    map(total, from, columns, inlined!(|[grad, sum]: [V; 2]| grad + sum));
                }
                for row in 0..len {
                    let from = [input(first, row), input(last, row), total.cast_const()];
                    map(
                        out(row),
                        from,
                        columns,
                        inlined!(|[grad, y, sum]: [V; 3]| y.exp().neg_mul_add(sum, grad)),
                    );
                }
            }
        }
    }
}

/// Computes a function along a dimension. `OPERANDS` counts the output and the `N` inputs.
fn kernel<const N: usize, const OPERANDS: usize>(
    function: Function,
    inputs: [&Tensor; N],
    dim: i64,
    out: &Tensor,
    name: &str,
) -> Result<()> {
    let tensors = [(out, Access::Write)].into_iter();
    let operands =
        KernelOperands::new(tensors.chain(inputs.into_iter().map(|input| (input, Access::Read))));
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let dim = dim as usize;
    let strides: [_; OPERANDS] = std::array::from_fn(|arg| nonempty(operands.meta(arg)).1);
    let (sizes, _) = nonempty(operands.meta(0));
    let len = sizes[dim] as usize;
    let steps = std::array::from_fn(|arg| strides[arg][dim] as isize);
    let lines = Lines::new(&sizes, dim, std::array::from_fn(|arg| &*strides[arg]));
    let ptrs: [_; OPERANDS] = std::array::from_fn(|arg| locked.ptr(arg));
    at_dispatch_opmath!(operands.meta(0).dtype(), name, T => {
        let grain_size = if super::loops::independent(&operands, 1) { grain::FUNCTION / len } else { usize::MAX };
        lines.parallel_for_each(grain_size, |run| {
            with_isa(Loops::<T, N, OPERANDS> {
                function,
                dtype: operands.meta(0).dtype(),
                out: ptrs[0].get().cast(),
                from: std::array::from_fn(|i| ptrs[i + 1].get().cast_const().cast()),
                steps,
                len,
                run,
            });
        });
        Ok(())
    })
}

pub fn softmax_kernel(input: &Tensor, dim: i64, out: &Tensor) -> Result<()> {
    kernel::<1, 2>(Softmax, [input], dim, out, "softmax_kernel_impl")
}

pub fn log_softmax_kernel(input: &Tensor, dim: i64, out: &Tensor) -> Result<()> {
    kernel::<1, 2>(LogSoftmax, [input], dim, out, "log_softmax_kernel_impl")
}

/// `output` is the result of `softmax`.
pub fn softmax_backward_kernel(
    grad: &Tensor,
    output: &Tensor,
    dim: i64,
    out: &Tensor,
) -> Result<()> {
    kernel::<2, 3>(SoftmaxBackward, [grad, output], dim, out, "softmax_backward_kernel_impl")
}

/// `output` is the result of `log_softmax`.
pub fn log_softmax_backward_kernel(
    grad: &Tensor,
    output: &Tensor,
    dim: i64,
    out: &Tensor,
) -> Result<()> {
    let name = "log_softmax_backward_kernel_impl";
    kernel::<2, 3>(LogSoftmaxBackward, [grad, output], dim, out, name)
}
