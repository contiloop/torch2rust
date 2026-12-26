// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/TensorCompareKernel.cpp (missing: aminmax_kernel, isposinf_kernel_impl, isneginf_kernel_impl, mode_kernel_impl, isin_default_kernel_cpu)

//! `clamp`, `where`, and the largest or smallest element along a dimension.

use super::lines::{Lines, nonempty};
use super::loops::{binary_kernel, cpu_kernel_vec, grain, ternary_kernel, unary_kernel};
use super::reduce_ops_kernel::best_of_lines;
use crate::vec_op;
use torch2rust_aten::{
    KernelOperands, Tensor, TensorIterator, at_dispatch_all_types, at_dispatch_integral_types,
    at_dispatch_opmath, at_dispatch_ordinary_types,
};
use torch2rust_c10::{Access, Result, Scalar};

vec_op! {
    ClampMin: |[x, min]| min.maximum(x);
    ClampMax: |[x, max]| max.minimum(x);
    Clamp: |[x, min, max]| max.minimum(min.maximum(x));
    ClampMinScalar { min }: |self, [x]| V::splat(self.min).maximum(x);
    ClampMaxScalar { max }: |self, [x]| V::splat(self.max).minimum(x);
    ClampScalar { min, max }: |self, [x]| {
        V::splat(self.max).minimum(V::splat(self.min).maximum(x))
    };
}

/// `clamp` with numbers, of which at least one is there. If the lower one is larger, the upper one
/// counts.
pub fn clamp_scalar_kernel_impl(
    iter: &mut TensorIterator,
    min: Option<Scalar>,
    max: Option<Scalar>,
) -> Result<()> {
    let dtype = iter.common_dtype();
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "clamp_scalar_cpu", T => {
            let limit = |limit: Option<Scalar>| limit.map(|limit| limit.to::<T>()).transpose();
            match (limit(min)?, limit(max)?) {
                (Some(min), Some(max)) => {
                    cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, ClampScalar { min, max })
                }
                (Some(min), None) => {
                    cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, ClampMinScalar { min })
                }
                (None, Some(max)) => {
                    cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, ClampMaxScalar { max })
                }
                (None, None) => Ok(()),
            }
        });
    }
    at_dispatch_integral_types!(dtype, "clamp_scalar_cpu", T => {
        let limit = |limit: Option<Scalar>| limit.map(|limit| limit.to::<T>()).transpose();
        let (min, max) = (limit(min)?.unwrap_or(T::MIN), limit(max)?.unwrap_or(T::MAX));
        unary_kernel(iter, grain::SIMPLE, move |x: T| x.max(min).min(max))
    })
}

/// `clamp` with tensors. The inputs of the iterator are the tensor and then the limits that are there.
pub fn clamp_kernel_impl(iter: &mut TensorIterator, has_min: bool, has_max: bool) -> Result<()> {
    let dtype = iter.common_dtype();
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "clamp_cpu", T => match (has_min, has_max) {
            (true, true) => cpu_kernel_vec::<T, 3>(iter, grain::SIMPLE, Clamp),
            (true, false) => cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, ClampMin),
            _ => cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, ClampMax),
        });
    }
    // With one tensor bound the original dispatches to maximum/minimum,
    // which also accept boolean inputs.
    if dtype == torch2rust_c10::ScalarType::Bool && has_min != has_max {
        return binary_kernel(
            iter,
            grain::SIMPLE,
            move |x: bool, bound: bool| {
                if has_min { x | bound } else { x & bound }
            },
        );
    }
    at_dispatch_all_types!(dtype, "clamp_cpu", T => match (has_min, has_max) {
        (true, true) => ternary_kernel(iter, grain::SIMPLE, |x: T, min: T, max: T| {
            let x = if x < min { min } else { x };
            if max < x { max } else { x }
        }),
        (true, false) => {
            binary_kernel(iter, grain::SIMPLE, |x: T, min: T| if x < min { min } else { x })
        }
        _ => binary_kernel(iter, grain::SIMPLE, |x: T, max: T| if max < x { max } else { x }),
    })
}

/// Elements of the second input where the first one, a `bool`, is true, and of the third elsewhere.
pub fn where_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    torch2rust_aten::at_dispatch_ordinary_and_complex!(iter.dtype(0), "where_cpu", T => {
        ternary_kernel(iter, grain::SIMPLE, |condition: bool, a: T, b: T| {
            if condition { a } else { b }
        })
    })
}

fn best_kernel(
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    values: &Tensor,
    indices: &Tensor,
    is_max: bool,
    name: &str,
) -> Result<()> {
    let operands = [(values, Access::Write), (indices, Access::Write), (self_, Access::Read)];
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let dim = dim as usize;
    let (sizes, strides) = nonempty(operands.meta(2));
    // The results have length one along the dimension, or do not have it.
    let result_strides = |arg: usize| {
        let mut strides = nonempty(operands.meta(arg)).1;
        if !keepdim && sizes.len() > 1 {
            strides.insert(dim, 0);
        }
        strides
    };
    let (value_strides, index_strides) = (result_strides(0), result_strides(1));
    let lines = Lines::new(&sizes, dim, [&value_strides, &index_strides, &strides]);
    let line = (strides[dim] as isize, sizes[dim] as usize);
    let [values, indices, from] = [0, 1, 2].map(|arg| locked.ptr(arg));
    at_dispatch_ordinary_types!(operands.meta(2).dtype(), name, T => {
        let grain_size = if super::loops::independent(&operands, 2) { grain::SIMPLE / line.1 } else { usize::MAX };
        lines.parallel_for_each(grain_size, |run| {
            let values = values.get().cast::<T>().wrapping_offset(run.offsets[0]);
            let indices = indices.get().cast::<i64>().wrapping_offset(run.offsets[1]);
            // SAFETY: the operands are locked, the lines lie inside them, and each line has its own
            // results.
            unsafe {
                best_of_lines::<T, 3>(from, line, run, is_max, |line, best, place| {
                    values.offset(line * run.strides[0]).write(best);
                    indices.offset(line * run.strides[1]).write(place);
                });
            }
        });
        Ok(())
    })
}

pub fn max_kernel_impl(
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    best_kernel(self_, dim, keepdim, values, indices, true, "max_cpu")
}

pub fn min_kernel_impl(
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    best_kernel(self_, dim, keepdim, values, indices, false, "min_cpu")
}
