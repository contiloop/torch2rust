// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/ScatterGatherKernel.cpp (missing: scatter_reduce_two_cpu_kernel with mean and amax and amin, gather_expanded_index_cpu_kernel, scatter_add_expanded_index_cpu_kernel, scatter_reduce_expanded_index_cpu_kernel, get_max_threads)

//! Moves elements to or from the places along a dimension that an index gives.

use super::binary_ops_kernel::Integer;
use super::lines::{Lines, nonempty};
use super::loops::{Failure, Stored, grain, may_overlap};
use crate::dispatch_by_size;
use torch2rust_aten::native::indexing_utils::ReductionType;
use torch2rust_aten::{
    KernelOperands, Tensor, at_dispatch, at_dispatch_floating_types, at_dispatch_integral_types,
    at_dispatch_ordinary_and_complex,
};
use torch2rust_c10::{
    Access, DimVector, Element, Result, Scalar, ScalarType, SharedPtr, bf16, f16, torch_error,
};

/// The three operands of a loop: the tensor whose places the index gives, the index, and the other
/// tensor.
struct Operands {
    ptrs: [SharedPtr; 3],
    lines: Lines<3>,
    /// The strides along the dimension.
    steps: [isize; 3],
    /// The length of the index along the dimension.
    len: usize,
    /// The length of the indexed tensor along the dimension.
    bound: i64,
    dim: usize,
    /// Whether threads can work at the same time.
    is_apart: bool,
}

impl Operands {
    /// Calls `f` with the place in the indexed tensor and the one in the other tensor for every element
    /// of the index, which has the type `I`. No two threads get the same line, so that the places on
    /// different threads differ.
    #[inline(always)]
    fn for_each<T, I: Copy + Into<i64>>(&self, f: impl Fn(*mut T, *mut T) + Sync) -> Result<()> {
        let failure = Failure::default();
        let grain_size = if self.is_apart { grain::INDEX / self.len } else { usize::MAX };
        let fail = |place: i64| {
            failure.set(torch_error!(
                Runtime,
                "index {place} is out of bounds for dimension {} with size {}",
                self.dim,
                self.bound
            ));
        };
        let is_inside = |place: i64| (0..self.bound).contains(&place);
        self.lines.parallel_for_each(grain_size, |run| {
            let indexed = self.ptrs[0].get().cast::<T>().wrapping_offset(run.offsets[0]);
            let index = self.ptrs[1].get().cast::<I>().wrapping_offset(run.offsets[1]);
            let other = self.ptrs[2].get().cast::<T>().wrapping_offset(run.offsets[2]);
            if self.steps == [1; 3] {
                // Lines of neighbours, the most frequent case.
                for line in 0..run.count as isize {
                    let [indexed, other] = [(indexed, 0), (other, 2)]
                        .map(|(ptr, arg)| ptr.wrapping_offset(line * run.strides[arg]));
                    let index = index.wrapping_offset(line * run.strides[1]);
                    for i in 0..self.len {
                        // SAFETY: the operands are locked, and the loops stay inside the index.
                        let place: i64 = unsafe { *index.add(i) }.into();
                        if !is_inside(place) {
                            return fail(place);
                        }
                        f(indexed.wrapping_offset(place as isize), other.wrapping_add(i));
                    }
                }
                return;
            }
            let element = |line: isize, i: isize| {
                let place = index.wrapping_offset(line * run.strides[1] + i * self.steps[1]);
                // SAFETY: as above.
                let place: i64 = unsafe { *place }.into();
                if !is_inside(place) {
                    fail(place);
                    return false;
                }
                f(
                    indexed.wrapping_offset(line * run.strides[0] + place as isize * self.steps[0]),
                    other.wrapping_offset(line * run.strides[2] + i * self.steps[2]),
                );
                true
            };
            // Goes through memory in the order in which the index lies there.
            let is_by_line = run.strides[1].abs() >= self.steps[1].abs();
            let (outer, inner) =
                if is_by_line { (run.count, self.len) } else { (self.len, run.count) };
            for a in 0..outer as isize {
                for b in 0..inner as isize {
                    let is_valid = if is_by_line { element(a, b) } else { element(b, a) };
                    if !is_valid {
                        return;
                    }
                }
            }
        });
        failure.into_result()
    }
}

/// Runs a kernel on the elements of the index. Without `other`, its strides are 0.
fn with_operands(
    (indexed, access): (&Tensor, Access),
    dim: i64,
    index: &Tensor,
    other: Option<(&Tensor, Access)>,
    kernel: impl FnOnce(&Operands, ScalarType) -> Result<()>,
) -> Result<()> {
    if indexed.dtype().is_barebones_unsigned_type() {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "scatter_gather_tensor_cpu",
            indexed.dtype(),
        ));
    }
    let tensors = [(indexed, access), (index, Access::Read)].into_iter().chain(other);
    let operands = KernelOperands::new(tensors);
    let locked = operands.lock()?;
    let dim = dim as usize;
    let (indexed_sizes, indexed_strides) = nonempty(operands.meta(0));
    let (sizes, index_strides) = nonempty(operands.meta(1));
    let (other, other_strides) = if other.is_some() {
        (locked.ptr(2), nonempty(operands.meta(2)).1)
    } else {
        (locked.ptr(0), DimVector::from_elem(0, sizes.len()))
    };
    let strides = [&indexed_strides[..], &index_strides, &other_strides];
    let loops = Operands {
        ptrs: [locked.ptr(0), locked.ptr(1), other],
        lines: Lines::new(&sizes, dim, strides),
        steps: strides.map(|strides| strides[dim] as isize),
        len: sizes[dim] as usize,
        bound: indexed_sizes[dim],
        dim,
        is_apart: operands
            .meta(if matches!(access, Access::Write) { 0 } else { 2 })
            .is_non_overlapping_and_dense()
            && !(1..locked.len()).any(|arg| {
                may_overlap(operands.meta(0), operands.meta(arg))
                    || (arg == 2 && may_overlap(operands.meta(1), operands.meta(2)))
            }),
    };
    kernel(&loops, operands.meta(1).dtype())
}

macro_rules! with_index {
    ($operands:expr, $dtype:expr, $T:ty, $f:expr) => {
        at_dispatch!($dtype, "scatter_gather", [Long: i64, Int: i32], I => {
            $operands.for_each::<$T, I>($f)
        })
    };
}

pub fn gather_cpu_kernel(self_: &Tensor, dim: i64, index: &Tensor, out: &Tensor) -> Result<()> {
    if self_.dtype() == ScalarType::ComplexHalf {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "gather",
            self_.dtype(),
        ));
    }
    let (size, out) = (self_.itemsize(), Some((out, Access::Write)));
    with_operands((self_, Access::Read), dim, index, out, |operands, dtype| {
        dispatch_by_size!(size, T => with_index!(operands, dtype, T, |from, to| {
            // SAFETY: the operands are locked, the index was checked, and each element of the output
            // belongs to one element of the index.
            unsafe { *to = *from };
        }))
    })
}

pub fn scatter_cpu_kernel(out: &Tensor, dim: i64, index: &Tensor, src: &Tensor) -> Result<()> {
    if out.dtype() == ScalarType::ComplexHalf {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "scatter",
            out.dtype(),
        ));
    }
    let (size, src) = (out.itemsize(), Some((src, Access::Read)));
    with_operands((out, Access::Write), dim, index, src, |operands, dtype| {
        dispatch_by_size!(size, T => with_index!(operands, dtype, T, |to, from| {
            // SAFETY: the operands are locked, and the index was checked. The places on another
            // thread are in other lines.
            unsafe { *to = *from };
        }))
    })
}

/// Runs code for the type of the elements with the function that combines two of them.
macro_rules! with_reduction {
    ($dtype:expr, $reduction:expr, $T:ident, $f:ident => $body:expr) => {
        match ($dtype, $reduction) {
            (ScalarType::Bool, reduction) => {
                type $T = bool;
                let $f = move |a: bool, b: bool| match reduction {
                    ReductionType::Sum => a | b,
                    ReductionType::Prod => a & b,
                };
                $body
            }
            (ScalarType::Half, reduction) => {
                type $T = f16;
                let $f = move |a: f16, b: f16| match reduction {
                    ReductionType::Sum => f16::from_f32(a.to_f32() + b.to_f32()),
                    ReductionType::Prod => f16::from_f32(a.to_f32() * b.to_f32()),
                };
                $body
            }
            (ScalarType::BFloat16, reduction) => {
                type $T = bf16;
                let $f = move |a: bf16, b: bf16| match reduction {
                    ReductionType::Sum => bf16::from_f32(a.to_f32() + b.to_f32()),
                    ReductionType::Prod => bf16::from_f32(a.to_f32() * b.to_f32()),
                };
                $body
            }
            (dtype, reduction) if dtype.is_complex_type() => {
                torch2rust_aten::at_dispatch_complex_types!(dtype, "scatter_gather_tensor_cpu", $T => {
                    let $f = move |a:$T,b:$T| match reduction {
                        ReductionType::Sum=>a+b,ReductionType::Prod=>a*b,
                    };
                    $body
                })
            }
            (dtype, ReductionType::Sum) if dtype.is_floating_type() => {
                at_dispatch_floating_types!(dtype, "scatter_gather_tensor_cpu", $T => {
                    let $f = |a: $T, b: $T| a + b;
                    $body
                })
            }
            (dtype, ReductionType::Prod) if dtype.is_floating_type() => {
                at_dispatch_floating_types!(dtype, "scatter_gather_tensor_cpu", $T => {
                    let $f = |a: $T, b: $T| a * b;
                    $body
                })
            }
            (dtype, ReductionType::Sum) => {
                at_dispatch_integral_types!(dtype, "scatter_gather_tensor_cpu", $T => {
                    let $f = <$T as Integer>::wrapping_add;
                    $body
                })
            }
            (dtype, ReductionType::Prod) => {
                at_dispatch_integral_types!(dtype, "scatter_gather_tensor_cpu", $T => {
                    let $f = <$T as Integer>::wrapping_mul;
                    $body
                })
            }
        }
    };
}

/// Combines a place with a number.
///
/// # Safety
/// The place can be read and written.
#[inline(always)]
unsafe fn update<T: Stored>(place: *mut T, value: T, f: impl Fn(T, T) -> T) {
    // SAFETY: passed on.
    unsafe { place.write(f(T::read(*place.cast::<T::Memory>()), value)) };
}

pub fn scatter_reduce_cpu_kernel(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    reduction: ReductionType,
) -> Result<()> {
    let (dtype, src) = (out.dtype(), Some((src, Access::Read)));
    with_operands((out, Access::Write), dim, index, src, |operands, index| {
        with_reduction!(dtype, reduction, T, f => with_index!(operands, index, T, |to, from| {
            // SAFETY: as in `scatter_cpu_kernel`.
            unsafe { update(to, T::read(*from.cast::<<T as Stored>::Memory>()), f) };
        }))
    })
}

fn number<T: Element>(value: Scalar) -> Result<T> {
    if T::SCALAR_TYPE.is_reduced_floating_type() { Ok(T::from_scalar(value)) } else { value.to() }
}

pub fn scatter_fill_cpu_kernel(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    value: Scalar,
) -> Result<()> {
    let dtype = out.dtype();
    if dtype == ScalarType::ComplexHalf {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented("scatter", dtype));
    }
    with_operands((out, Access::Write), dim, index, None, |operands, index| {
        at_dispatch_ordinary_and_complex!(dtype, "scatter_gather_scalar_cpu", T => {
            let value: T = number(value)?;
            with_index!(operands, index, T, |to: *mut T, _| {
                // SAFETY: as in `scatter_cpu_kernel`.
                unsafe { to.write(value) };
            })
        })
    })
}

pub fn scatter_scalar_reduce_cpu_kernel(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    value: Scalar,
    reduction: ReductionType,
) -> Result<()> {
    let dtype = out.dtype();
    if dtype == ScalarType::ComplexHalf {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented("scatter", dtype));
    }
    with_operands((out, Access::Write), dim, index, None, |operands, index| {
        with_reduction!(dtype, reduction, T, f => {
            let value: T = number(value)?;
            with_index!(operands, index, T, |to: *mut T, _| {
                // SAFETY: as in `scatter_cpu_kernel`.
                unsafe { update(to, value, f) };
            })
        })
    })
}
