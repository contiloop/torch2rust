// SPDX-License-Identifier: BSD-3-Clause

//! Kernels that take slices of a tensor, and `nonzero`. The other half of
//! `aten/src/ATen/native/TensorAdvancedIndexing.cpp` is in `torch2rust-aten`.

use super::cpu::binary_ops_kernel::{Integer, truth};
use super::cpu::lines::{Lines, nonempty};
use super::cpu::loops::{Stored, grain, independent};
use crate::dispatch_by_size;
use crate::engine::parallel_for_balanced;
use std::mem::MaybeUninit;
use torch2rust_aten::{
    KernelOperands, Tensor, TensorIteratorConfig, at_dispatch_floating_types,
    at_dispatch_integral_types, at_dispatch_ordinary_and_complex,
};
use torch2rust_c10::{
    Access, Result, Scalar, ScalarType, SharedPtr, TensorMeta, bf16, f16, torch_check_index,
};

/// A copy of an index of 32 or 64 bits, whose numbers are all in the range. A copy, because its
/// memory could change after the check if it is shared with a program outside.
///
/// # Safety
/// `ptr` is the locked memory of the tensor that `meta` describes, which has at most one dimension.
unsafe fn read_index(ptr: SharedPtr, meta: &TensorMeta, bound: i64) -> Result<Vec<usize>> {
    let stride = meta.strides().first().map_or(1, |stride| *stride as isize);
    let is_short = meta.dtype() == ScalarType::Int;
    let at = |i: i64| {
        // SAFETY: the caller vouches for the elements.
        unsafe {
            if is_short {
                i64::from(*ptr.get().cast::<i32>().offset(i as isize * stride))
            } else {
                *ptr.get().cast::<i64>().offset(i as isize * stride)
            }
        }
    };
    let index: Vec<usize> = (0..meta.numel()).map(|i| at(i) as usize).collect();
    // A negative number is larger than every length here.
    torch_check_index!(index.iter().all(|i| *i < bound as usize), "index out of range in self");
    Ok(index)
}

/// Copies the slices of the input that the index names to the output, one after the other.
pub fn index_select_out_cpu_(self_: &Tensor, dim: i64, index: &Tensor, out: &Tensor) -> Result<()> {
    if self_.dtype().is_barebones_unsigned_type() && self_.dim() <= 1 {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "index_select",
            self_.dtype(),
        ));
    }
    let operands = [(out, Access::Write), (self_, Access::Read), (index, Access::Read)];
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let dim = dim as usize;
    let (sizes, from_strides) = nonempty(operands.meta(1));
    let (_, to_strides) = nonempty(operands.meta(0));
    // SAFETY: the index is locked.
    let index = unsafe { read_index(locked.ptr(2), operands.meta(2), sizes[dim])? };
    let lines = Lines::new(&sizes, dim, [&to_strides, &from_strides]);
    let (to_step, from_step) = (to_strides[dim] as isize, from_strides[dim] as isize);
    let (to, from) = (locked.ptr(0), locked.ptr(1));
    // How far each slice of the input is from the first one.
    let places: Vec<isize> = index.iter().map(|index| *index as isize * from_step).collect();
    let count = lines.count();
    dispatch_by_size!(operands.meta(0).itemsize(), T => {
        let to = |offset: isize| to.get().cast::<T>().wrapping_offset(offset);
        let from = |offset: isize| from.get().cast_const().cast::<T>().wrapping_offset(offset);
        // Large slices are cut into runs of neighbours, small ones are handled line by line.
        let copy_slices = |slices: std::ops::Range<usize>, lines_: std::ops::Range<usize>| {
            lines.for_each(lines_, |run| {
                if run.strides == [1, 1] && run.count > 1 {
                    for i in slices.clone() {
                        let to = to(run.offsets[0] + i as isize * to_step);
                        let from = from(run.offsets[1] + places[i]);
                        // SAFETY: the operands are locked, and the index was checked.
                        unsafe { std::ptr::copy(from, to, run.count) };
                    }
                    return;
                }
                for line in 0..run.count as isize {
                    let to = to(run.offsets[0] + line * run.strides[0]);
                    let to = to.wrapping_offset(slices.start as isize * to_step);
                    let from = from(run.offsets[1] + line * run.strides[1]);
                    let places = &places[slices.clone()];
                    // SAFETY: as above. Operands that overlap come here with one place at a time.
                    unsafe {
                        if to_step == 1 && places.len() > 1 {
                            // The compiler sees that the output is not what it reads.
                            let to = to.cast::<MaybeUninit<T>>();
                            let to = std::slice::from_raw_parts_mut(to, places.len());
                            for (to, place) in to.iter_mut().zip(places) {
                                to.write(*from.offset(*place));
                            }
                        } else {
                            for (i, place) in places.iter().enumerate() {
                                *to.offset(i as isize * to_step) = *from.offset(*place);
                            }
                        }
                    }
                }
            });
        };
        if !independent(&operands, 1) {
            // The checks let operands with gaps pass. The original copies slice by slice.
            (0..index.len()).for_each(|i| copy_slices(i..i + 1, 0..count));
        } else if count >= index.len() && !lines.is_one_run() {
            let grain_size = grain::SIMPLE.div_ceil(index.len());
            parallel_for_balanced(0..count, grain_size, |lines| copy_slices(0..index.len(), lines));
        } else {
            let grain_size = grain::SIMPLE.div_ceil(count);
            parallel_for_balanced(0..index.len(), grain_size, |slices| copy_slices(slices, 0..count));
        }
    });
    Ok(())
}

/// Adds `alpha` times each slice of the source to the slice of the output that the index names.
pub fn index_add_cpu_(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
    alpha: Scalar,
) -> Result<()> {
    let operands = [(out, Access::Write), (source, Access::Read), (index, Access::Read)];
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let dim = dim as usize;
    let (sizes, to_strides) = nonempty(operands.meta(0));
    let (_, from_strides) = nonempty(operands.meta(1));
    // SAFETY: the index is locked.
    let index = unsafe { read_index(locked.ptr(2), operands.meta(2), sizes[dim])? };
    let lines = Lines::new(&sizes, dim, [&to_strides, &from_strides]);
    let steps = (to_strides[dim] as isize, from_strides[dim] as isize);
    let ptrs = (locked.ptr(0), locked.ptr(1));
    let is_apart = independent(&operands, 1);
    macro_rules! add {
        ($T:ty, $f:expr) => {
            add_slices::<$T>(&lines, &index, steps, ptrs, is_apart, $f)
        };
    }
    let dtype = operands.meta(0).dtype();
    match dtype {
        ScalarType::Bool => {
            let alpha: bool = alpha.to()?;
            add!(bool, |a: bool, b: bool| a | (alpha & b));
        }
        ScalarType::Half => {
            let alpha: f32 = alpha.to()?;
            add!(f16, |a: f16, b: f16| f16::from_f32(a.to_f32() + alpha * b.to_f32()));
        }
        ScalarType::BFloat16 => {
            let alpha: f32 = alpha.to()?;
            add!(bf16, |a: bf16, b: bf16| bf16::from_f32(a.to_f32() + alpha * b.to_f32()));
        }
        dtype if dtype.is_complex_type() => {
            use torch2rust_c10::{Complex, convert};
            let k: Complex<f64> = alpha.to()?;
            return torch2rust_aten::at_dispatch!(dtype,"index_add_",[ComplexHalf:Complex<f16>,ComplexFloat:Complex<f32>,ComplexDouble:Complex<f64>],T => {
                add!(T, |a:T,b:T| convert::<T,_>(convert::<Complex<f64>,_>(a)+k*convert::<Complex<f64>,_>(b)));
                Ok(())
            });
        }
        dtype if dtype.is_floating_type() => {
            return at_dispatch_floating_types!(dtype, "index_add_", T => {
                let alpha: T = alpha.to()?;
                add!(T, |a: T, b: T| a + alpha * b);
                Ok(())
            });
        }
        dtype => {
            return at_dispatch_integral_types!(dtype, "index_add_", T => {
                let alpha: T = alpha.to()?;
                add!(T, |a: T, b: T| {
                    Integer::wrapping_add(a, Integer::wrapping_mul(alpha, b))
                });
                Ok(())
            });
        }
    }
    Ok(())
}

/// Every thread adds the same slices in the same order, but only its own lines of them.
fn add_slices<T: Stored>(
    lines: &Lines<2>,
    index: &[usize],
    (to_step, from_step): (isize, isize),
    (to, from): (SharedPtr, SharedPtr),
    is_apart: bool,
    f: impl Fn(T, T) -> T + Sync,
) {
    if index.is_empty() {
        return;
    }
    let grain_size = if is_apart { grain::SIMPLE.div_ceil(index.len()) } else { usize::MAX };
    lines.parallel_for_each(grain_size, |run| {
        let to = to.get().cast::<T>().wrapping_offset(run.offsets[0]);
        let from = from.get().cast_const().cast::<T::Memory>().wrapping_offset(run.offsets[1]);
        // SAFETY: the operands are locked, and the index was checked.
        let add = |to: *mut T, from: *const T::Memory| unsafe {
            to.write(f(T::read(*to.cast::<T::Memory>()), T::read(*from)));
        };
        if run.strides == [1, 1] && run.count > 1 {
            for (i, place) in index.iter().enumerate() {
                let to = to.wrapping_offset(*place as isize * to_step);
                let from = from.wrapping_offset(i as isize * from_step);
                for line in 0..run.count {
                    add(to.wrapping_add(line), from.wrapping_add(line));
                }
            }
            return;
        }
        for line in 0..run.count as isize {
            let to = to.wrapping_offset(line * run.strides[0]);
            let from = from.wrapping_offset(line * run.strides[1]);
            for (i, place) in index.iter().enumerate() {
                add(
                    to.wrapping_offset(*place as isize * to_step),
                    from.wrapping_offset(i as isize * from_step),
                );
            }
        }
    });
}

/// Calls `f` with the number of every element that is not zero, in row-major order.
fn for_each_nonzero(self_: &Tensor, mut f: impl FnMut(i64)) -> Result<()> {
    let config = TensorIteratorConfig::new().enforce_linear_iteration(true).add_const_input(self_);
    let iter = config.build()?;
    let locked = iter.lock()?;
    at_dispatch_ordinary_and_complex!(iter.dtype(0), "nonzero_cpu", T => {
        type Memory = <T as Stored>::Memory;
        let mut number = 0;
        locked.serial_for_each(0..locked.numel(), |ptrs, strides, size0, size1| {
            for j in 0..size1 {
                let row = ptrs[0].wrapping_offset((j * strides[1]) as isize);
                for i in 0..size0 {
                    let place = row.wrapping_offset((i * strides[0]) as isize).cast::<Memory>();
                    // SAFETY: the operand is locked, and the loops stay inside it.
                    if truth(T::read(unsafe { *place })) {
                        f(number + i);
                    }
                }
                number += size0;
            }
        });
        Ok(())
    })
}

pub fn count_nonzero_impl(self_: &Tensor) -> Result<i64> {
    let mut count = 0;
    for_each_nonzero(self_, |_| count += 1)?;
    Ok(count)
}

/// Writes the coordinates of the elements that are not zero, a row for each.
pub fn nonzero_out_cpu(self_: &Tensor, out: &Tensor) -> Result<()> {
    let sizes = self_.sizes();
    let mut coordinates = Vec::with_capacity(out.numel() as usize);
    for_each_nonzero(self_, |number| {
        let start = coordinates.len();
        let mut rest = number;
        for size in sizes.iter().rev() {
            coordinates.push(rest % size);
            rest /= size;
        }
        coordinates[start..].reverse();
    })?;
    let operands = KernelOperands::new([(out, Access::Write)]);
    let locked = operands.lock()?;
    let meta = operands.meta(0);
    let (rows, strides) = (meta.sizes()[0] as usize, meta.strides());
    // Another thread may have changed elements since they were counted.
    for (row, coordinates) in coordinates.chunks(sizes.len().max(1)).take(rows).enumerate() {
        for (column, coordinate) in coordinates.iter().enumerate() {
            let offset = row as isize * strides[0] as isize + column as isize * strides[1] as isize;
            // SAFETY: the output is locked, and it has this row and column.
            unsafe { locked.ptr(0).get().cast::<i64>().offset(offset).write(*coordinate) };
        }
    }
    Ok(())
}
