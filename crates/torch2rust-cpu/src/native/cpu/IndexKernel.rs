// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/IndexKernel.cpp (missing: take_kernel, put_kernel, index_fill_kernel, index_copy_kernel, masked_scatter_kernel, masked_select_serial_kernel, masked_select_kernel)
//   merged  aten/src/ATen/native/cpu/IndexKernelUtils.h

//! Elements at places that tensors of indices give, and elements that a mask selects.

use super::binary_ops_kernel::Integer;
use super::loops::{Failure, for_each, grain, unary_for_each};
use super::vec::{Isa, Kernel, with_isa};
use crate::dispatch_by_size;
use torch2rust_aten::{
    TensorIterator, at_dispatch_floating_types, at_dispatch_integral_types,
    at_dispatch_ordinary_and_complex,
};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Result, Scalar, ScalarType, bf16, f16, torch_error};

/// Calls `f(output, input, offset)` for every element. The offset, in bytes, is the sum of all indices
/// times the strides of their dimensions. The indices are the operands from the third on.
fn cpu_index_kernel(
    iter: &TensorIterator,
    sizes: &[i64],
    index_strides: &[i64],
    grain_size: usize,
    f: impl Fn(*mut u8, *const u8, isize) + Sync,
) -> Result<()> {
    let each = |places: [*mut u8; 2], steps: [i64; 2], offset: isize, len: i64| {
        for i in 0..len {
            let [out, from] =
                [0, 1].map(|arg| places[arg].wrapping_offset((i * steps[arg]) as isize));
            f(out, from, offset);
        }
    };
    cpu_index_rows(iter, sizes, index_strides, grain_size, &f, each)
}

/// [`cpu_index_kernel`] with a second function for rows of elements with one offset. It gets the first
/// places in the output and the input, how far apart the elements are in bytes, the offset and the
/// number of elements.
#[inline(always)]
fn cpu_index_rows(
    iter: &TensorIterator,
    sizes: &[i64],
    index_strides: &[i64],
    grain_size: usize,
    f: impl Fn(*mut u8, *const u8, isize) + Sync,
    row: impl Fn([*mut u8; 2], [i64; 2], isize, i64) + Sync,
) -> Result<()> {
    let failure = Failure::default();
    let locked = iter.lock()?;
    // The iterator hides the indexed dimensions. Its byte range cannot see
    // an alias reached only after adding the index offset.
    let grain_size = if iter.meta(0).storage()?.is_alias_of(iter.meta(1).storage()?) {
        usize::MAX
    } else {
        grain_size
    };
    let count = locked.ntensors();
    for_each(&locked, grain_size, &|ptrs, strides, size0, size1| {
        let (inner, outer) = strides.split_at(count);
        let is_constant = inner[2..].iter().all(|stride| *stride == 0);
        for j in 0..size1 {
            let place = |arg: usize, i: i64| {
                ptrs[arg].wrapping_offset((j * outer[arg] + i * inner[arg]) as isize)
            };
            let offset = |i: i64| {
                let mut offset = 0;
                for (dim, (size, stride)) in sizes.iter().zip(index_strides).enumerate() {
                    // SAFETY: the operands are locked, and the loops stay inside them.
                    let mut index = unsafe { *place(dim + 2, i).cast::<i64>() };
                    if index < -size || index >= *size {
                        failure.set(torch_error!(
                            Index,
                            "index {index} is out of bounds for dimension {dim} with size {size}"
                        ));
                        return None;
                    }
                    index += if index < 0 { *size } else { 0 };
                    offset += (index * stride) as isize;
                }
                Some(offset)
            };
            if is_constant {
                let Some(offset) = offset(0) else { return };
                row([place(0, 0), place(1, 0)], [inner[0], inner[1]], offset, size0);
                continue;
            }
            for i in 0..size0 {
                let Some(offset) = offset(i) else { return };
                f(place(0, i), place(1, i), offset);
            }
        }
    });
    failure.into_result()
}

pub fn index_kernel(iter: &mut TensorIterator, sizes: &[i64], strides: &[i64]) -> Result<()> {
    dispatch_by_size!(iter.dtype(0).element_size(), T => {
        let one = |out: *mut u8, from: *const u8, offset: isize| {
            // SAFETY: the operands are locked, and the indices were checked.
            unsafe { *out.cast::<T>() = *from.wrapping_offset(offset).cast::<T>() };
        };
        let size = size_of::<T>() as i64;
        let row = |[out, from]: [*mut u8; 2], steps: [i64; 2], offset: isize, len: i64| {
            let from = from.wrapping_offset(offset).cast_const();
            if steps == [size, size] {
                // SAFETY: as above.
                return unsafe { std::ptr::copy(from.cast::<T>(), out.cast(), len as usize) };
            }
            for i in 0..len {
                let place = |step: i64| (i * step) as isize;
                one(out.wrapping_offset(place(steps[0])), from.wrapping_offset(place(steps[1])), 0);
            }
        };
        cpu_index_rows(iter, sizes, strides, grain::INDEX, one, row)
    })
}

/// Replaces elements, or adds to them. For a place that appears twice, the second value counts, as with
/// one thread in the original, or both are added.
///
/// The original adds `f32` on several threads with atomic instructions, in no particular order, so its
/// sums differ from run to run. Here one thread does all.
pub fn index_put_kernel(
    iter: &mut TensorIterator,
    sizes: &[i64],
    strides: &[i64],
    accumulate: bool,
) -> Result<()> {
    // Two elements can go to the same place.
    let serial = usize::MAX;
    let dtype = iter.dtype(0);
    if dtype.is_barebones_unsigned_type() {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented("index_put", dtype));
    }
    if !accumulate {
        return dispatch_by_size!(dtype.element_size(), T => {
            cpu_index_kernel(iter, sizes, strides, serial, |to, from, offset| {
                // SAFETY: the operands are locked, and the indices were checked.
                unsafe { *to.wrapping_offset(offset).cast::<T>() = *from.cast::<T>() };
            })
        });
    }
    macro_rules! add {
        ($T:ty, $add:expr) => {
            cpu_index_kernel(iter, sizes, strides, serial, |to, from, offset| {
                // SAFETY: as above.
                unsafe {
                    let place = to.wrapping_offset(offset).cast::<$T>();
                    *place = $add(*place, *from.cast::<$T>());
                }
            })
        };
    }
    match dtype {
        ScalarType::Bool => add!(u8, |a: u8, b: u8| u8::from(a != 0 || b != 0)),
        ScalarType::Half => add!(f16, |a: f16, b: f16| f16::from_f32(a.to_f32() + b.to_f32())),
        ScalarType::BFloat16 => {
            add!(bf16, |a: bf16, b: bf16| bf16::from_f32(a.to_f32() + b.to_f32()))
        }
        dtype if dtype.is_complex_type() => {
            torch2rust_aten::at_dispatch_complex_types!(dtype,"index_put",T => add!(T,|a:T,b:T| a+b))
        }
        dtype if dtype.is_floating_type() => {
            at_dispatch_floating_types!(dtype, "index_put", T => add!(T, |a: T, b: T| a + b))
        }
        dtype => at_dispatch_integral_types!(dtype, "index_put", T => {
            add!(T, <T as Integer>::wrapping_add)
        }),
    }
}

/// The part of [`masked_fill_kernel`] for neighbours, which are moved as integers. The compiler makes
/// vectors of the loop.
struct FillWhere<'a, M> {
    out: &'a mut [M],
    mask: &'a [u8],
    value: M,
}

impl<M: Copy> Kernel for FillWhere<'_, M> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        for (out, mask) in self.out.iter_mut().zip(self.mask) {
            *out = if *mask != 0 { self.value } else { *out };
        }
    }
}

/// Sets the elements where the mask, the second operand, is true.
pub fn masked_fill_kernel(iter: &mut TensorIterator, value: Scalar) -> Result<()> {
    let dtype = iter.dtype(0);
    at_dispatch_ordinary_and_complex!(dtype, "masked_fill", T => {
        let value = if dtype.is_reduced_floating_type() { T::from_scalar(value) } else { value.to()? };
        let locked = iter.lock()?;
        for_each(&locked, grain::SIMPLE, &|ptrs, strides, size0, size1| {
            let is_contiguous =
                strides[0] == size_of::<T>() as i64 && strides[1] == 1 && size_of::<T>() > 1;
            for j in 0..size1 {
                let place = |arg: usize| ptrs[arg].wrapping_offset((j * strides[2 + arg]) as isize);
                let (out, mask) = (place(0), place(1));
                // SAFETY: the operands are locked, and the loops stay inside them. The memory of an
                // element may be written with what it held.
                unsafe {
                    if is_contiguous {
                        let len = size0 as usize;
                        let mask = std::slice::from_raw_parts(mask, len);
                        dispatch_by_size!(size_of::<T>(), Word => {
                            let out = std::slice::from_raw_parts_mut(out.cast::<Word>(), len);
                            let value = std::mem::transmute_copy::<T, Word>(&value);
                            with_isa(FillWhere { out, mask, value });
                        });
                        continue;
                    }
                    for i in 0..size0 as isize {
                        if *mask.offset(i * strides[1] as isize) != 0 {
                            out.offset(i * strides[0] as isize).cast::<T>().write(value);
                        }
                    }
                }
            }
        });
        Ok(())
    })
}

/// Copies elements to an output that is walked through backwards in some dimensions. The third operand
/// only shaped the loops.
pub fn flip_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(0).is_barebones_unsigned_type() || iter.dtype(0) == ScalarType::ComplexHalf {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented("flip", iter.dtype(0)));
    }
    let size = iter.dtype(0).element_size();
    let mut locked = iter.lock()?;
    locked.nest_mut().remove_operand(2);
    dispatch_by_size!(size, T => unary_for_each(&locked, grain::SIMPLE, |x: T| x));
    Ok(())
}
