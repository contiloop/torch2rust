// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/cpu/FillKernel.cpp

//! Sets every element to one number.

use super::loops::{for_each, grain};
use super::vec::{Isa, Kernel, with_isa};
use std::mem::MaybeUninit;
use torch2rust_aten::{LoopNest, TensorIterator, at_dispatch_stored_and_complex};
use torch2rust_c10::{Complex, Element, Result, Scalar, ScalarType, convert, f16};

pub fn fill_kernel(iter: &mut TensorIterator, value: Scalar) -> Result<()> {
    let dtype = iter.dtype(0);
    if dtype == ScalarType::ComplexHalf {
        let value = value.to::<Complex<f32>>()?;
        let locked = iter.lock()?;
        fill_nest::<Complex<f16>>(&locked, convert(value));
        return Ok(());
    }
    at_dispatch_stored_and_complex!(dtype, "fill_cpu", T => {
        // The one-element shortcut in scalar_fill permits finite overflow.
        let value = value.to::<T>()?;
        let locked = iter.lock()?;
        fill_nest::<T>(&locked, value);
        Ok(())
    })
}

struct FillRow<'a, T>(&'a mut [MaybeUninit<T>], T);

impl<T: Copy> Kernel for FillRow<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        for place in self.0 {
            *place = MaybeUninit::new(self.1);
        }
    }
}

/// Sets every place of the first operand.
pub fn fill_nest<T: Element>(nest: &LoopNest, value: T) {
    for_each(nest, grain::SIMPLE, &|ptrs, strides, size0, size1| {
        let outer = strides[strides.len() / 2];
        for j in 0..size1 {
            let row = ptrs[0].wrapping_offset((j * outer) as isize).cast::<T>();
            if strides[0] == size_of::<T>() as i64 {
                let row = row.cast::<MaybeUninit<T>>();
                // SAFETY: the operand is locked for writing, and the row lies inside it.
                let row = unsafe { std::slice::from_raw_parts_mut(row, size0 as usize) };
                with_isa(FillRow(row, value));
                continue;
            }
            for i in 0..size0 {
                // SAFETY: as above.
                unsafe { row.byte_offset((i * strides[0]) as isize).write(value) };
            }
        }
    });
}
