// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/CopyKernel.cpp (missing: complex and quantized and sub-byte types, neg_kernel for lazy negation)
//   ported  aten/src/ATen/native/cpu/CopyKernel.h

//! Copies elements and converts their type.

use super::loops::{Stored, for_each, grain, unary_for_each};
use super::transpose::transpose_2d;
use crate::dispatch_by_size;
use torch2rust_aten::{LoopNest, TensorIterator, at_dispatch_stored_types};
use torch2rust_c10::{Element, Result, bf16, convert, f16};

/// Copies the second operand to the first.
pub fn copy_kernel(iter: &mut TensorIterator) -> Result<()> {
    let (to, from) = (iter.dtype(0), iter.dtype(1));
    let locked = iter.lock()?;
    if to == from {
        dispatch_by_size!(to.element_size(), T => copy_same_type::<T>(&locked));
        return Ok(());
    }
    at_dispatch_stored_types!(from, "copy_", From => {
        at_dispatch_stored_types!(to, "copy_", To => {
            unary_for_each(&locked, grain::SIMPLE, <From as ConvertTo<To>>::convert_to);
            Ok(())
        })
    })
}

/// Copies elements that are moved as unsigned integers of their size.
pub fn copy_same_type<T: Copy + 'static>(nest: &LoopNest) {
    let size = size_of::<T>() as i64;
    for_each(nest, grain::SIMPLE, &|ptrs, strides, size0, size1| {
        let [out0, from0, out1, from1] = [0, 1, 2, 3].map(|i| strides[i]);
        let (out, from) = (ptrs[0].cast::<T>(), ptrs[1].cast_const().cast::<T>());
        let (rows, columns) = (size1 as usize, size0 as usize);
        if out0 == size && from1 == size && from0 != size && rows > 1 && columns > 1 {
            // SAFETY: the operands are locked, and the loops stay inside them.
            return unsafe {
                transpose_2d(from, from0 as isize, out, out1 as isize, rows, columns);
            };
        }
        for j in 0..size1 {
            // SAFETY: as above.
            unsafe {
                let out = out.byte_offset((j * out1) as isize);
                let from = from.byte_offset((j * from1) as isize);
                if out0 == size && from0 == size {
                    std::ptr::copy(from, out, columns);
                } else if out0 == size && from0 == 0 {
                    std::slice::from_raw_parts_mut(out, columns).fill(*from);
                } else {
                    for i in 0..size0 {
                        *out.byte_offset((i * out0) as isize) =
                            *from.byte_offset((i * from0) as isize);
                    }
                }
            }
        }
    });
}

/// The conversion between two element types, with the results of [`convert`]. Those between numbers
/// that the processor converts directly are written out, so that the compiler finds the
/// instructions.
pub trait ConvertTo<To: Element>: Stored {
    fn convert_to(self) -> To;
}

macro_rules! conversions {
    ($($From:ty => $($To:ty)*: |$x:ident, $T:ident| $value:expr;)*) => { $($(
        impl ConvertTo<$To> for $From {
            #[inline(always)]
            fn convert_to(self) -> $To {
                #[allow(dead_code)]
                type $T = $To;
                let $x = self;
                $value
            }
        }
    )*)* };
}

conversions! {
    i8 => i8 i16 u16 u32 u64 u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    i16 => i8 i16 u16 u32 u64 u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    u16 => i8 i16 u16 u32 u64 u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    u32 => i8 i16 u16 u32 u64 u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    u64 => i8 i16 u16 u32 u64 u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    u8 => i8 i16 u16 u32 u64: |x, T| convert(x);
    i32 => i8 i16 u16 u32 u64: |x, T| convert(x);
    i64 => i8 i16 u16 u32 u64: |x, T| convert(x);
    f32 => i8 i16 u16 u32 u64: |x, T| convert(x);
    f64 => i8 i16 u16 u32 u64: |x, T| convert(x);
    bool => i8 i16 u16 u32 u64: |x, T| convert(x);
    f16 => i8 i16 u16 u32 u64: |x, T| convert(x);
    bf16 => i8 i16 u16 u32 u64: |x, T| convert(x);
    u8 => u8 i32 i64 f32 f64: |x, T| x as T;
    i32 => u8 i32 i64 f32 f64: |x, T| x as T;
    i64 => u8 i32 i64 f32 f64: |x, T| x as T;
    f32 => i32 i64 f32 f64: |x, T| x as T;
    f64 => i32 i64 f32 f64: |x, T| x as T;
    // C++ does not define the conversion of a number outside of the range. The original converts to
    // 64 bits first, and those above the result are cut off.
    f32 => u8: |x, T| x as i64 as T;
    f64 => u8: |x, T| x as i64 as T;
    bool => u8 i32 i64: |x, T| T::from(x);
    bool => f32 f64: |x, T| T::from(u8::from(x));
    bool => bool: |x, T| x;
    u8 => bool: |x, T| x != 0;
    i32 => bool: |x, T| x != 0;
    i64 => bool: |x, T| x != 0;
    f32 => bool: |x, T| x != 0.0;
    f64 => bool: |x, T| x != 0.0;
    f16 => u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    bf16 => u8 i32 i64 f32 f64 bool f16 bf16: |x, T| convert(x);
    u8 => f16 bf16: |x, T| convert(x);
    i32 => f16 bf16: |x, T| convert(x);
    i64 => f16 bf16: |x, T| convert(x);
    f32 => f16 bf16: |x, T| convert(x);
    f64 => f16 bf16: |x, T| convert(x);
    bool => f16 bf16: |x, T| convert(x);
}

#[cfg(test)]
mod tests {
    use super::*;
    use torch2rust_c10::Scalar;

    /// The conversions that are written out give the results of the general one.
    #[test]
    fn conversions_agree() {
        fn check<From: ConvertTo<To> + 'static, To: Element>(numbers: &[f64]) {
            for number in numbers {
                let from: From = convert(*number);
                let (own, general) = (from.convert_to(), convert::<To, From>(from));
                let is_nan = |x: To| matches!(x.into(), Scalar::Double(x) if x.is_nan());
                assert!(own == general || (is_nan(own) && is_nan(general)), "{from:?}: {own:?}");
            }
        }
        let numbers = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            254.9,
            255.0,
            256.0,
            -300.7,
            3e9,
            -3e9,
            1e19,
            -1e19,
            1e40,
            1e-40,
            16777217.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        macro_rules! check_all {
            ($($From:ty)*) => { $(
                check::<$From, u8>(&numbers);
                check::<$From, i8>(&numbers);
                check::<$From, i16>(&numbers);
                check::<$From, u16>(&numbers);
                check::<$From, u32>(&numbers);
                check::<$From, u64>(&numbers);
                check::<$From, i32>(&numbers);
                check::<$From, i64>(&numbers);
                check::<$From, f32>(&numbers);
                check::<$From, f64>(&numbers);
                check::<$From, bool>(&numbers);
                check::<$From, f16>(&numbers);
                check::<$From, bf16>(&numbers);
            )* };
        }
        check_all!(u8 i8 i16 u16 u32 u64 i32 i64 f32 f64 bool f16 bf16);
    }
}
