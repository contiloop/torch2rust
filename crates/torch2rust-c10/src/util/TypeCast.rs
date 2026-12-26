// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/util/TypeCast.h
//   ported  c10/util/TypeCast.cpp
//   merged  c10/util/overflows.h
//   merged  c10/util/TypeSafeSignMath.h
//   merged  torch/headeronly/util/TypeSafeSignMath.h

//! Conversion of numbers between element types.
//!
//! The original instantiates one conversion per pair of types. Here a number first becomes a
//! [`Scalar`], the widest type of its category, which holds every element exactly, and then the
//! target type.

use crate::util::complex::Complex;
use crate::{Element, Result, Scalar, bf16, f16, torch_check};

/// The conversion from a [`Scalar`], which every [`Element`] has.
pub trait Cast: Sized + Into<Scalar> {
    /// Converts like a cast in C++: integers wrap and fractions are cut off.
    fn from_scalar(value: Scalar) -> Self;

    /// Whether `value` is outside the range of the type. A negative number for an unsigned type is
    /// inside when its negation is, so that `a - b` can be computed as `a + 255 * b`, unless
    /// `strict_unsigned` is set.
    fn overflows(value: Scalar, strict_unsigned: bool) -> bool;
}

/// Converts a number like the kernels do. An imaginary part is dropped.
pub fn convert<To: Element, From: Element>(from: From) -> To {
    To::from_scalar(from.into())
}

/// Like [`convert`], but a number outside the range of the target type is an error.
pub fn checked_convert<To: Element>(from: Scalar) -> Result<To> {
    torch_check!(
        !To::overflows(from, false),
        "value cannot be converted to type {} without overflow",
        To::SCALAR_TYPE.name()
    );
    Ok(To::from_scalar(from))
}

/// Whether `from` is outside the range of `To` (see [`Cast::overflows`]).
pub fn overflows<To: Element>(from: Scalar, strict_unsigned: bool) -> bool {
    To::overflows(from, strict_unsigned)
}

/// `$via` is the integer that a floating point number becomes first. C++ leaves the direct
/// conversion of a number outside the range undefined, and the original goes through int64 for
/// uint8 to get the same result with every compiler. The narrow types go through int32, as the
/// processors do.
macro_rules! cast_to_integer {
    ($($to:ty, via $via:ty;)*) => { $(
        impl Cast for $to {
            #[inline]
            fn from_scalar(value: Scalar) -> $to {
                match value {
                    Scalar::Bool(value) => value.into(),
                    Scalar::Long(value) => value as $to,
                    Scalar::UInt64(value) => value as $to,
                    Scalar::Double(value) => value as $via as $to,
                    Scalar::ComplexDouble(value) => value.re as $via as $to,
                }
            }

            #[inline]
            fn overflows(value: Scalar, strict_unsigned: bool) -> bool {
                const SIGNED: bool = <$to>::MIN != 0;
                match value {
                    Scalar::Bool(_) => false,
                    Scalar::Long(value) if value < 0 && !SIGNED => {
                        strict_unsigned || value.unsigned_abs() > <$to>::MAX as u64
                    }
                    Scalar::Long(value) => <$to>::try_from(value).is_err(),
                    Scalar::UInt64(value) => value > <$to>::MAX as u64,
                    // The comparison is false for NaN, which no integer represents.
                    Scalar::Double(value) => {
                        !(value >= <$to>::MIN as f64 && value <= <$to>::MAX as f64)
                    }
                    Scalar::ComplexDouble(value) => {
                        value.im != 0.0 || Self::overflows(value.re.into(), strict_unsigned)
                    }
                }
            }
        }
    )* };
}

cast_to_integer! {
    u8, via i64;
    i8, via i32;
    i16, via i32;
    i32, via i32;
    i64, via i64;
    u16, via i32;
    u32, via u32;
    u64, via u64;
}

impl Cast for bool {
    #[inline]
    fn from_scalar(value: Scalar) -> bool {
        match value {
            Scalar::Bool(value) => value,
            Scalar::Long(value) => value != 0,
            Scalar::UInt64(value) => value != 0,
            Scalar::Double(value) => value != 0.0,
            Scalar::ComplexDouble(value) => value.re != 0.0 || value.im != 0.0,
        }
    }

    #[inline]
    fn overflows(_value: Scalar, _strict_unsigned: bool) -> bool {
        false
    }
}

/// Rounds once on ARM and twice elsewhere, through `f32`. The original does the same, because
/// `c10::Half` converts from the half precision type of the processor on ARM and from `float`
/// elsewhere.
fn half_from_f64(value: f64) -> f16 {
    if cfg!(target_arch = "aarch64") { f16::from_f64(value) } else { f16::from_f32(value as f32) }
}

/// The three functions convert a real number of each category.
macro_rules! cast_to_float {
    ($($to:ty, max $max:expr, $from_float:expr, $from_signed:expr, $from_unsigned:expr;)*) => { $(
        impl Cast for $to {
            #[inline]
            fn from_scalar(value: Scalar) -> $to {
                match value {
                    Scalar::Bool(value) => $from_signed(value.into()),
                    Scalar::Long(value) => $from_signed(value),
                    Scalar::UInt64(value) => $from_unsigned(value),
                    Scalar::Double(value) => $from_float(value),
                    Scalar::ComplexDouble(value) => $from_float(value.re),
                }
            }

            #[inline]
            fn overflows(value: Scalar, strict_unsigned: bool) -> bool {
                let outside = |value: f64| value.is_finite() && value.abs() > $max;
                match value {
                    Scalar::Bool(_) => false,
                    Scalar::Long(value) => outside(value as f64),
                    Scalar::UInt64(value) => outside(value as f64),
                    Scalar::Double(value) => outside(value),
                    Scalar::ComplexDouble(value) => {
                        value.im != 0.0 || Self::overflows(value.re.into(), strict_unsigned)
                    }
                }
            }
        }

        impl Cast for Complex<$to> {
            #[inline]
            fn from_scalar(value: Scalar) -> Complex<$to> {
                // ComplexHalf is constructed from complex<float>, even on ARM.
                let value = if <$to as Element>::SCALAR_TYPE == crate::ScalarType::Half {
                    Scalar::from(Complex::<f32>::from_scalar(value))
                } else {
                    value
                };
                match value {
                    Scalar::ComplexDouble(value) => {
                        Complex::new($from_float(value.re), $from_float(value.im))
                    }
                    real => Complex::new(<$to>::from_scalar(real), <$to>::from_scalar(Scalar::Bool(false))),
                }
            }

            #[inline]
            fn overflows(value: Scalar, strict_unsigned: bool) -> bool {
                match value {
                    Scalar::ComplexDouble(value) => {
                        <$to>::overflows(value.re.into(), strict_unsigned)
                            || <$to>::overflows(value.im.into(), strict_unsigned)
                    }
                    real => <$to>::overflows(real, strict_unsigned),
                }
            }
        }
    )* };
}

cast_to_float! {
    f64, max f64::MAX, |v: f64| v, |v: i64| v as f64, |v: u64| v as f64;
    f32, max f64::from(f32::MAX), |v: f64| v as f32, |v: i64| v as f32, |v: u64| v as f32;
    f16, max f64::from(f16::MAX), half_from_f64,
        |v: i64| f16::from_f32(v as f32), |v: u64| f16::from_f32(v as f32);
}

impl Cast for bf16 {
    #[inline]
    fn from_scalar(value: Scalar) -> bf16 {
        bf16::from_f32(f32::from_scalar(value))
    }

    #[inline]
    fn overflows(value: Scalar, _strict_unsigned: bool) -> bool {
        match value {
            Scalar::ComplexDouble(value) => {
                value.im != 0.0 || Self::overflows(value.re.into(), false)
            }
            Scalar::Double(value) => value.is_finite() && value.abs() > f64::from(bf16::MAX),
            _ => false,
        }
    }
}
