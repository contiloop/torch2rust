// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/Scalar.h (missing: SymInt, SymFloat, SymBool, conversions of the Float8 types)
//   ported  c10/core/Scalar.cpp

//! A single number whose type is known only when the program runs.

use crate::util::complex::Complex;
use crate::util::type_cast::{checked_convert, overflows};
use crate::{Element, Result, ScalarType, bf16, f16, torch_error};
use std::fmt;

/// A number in the widest type of its category. It represents a mathematical quantity rather than
/// a type: an `i32` becomes an `i64`, and an `f32` becomes an `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    Double(f64),
    Long(i64),
    /// An integer that does not fit `Long`. `Scalar::from(u64)` picks this variant only then.
    UInt64(u64),
    ComplexDouble(Complex<f64>),
    Bool(bool),
}

impl Default for Scalar {
    fn default() -> Scalar {
        Scalar::Long(0)
    }
}

macro_rules! from_number {
    ($variant:ident: $($from:ty),*) => { $(
        impl From<$from> for Scalar {
            #[inline]
            fn from(value: $from) -> Scalar {
                Scalar::$variant(value.into())
            }
        }
    )* };
}

from_number!(Long: u8, i8, i16, i32, i64, u16, u32);
from_number!(Double: f16, bf16, f32, f64);
from_number!(Bool: bool);

impl From<u64> for Scalar {
    #[inline]
    fn from(value: u64) -> Scalar {
        i64::try_from(value).map_or(Scalar::UInt64(value), Scalar::Long)
    }
}

macro_rules! from_complex {
    ($($real:ty),*) => { $(
        impl From<Complex<$real>> for Scalar {
            #[inline]
            fn from(value: Complex<$real>) -> Scalar {
                Scalar::ComplexDouble(Complex::new(value.re.into(), value.im.into()))
            }
        }
    )* };
}

from_complex!(f16, f32, f64);

/// Defines the conversions with the names of the original (`DEFINE_ACCESSOR`), for the types in which a
/// program goes on with a number.
macro_rules! accessors {
    ($($to:ident, $try_to:ident, $type:ty;)*) => {
        impl Scalar { $(
            #[doc = concat!("The number as `", stringify!($type), "`. Panics where [`Scalar::")]
            #[doc = concat!(stringify!($try_to), "`] returns an error.")]
            #[track_caller]
            pub fn $to(self) -> $type {
                self.$try_to().unwrap_or_else(|error| panic!("{error}"))
            }

            #[doc = concat!("The number as `", stringify!($type), "`. See [`Scalar::to`].")]
            pub fn $try_to(self) -> Result<$type> {
                self.to()
            }
        )* }
    };
}

accessors! {
    to_double, try_to_double, f64;
    to_float, try_to_float, f32;
    to_long, try_to_long, i64;
    to_bool, try_to_bool, bool;
}

/// The number alone, with the precision of the format: `{:.4}`.
impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::Double(value) => value.fmt(f),
            Scalar::Long(value) => value.fmt(f),
            Scalar::UInt64(value) => value.fmt(f),
            Scalar::ComplexDouble(value) => {
                write!(f, "(")?;
                value.re.fmt(f)?;
                write!(f, ",")?;
                value.im.fmt(f)?;
                write!(f, ")")
            }
            Scalar::Bool(value) => value.fmt(f),
        }
    }
}

impl Scalar {
    /// Converts to an element type. A number outside its range is a `Runtime` error; a fraction is
    /// cut off, and a negative number wraps in an unsigned type, as in the original.
    pub fn to<T: Element>(self) -> Result<T> {
        checked_convert(self)
    }

    pub const fn is_floating_point(self) -> bool {
        matches!(self, Scalar::Double(_))
    }

    pub const fn is_integral(self, include_bool: bool) -> bool {
        matches!(self, Scalar::Long(_) | Scalar::UInt64(_)) || (include_bool && self.is_boolean())
    }

    /// Whether the number is an integer that is not negative.
    pub const fn is_unsigned(self) -> bool {
        matches!(self, Scalar::UInt64(_) | Scalar::Long(0..))
    }

    pub const fn is_complex(self) -> bool {
        matches!(self, Scalar::ComplexDouble(_))
    }

    pub const fn is_boolean(self) -> bool {
        matches!(self, Scalar::Bool(_))
    }

    /// The type that stands for the category of the number in type promotion (`Scalar::type`).
    pub const fn scalar_type(self) -> ScalarType {
        match self {
            Scalar::Double(_) => ScalarType::Double,
            Scalar::Long(_) => ScalarType::Long,
            Scalar::UInt64(_) => ScalarType::UInt64,
            Scalar::ComplexDouble(_) => ScalarType::ComplexDouble,
            Scalar::Bool(_) => ScalarType::Bool,
        }
    }

    /// Whether the number equals `other`, whatever the types. A boolean equals only booleans.
    pub fn equal<T: Element>(self, other: T) -> bool {
        match (self, other.into()) {
            (Scalar::Bool(a), Scalar::Bool(b)) => a == b,
            (Scalar::Bool(_), _) | (_, Scalar::Bool(_)) => false,
            (Scalar::Long(_) | Scalar::UInt64(_), _) => {
                !overflows::<T>(self, true) && T::from_scalar(self) == other
            }
            (_, other) => self.as_complex() == other.as_complex(),
        }
    }

    /// The negated number (`operator-`).
    pub fn negate(self) -> Result<Scalar> {
        match self {
            Scalar::Double(value) => Ok(Scalar::Double(-value)),
            Scalar::Long(value) => Ok(Scalar::Long(value.wrapping_neg())),
            Scalar::UInt64(value) => Ok(Scalar::Long((value as i64).wrapping_neg())),
            Scalar::ComplexDouble(value) => Ok(Scalar::ComplexDouble(-value)),
            Scalar::Bool(_) => Err(torch_error!(
                Runtime,
                "torch boolean negative, the `-` operator, is not supported."
            )),
        }
    }

    pub fn conj(self) -> Scalar {
        match self {
            Scalar::ComplexDouble(value) => Scalar::ComplexDouble(value.conj()),
            real => real,
        }
    }

    pub fn log(self) -> Result<Scalar> {
        match self {
            Scalar::Double(value) => Ok(Scalar::Double(value.ln())),
            Scalar::Long(value) => Ok(Scalar::Double((value as f64).ln())),
            Scalar::UInt64(value) => Ok(Scalar::Double((value as f64).ln())),
            Scalar::ComplexDouble(value) => Ok(Scalar::ComplexDouble(value.ln())),
            Scalar::Bool(_) => Err(torch_error!(Runtime, "log of a boolean is not supported")),
        }
    }

    fn as_complex(self) -> Complex<f64> {
        match self {
            Scalar::ComplexDouble(value) => value,
            Scalar::Double(value) => Complex::new(value, 0.0),
            Scalar::Long(value) => Complex::new(value as f64, 0.0),
            Scalar::UInt64(value) => Complex::new(value as f64, 0.0),
            Scalar::Bool(value) => Complex::new(value.into(), 0.0),
        }
    }
}
