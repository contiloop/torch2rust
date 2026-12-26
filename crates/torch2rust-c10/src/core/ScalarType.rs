// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/ScalarType.h
//   ported  c10/core/ScalarType.cpp
//   partial torch/headeronly/core/ScalarType.h (missing: CppTypeToScalarType of the quantized and bits and Float8 and Float4 and one-to-seven-bit types)
//   replaced c10/core/ScalarTypeToTypeMeta.h
//   replaced c10/util/typeid.h
//   replaced c10/util/typeid.cpp

//! Data types of tensor elements, their properties and the promotion rules.
//!
//! The original has a second description of element types, `caffe2::TypeMeta`. Here [`ScalarType`]
//! is the only one.

use crate::util::complex::Complex;
use crate::util::type_cast::Cast;
use crate::{Result, bf16, f16, torch_check, torch_check_not_implemented, torch_error};
use std::fmt;

/// Defines the enumeration with, for each type, its size in bytes, its name in Python and an older
/// second name.
macro_rules! scalar_types {
    ($($name:ident, $size:literal, $python:literal, $legacy:expr;)*) => {
        /// The type of the elements of a tensor. The numbers are those of the original, and files
        /// store them.
        #[allow(non_camel_case_types)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(i8)]
        #[non_exhaustive]
        pub enum ScalarType {
            $($name,)*
            /// The absence of a type, for example the promotion of types without a common one.
            Undefined,
        }

        impl ScalarType {
            /// Every type except `Undefined`, in the order of the numbers.
            pub const ALL: &'static [ScalarType] = &[$(ScalarType::$name),*];

            /// Bytes per element. The types with less than a byte per element count as one byte,
            /// and `Undefined` has none.
            pub const fn element_size(self) -> usize {
                match self { $(ScalarType::$name => $size,)* ScalarType::Undefined => 0 }
            }

            /// The name in Python without `torch.`, such as `float32`.
            pub const fn name(self) -> &'static str {
                match self { $(ScalarType::$name => $python,)* ScalarType::Undefined => "undefined" }
            }

            /// The older second name in Python, such as `float`.
            pub const fn legacy_name(self) -> Option<&'static str> {
                match self { $(ScalarType::$name => $legacy,)* ScalarType::Undefined => None }
            }
        }
    };
}

scalar_types! {
    Byte, 1, "uint8", None;
    Char, 1, "int8", None;
    Short, 2, "int16", Some("short");
    Int, 4, "int32", Some("int");
    Long, 8, "int64", Some("long");
    Half, 2, "float16", Some("half");
    Float, 4, "float32", Some("float");
    Double, 8, "float64", Some("double");
    ComplexHalf, 4, "complex32", Some("chalf");
    ComplexFloat, 8, "complex64", Some("cfloat");
    ComplexDouble, 16, "complex128", Some("cdouble");
    Bool, 1, "bool", None;
    QInt8, 1, "qint8", None;
    QUInt8, 1, "quint8", None;
    QInt32, 4, "qint32", None;
    BFloat16, 2, "bfloat16", None;
    QUInt4x2, 1, "quint4x2", None;
    QUInt2x4, 1, "quint2x4", None;
    Bits1x8, 1, "bits1x8", None;
    Bits2x4, 1, "bits2x4", None;
    Bits4x2, 1, "bits4x2", None;
    Bits8, 1, "bits8", None;
    Bits16, 2, "bits16", None;
    Float8_e5m2, 1, "float8_e5m2", None;
    Float8_e4m3fn, 1, "float8_e4m3fn", None;
    Float8_e5m2fnuz, 1, "float8_e5m2fnuz", None;
    Float8_e4m3fnuz, 1, "float8_e4m3fnuz", None;
    UInt16, 2, "uint16", None;
    UInt32, 4, "uint32", None;
    UInt64, 8, "uint64", None;
    UInt1, 1, "uint1", Some("bit");
    UInt2, 1, "uint2", None;
    UInt3, 1, "uint3", None;
    UInt4, 1, "uint4", None;
    UInt5, 1, "uint5", None;
    UInt6, 1, "uint6", None;
    UInt7, 1, "uint7", None;
    Int1, 1, "int1", None;
    Int2, 1, "int2", None;
    Int3, 1, "int3", None;
    Int4, 1, "int4", None;
    Int5, 1, "int5", None;
    Int6, 1, "int6", None;
    Int7, 1, "int7", None;
    Float8_e8m0fnu, 1, "float8_e8m0fnu", None;
    Float4_e2m1fn_x2, 1, "float4_e2m1fn_x2", None;
}

use ScalarType::*;

/// Prints the name of the variant, as the original does in messages.
impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl ScalarType {
    /// The type with this number, `Undefined` included.
    pub fn from_i8(number: i8) -> Option<ScalarType> {
        let index = usize::try_from(number).ok()?;
        if index == Self::ALL.len() { Some(Undefined) } else { Self::ALL.get(index).copied() }
    }

    /// The type with this Python name or older second name (`getStringToDtypeMap`).
    pub fn from_name(name: &str) -> Option<ScalarType> {
        Self::ALL.iter().copied().find(|t| t.name() == name || t.legacy_name() == Some(name))
    }

    /// Fails with `NotImplemented` for a type that torch2rust cannot store yet. Every function that
    /// creates a tensor calls this.
    pub fn check_storage_supported(self) -> Result<()> {
        torch_check_not_implemented!(
            self.supported(),
            "torch2rust does not support tensors of type torch.{} yet",
            self.name()
        );
        Ok(())
    }

    /// Fails with `NotImplemented` for a type that torch2rust cannot compute with yet.
    pub fn check_compute_supported(self) -> Result<()> {
        torch_check_not_implemented!(
            self.supported(),
            "torch2rust does not support computing with torch.{} yet",
            self.name()
        );
        Ok(())
    }

    /// The digits of a floating point type, and its largest number.
    pub fn float_limits(self) -> Option<(u32, f64)> {
        match self {
            Half => Some((11, f64::from(f16::MAX))),
            BFloat16 => Some((8, f64::from(bf16::MAX))),
            Float => Some((24, f64::from(f32::MAX))),
            Double => Some((53, f64::MAX)),
            _ => None,
        }
    }

    /// The range of an integer type.
    pub fn integer_limits(self) -> Option<(i64, u64)> {
        match self {
            Bool => Some((0, 1)),
            Byte => Some((0, u8::MAX.into())),
            Char => Some((i8::MIN.into(), i8::MAX as u64)),
            Short => Some((i16::MIN.into(), i16::MAX as u64)),
            UInt16 => Some((0, u16::MAX.into())),
            UInt32 => Some((0, u32::MAX.into())),
            UInt64 => Some((0, u64::MAX)),
            Int => Some((i32::MIN.into(), i32::MAX as u64)),
            Long => Some((i64::MIN, i64::MAX as u64)),
            _ => None,
        }
    }

    const fn supported(self) -> bool {
        self.is_integral_type(true)
            || self.is_complex_type()
            || matches!(self, Float | Double | Half | BFloat16)
    }

    pub const fn is_integral_type(self, include_bool: bool) -> bool {
        matches!(self, Byte | Char | Int | Long | Short | UInt16 | UInt32 | UInt64)
            || (include_bool && matches!(self, Bool))
    }

    pub const fn is_float8_type(self) -> bool {
        matches!(
            self,
            Float8_e5m2 | Float8_e5m2fnuz | Float8_e4m3fn | Float8_e4m3fnuz | Float8_e8m0fnu
        )
    }

    pub const fn is_reduced_floating_type(self) -> bool {
        matches!(self, Half | BFloat16 | Float4_e2m1fn_x2) || self.is_float8_type()
    }

    pub const fn is_floating_type(self) -> bool {
        matches!(self, Double | Float) || self.is_reduced_floating_type()
    }

    pub const fn is_complex_type(self) -> bool {
        matches!(self, ComplexHalf | ComplexFloat | ComplexDouble)
    }

    pub const fn is_qint_type(self) -> bool {
        matches!(self, QInt8 | QUInt8 | QInt32 | QUInt4x2 | QUInt2x4)
    }

    pub const fn is_bits_type(self) -> bool {
        matches!(self, Bits1x8 | Bits2x4 | Bits4x2 | Bits8 | Bits16)
    }

    pub const fn is_barebones_unsigned_type(self) -> bool {
        matches!(
            self,
            UInt1 | UInt2 | UInt3 | UInt4 | UInt5 | UInt6 | UInt7 | UInt16 | UInt32 | UInt64
        )
    }

    pub fn is_signed_type(self) -> Result<bool> {
        torch_check!(!self.is_qint_type(), "isSignedType not supported for quantized types");
        torch_check!(!self.is_bits_type(), "Bits types are undefined");
        torch_check!(self != Undefined, "Unknown ScalarType {self}");
        Ok(!matches!(self, Byte | Bool | Float8_e8m0fnu) && !self.is_barebones_unsigned_type())
    }

    /// The type of the plain numbers that a quantized type stores.
    pub const fn to_underlying(self) -> ScalarType {
        match self {
            QUInt8 | QUInt4x2 | QUInt2x4 => Byte,
            QInt8 => Char,
            QInt32 => Int,
            other => other,
        }
    }

    pub fn is_underlying(self, qtype: ScalarType) -> bool {
        self == qtype.to_underlying()
    }

    pub const fn to_qint_type(self) -> ScalarType {
        match self {
            Byte => QUInt8,
            Char => QInt8,
            Int => QInt32,
            other => other,
        }
    }

    /// The type of the real and the imaginary part. A real type stays as it is.
    pub const fn to_real_value_type(self) -> ScalarType {
        match self {
            ComplexHalf => Half,
            ComplexFloat => Float,
            ComplexDouble => Double,
            other => other,
        }
    }

    pub fn to_complex_type(self) -> Result<ScalarType> {
        Ok(match self {
            Half | ComplexHalf => ComplexHalf,
            // BFloat16 has the range of Float.
            BFloat16 | Float | ComplexFloat => ComplexFloat,
            Double | ComplexDouble => ComplexDouble,
            other => return Err(torch_error!(Runtime, "Unknown Complex ScalarType for {other}")),
        })
    }

    /// An unsigned type of the same size, for code that only moves elements.
    pub fn opaque_scalar_type(self) -> Result<ScalarType> {
        Ok(match self.element_size() {
            1 => Byte,
            2 => UInt16,
            4 => UInt32,
            8 => UInt64,
            16 => ComplexDouble,
            _ => return Err(torch_error!(Runtime, "Unknown ScalarType {self}")),
        })
    }
}

/// Whether the result of a computation in `from` may be written to a tensor of type `to`.
pub const fn can_cast(from: ScalarType, to: ScalarType) -> bool {
    if from.is_complex_type() && !to.is_complex_type() {
        return false;
    }
    if from.is_floating_type() && to.is_integral_type(false) {
        return false;
    }
    // Bool is a category of its own, as in type promotion, where `bool_tensor + 5` is int64.
    matches!(from, Bool) || !matches!(to, Bool)
}

/// The smallest type that both types convert to. It is `Undefined` when either is undefined or one
/// is a bits type, and an error for combinations that the original refuses.
pub fn promote_types(a: ScalarType, b: ScalarType) -> Result<ScalarType> {
    if a == Undefined || b == Undefined {
        return Ok(Undefined);
    }
    if a == b {
        return Ok(a);
    }
    torch_check!(
        !a.is_qint_type() && !b.is_qint_type(),
        "promoteTypes with quantized numbers is not handled yet; figure out what the correct rules \
         should be, offending types: {a} {b}"
    );
    if a.is_bits_type() || b.is_bits_type() {
        return Ok(Undefined);
    }
    torch_check!(
        !a.is_float8_type() && !b.is_float8_type(),
        "Promotion for Float8 Types is not supported, attempted to promote {a} and {b}"
    );
    if a.is_barebones_unsigned_type() || b.is_barebones_unsigned_type() {
        if a.is_floating_type() {
            return Ok(a);
        }
        if b.is_floating_type() {
            return Ok(b);
        }
        return Err(torch_error!(
            Runtime,
            "Promotion for uint16, uint32, uint64 types is not supported, attempted to promote {a} \
             and {b}"
        ));
    }
    let position = |t| PROMOTABLE.iter().position(|other| *other == t);
    let (Some(row), Some(column)) = (position(a), position(b)) else {
        return Err(torch_error!(Runtime, "{a} and {b} have no promotion rule"));
    };
    Ok(PROMOTE_TYPES_LOOKUP[row][column])
}

const PROMOTABLE: [ScalarType; 13] = [
    Byte,
    Char,
    Short,
    Int,
    Long,
    Half,
    Float,
    Double,
    ComplexHalf,
    ComplexFloat,
    ComplexDouble,
    Bool,
    BFloat16,
];

/// Rows and columns follow `PROMOTABLE`.
#[rustfmt::skip]
const PROMOTE_TYPES_LOOKUP: [[ScalarType; 13]; 13] = {
    const U1: ScalarType = Byte;
    const I1: ScalarType = Char;
    const I2: ScalarType = Short;
    const I4: ScalarType = Int;
    const I8: ScalarType = Long;
    const F2: ScalarType = Half;
    const F4: ScalarType = Float;
    const F8: ScalarType = Double;
    const C2: ScalarType = ComplexHalf;
    const C4: ScalarType = ComplexFloat;
    const C8: ScalarType = ComplexDouble;
    const B1: ScalarType = Bool;
    const BF: ScalarType = BFloat16;
    [
        /*        u1  i1  i2  i4  i8  f2  f4  f8  c2  c4  c8  b1  bf */
        /* u1 */ [U1, I2, I2, I4, I8, F2, F4, F8, C2, C4, C8, U1, BF],
        /* i1 */ [I2, I1, I2, I4, I8, F2, F4, F8, C2, C4, C8, I1, BF],
        /* i2 */ [I2, I2, I2, I4, I8, F2, F4, F8, C2, C4, C8, I2, BF],
        /* i4 */ [I4, I4, I4, I4, I8, F2, F4, F8, C2, C4, C8, I4, BF],
        /* i8 */ [I8, I8, I8, I8, I8, F2, F4, F8, C2, C4, C8, I8, BF],
        /* f2 */ [F2, F2, F2, F2, F2, F2, F4, F8, C2, C4, C8, F2, F4],
        /* f4 */ [F4, F4, F4, F4, F4, F4, F4, F8, C4, C4, C8, F4, F4],
        /* f8 */ [F8, F8, F8, F8, F8, F8, F8, F8, C8, C8, C8, F8, F8],
        /* c2 */ [C2, C2, C2, C2, C2, C2, C4, C8, C2, C4, C8, C2, C4],
        /* c4 */ [C4, C4, C4, C4, C4, C4, C4, C8, C4, C4, C8, C4, C4],
        /* c8 */ [C8, C8, C8, C8, C8, C8, C8, C8, C8, C8, C8, C8, C8],
        /* b1 */ [U1, I1, I2, I4, I8, F2, F4, F8, C2, C4, C8, B1, BF],
        /* bf */ [BF, BF, BF, BF, BF, F4, F4, F8, C4, C4, C8, BF, BF],
    ]
};

mod sealed {
    /// Private, so that no other crate can implement [`super::Element`].
    pub trait Sealed {}
}

/// A Rust type that is the element of a tensor (`CppTypeToScalarType`).
///
/// Only this crate can implement it. Storages rely on that: every implementation is plain data
/// without padding or pointers, its size is [`ScalarType::element_size`], and every bit pattern
/// except those of `bool` is a value.
///
/// ```compile_fail,E0277
/// # use torch2rust_c10::{Element, Scalar, ScalarType, type_cast::Cast};
/// #[derive(Debug, Clone, Copy, PartialEq)]
/// struct Reference(&'static u8);
/// # impl From<Reference> for Scalar {
/// #     fn from(_: Reference) -> Scalar { Scalar::Long(0) }
/// # }
/// # impl Cast for Reference {
/// #     fn from_scalar(_: Scalar) -> Reference { Reference(&0) }
/// #     fn overflows(_: Scalar, _: bool) -> bool { false }
/// # }
/// impl Element for Reference {
///     const SCALAR_TYPE: ScalarType = ScalarType::Long;
/// }
/// ```
pub trait Element:
    Copy + PartialEq + fmt::Debug + Send + Sync + Cast + sealed::Sealed + 'static
{
    const SCALAR_TYPE: ScalarType;
}

macro_rules! elements {
    ($($rust:ty => $name:ident,)*) => {
        $(
            impl sealed::Sealed for $rust {}
            impl Element for $rust {
                const SCALAR_TYPE: ScalarType = $name;
            }
            const _: () = assert!(size_of::<$rust>() == $name.element_size());
        )*
    };
}

elements! {
    u8 => Byte,
    i8 => Char,
    i16 => Short,
    i32 => Int,
    i64 => Long,
    f16 => Half,
    f32 => Float,
    f64 => Double,
    Complex<f16> => ComplexHalf,
    Complex<f32> => ComplexFloat,
    Complex<f64> => ComplexDouble,
    bool => Bool,
    bf16 => BFloat16,
    u16 => UInt16,
    u32 => UInt32,
    u64 => UInt64,
}
