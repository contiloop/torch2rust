// SPDX-License-Identifier: BSD-3-Clause

//! The data types, memory formats and layouts that are constants of the module `torch` in Python.
//!
//! They have the names of Python, in lower case. The compiler only warns about such names where a
//! constant is defined, so programs that use them as `torch::float32` get no warning.

#![allow(non_upper_case_globals)]

use torch2rust_c10::{Layout, MemoryFormat, ScalarType};

macro_rules! dtypes {
    ($($name:ident $($legacy:ident)?: $variant:ident;)*) => {
        $(
            #[doc = concat!("The data type `torch.", stringify!($name), "`.")]
            pub const $name: ScalarType = ScalarType::$variant;
            $(
                #[doc = concat!("Another name of [`", stringify!($name), "`].")]
                pub const $legacy: ScalarType = ScalarType::$variant;
            )?
        )*

        #[cfg(test)]
        const NAMES: &[(&str, Option<&str>, ScalarType)] =
            &[$((stringify!($name), dtypes!(@name $($legacy)?), $name)),*];
    };
    (@name) => { None };
    (@name $legacy:ident) => { Some(stringify!($legacy)) };
}

dtypes! {
    float32 float: Float;
    float64 double: Double;
    float16 half: Half;
    bfloat16: BFloat16;
    int64 long: Long;
    int32 int: Int;
    int16 short: Short;
    int8: Char;
    uint8: Byte;
    uint16: UInt16;
    uint32: UInt32;
    uint64: UInt64;
    bool: Bool;
    complex32 chalf: ComplexHalf;
    complex64 cfloat: ComplexFloat;
    complex128 cdouble: ComplexDouble;
}

/// Elements in row-major order.
pub const contiguous_format: MemoryFormat = MemoryFormat::Contiguous;
/// The format of the input.
pub const preserve_format: MemoryFormat = MemoryFormat::Preserve;
/// The channels of an image lie next to each other.
pub const channels_last: MemoryFormat = MemoryFormat::ChannelsLast;
/// [`channels_last`] for tensors with five dimensions.
pub const channels_last_3d: MemoryFormat = MemoryFormat::ChannelsLast3d;

/// The usual layout, in which sizes and strides say where an element is.
pub const strided: Layout = Layout::Strided;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_data_type_has_its_name_in_python() {
        for (name, legacy, dtype) in NAMES {
            assert_eq!((*name, *legacy), (dtype.name(), dtype.legacy_name()));
        }
    }
}
