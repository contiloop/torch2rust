// SPDX-License-Identifier: BSD-3-Clause

//! # Numbers, data types and devices
//!
//! An argument that Python can leave out is a pointer here, and NULL stands for None. In C, the address of a
//! value can be written in place:
//!
//! ```c
//! t2r_argmax(scores, &(int64_t){1}, 0, &digits);
//! t2r_zeros((int64_t[]){2, 3}, 2, &(t2r_dtype){T2R_INT64}, NULL, NULL, NULL, &x);
//! ```
//!
//! C++ has no such expressions and needs variables.

use torch2rust::nn::Reduction;

/// A truth value. 0 is false, and every other number is true. Functions return 0 or 1.
pub type t2r_bool = i32;

/// The type of the elements of a tensor (torch.dtype).
pub type t2r_dtype = i32;

/// The order of the elements in memory (torch.memory_format).
pub type t2r_memory_format = i32;

/// How a tensor lies in memory (torch.layout).
pub type t2r_layout = i32;

/// A kind of device.
pub type t2r_device_type = i32;

/// A device, such as {T2R_DEVICE_CPU, -1} or {T2R_DEVICE_MPS, 0}. t2r_device_from_name() makes one from a
/// name such as "mps".
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct t2r_device {
    pub r#type: t2r_device_type,
    /// Counts from 0. -1 is the current device of the kind.
    pub index: i32,
}

/// One T2R_COMPLEX64 tensor element in memory.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct t2r_complex64 {
    pub re: f32,
    pub im: f32,
}

/// One T2R_COMPLEX128 tensor element in memory.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct t2r_complex128 {
    pub re: f64,
    pub im: f64,
}

/// A number whose type is known only when the program runs. t2r_scalar_int(), t2r_scalar_float() and
/// t2r_scalar_bool() make one. The type matters: a tensor of integers plus 1 has integers, and plus 1.0 it
/// has floating point numbers.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct t2r_scalar {
    /// T2R_INT64, T2R_UINT64, T2R_FLOAT64, T2R_BOOL or T2R_COMPLEX128. Use t2r_scalar_complex()
    /// and t2r_scalar_as_complex() for complex numbers. The real component is in as_float and the
    /// imaginary component occupies the bits of as_int.
    pub dtype: t2r_dtype,
    /// The number, without its fraction. For T2R_UINT64 cast this field to uint64_t.
    pub as_int: i64,
    /// The number.
    pub as_float: f64,
}

/// What a loss does with the losses of the elements.
pub type t2r_reduction = i64;
/// a loss for each
pub const T2R_REDUCTION_NONE: i64 = 0;
/// the default in Python
pub const T2R_REDUCTION_MEAN: i64 = 1;
pub const T2R_REDUCTION_SUM: i64 = 2;

const _: () = {
    assert!(T2R_REDUCTION_NONE == Reduction::None as i64);
    assert!(T2R_REDUCTION_MEAN == Reduction::Mean as i64);
    assert!(T2R_REDUCTION_SUM == Reduction::Sum as i64);
};
