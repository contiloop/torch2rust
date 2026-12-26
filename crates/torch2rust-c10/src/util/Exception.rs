// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/util/Exception.h (missing: Backtrace, Error::add_context, BufferError, LinAlgError, SyntaxError, DistError)
//   partial c10/util/Exception.cpp (missing: Error::what, GetExceptionString)
//   merged  torch/headeronly/util/Exception.h

//! The kinds of errors, the error type and the checks that return it.
//!
//! The original throws; here every function that can fail returns [`Result`], and the `torch_check`
//! family of macros returns early from the calling function.

use std::fmt;

macro_rules! error_kinds {
    ($($(#[$doc:meta])* $name:ident = $code:literal, $python:literal;)*) => {
        /// What went wrong. This is the only definition of the kinds; the C status codes and the
        /// Python exceptions are generated from it.
        ///
        /// A number never changes once it is given, because it is part of the C interface. `0`
        /// means success there and is no kind.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(i32)]
        #[non_exhaustive]
        pub enum ErrorKind {
            $($(#[$doc])* $name = $code,)*
        }

        impl ErrorKind {
            /// Every kind in the order of its code.
            pub const ALL: &'static [ErrorKind] = &[$(ErrorKind::$name),*];

            /// The name of the variant.
            pub const fn name(self) -> &'static str {
                match self { $(ErrorKind::$name => stringify!($name),)* }
            }

            /// The Python exception. A name with a dot is not a built-in one.
            pub const fn python_name(self) -> &'static str {
                match self { $(ErrorKind::$name => $python,)* }
            }
        }
    };
}

error_kinds! {
    /// A failed check without a more specific kind, internal assertions included.
    Runtime = 1, "RuntimeError";
    Index = 2, "IndexError";
    Value = 3, "ValueError";
    Type = 4, "TypeError";
    NotImplemented = 5, "NotImplementedError";
    OutOfMemory = 6, "torch2rust.OutOfMemoryError";
    Assertion = 7, "AssertionError";
    Key = 8, "KeyError";
    Attribute = 9, "AttributeError";
    /// Python raises `FileNotFoundError` when [`Error::is_not_found`] holds.
    Io = 10, "OSError";
    Unpickling = 11, "pickle.UnpicklingError";
    /// A panic that was caught at the edge to C or Python.
    Internal = 12, "RuntimeError";
    /// A failure reported by an accelerator while executing an operator.
    Accelerator = 13, "torch2rust.AcceleratorError";
}

impl ErrorKind {
    /// The unqualified name returned by Python's type(error).__name__.
    pub fn python_class_name(self) -> &'static str {
        self.python_name().rsplit('.').next().expect("an exception has a name")
    }

    /// The status code of the C interface.
    pub const fn code(self) -> i32 {
        self as i32
    }

    pub fn from_code(code: i32) -> Option<ErrorKind> {
        Self::ALL.iter().copied().find(|kind| kind.code() == code)
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// An error with its kind and message. It is one pointer wide, so that a `Result` stays cheap.
#[derive(Clone)]
pub struct Error(Box<Contents>);

#[derive(Clone)]
struct Contents {
    kind: ErrorKind,
    message: String,
    is_not_found: bool,
}

impl Error {
    #[cold]
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Error {
        Error(Box::new(Contents { kind, message: message.into(), is_not_found: false }))
    }

    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }

    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// The same kind of error with another message, for a caller that knows more about it.
    #[must_use]
    pub fn with_message(mut self, message: impl Into<String>) -> Error {
        self.0.message = message.into();
        self
    }

    /// True for an [`ErrorKind::Io`] error about a missing file.
    pub fn is_not_found(&self) -> bool {
        self.0.is_not_found
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        let mut result = Error::new(ErrorKind::Io, error.to_string());
        result.0.is_not_found = error.kind() == std::io::ErrorKind::NotFound;
        result
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind().name(), self.message())
    }
}

impl std::error::Error for Error {}

/// Builds an [`Error`] of the given kind: `torch_error!(Value, "bad size {size}")`.
#[macro_export]
macro_rules! torch_error {
    ($kind:ident, $($message:tt)+) => {
        $crate::Error::new($crate::ErrorKind::$kind, ::std::format!($($message)+))
    };
}

/// Returns an error of the given kind from the calling function unless the condition holds
/// (`TORCH_CHECK_WITH`). The other checks are short forms for the common kinds.
#[macro_export]
macro_rules! torch_check_with {
    ($kind:ident, $cond:expr $(,)?) => {
        $crate::torch_check_with!(
            $kind,
            $cond,
            "{}",
            ::std::concat!(
                "Expected ",
                ::std::stringify!($cond),
                " to be true, but got false."
            )
        )
    };
    ($kind:ident, $cond:expr, $($message:tt)+) => {
        if !$cond {
            return ::std::result::Result::Err($crate::torch_error!($kind, $($message)+));
        }
    };
}

/// `TORCH_CHECK`: a `Runtime` error.
#[macro_export]
macro_rules! torch_check {
    ($($arguments:tt)+) => { $crate::torch_check_with!(Runtime, $($arguments)+) };
}

/// `TORCH_CHECK_INDEX`: an `Index` error.
#[macro_export]
macro_rules! torch_check_index {
    ($($arguments:tt)+) => { $crate::torch_check_with!(Index, $($arguments)+) };
}

/// `TORCH_CHECK_VALUE`: a `Value` error.
#[macro_export]
macro_rules! torch_check_value {
    ($($arguments:tt)+) => { $crate::torch_check_with!(Value, $($arguments)+) };
}

/// `TORCH_CHECK_TYPE`: a `Type` error.
#[macro_export]
macro_rules! torch_check_type {
    ($($arguments:tt)+) => { $crate::torch_check_with!(Type, $($arguments)+) };
}

/// `TORCH_CHECK_NOT_IMPLEMENTED`: a `NotImplemented` error.
#[macro_export]
macro_rules! torch_check_not_implemented {
    ($($arguments:tt)+) => { $crate::torch_check_with!(NotImplemented, $($arguments)+) };
}

/// `TORCH_INTERNAL_ASSERT`: a `Runtime` error, as in the original, that names the condition and the
/// place. Use it for mistakes in torch2rust, not for mistakes of its user.
#[macro_export]
macro_rules! torch_internal_assert {
    ($cond:expr $(,)?) => { $crate::torch_internal_assert!($cond, "") };
    ($cond:expr, $($message:tt)+) => {
        $crate::torch_check_with!(
            Runtime,
            $cond,
            "{} INTERNAL ASSERT FAILED at {}:{}, please report a bug to torch2rust. {}",
            ::std::stringify!($cond),
            ::std::file!(),
            ::std::line!(),
            ::std::format_args!($($message)+)
        )
    };
}
