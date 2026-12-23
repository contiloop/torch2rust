// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torchgen/context.py

//! The error of the generator. A build script prints it, so it is a message and nothing else.

use std::fmt;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        Error(error.to_string())
    }
}

/// Says where an error happened (`torchgen.utils.context`).
pub trait Context<T> {
    fn context(self, place: impl FnOnce() -> String) -> Result<T>;
}

impl<T> Context<T> for Result<T> {
    fn context(self, place: impl FnOnce() -> String) -> Result<T> {
        self.map_err(|error| Error(format!("{}:\n  {}", place(), error.0)))
    }
}

/// Returns an error from the calling function.
#[macro_export]
#[doc(hidden)]
macro_rules! bail {
    ($($message:tt)+) => { return Err($crate::Error::new(format!($($message)+))) };
}

/// Returns an error from the calling function unless the condition holds.
#[macro_export]
#[doc(hidden)]
macro_rules! ensure {
    ($cond:expr, $($message:tt)+) => { if !$cond { $crate::bail!($($message)+) } };
}
