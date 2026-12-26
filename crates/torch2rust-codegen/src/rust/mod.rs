// SPDX-License-Identifier: BSD-3-Clause

//! The Rust side of the generator, which has no counterpart in the original.

pub mod api;
pub mod boxing;
pub mod defaults;
pub mod formula;
pub mod functions_manual;
pub mod kernels;
#[path = "MathBitsFallback.rs"]
mod math_bits_fallback;
pub mod naming;
pub mod operator;
pub mod operators;
pub mod translate;
pub mod types;
pub mod writer;
