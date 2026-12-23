// SPDX-License-Identifier: BSD-3-Clause

//! The smallest runtime that satisfies what the generated code expects, with a few kernels for
//! `float64` on the CPU. The tests of `torch2rust-codegen` call it.
//!
//! - `aten` stands for `torch2rust-aten`. `dispatch` and `arguments` do all that the generated
//!   code needs of them; `tensor` and `kernels` do only what the tests need.
//! - `autograd` stands for `torch2rust-autograd`, with a backward pass for simple graphs.
#![forbid(unsafe_code)]

pub mod aten;
pub mod autograd;
