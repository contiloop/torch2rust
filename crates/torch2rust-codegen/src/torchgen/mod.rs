// SPDX-License-Identifier: BSD-3-Clause

//! `torchgen`: the model of the operator definitions.

pub mod api;
// `gen` is a keyword.
#[path = "gen.rs"]
pub mod gen_;
pub mod model;
pub mod native_function_generation;
pub mod utils;
