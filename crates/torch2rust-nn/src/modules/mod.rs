// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/__init__.py (missing: what the headers of the other files miss)

//! The modules, in files with the names of those in Python.

pub mod activation;
pub mod adaptive;
pub mod batchnorm;
pub mod bilinear;
pub mod channelshuffle;
pub mod container;
pub mod conv;
pub mod cross_map;
pub mod distance;
pub mod dropout;
pub(crate) mod embedding_bag;
pub mod flatten;
pub mod fold;
pub mod instancenorm;
pub mod linear;
pub mod loss;
pub mod module;
pub mod normalization;
pub mod padding;
pub mod pixelshuffle;
pub mod pooling;
pub mod rnn;
pub mod sparse;
pub mod transformer;
pub mod upsampling;
pub mod utils;

use crate::{Parameter, ParameterOpts};
use torch2rust_aten::ops;
use torch2rust_c10::Result;

/// How Python prints a `bool`, for the settings of a module.
fn python_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// How Python prints a `float`, for the settings of a module.
fn python_float(value: f64) -> String {
    let text = format!("{value:?}");
    // Both write an exponent for the same numbers, but Python with a sign and at least two digits.
    let Some((digits, exponent)) = text.split_once('e') else { return text };
    let (sign, exponent) = exponent.strip_prefix('-').map_or(('+', exponent), |rest| ('-', rest));
    format!("{digits}e{sign}{exponent:0>2}")
}

/// Copies a parameter, as `copy.deepcopy` does.
fn deep_copy(parameter: &Parameter) -> Result<Parameter> {
    let opts = ParameterOpts { requires_grad: parameter.requires_grad() };
    Parameter::try_new_opts(ops::clone::call(&ops::detach::call(parameter)?, None)?, opts)
}
