// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/functional.py (missing: atleast_1d, atleast_2d, atleast_3d, align_tensors, broadcast_shapes, broadcast_tensors, cartesian_prod, block_diag, cdist, chain_matmul, istft, lu, meshgrid, pca_lowrank, stft, svd_lowrank, tensordot, unique, unique_consecutive, unravel_index)

//! Functions of `torch` that the original writes in Python around an operator.

use crate::binding::{Binding, Object, binding};
use crate::missing::NotInTorch2rust;
use crate::python_variable::{as_tensor, is_tensor};
use crate::utils::python_arg_parser::{PythonArgs, type_name};
use crate::utils::python_numbers::{check_long, unpack_index, unpack_scalar};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};
use torch2rust::{Scalar, Tensor};
use torch2rust_aten::ops;
use torch2rust_c10::DimVector;

include!("functional/pointwise.rs");
include!("functional/reductions.rs");
include!("functional/shapes.rs");
include!("functional/random.rs");
include!("functional/linalg.rs");
include!("functional/fft.rs");
include!("functional/convolution.rs");
include!("functional/layers.rs");
include!("functional/optim.rs");
include!("functional/sparse.rs");
include!("functional/amp.rs");
include!("functional/core.rs");

#[derive(Clone, Copy)]
enum Namespace {
    Torch,
    Functional,
}

fn collect_bindings(namespace: Namespace) -> Vec<&'static Binding> {
    [
        pointwise_bindings(namespace),
        reductions_bindings(namespace),
        shapes_bindings(namespace),
        random_bindings(namespace),
        linalg_bindings(namespace),
        fft_bindings(namespace),
        convolution_bindings(namespace),
        layers_bindings(namespace),
        optim_bindings(namespace),
        sparse_bindings(namespace),
        amp_bindings(namespace),
        core_bindings(namespace),
    ]
    .concat()
}

/// Functions that the original writes by hand although an operator has their name.
pub fn bindings() -> Vec<&'static Binding> {
    collect_bindings(Namespace::Torch)
}

/// The functions of `torch.functional`. `torch` has them instead of the operators with their names.
pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let functional = crate::add_module(module, "_functional")?;
    for binding in collect_bindings(Namespace::Functional) {
        functional.add(binding.name(), binding.function(module.py(), "torch2rust.functional")?)?;
    }
    add_einsum(&functional)
}
