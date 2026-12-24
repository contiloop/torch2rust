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

/// `torch.norm`. Its arguments `p`, `dim`, `keepdim` and `dtype` begin at `first`; `out` comes before
/// `dtype` if there is one.
pub fn norm<'py>(r: &PythonArgs<'_, 'py>, input: &Tensor, first: usize) -> PyResult<Object<'py>> {
    let dim: Option<DimVector> = r.get(first + 1)?;
    let ord = match r.object(first) {
        Some(p) if p.is_instance_of::<PyString>() => {
            let name: String = p.extract()?;
            if name != "fro" || dim.as_ref().is_some_and(|dim| dim.len() > 2) {
                return Err(NotInTorch2rust::error(&format!("torch.norm with p='{name}'")));
            }
            Scalar::Long(2)
        }
        Some(p) => unpack_scalar(&p)?,
        // As in the original, the text `fro` is the default, and `None` means the same.
        None => Scalar::Double(2.0),
    };
    let keepdim = r.get(first + 2)?;
    let has_out = first > 0;
    let dtype = r.get(first + 3 + usize::from(has_out))?;
    let out = if has_out { r.optional_tensor(first + 3)? } else { None };
    r.call(|| match out {
        Some(out) => {
            ops::linalg_vector_norm_out::call(input, ord, dim.as_deref(), keepdim, dtype, &out)
        }
        None => ops::linalg_vector_norm::call(input, ord, dim.as_deref(), keepdim, dtype),
    })
}

fn torch_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    norm(r, &input, 1)
}

/// `torch.split`: `split_size` is the length of each part, or the list of all lengths.
pub fn split<'py>(r: &PythonArgs<'_, 'py>, input: &Tensor, first: usize) -> PyResult<Object<'py>> {
    let size = r.required(first)?;
    let dim: i64 = r.get(first + 1)?;
    if check_long(&size)? || is_tensor(&size) {
        let size = unpack_index(&size)?;
        return r.call(|| ops::split::call(input, size, dim));
    }
    let sizes = if size.is_instance_of::<PyTuple>() || size.is_instance_of::<PyList>() {
        size.try_iter()?.map(|size| unpack_index(&size?)).collect::<PyResult<DimVector>>()?
    } else {
        return Err(PyTypeError::new_err(format!(
            "split_with_sizes(): argument 'split_sizes' (position 2) must be tuple of ints, not {}",
            type_name(&size)
        )));
    };
    r.call(|| ops::split_with_sizes::call(input, &sizes, dim))
}

fn torch_split<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    split(r, &input, 1)
}

/// `torch.einsum(equation, *operands)`. The tensors can also come as one list, and the equation can be
/// written with lists of numbers: `einsum(x, [0, 1], y, [1, 2], [0, 2])`.
#[pyfunction]
#[pyo3(signature = (*args))]
fn einsum<'py>(args: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
    let py = args.py();
    if args.len() < 2 {
        return Err(PyValueError::new_err(
            "einsum(): must specify the equation string and at least one operand, or at least one \
             operand and its subscripts list",
        ));
    }
    let first = args.get_item(0)?;
    let (equation, operands) = if is_tensor(&first) {
        let mut parts = Vec::new();
        let mut operands = Vec::new();
        for i in 0..args.len() / 2 {
            operands.push(args.get_item(2 * i)?);
            parts.push(subscripts(&args.get_item(2 * i + 1)?)?);
        }
        let mut equation = parts.join(",");
        if args.len() % 2 == 1 {
            equation += &format!("->{}", subscripts(&args.get_item(args.len() - 1)?)?);
        }
        (equation, operands)
    } else {
        (first.extract::<String>()?, args.iter().skip(1).collect())
    };
    let operands = match &operands[..] {
        [only] if only.is_instance_of::<PyTuple>() || only.is_instance_of::<PyList>() => {
            only.try_iter()?.collect::<PyResult<Vec<_>>>()?
        }
        _ => operands,
    };
    let tensors = operands.iter().map(|operand| {
        as_tensor(operand).map(Tensor::shallow_clone).ok_or_else(|| {
            let name = type_name(operand);
            PyTypeError::new_err(format!("einsum(): the operands must be tensors, not {name}"))
        })
    });
    let tensors = tensors.collect::<PyResult<Vec<_>>>()?;
    let result =
        crate::exceptions::without_gil(py, || ops::einsum::call(&equation, &tensors, None))?;
    crate::python_variable::wrap(py, result)
}

/// The letters for a list of numbers and `...`.
fn subscripts(list: &Bound<'_, PyAny>) -> PyResult<String> {
    let mut text = String::new();
    for item in list.try_iter()? {
        let item = item?;
        if item.is(item.py().Ellipsis()) {
            text += "...";
            continue;
        }
        let number = unpack_index(&item)?;
        let letter = match number {
            0..26 => b'A' + number as u8,
            26..52 => b'a' + (number - 26) as u8,
            _ => {
                return Err(PyValueError::new_err(
                    "einsum(): subscript in subscript list is not within the valid range [0, 52)",
                ));
            }
        };
        text.push(letter.into());
    }
    Ok(text)
}

fn nonzero<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    if r.idx() == 1 && r.get(1)? {
        return r.call(|| ops::nonzero_numpy::call(&input));
    }
    if r.idx() == 0
        && let Some(out) = r.optional_tensor(1)?
    {
        return r.call(|| ops::nonzero_out::call(&input, &out));
    }
    r.call(|| ops::nonzero::call(&input))
}

fn numel<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    r.call(|| Ok(input.numel()))
}

/// Functions that the original writes by hand although an operator has their name.
pub fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"nonzero",
            [
                "nonzero(Tensor input, *, Tensor out=None)",
                "nonzero(Tensor input, *, bool as_tuple)"
            ],
            nonzero
        ),
        binding!(Torch, c"numel", ["numel(Tensor input)"], numel),
    ]
}

/// The functions of `torch.functional`. `torch` has them instead of the operators with their names.
pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let functional = crate::add_module(module, "_functional")?;
    let bindings: [&'static Binding; 2] = [
        binding!(
            Torch,
            c"norm",
            [
                "norm(Tensor input, PyObject* p=\"fro\", IntArrayRef[1]? dim=None, bool keepdim=False, Tensor? out=None, ScalarType? dtype=None)"
            ],
            torch_norm
        ),
        binding!(
            Torch,
            c"split",
            ["split(Tensor tensor, PyObject* split_size_or_sections, int64_t dim=0)"],
            torch_split
        ),
    ];
    for binding in bindings {
        functional.add(binding.name(), binding.function(module.py(), "torch2rust.functional")?)?;
    }
    functional.add_function(wrap_pyfunction!(einsum, &functional)?)
}
