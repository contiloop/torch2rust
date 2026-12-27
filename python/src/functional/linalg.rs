// SPDX-License-Identifier: BSD-3-Clause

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

fn linalg_bindings(namespace: Namespace) -> Vec<&'static Binding> {
    match namespace {
        Namespace::Functional => vec![
            binding!(
                Torch,
                c"svd_lowrank",
                ["svd_lowrank(Tensor A, int64_t? q=6, int64_t? niter=2, Tensor? M=None)"],
                svd_lowrank
            ),
            binding!(
                Torch,
                c"pca_lowrank",
                ["pca_lowrank(Tensor A, int64_t? q=None, bool center=True, int64_t niter=2)"],
                pca_lowrank
            ),
            binding!(
                Torch,
                c"cdist",
                [
                    "cdist(Tensor x1, Tensor x2, double p=2.0, PyObject* compute_mode='use_mm_for_euclid_dist_if_necessary')"
                ],
                cdist
            ),
            binding!(
                Torch,
                c"tensordot",
                ["tensordot(Tensor a, Tensor b, PyObject* dims=2, Tensor? out=None)"],
                tensordot
            ),
            binding!(
                Torch,
                c"lu",
                ["lu(Tensor A, bool pivot=True, bool get_infos=False, PyObject* out=None)"],
                lu
            ),
        ],
        Namespace::Torch => vec![
            binding!(
                Torch,
                c"eig",
                [
                    "eig(PyObject* self, PyObject* eigenvectors=False, *, PyObject* e=None, PyObject* v=None)"
                ],
                removed::eig
            ),
            binding!(
                Torch,
                c"symeig",
                [
                    "symeig(PyObject* input, PyObject* eigenvectors=False, PyObject* upper=True, *, PyObject* out=None)"
                ],
                removed::symeig
            ),
            binding!(
                Torch,
                c"solve",
                ["solve(PyObject* input, PyObject* A, *, PyObject* out=None)"],
                removed::solve
            ),
            binding!(
                Torch,
                c"lstsq",
                ["lstsq(PyObject* input, PyObject* A, *, PyObject* out=None)"],
                removed::lstsq
            ),
            binding!(
                Torch,
                c"matrix_rank",
                [
                    "matrix_rank(PyObject* input, PyObject* tol=None, PyObject* symmetric=False, *, PyObject* out=None)"
                ],
                removed::matrix_rank
            ),
        ],
    }
}

fn add_linalg_functions(functional: &Bound<'_, PyModule>) -> PyResult<()> {
    let notes = pyo3::types::PyDict::new(functional.py());
    notes.set_item(
        "experimental_warning",
        "This function is \"experimental\" and it may change in a future PyTorch release.",
    )?;
    notes.set_item(
        "sync_note",
        "When inputs are on a CUDA device, this function synchronizes that device with the CPU.",
    )?;
    notes.set_item("sync_note_ex", "When the inputs are on a CUDA device, this function synchronizes only when :attr:`check_errors`\\ `= True`.")?;
    notes.set_item("sync_note_has_ex", "When inputs are on a CUDA device, this function synchronizes that device with the CPU. For a version of this function that does not synchronize, see :func:`{}`.")?;
    functional.add("common_notes", notes)?;
    functional.add_function(wrap_pyfunction!(chain_matmul, functional)?)?;
    functional.add_function(wrap_pyfunction!(einsum, functional)?)
}

fn cdist<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x1 = r.tensor(0)?;
    let x2 = r.tensor(1)?;
    let p = r.get(2)?;
    let mode = match r.object(3) {
        None => None,
        Some(mode) if mode.eq("use_mm_for_euclid_dist_if_necessary")? => None,
        Some(mode) if mode.eq("use_mm_for_euclid_dist")? => Some(1),
        Some(mode) if mode.eq("donot_use_mm_for_euclid_dist")? => Some(2),
        Some(mode) => {
            return Err(PyValueError::new_err(format!(
                "{} is not a valid value for compute_mode",
                mode.str()?
            )));
        }
    };
    r.call(|| ops::cdist::call(&x1, &x2, p, mode))
}

#[pyfunction(signature = (*matrices, out=None))]
fn chain_matmul<'py>(
    matrices: &Bound<'py, PyTuple>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let py = matrices.py();
    let matrices = tensor_args(matrices, false)?;
    let out = out
        .map(|x| as_tensor(x).ok_or_else(|| PyTypeError::new_err("out must be a Tensor")))
        .transpose()?;
    let result = crate::exceptions::without_gil(py, || match out {
        Some(out) => ops::chain_matmul_out::call(&matrices, out),
        None => ops::chain_matmul::call(&matrices),
    })?;
    crate::python_variable::wrap(py, result)
}

fn contraction_dims(
    dims: &Bound<'_, PyAny>,
    a: &Tensor,
    b: &Tensor,
) -> PyResult<(Vec<i64>, Vec<i64>)> {
    use pyo3::exceptions::{PyAssertionError, PyRuntimeError};
    let count = if is_tensor(dims) {
        if dims.call_method0("numel")?.extract::<usize>()? > 1 {
            let size = dims.call_method1("size", (0,))?.extract::<i64>()?;
            if size != 2 {
                return Err(PyAssertionError::new_err(format!(
                    "dims tensor must have size 2 in first dimension, got {size}"
                )));
            }
            let axes = |i: usize| dims.get_item(i)?.call_method0("tolist")?.extract::<Vec<i64>>();
            return Ok((axes(0)?, axes(1)?));
        }
        dims.call_method0("item")?.call_method0("__int__")?.extract::<i64>()?
    } else if dims.is_instance_of::<PyTuple>() || dims.is_instance_of::<PyList>() {
        match dims.len()? {
            2 => return Ok((dims.get_item(0)?.extract()?, dims.get_item(1)?.extract()?)),
            n if n < 2 => {
                return Err(PyValueError::new_err(format!(
                    "not enough values to unpack (expected 2, got {n})"
                )));
            }
            _ => return Err(PyValueError::new_err("too many values to unpack (expected 2)")),
        }
    } else if dims.is_instance_of::<pyo3::types::PyInt>() {
        dims.extract::<i64>()?
    } else {
        return Err(PyRuntimeError::new_err(format!(
            "tensordot expects dims to be int or tuple[list[int], list[int]] or list[list[int]] containing two lists, but got dims={}",
            dims.str()?
        )));
    };
    if count < 0 {
        return Err(PyRuntimeError::new_err(format!(
            "tensordot expects dims >= 0, but got dims={count}"
        )));
    }
    let tensor_count = is_tensor(dims);
    let rank = crate::exceptions::without_gil(dims.py(), || {
        // Scalar tensors bypass the Python rank check. Validate the outermost
        // axes before allocating lists whose length came from a tensor.
        if tensor_count && count > 0 {
            a.try_size(-count)?;
            b.try_size(count - 1)?;
        }
        Ok(a.dim().min(b.dim()))
    })?;
    if count > rank {
        return Err(PyRuntimeError::new_err(format!(
            "tensordot expects dims < ndim_a or ndim_b, but got dims={count}"
        )));
    }
    Ok(((-count..0).collect(), (0..count).collect()))
}

fn tensordot<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let a = r.tensor(0)?;
    let b = r.tensor(1)?;
    let dims = match r.object(2) {
        Some(dims) => dims.to_owned(),
        None => 2_i64.into_pyobject(r.py())?.into_any(),
    };
    let (left, right) = contraction_dims(&dims, &a, &b)?;
    let out = r.optional_tensor(3)?;
    r.call(|| match out {
        Some(out) => ops::tensordot_out::call(&a, &b, &left, &right, &out),
        None => ops::tensordot::call(&a, &b, &left, &right),
    })
}

pub(crate) fn tensor_lu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.self_tensor();
    let pivot = r.get(0)?;
    let infos: bool = r.get(1)?;
    if infos {
        r.call(|| ops::_lu_with_info::call(input, pivot, false))
    } else {
        r.call(|| ops::_lu_with_info::call(input, pivot, true).map(|(lu, pivots, _)| (lu, pivots)))
    }
}

fn lu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let pivot: bool = r.get(1)?;
    let infos: bool = r.get(2)?;
    let result = r
        .py()
        .import("torch2rust._C._VariableFunctions")?
        .call_method1("_lu_with_info", (r.required(0)?, pivot, !infos))?;
    let Some(out) = r.object(3) else {
        return if infos {
            Ok(result)
        } else {
            Ok(PyTuple::new(r.py(), [result.get_item(0)?, result.get_item(1)?])?.into_any())
        };
    };
    let n = out.len()?;
    let expected = if infos { 3 } else { 2 };
    if n != expected {
        return Err(PyTypeError::new_err(format!(
            "expected tuple of {expected} elements but got {n}"
        )));
    }
    if !out.is_instance_of::<PyTuple>() && !out.is_instance_of::<PyList>() {
        return Err(PyTypeError::new_err(format!(
            "argument 'out' must be tuple of Tensors, not {}",
            type_name(&out)
        )));
    }
    for i in 0..n {
        let value = result.get_item(i)?;
        out.get_item(i)?.call_method1("resize_as_", (&value,))?.call_method1("copy_", (value,))?;
    }
    Ok(out.to_owned())
}

fn svd_lowrank<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let a = r.tensor(0)?;
    let shift = r.optional_tensor(3)?;
    let opts = torch2rust::SvdLowrankOpts { q: r.get(1)?, niter: r.get(2)?, m: shift.as_deref() };
    r.call(|| torch2rust::try_svd_lowrank_opts(&a, opts))
}

fn pca_lowrank<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let a = r.tensor(0)?;
    let opts = torch2rust::PcaLowrankOpts { q: r.get(1)?, center: r.get(2)?, niter: r.get(3)? };
    r.call(|| torch2rust::try_pca_lowrank_opts(&a, opts))
}
