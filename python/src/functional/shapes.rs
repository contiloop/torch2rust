// SPDX-License-Identifier: BSD-3-Clause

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

fn shapes_bindings(namespace: Namespace) -> Vec<&'static Binding> {
    match namespace {
        Namespace::Torch => vec![binding!(
            Torch,
            c"nonzero",
            [
                "nonzero(Tensor input, *, Tensor out=None)",
                "nonzero(Tensor input, *, bool as_tuple)"
            ],
            nonzero
        )],
        Namespace::Functional => vec![binding!(
            Torch,
            c"split",
            ["split(Tensor tensor, PyObject* split_size_or_sections, int64_t dim=0)"],
            torch_split
        )],
    }
}

fn tensor_args(args: &Bound<'_, PyTuple>, unpack: bool) -> PyResult<Vec<Tensor>> {
    let tensors = if unpack && args.len() == 1 && !is_tensor(&args.get_item(0)?) {
        args.get_item(0)?.try_iter()?.collect::<PyResult<Vec<_>>>()?
    } else {
        args.iter().collect()
    };
    tensors
        .iter()
        .map(|x| {
            as_tensor(x).map(Tensor::shallow_clone).ok_or_else(|| {
                PyTypeError::new_err(format!("expected a Tensor, got {}", type_name(x)))
            })
        })
        .collect()
}

macro_rules! atleast {
    ($name:ident, $seq:ident) => {
        #[pyfunction]
        #[pyo3(signature = (*tensors))]
        fn $name<'py>(tensors: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
            use crate::utils::wrap_outputs::IntoObject;
            let py = tensors.py();
            let single = tensors.len() == 1 && is_tensor(&tensors.get_item(0)?);
            let xs = tensor_args(tensors, true)?;
            if single {
                crate::exceptions::without_gil(py, || ops::$name::call(&xs[0]))?.into_object(py)
            } else {
                crate::exceptions::without_gil(py, || ops::$seq::call(&xs))?.into_object(py)
            }
        }
    };
}
atleast!(atleast_1d, atleast_1d_sequence);
atleast!(atleast_2d, atleast_2d_sequence);
atleast!(atleast_3d, atleast_3d_sequence);

#[pyfunction]
#[pyo3(signature = (*tensors))]
fn broadcast_tensors<'py>(tensors: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
    use crate::utils::wrap_outputs::IntoObject;
    let py = tensors.py();
    let xs = tensor_args(tensors, false)?;
    crate::exceptions::without_gil(py, || ops::broadcast_tensors::call(&xs))?.into_object(py)
}

#[pyfunction]
#[pyo3(signature = (*shapes))]
fn broadcast_shapes<'py>(shapes: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
    use crate::exceptions::OrRaise;
    let mut result = DimVector::new();
    for shape in shapes.iter() {
        let dims = if check_long(&shape)? {
            vec![unpack_index(&shape)?]
        } else {
            shape.extract::<Vec<i64>>()?
        };
        if dims.iter().any(|&d| d < 0) {
            return Err(PyValueError::new_err(
                "Attempting to broadcast a dimension with negative length!",
            ));
        }
        result = torch2rust_aten::expand_utils::infer_size(&result, &dims).or_raise()?;
    }
    Ok(crate::size::size_object(shapes.py(), &result)?.into_any())
}

fn add_shape_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(meshgrid, module)?)?;
    module.add_function(wrap_pyfunction!(cartesian_prod, module)?)?;
    module.add_function(wrap_pyfunction!(block_diag, module)?)?;
    module.add_function(wrap_pyfunction!(atleast_1d, module)?)?;
    module.add_function(wrap_pyfunction!(atleast_2d, module)?)?;
    module.add_function(wrap_pyfunction!(atleast_3d, module)?)?;
    module.add_function(wrap_pyfunction!(broadcast_shapes, module)?)?;
    module.add_function(wrap_pyfunction!(broadcast_tensors, module)?)
}

#[pyfunction]
#[pyo3(signature = (*tensors, indexing=None))]
fn meshgrid<'py>(tensors: &Bound<'py, PyTuple>, indexing: Option<String>) -> PyResult<Object<'py>> {
    use crate::utils::wrap_outputs::IntoObject;
    let py = tensors.py();
    let xs = tensor_args(tensors, true)?;
    crate::exceptions::without_gil(py, || match indexing {
        Some(mode) => ops::meshgrid_indexing::call(&xs, &mode),
        None => ops::meshgrid::call(&xs),
    })?
    .into_object(py)
}

#[pyfunction]
#[pyo3(signature = (*tensors))]
fn cartesian_prod<'py>(tensors: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
    let xs = tensor_args(tensors, false)?;
    let result = crate::exceptions::without_gil(tensors.py(), || ops::cartesian_prod::call(&xs))?;
    crate::python_variable::wrap(tensors.py(), result)
}

#[pyfunction]
#[pyo3(signature = (*tensors))]
fn block_diag<'py>(tensors: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
    let xs = tensor_args(tensors, false)?;
    let result = crate::exceptions::without_gil(tensors.py(), || ops::block_diag::call(&xs))?;
    crate::python_variable::wrap(tensors.py(), result)
}
