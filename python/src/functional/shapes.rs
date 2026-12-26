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
