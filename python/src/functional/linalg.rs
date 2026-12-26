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

fn linalg_bindings(_: Namespace) -> Vec<&'static Binding> {
    vec![]
}

fn add_einsum(functional: &Bound<'_, PyModule>) -> PyResult<()> {
    functional.add_function(wrap_pyfunction!(einsum, functional)?)
}
