// SPDX-License-Identifier: BSD-3-Clause

use super::*;
use pyo3::exceptions::PyZeroDivisionError;

fields! { CrossMapLRN2d { size, alpha, beta, k } }

fn signature() -> String {
    let opts = nn::CrossMapLRN2dOpts::default();
    format!(
        "__init__(int64_t size, PyObject* alpha={}, PyObject* beta={}, PyObject* k={})",
        default_of(opts.alpha),
        default_of(opts.beta),
        opts.k
    )
}

fn construct<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    init_state(slf)?;
    let defaults = nn::CrossMapLRN2dOpts::default();
    slf.setattr("size", r.get::<i64>(0)?)?;
    slf.setattr("alpha", defaults.alpha)?;
    slf.setattr("beta", defaults.beta)?;
    slf.setattr("k", defaults.k as i64)?;
    for (i, name) in [(1, "alpha"), (2, "beta"), (3, "k")] {
        if let Some(value) = r.object(i) {
            slf.setattr(name, value)?;
        }
    }
    none(r.py())
}

fn describe<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let attr = |name: &str| r.self_object().getattr(name)?.str()?.extract::<String>();
    format!("{}, alpha={}, beta={}, k={}", attr("size")?, attr("alpha")?, attr("beta")?, attr("k")?)
        .into_bound_py_any(r.py())
}

fn run<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::CrossMapLRN2d::load(r.self_object())?;
    let input = r.tensor(0)?;
    if layer.size == 0 && without_gil(r.py(), || Ok(input.dim() == 4 && input.try_size(1)? > 0))? {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    r.call(|| layer.try_forward(&input))
}

pub(super) fn register(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    let methods = vec![
        binding!(Class, c"__init__", signature, construct, ""),
        binding!(Class, c"forward", ["forward(Tensor input)"], run),
        binding!(Class, c"extra_repr", ["extra_repr()"], describe),
    ];
    file.add(
        "CrossMapLRN2d",
        module,
        "Normalizes responses across channels of a 4D input.",
        methods,
    )?;
    Ok(())
}
