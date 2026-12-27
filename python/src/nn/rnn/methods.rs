// SPDX-License-Identifier: BSD-3-Clause

use super::*;
use pyo3::exceptions::{PyFutureWarning, PyRuntimeError};
use pyo3::types::PyList;

// Resolve names on demand so replacing or tying a weight cannot leave stale references.
fn flat_weights<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let names: Vec<String> = slf.getattr("_flat_weights_names")?.extract()?;
    names
        .iter()
        .map(|key| slf.getattr(key.as_str()))
        .collect::<PyResult<Vec<_>>>()?
        .into_bound_py_any(r.py())
}

fn base_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let mode: String = r.get(0)?;
    let input = r.get(1)?;
    let hidden = r.get(2)?;
    let opts: nn::LSTMOpts = Options::read(r, 3)?;
    let slf = r.self_object();
    init_state(slf)?;
    let layer =
        without_gil(r.py(), || nn::RecurrentBase::try_uninit_opts(&mode, input, hidden, opts))?;
    slf.setattr("mode", mode)?;
    Fields::store(layer, slf)?;
    slf.call_method0("reset_parameters")
}

fn cell_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    init_state(slf)?;
    let (input, hidden, bias, chunks): (i64, i64, bool, i64) =
        (r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?);
    let (device, dtype) = read_factory(r, 4)?;
    slf.setattr("input_size", input)?;
    slf.setattr("hidden_size", hidden)?;
    slf.setattr("bias", bias)?;
    let width = chunks
        .checked_mul(hidden)
        .ok_or_else(|| PyRuntimeError::new_err("RNN cell size overflow"))?;
    for (name, shape) in [
        ("weight_ih", vec![width, input]),
        ("weight_hh", vec![width, hidden]),
        ("bias_ih", vec![width]),
        ("bias_hh", vec![width]),
    ] {
        let p = if bias || shape.len() == 2 {
            Some(without_gil(r.py(), || {
                nn::Parameter::try_new(torch2rust_aten::ops::empty::call(
                    &shape, dtype, None, device, None, None,
                )?)
            })?)
        } else {
            None
        };
        p.store(slf, &PyString::new(r.py(), name))?;
    }
    slf.call_method0("reset_parameters")
}

fn reset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let b = nn::recurrent_bound(slf.getattr("hidden_size")?.extract()?);
    // parameters() preserves registration order, removes ties and includes subclasses.
    for p in slf.call_method0("parameters")?.try_iter()? {
        let p = p?;
        let weight = as_tensor(&p).ok_or_else(|| PyTypeError::new_err("expected a parameter"))?;
        without_gil(r.py(), || {
            nn::init::try_uniform__opts(weight, nn::init::UniformOpts { a: -b, b, generator: None })
        })?;
    }
    none(r.py())
}

fn check_input<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer: nn::RecurrentBase = Fields::load(r.self_object())?;
    let x = r.tensor(0)?;
    let sizes = r.optional_tensor(1)?;
    r.call(|| layer.try_check_input(&x, sizes.as_deref()))
}

fn expected<'py, const CELL: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer: nn::RecurrentBase = Fields::load(r.self_object())?;
    let x = r.tensor(0)?;
    let sizes = r.optional_tensor(1)?;
    let [layers, batch, width] = without_gil(r.py(), || {
        if CELL {
            layer.try_get_expected_cell_size(&x, sizes.as_deref())
        } else {
            layer.try_get_expected_hidden_size(&x, sizes.as_deref())
        }
    })?;
    (layers, batch, width).into_bound_py_any(r.py())
}

fn check_hidden_size<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let expected = r.required(1)?;
    let shape = r.required(0)?.call_method0("size")?;
    if !shape.eq(&expected)? {
        let msg = match r.object(2) {
            Some(msg) => msg.to_owned(),
            None => PyString::new(r.py(), "Expected hidden size {}, got {}").into_any(),
        };
        let actual = PyList::new(r.py(), shape.extract::<Vec<i64>>()?)?;
        let text = msg.call_method1("format", (expected, actual))?.extract::<String>()?;
        return Err(PyRuntimeError::new_err(text));
    }
    none(r.py())
}

fn check_forward_args<'py, const LSTM: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let x = r.required(0)?;
    let hidden = r.required(1)?;
    let sizes = r.object(2).map(|s| s.to_owned());
    slf.call_method1("check_input", (&x, &sizes))?;
    let shape = slf.call_method1("get_expected_hidden_size", (&x, &sizes))?;
    if LSTM {
        slf.call_method1(
            "check_hidden_size",
            (hidden.get_item(0)?, shape, "Expected hidden[0] size {}, got {}"),
        )?;
        let cell = slf.call_method1("get_expected_cell_size", (&x, &sizes))?;
        slf.call_method1(
            "check_hidden_size",
            (hidden.get_item(1)?, cell, "Expected hidden[1] size {}, got {}"),
        )?;
    } else {
        slf.call_method1("check_hidden_size", (hidden, shape))?;
    }
    none(r.py())
}

fn permute_hidden<'py, const LSTM: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let hx = r.required(0)?;
    let Some(idx) = r.object(1) else { return Ok(hx) };
    let select = |x: &Object<'py>| x.call_method1("index_select", (1, idx.to_owned()));
    if LSTM {
        (select(&hx.get_item(0)?)?, select(&hx.get_item(1)?)?).into_bound_py_any(r.py())
    } else {
        select(&hx)
    }
}

fn apply_permutation<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    PyErr::warn(r.py(),&r.py().get_type::<PyFutureWarning>(),c"`apply_permutation` is deprecated, please use `tensor.index_select(dim, permutation)` instead",1)?;
    let x = r.tensor(0)?;
    let idx = r.tensor(1)?;
    let dim = r.get(2)?;
    r.call(|| nn::try_apply_permutation(&x, &idx, dim))
}

pub(super) fn register(file: &File<'_, '_>) -> PyResult<()> {
    let f = binding!(
        Torch,
        c"apply_permutation",
        ["apply_permutation(Tensor tensor, Tensor permutation, int64_t dim=1)"],
        apply_permutation
    );
    file.place.add(f.name(), f.function(file.place.py(), "torch2rust.nn.modules.rnn")?)
}

fn reset_method() -> &'static Binding {
    binding!(Class, c"reset_parameters", ["reset_parameters()"], reset)
}

pub(super) fn cell_methods() -> Vec<&'static Binding> {
    vec![
        binding!(
            Class,
            c"__init__",
            [
                "__init__(int64_t input_size, int64_t hidden_size, bool bias, int64_t num_chunks, Device? device=None, ScalarType? dtype=None)"
            ],
            cell_init
        ),
        reset_method(),
    ]
}

pub(super) fn base_methods() -> Vec<&'static Binding> {
    vec![
        init!("std::string mode, int64_t input_size, int64_t hidden_size", nn::LSTMOpts, base_init),
        reset_method(),
        binding!(Class, c"flatten_parameters", ["flatten_parameters()"], flatten_parameters),
        binding!(Class, c"_get_flat_weights", ["_get_flat_weights()"], flat_weights),
        binding!(Class, c"_get_all_weights", ["_get_all_weights()"], all_weights),
        binding!(
            Class,
            c"check_input",
            ["check_input(Tensor input, Tensor? batch_sizes)"],
            check_input
        ),
        binding!(
            Class,
            c"get_expected_hidden_size",
            ["get_expected_hidden_size(Tensor input, Tensor? batch_sizes)"],
            expected::<false>
        ),
        binding!(
            Class,
            c"check_hidden_size",
            ["check_hidden_size(Tensor hx, PyObject* expected_hidden_size, PyObject* msg=None)"],
            check_hidden_size
        ),
        binding!(
            Class,
            c"check_forward_args",
            ["check_forward_args(Tensor input, PyObject* hidden, Tensor? batch_sizes)"],
            check_forward_args::<false>
        ),
        binding!(
            Class,
            c"permute_hidden",
            ["permute_hidden(PyObject* hx, Tensor? permutation)"],
            permute_hidden::<false>
        ),
    ]
}

pub(super) fn lstm_methods() -> Vec<&'static Binding> {
    vec![
        binding!(
            Class,
            c"get_expected_cell_size",
            ["get_expected_cell_size(Tensor input, Tensor? batch_sizes)"],
            expected::<true>
        ),
        binding!(
            Class,
            c"check_forward_args",
            ["check_forward_args(Tensor input, PyObject* hidden, Tensor? batch_sizes)"],
            check_forward_args::<true>
        ),
        binding!(
            Class,
            c"permute_hidden",
            ["permute_hidden(PyObject* hx, Tensor? permutation)"],
            permute_hidden::<true>
        ),
    ]
}
