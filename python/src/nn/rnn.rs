// SPDX-License-Identifier: BSD-3-Clause
//! Recurrent modules borrow the current Python parameters on every call.

use super::*;

options! {
    nn::RNNOpts { num_layers, nonlinearity, bias, batch_first, dropout, bidirectional } + device, dtype
    nn::GRUOpts { num_layers, bias, batch_first, dropout, bidirectional } + device, dtype
    nn::LSTMOpts { num_layers, bias, batch_first, dropout, bidirectional, proj_size } + device, dtype
    nn::RNNCellOpts { bias, nonlinearity } + device, dtype
    nn::LSTMCellOpts { bias } + device, dtype
    nn::GRUCellOpts { bias } + device, dtype
}
fields! {
    RecurrentBase {input_size,hidden_size,num_layers,bias,batch_first,dropout,bidirectional,proj_size,training,weights}
    GRU {base,mode}
    LSTM {base,mode}
    RNNCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh,nonlinearity}
    LSTMCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh}
    GRUCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh}
}
#[path = "rnn/methods.rs"]
mod methods;

use crate::utils::wrap_outputs::IntoObject;

impl Fields for nn::RNN {
    fn store(self, module: &Bound<'_, PyAny>) -> PyResult<()> {
        let activation = if self.mode == "RNN_RELU" { "relu" } else { "tanh" };
        module.setattr("nonlinearity", activation)?;
        module.setattr("mode", self.mode)?;
        Fields::store(self.base, module)
    }
    fn load(module: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self { base: Fields::load(module)?, mode: module.getattr("mode")?.extract()? })
    }
}

fn all_weights<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let module = r.self_object();
    let names: Vec<Vec<String>> = module.getattr("_all_weights")?.extract()?;
    let mut weights = Vec::new();
    for group in names {
        let tensors = group
            .into_iter()
            .map(|name| module.getattr(name.as_str()))
            .collect::<PyResult<Vec<_>>>()?;
        weights.push(tensors);
    }
    weights.into_bound_py_any(r.py())
}

impl Attribute for nn::RecurrentBase {
    fn store(self, module: &Bound<'_, PyAny>, _: &Bound<'_, PyString>) -> PyResult<()> {
        Fields::store(self, module)
    }
    fn load(module: &Bound<'_, PyAny>, _: &Bound<'_, PyString>) -> PyResult<Self> {
        Fields::load(module)
    }
}

impl Attribute for nn::RecurrentWeights {
    fn store(self, module: &Bound<'_, PyAny>, _: &Bound<'_, PyString>) -> PyResult<()> {
        let mut names = Vec::new();
        for group in self.0 {
            let mut keys = Vec::new();
            for (key, p) in group {
                p.store(module, &PyString::new(module.py(), &key))?;
                keys.push(key);
            }
            names.push(keys);
        }
        module
            .setattr("_flat_weights_names", names.iter().flatten().cloned().collect::<Vec<_>>())?;
        module.setattr("_all_weights", names)?;
        module.call_method0("flatten_parameters").map(drop)
    }
    fn load(module: &Bound<'_, PyAny>, _: &Bound<'_, PyString>) -> PyResult<Self> {
        let names: Vec<Vec<String>> = module.getattr("_all_weights")?.extract()?;
        let mut groups = Vec::new();
        for group in names {
            let mut params = Vec::new();
            for key in group {
                let p = nn::Parameter::load(module, &PyString::new(module.py(), &key))?;
                params.push((key, p));
            }
            groups.push(params);
        }
        Ok(Self(groups))
    }
}

fn simple<'py, L, O: IntoObject + Send>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: Fields + for<'a, 'b> Forward<(&'a Tensor, Option<&'b Tensor>), Output = O>,
{
    let layer = L::load(r.self_object())?;
    let x = r.tensor(0)?;
    let h = r.optional_tensor(1)?;
    r.call(|| layer.try_forward((&*x, h.as_deref())))
}

fn lstm<'py, L, O: IntoObject + Send>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: Fields + for<'a, 'b, 'c> Forward<(&'a Tensor, Option<(&'b Tensor, &'c Tensor)>), Output = O>,
{
    let layer = L::load(r.self_object())?;
    let x = r.tensor(0)?;
    let hx = if r.is_none(1) { None } else { Some(r.tensorlist_n::<2>(1)?) };
    r.call(|| layer.try_forward((&*x, hx.as_ref().map(|[h, c]| (h, c)))))
}

pub(super) fn register(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    for f in [
        binding!(
            Torch,
            c"pad_sequence",
            [
                "pad_sequence(PyObject* sequences, bool batch_first=False, double padding_value=0.0, std::string padding_side='right')"
            ],
            pad_sequence
        ),
        binding!(
            Torch,
            c"pack_padded_sequence",
            [
                "pack_padded_sequence(Tensor input, PyObject* lengths, bool batch_first=False, bool enforce_sorted=True)"
            ],
            pack
        ),
        binding!(
            Torch,
            c"pad_packed_sequence",
            [
                "pad_packed_sequence(PyObject* sequence, bool batch_first=False, double padding_value=0.0, int64_t? total_length=None)"
            ],
            pad
        ),
    ] {
        file.place.add(f.name(), f.function(file.place.py(), "torch2rust.nn.utils.rnn")?)?;
    }
    methods::register(file)?;
    let base = file.add(
        "RNNCellBase",
        module,
        "Base class for recurrent cells.",
        methods::cell_methods(),
    )?;
    macro_rules! register_layer {
        ($parent:expr, $layer:ident,$opts:ident,$signature:literal,$forward:path $(,$extra:expr)?) => {{
            fn make<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                let (i, h, opts) = (r.get(0)?, r.get(1)?, Options::read(r, 2)?);
                finish_and_reset(r, move || nn::$layer::try_uninit_opts(i, h, opts))
            }
            let methods = vec![
                init!("int64_t input_size, int64_t hidden_size", nn::$opts, make),
                binding!(Class, c"forward", [$signature], $forward),
                binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::$layer>),
            ];
            $(let methods = methods.into_iter().chain($extra).collect();)?
            file.add(stringify!($layer), $parent, "Applies a recurrent layer.", methods)?;
        }};
    }
    register_layer!(
        &base,
        GRUCell,
        GRUCellOpts,
        "forward(Tensor input, Tensor? hx=None)",
        simple::<nn::GRUCell, _>
    );
    register_layer!(
        &base,
        RNNCell,
        RNNCellOpts,
        "forward(Tensor input, Tensor? hx=None)",
        simple::<nn::RNNCell, _>
    );
    register_layer!(
        &base,
        LSTMCell,
        LSTMCellOpts,
        "forward(Tensor input, TensorList? hx=None)",
        lstm::<nn::LSTMCell, _>
    );
    let base = file.add(
        "RNNBase",
        module,
        "Base class for recurrent sequence layers.",
        methods::base_methods(),
    )?;
    let property = file.place.py().import("builtins")?.getattr("property")?;
    base.setattr("all_weights", property.call1((base.getattr("_get_all_weights")?,))?)?;
    base.setattr("_flat_weights", property.call1((base.getattr("_get_flat_weights")?,))?)?;
    register_layer!(
        &base,
        GRU,
        GRUOpts,
        "forward(PyObject* input, Tensor? hx=None)",
        sequence::<nn::GRU>
    );
    register_layer!(
        &base,
        RNN,
        RNNOpts,
        "forward(PyObject* input, Tensor? hx=None)",
        sequence::<nn::RNN>
    );
    register_layer!(
        &base,
        LSTM,
        LSTMOpts,
        "forward(PyObject* input, TensorList? hx=None)",
        lstm_sequence,
        methods::lstm_methods()
    );
    Ok(())
}

fn flatten_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    // This optimization applies only to cuDNN.
    none(r.py())
}

use nn::utils::rnn::{PackedSequence, try_pack_padded_sequence, try_pad_packed_sequence};
use pyo3::exceptions::PyTypeError;

impl IntoObject for PackedSequence {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        let cls = py.import("torch2rust.nn.utils.rnn")?.getattr("PackedSequence")?;
        cls.call1((
            self.data.into_object(py)?,
            self.batch_sizes.into_object(py)?,
            self.sorted_indices.into_object(py)?,
            self.unsorted_indices.into_object(py)?,
        ))
    }
}

fn unpack(obj: &Bound<'_, PyAny>) -> PyResult<PackedSequence> {
    let get = |key: &str| -> PyResult<Option<Tensor>> {
        let value = obj.getattr(key)?;
        if value.is_none() {
            return Ok(None);
        }
        as_tensor(&value)
            .map(|t| Some(t.shallow_clone()))
            .ok_or_else(|| PyTypeError::new_err(format!("{key} must be a Tensor")))
    };
    Ok(PackedSequence {
        data: get("data")?.ok_or_else(|| PyTypeError::new_err("missing packed data"))?,
        batch_sizes: get("batch_sizes")?
            .ok_or_else(|| PyTypeError::new_err("missing batch sizes"))?,
        sorted_indices: get("sorted_indices")?,
        unsorted_indices: get("unsorted_indices")?,
    })
}

fn pad_sequence<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let obj = r.required(0)?;
    let iter = obj.try_iter().map_err(|_| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "pad_sequence: Expected iterable for input sequences, but got arg of type: {}",
            obj.get_type()
        ))
    })?;
    let sequences = iter
        .map(|v| {
            as_tensor(&v?)
                .map(Tensor::shallow_clone)
                .ok_or_else(|| PyTypeError::new_err("expected a tensor"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let (first, padding, side): (bool, f64, String) = (r.get(1)?, r.get(2)?, r.get(3)?);
    r.call(|| torch2rust_aten::ops::pad_sequence::call(&sequences, first, padding, &side))
}

fn pack<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let obj = r.object(1).ok_or_else(|| PyTypeError::new_err("missing lengths"))?;
    let lengths = if let Some(t) = as_tensor(&obj) {
        without_gil(r.py(), || {
            torch2rust_c10::torch_check!(
                t.is_cpu() && t.dim() == 1,
                "lengths must be a 1D CPU tensor"
            );
            t.try_to(torch2rust::ScalarType::Long)?.try_to_vec::<i64>()
        })?
    } else {
        obj.extract::<Vec<i64>>()?
    };
    let (first, sorted) = (r.get(2)?, r.get(3)?);
    r.call(|| try_pack_padded_sequence(&x, &lengths, first, sorted))
}

fn pad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let packed = r.object(0).ok_or_else(|| PyTypeError::new_err("missing packed input"))?;
    let input = unpack(&packed)?;
    let (first, value, total) = (r.get(1)?, r.get(2)?, r.get(3)?);
    r.call(|| try_pad_packed_sequence(&input, first, value, total))
}

fn sequence<'py, L>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: Fields
        + for<'a, 'b> Forward<(&'a Tensor, Option<&'b Tensor>), Output = (Tensor, Tensor)>
        + for<'a, 'b> Forward<
            (&'a PackedSequence, Option<&'b Tensor>),
            Output = (PackedSequence, Tensor),
        >,
{
    let obj = r.object(0).ok_or_else(|| PyTypeError::new_err("missing input"))?;
    if as_tensor(&obj).is_some() {
        return simple::<L, _>(r);
    }
    let input = unpack(&obj)?;
    let layer = L::load(r.self_object())?;
    let h = r.optional_tensor(1)?;
    r.call(|| layer.try_forward((&input, h.as_deref())))
}

fn lstm_sequence<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let obj = r.object(0).ok_or_else(|| PyTypeError::new_err("missing input"))?;
    if as_tensor(&obj).is_some() {
        return lstm::<nn::LSTM, _>(r);
    }
    let input = unpack(&obj)?;
    let layer = nn::LSTM::load(r.self_object())?;
    let hx = if r.is_none(1) { None } else { Some(r.tensorlist_n::<2>(1)?) };
    r.call(|| layer.try_forward((&input, hx.as_ref().map(|[h, c]| (h, c)))))
}
