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
    RNN {base,mode}
    RNNCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh,nonlinearity}
    LSTMCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh}
    GRUCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh}
}
reset! {RNN GRU LSTM RNNCell LSTMCell GRUCell}

use crate::utils::wrap_outputs::IntoObject;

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
        module.setattr("_all_weights", names)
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
    let base = file.add("RNNCellBase", module, "Base class for recurrent cells.", Vec::new())?;
    macro_rules! register_layer {
        ($parent:expr, $layer:ident,$opts:ident,$signature:literal,$forward:path) => {{
            fn make<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                let (i, h, opts) = (r.get(0)?, r.get(1)?, Options::read(r, 2)?);
                finish_and_reset(r, move || nn::$layer::try_uninit_opts(i, h, opts))
            }
            let methods = with_reset!(
                nn::$layer,
                vec![
                    init!("int64_t input_size, int64_t hidden_size", nn::$opts, make),
                    binding!(Class, c"forward", [$signature], $forward),
                    binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::$layer>),
                ]
            );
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
        vec![binding!(Class, c"flatten_parameters", ["flatten_parameters()"], flatten_parameters)],
    )?;
    register_layer!(
        &base,
        GRU,
        GRUOpts,
        "forward(Tensor input, Tensor? hx=None)",
        simple::<nn::GRU, _>
    );
    register_layer!(
        &base,
        RNN,
        RNNOpts,
        "forward(Tensor input, Tensor? hx=None)",
        simple::<nn::RNN, _>
    );
    register_layer!(
        &base,
        LSTM,
        LSTMOpts,
        "forward(Tensor input, TensorList? hx=None)",
        lstm::<nn::LSTM, _>
    );
    Ok(())
}

fn flatten_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    // This optimization applies only to cuDNN.
    none(r.py())
}
