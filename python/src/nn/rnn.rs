// SPDX-License-Identifier: BSD-3-Clause
//! Recurrent modules borrow the current Python parameters on every call.

use super::*;

options! {
    nn::RNNCellOpts { bias, nonlinearity } + device, dtype
    nn::LSTMCellOpts { bias } + device, dtype
    nn::GRUCellOpts { bias } + device, dtype
}
fields! {
    RNNCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh,nonlinearity}
    LSTMCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh}
    GRUCell {input_size,hidden_size,bias,weight_ih,weight_hh,bias_ih,bias_hh}
}
reset! {RNNCell LSTMCell GRUCell}

fn simple<'py, L>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: Fields + for<'a, 'b> Forward<(&'a Tensor, Option<&'b Tensor>), Output = Tensor>,
{
    let layer = L::load(r.self_object())?;
    let x = r.tensor(0)?;
    let h = r.optional_tensor(1)?;
    r.call(|| layer.try_forward((&*x, h.as_deref())))
}

fn lstm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::LSTMCell::load(r.self_object())?;
    let x = r.tensor(0)?;
    let hx = if r.is_none(1) { None } else { Some(r.tensorlist_n::<2>(1)?) };
    r.call(|| layer.try_forward((&*x, hx.as_ref().map(|[h, c]| (h, c)))))
}

pub(super) fn register(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    let base = file.add("RNNCellBase", module, "Base class for recurrent cells.", Vec::new())?;
    macro_rules! register_cell {
        ($layer:ident,$opts:ident,$signature:literal,$forward:path) => {{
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
            file.add(stringify!($layer), &base, "Computes one recurrent step.", methods)?;
        }};
    }
    register_cell!(
        GRUCell,
        GRUCellOpts,
        "forward(Tensor input, Tensor? hx=None)",
        simple::<nn::GRUCell>
    );
    register_cell!(
        RNNCell,
        RNNCellOpts,
        "forward(Tensor input, Tensor? hx=None)",
        simple::<nn::RNNCell>
    );
    register_cell!(LSTMCell, LSTMCellOpts, "forward(Tensor input, TensorList? hx=None)", lstm);
    Ok(())
}
