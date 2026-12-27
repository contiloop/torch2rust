// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/rnn.py (missing: serialization helpers)

use crate::functional::rnn::{Mode, State, Weights};
use crate::utils::rnn::PackedSequence;
use crate::{Forward, Module, Parameter, init};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, Result, ScalarType};

fn reset(layer: &dyn Module, hidden_size: i64) -> Result<()> {
    let b = if hidden_size > 0 { 1.0 / (hidden_size as f64).sqrt() } else { 0.0 };
    for p in layer.parameters() {
        init::try_uniform__opts(&p, init::UniformOpts { a: -b, b, generator: None })?;
    }
    Ok(())
}

macro_rules! constructors {
    ($opts:ident) => {
        pub fn new(input_size: i64, hidden_size: i64) -> Self {
            Self::new_opts(input_size, hidden_size, $opts::default())
        }
        pub fn try_new(input_size: i64, hidden_size: i64) -> Result<Self> {
            Self::try_new_opts(input_size, hidden_size, $opts::default())
        }
        pub fn new_opts(input_size: i64, hidden_size: i64, opts: $opts) -> Self {
            Self::try_new_opts(input_size, hidden_size, opts).unwrap_or_else(|e| panic!("{e}"))
        }
        pub fn try_new_opts(input_size: i64, hidden_size: i64, opts: $opts) -> Result<Self> {
            let layer = Self::try_uninit_opts(input_size, hidden_size, opts)?;
            layer.try_reset_parameters()?;
            Ok(layer)
        }
        pub fn try_reset_parameters(&self) -> Result<()> {
            reset(self, self.hidden_size)
        }
        pub fn reset_parameters(&self) {
            self.try_reset_parameters().unwrap_or_else(|e| panic!("{e}"))
        }
    };
}

macro_rules! cell {
    ($name:ident, $opts:ident, $out:ty, $mode:expr $(, $activation:ident)?) => {
        #[derive(Debug, Clone)]
        pub struct $opts {
            pub bias: bool,
            $(pub $activation: String,)?
            pub device: Option<Device>,
            pub dtype: Option<ScalarType>,
        }

        impl Default for $opts {
            fn default() -> Self {
                Self { bias: true, $($activation: "tanh".into(),)? device: None, dtype: None }
            }
        }

        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub input_size: i64,
            pub hidden_size: i64,
            pub bias: bool,
            pub weight_ih: Parameter,
            pub weight_hh: Parameter,
            pub bias_ih: Option<Parameter>,
            pub bias_hh: Option<Parameter>,
            $(pub $activation: String,)?
        }

        impl $name {
            constructors!($opts);

            pub fn try_uninit_opts(input_size: i64, hidden_size: i64, opts: $opts) -> Result<Self> {
                let parameter = |shape: &[i64]| {
                    Parameter::try_new(ops::empty::call(shape, opts.dtype, None, opts.device, None, None)?)
                };
                let width = $mode.gates() * hidden_size;
                let bias = opts.bias;
                Ok(Self {
                    input_size, hidden_size, bias,
                    weight_ih: parameter(&[width, input_size])?,
                    weight_hh: parameter(&[width, hidden_size])?,
                    bias_ih: bias.then(|| parameter(&[width])).transpose()?,
                    bias_hh: bias.then(|| parameter(&[width])).transpose()?,
                    $($activation: opts.$activation,)?
                })
            }

            fn extra_repr(&self) -> String {
                let mut s = format!("{}, {}", self.input_size, self.hidden_size);
                if !self.bias { s.push_str(", bias=False"); }
                $(if self.$activation != "tanh" {
                    s.push_str(&format!(", nonlinearity={}", self.$activation));
                })?
                s
            }

            fn apply(&self, x: &Tensor, hx: Option<(&Tensor, Option<&Tensor>)>) -> Result<State> {
                let w = Weights {
                    ih: &self.weight_ih, hh: &self.weight_hh,
                    bi: self.bias_ih.as_deref(), bh: self.bias_hh.as_deref(), hr: None,
                };
                let mode = $mode;
                $(let mode = match mode {
                    Mode::Simple(_) => Mode::Simple(&self.$activation),
                    other => other,
                };)?
                w.cell(mode, stringify!($name), x, hx)
            }
        }

        impl Forward<&Tensor> for $name {
            type Output = $out;
            fn try_forward(&self, x: &Tensor) -> Result<Self::Output> {
                self.try_forward((x, None))
            }
        }
    }
}

cell!(RNNCell, RNNCellOpts, Tensor, Mode::Simple("tanh"), nonlinearity);
cell!(GRUCell, GRUCellOpts, Tensor, Mode::Gru);
cell!(LSTMCell, LSTMCellOpts, (Tensor, Tensor), Mode::Lstm);

macro_rules! simple_forward {
    ($name:ident) => {
        impl Forward<(&Tensor, Option<&Tensor>)> for $name {
            type Output = Tensor;
            fn try_forward(&self, (x, h): (&Tensor, Option<&Tensor>)) -> Result<Tensor> {
                Ok(self.apply(x, h.map(|h| (h, None)))?.0)
            }
        }
    };
}
simple_forward!(GRUCell);
simple_forward!(RNNCell);

impl Forward<(&Tensor, Option<(&Tensor, &Tensor)>)> for LSTMCell {
    type Output = (Tensor, Tensor);
    fn try_forward(&self, (x, h): (&Tensor, Option<(&Tensor, &Tensor)>)) -> Result<Self::Output> {
        let (y, c) = self.apply(x, h.map(|(h, c)| (h, Some(c))))?;
        Ok((y, c.expect("LSTM cell state")))
    }
}

use crate::{Member, ModuleField, Training};
use torch2rust_c10::{torch_check_value, torch_warn};

/// Each direction registers its own parameters directly on the parent layer.
#[derive(Debug)]
pub struct RecurrentWeights(pub Vec<Vec<(String, Parameter)>>);

impl ModuleField for RecurrentWeights {
    fn visit<'a>(&'a self, _: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        for (name, p) in self.0.iter().flatten() {
            visit(name, Member::Parameter(p));
        }
    }
}

#[derive(Debug)]
pub struct RecurrentBase {
    pub input_size: i64,
    pub hidden_size: i64,
    pub num_layers: i64,
    pub bias: bool,
    pub batch_first: bool,
    pub dropout: f64,
    pub bidirectional: bool,
    pub proj_size: i64,
    pub training: Training,
    pub weights: RecurrentWeights,
}

impl ModuleField for RecurrentBase {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        self.training.visit(name, visit);
        self.weights.visit(name, visit);
    }
}

impl RecurrentBase {
    pub(crate) fn directions(&self) -> i64 {
        if self.bidirectional { 2 } else { 1 }
    }
    pub(crate) fn output_size(&self) -> i64 {
        if self.proj_size > 0 { self.proj_size } else { self.hidden_size }
    }

    fn allocate(
        &mut self,
        mode: Mode<'_>,
        device: Option<Device>,
        dtype: Option<ScalarType>,
    ) -> Result<()> {
        torch_check_value!(
            (0.0..=1.0).contains(&self.dropout),
            "dropout should be a number in range [0, 1] representing the probability of an element being zeroed"
        );
        if self.dropout > 0.0 && self.num_layers == 1 {
            torch_warn!(
                "dropout option adds dropout after all but last recurrent layer, so non-zero dropout expects num_layers greater than 1, but got dropout={} and num_layers=1",
                super::python_float(self.dropout)
            );
        }
        torch_check_value!(self.input_size > 0, "input_size must be greater than zero");
        torch_check_value!(self.hidden_size > 0, "hidden_size must be greater than zero");
        torch_check_value!(self.num_layers > 0, "num_layers must be greater than zero");
        torch_check_value!(
            self.proj_size >= 0,
            "proj_size should be a positive integer or zero to disable projections"
        );
        torch_check_value!(
            self.proj_size < self.hidden_size,
            "proj_size has to be smaller than hidden_size"
        );
        let width = mode.gates() * self.hidden_size;
        for layer in 0..self.num_layers {
            let input =
                if layer == 0 { self.input_size } else { self.output_size() * self.directions() };
            for direction in 0..self.directions() {
                let suffix = if direction == 0 { "" } else { "_reverse" };
                let mut params = Vec::new();
                let mut push = |key: &str, shape: &[i64]| -> Result<()> {
                    let p = Parameter::try_new(ops::empty::call(
                        shape, dtype, None, device, None, None,
                    )?)?;
                    params.push((format!("{key}_l{layer}{suffix}"), p));
                    Ok(())
                };
                push("weight_ih", &[width, input])?;
                push("weight_hh", &[width, self.output_size()])?;
                if self.bias {
                    push("bias_ih", &[width])?;
                    push("bias_hh", &[width])?;
                }
                if self.proj_size > 0 {
                    push("weight_hr", &[self.proj_size, self.hidden_size])?;
                }
                self.weights.0.push(params);
            }
        }
        Ok(())
    }

    fn extra_repr(&self) -> String {
        let mut s = format!("{}, {}", self.input_size, self.hidden_size);
        if self.proj_size != 0 {
            s.push_str(&format!(", proj_size={}", self.proj_size));
        }
        if self.num_layers != 1 {
            s.push_str(&format!(", num_layers={}", self.num_layers));
        }
        if !self.bias {
            s.push_str(", bias=False");
        }
        if self.batch_first {
            s.push_str(", batch_first=True");
        }
        if self.dropout != 0.0 {
            s.push_str(&format!(", dropout={}", super::python_float(self.dropout)));
        }
        if self.bidirectional {
            s.push_str(", bidirectional=True");
        }
        s
    }
}

macro_rules! sequence {
    ($name:ident, $opts:ident, $output:ty, $mode:expr, $($field:ident: $ty:ty = $default:expr),*) => {
        #[derive(Debug,Clone)]
        pub struct $opts {
            pub num_layers: i64,
            pub bias: bool,
            pub batch_first: bool,
            pub dropout: f64,
            pub bidirectional: bool,
            $(pub $field: $ty,)*
            pub device: Option<Device>,
            pub dtype: Option<ScalarType>,
        }

        impl Default for $opts {
            fn default() -> Self {
                Self {
                    num_layers: 1, bias: true, batch_first: false, dropout: 0.0,
                    bidirectional: false, device: None, dtype: None,
                    $($field: $default,)*
                }
            }
        }

        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub base: RecurrentBase,
            pub mode: String,
        }

        impl std::ops::Deref for $name {
            type Target = RecurrentBase;
            fn deref(&self) -> &Self::Target { &self.base }
        }

        impl $name {
            constructors!($opts);
            pub fn try_uninit_opts(input_size: i64, hidden_size: i64, opts: $opts) -> Result<Self> {
                let (mode, proj_size) = ($mode)(&opts)?;
                let mut base = RecurrentBase {
                    input_size, hidden_size, proj_size, num_layers: opts.num_layers,
                    bias: opts.bias, batch_first: opts.batch_first, dropout: opts.dropout,
                    bidirectional: opts.bidirectional, training: Training::default(),
                    weights: RecurrentWeights(Vec::new()),
                };
                base.allocate(mode_of(&mode), opts.device, opts.dtype)?;
                Ok(Self { base, mode })
            }
            fn extra_repr(&self) -> String { self.base.extra_repr() }
        }

        impl Forward<&Tensor> for $name {
            type Output = $output;
            fn try_forward(&self, x: &Tensor) -> Result<Self::Output> { self.try_forward((x, None)) }
        }
    }
}

fn mode_of(mode: &str) -> Mode<'_> {
    match mode {
        "LSTM" => Mode::Lstm,
        "GRU" => Mode::Gru,
        "RNN_TANH" => Mode::Simple("tanh"),
        "RNN_RELU" => Mode::Simple("relu"),
        s => Mode::Simple(s),
    }
}

fn rnn_mode(opts: &RNNOpts) -> Result<(String, i64)> {
    let name = opts.nonlinearity.as_str();
    torch_check_value!(
        matches!(name, "tanh" | "relu"),
        "Unknown nonlinearity '{name}'. Select from 'tanh' or 'relu'."
    );
    Ok((String::from(if name == "relu" { "RNN_RELU" } else { "RNN_TANH" }), 0))
}

sequence!(GRU, GRUOpts, (Tensor, Tensor), |_: &GRUOpts| -> Result<_> { Ok(("GRU".to_owned(), 0)) },);
sequence!(LSTM, LSTMOpts, (Tensor, (Tensor, Tensor)),
    |o: &LSTMOpts| -> Result<_> { Ok(("LSTM".to_owned(), o.proj_size)) }, proj_size: i64 = 0);
sequence!(RNN, RNNOpts, (Tensor, Tensor), rnn_mode, nonlinearity: String = "tanh".into());

macro_rules! simple_sequence {
    ($name:ident) => {
        impl Forward<(&PackedSequence, Option<&Tensor>)> for $name {
            type Output = (PackedSequence, Tensor);
            fn try_forward(
                &self,
                (x, h): (&PackedSequence, Option<&Tensor>),
            ) -> Result<Self::Output> {
                let (y, (h, _)) =
                    self.base.sequence(mode_of(&self.mode), &x.data, h, None, Some(x))?;
                Ok((x.with_data(y), h))
            }
        }
        impl Forward<(&Tensor, Option<&Tensor>)> for $name {
            type Output = (Tensor, Tensor);
            fn try_forward(&self, (x, h): (&Tensor, Option<&Tensor>)) -> Result<Self::Output> {
                let (y, (h, _)) = self.base.sequence(mode_of(&self.mode), x, h, None, None)?;
                Ok((y, h))
            }
        }
    };
}
simple_sequence!(RNN);
simple_sequence!(GRU);

impl Forward<(&Tensor, Option<(&Tensor, &Tensor)>)> for LSTM {
    type Output = (Tensor, (Tensor, Tensor));
    fn try_forward(&self, (x, hx): (&Tensor, Option<(&Tensor, &Tensor)>)) -> Result<Self::Output> {
        let (y, (h, c)) =
            self.base.sequence(Mode::Lstm, x, hx.map(|v| v.0), hx.map(|v| v.1), None)?;
        Ok((y, (h, c.expect("LSTM cell state"))))
    }
}

impl Forward<(&PackedSequence, Option<(&Tensor, &Tensor)>)> for LSTM {
    type Output = (PackedSequence, (Tensor, Tensor));
    fn try_forward(
        &self,
        (x, hx): (&PackedSequence, Option<(&Tensor, &Tensor)>),
    ) -> Result<Self::Output> {
        let (y, (h, c)) =
            self.base.sequence(Mode::Lstm, &x.data, hx.map(|v| v.0), hx.map(|v| v.1), Some(x))?;
        Ok((x.with_data(y), (h, c.expect("LSTM cell state"))))
    }
}
