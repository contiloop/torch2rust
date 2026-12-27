// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/rnn.py (missing: sequence layers)

use crate::functional::rnn::{Mode, State, Weights};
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
    ($name:ident,$opts:ident,$out:ty,$mode:expr $(,$activation:ident)?)=>{
        #[derive(Debug,Clone)]
        pub struct $opts {
            pub bias:bool,
            $(pub $activation:String,)?
            pub device:Option<Device>,
            pub dtype:Option<ScalarType>,
        }
        impl Default for $opts {
            fn default()->Self{Self{bias:true,$($activation:"tanh".into(),)?device:None,dtype:None}}
        }
        #[derive(Debug,Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub input_size:i64,
            pub hidden_size:i64,
            pub bias:bool,
            pub weight_ih:Parameter,
            pub weight_hh:Parameter,
            pub bias_ih:Option<Parameter>,
            pub bias_hh:Option<Parameter>,
            $(pub $activation:String,)?
        }
        impl $name {
            constructors!($opts);
            pub fn try_uninit_opts(input_size:i64,hidden_size:i64,opts:$opts)->Result<Self>{
                let parameter=|shape:&[i64]|Parameter::try_new(ops::empty::call(shape,opts.dtype,None,opts.device,None,None)?);
                let width=$mode.gates()*hidden_size;
                let bias=opts.bias;
                Ok(Self{input_size,hidden_size,bias,
                    weight_ih:parameter(&[width,input_size])?,
                    weight_hh:parameter(&[width,hidden_size])?,
                    bias_ih:bias.then(||parameter(&[width])).transpose()?,
                    bias_hh:bias.then(||parameter(&[width])).transpose()?,
                    $($activation:opts.$activation,)?
                })
            }
            fn extra_repr(&self)->String{
                let mut s=format!("{}, {}",self.input_size,self.hidden_size);
                if !self.bias{s.push_str(", bias=False");}
                $(if self.$activation!="tanh"{s.push_str(&format!(", nonlinearity={}",self.$activation));})?
                s
            }
            fn apply(&self,x:&Tensor,hx:Option<(&Tensor,Option<&Tensor>)>)->Result<State>{
                let w=Weights{ih:&self.weight_ih,hh:&self.weight_hh,bi:self.bias_ih.as_deref(),bh:self.bias_hh.as_deref(),hr:None};
                let mode=$mode;
                $(let mode=match mode{Mode::Simple(_)=>Mode::Simple(&self.$activation),other=>other};)?
                w.cell(mode,stringify!($name),x,hx)
            }
        }
        impl Forward<&Tensor> for $name {
            type Output=$out;
            fn try_forward(&self,x:&Tensor)->Result<Self::Output>{self.try_forward((x,None))}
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
