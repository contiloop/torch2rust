// SPDX-License-Identifier: BSD-3-Clause

#[derive(Debug, Clone, Copy)]
pub struct EluOpts {
    pub alpha: f64,
    pub inplace: bool,
}
impl Default for EluOpts {
    fn default() -> Self {
        Self { alpha: 1.0, inplace: false }
    }
}
pub type CeluOpts = EluOpts;

#[derive(Debug, Clone, Copy)]
pub struct HardtanhOpts {
    pub min_val: f64,
    pub max_val: f64,
    pub inplace: bool,
}
impl Default for HardtanhOpts {
    fn default() -> Self {
        Self { min_val: -1.0, max_val: 1.0, inplace: false }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SoftplusOpts {
    pub beta: f64,
    pub threshold: f64,
}
impl Default for SoftplusOpts {
    fn default() -> Self {
        Self { beta: 1.0, threshold: 20.0 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ShrinkOpts {
    pub lambd: f64,
}
impl Default for ShrinkOpts {
    fn default() -> Self {
        Self { lambd: 0.5 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GluOpts {
    pub dim: i64,
}
impl Default for GluOpts {
    fn default() -> Self {
        Self { dim: -1 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GumbelSoftmaxOpts {
    pub tau: f64,
    pub hard: bool,
    pub eps: f64,
    pub dim: i64,
}
impl Default for GumbelSoftmaxOpts {
    fn default() -> Self {
        Self { tau: 1.0, hard: false, eps: 1e-10, dim: -1 }
    }
}

functions! {
    fn threshold, try_threshold, threshold_opts, try_threshold_opts(input: &Tensor, threshold: f64, value: f64; opts: InplaceOpts) {
        let call = if opts.inplace { ops::threshold_::call } else { ops::threshold::call };
        call(input, threshold.into(), value.into())
    }
    fn hardtanh, try_hardtanh, hardtanh_opts, try_hardtanh_opts(input: &Tensor; opts: HardtanhOpts) {
        torch_check_value!(opts.min_val <= opts.max_val, "min_val cannot be greater than max_val");
        let call = if opts.inplace { ops::hardtanh_::call } else { ops::hardtanh::call };
        call(input,opts.min_val.into(),opts.max_val.into())
    }
    fn relu6, try_relu6, relu6_opts, try_relu6_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::relu6_::call(input) } else { ops::relu6::call(input) }
    }
    fn hardsigmoid, try_hardsigmoid, hardsigmoid_opts, try_hardsigmoid_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::hardsigmoid_::call(input) } else { ops::hardsigmoid::call(input) }
    }
    fn hardswish, try_hardswish, hardswish_opts, try_hardswish_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::hardswish_::call(input) } else { ops::hardswish::call(input) }
    }
    fn elu, try_elu, elu_opts, try_elu_opts(input: &Tensor; opts: EluOpts) {
        let call = if opts.inplace { ops::elu_::call } else { ops::elu::call };
        call(input, opts.alpha.into(), 1.into(), 1.into())
    }
    fn celu, try_celu, celu_opts, try_celu_opts(input: &Tensor; opts: CeluOpts) {
        let call = if opts.inplace { ops::celu_::call } else { ops::celu::call };
        call(input, opts.alpha.into())
    }
    fn selu, try_selu, selu_opts, try_selu_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::selu_::call(input) } else { ops::selu::call(input) }
    }
    fn mish, try_mish, mish_opts, try_mish_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::mish_::call(input) } else { ops::mish::call(input) }
    }
    fn glu, try_glu, glu_opts, try_glu_opts(input: &Tensor; opts: GluOpts) {
        torch_check!(input.dim()!=0, "glu does not support scalars because halving size must be even");
        ops::glu::call(input, opts.dim)
    }
    fn softplus, try_softplus, softplus_opts, try_softplus_opts(input: &Tensor; opts: SoftplusOpts) {
        ops::softplus::call(input, opts.beta.into(), opts.threshold.into())
    }
    fn hardshrink, try_hardshrink, hardshrink_opts, try_hardshrink_opts(input: &Tensor; opts: ShrinkOpts) {
        ops::hardshrink::call(input, opts.lambd.into())
    }
    fn softshrink, try_softshrink, softshrink_opts, try_softshrink_opts(input: &Tensor; opts: ShrinkOpts) {
        ops::softshrink::call(input, opts.lambd.into())
    }
    fn softmin, try_softmin, softmin_opts, try_softmin_opts(input: &Tensor, dim: impl Into<Option<i64>>; opts: SoftmaxOpts) {
        ops::softmax::call(&ops::neg::call(input)?, get_softmax_dim("softmin", dim, input), opts.dtype)
    }
    fn gumbel_softmax, try_gumbel_softmax, gumbel_softmax_opts, try_gumbel_softmax_opts(logits: &Tensor; opts: GumbelSoftmaxOpts) {
        if opts.eps != GumbelSoftmaxOpts::default().eps {
            torch2rust_c10::torch_warn!("`eps` parameter is deprecated and has no effect.");
        }
        let noise = ops::empty::call(
            &logits.sizes(),
            Some(logits.dtype()),
            None,
            Some(logits.device()),
            None,
            None,
        )?;
        let sample = ops::exponential_::call(&noise, 1., None)?;
        let scores = logits.try_sub(&ops::log::call(&sample)?)?.try_div_scalar(opts.tau)?;
        let soft = ops::softmax::call(&scores, opts.dim, None)?;
        if !opts.hard {
            return Ok(soft);
        }
        let (_, index) = ops::max_dim::call(&soft, opts.dim, true)?;
        let zeros = ops::zeros_like::call(&noise, None, None, None, None, None)?;
        let hard = ops::scatter_value::call(&zeros, opts.dim, &index, 1.into())?;
        hard.try_sub(&ops::detach::call(&soft)?)?.try_add(&soft)
    }
}

macro_rules! activation_fn {
    ($name:ident,$fallible:ident,($($x:ident),+),$body:block)=>{
        pub fn $name($($x:&Tensor),+)->Tensor { $fallible($($x),+).unwrap_or_else(|e|panic!("{e}")) }
        pub fn $fallible($($x:&Tensor),+)->Result<Tensor> $body
    };
}
activation_fn!(softsign, try_softsign, (x), { x.try_div(&ops::abs::call(x)?.try_add_scalar(1)?) });
activation_fn!(tanhshrink, try_tanhshrink, (x), { x.try_sub(&ops::tanh::call(x)?) });
activation_fn!(logsigmoid, try_logsigmoid, (x), { ops::log_sigmoid::call(x) });
pub use torch2rust_aten::functions::{prelu, try_prelu};

// The trailing underscore is part of the function name, as in nn.init.
#[allow(non_snake_case, reason = "the suffix _opts follows an in-place name")]
mod inplace_activations {
    use super::*;

    functions! {
        fn elu_, try_elu_, elu__opts, try_elu__opts(input: &Tensor; opts: EluOpts) {
            try_elu_opts(input, EluOpts {inplace:true, ..opts})
        }
        fn celu_, try_celu_, celu__opts, try_celu__opts(input: &Tensor; opts: CeluOpts) {
            try_celu_opts(input, CeluOpts {inplace:true, ..opts})
        }
        fn hardtanh_, try_hardtanh_, hardtanh__opts, try_hardtanh__opts(input: &Tensor; opts: HardtanhOpts) {
            // This direct operator does not run the Python wrapper's bounds check.
            ops::hardtanh_::call(input,opts.min_val.into(),opts.max_val.into())
        }
    }

    pub fn threshold_(input: &Tensor, threshold: f64, value: f64) -> Tensor {
        try_threshold_(input, threshold, value).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_threshold_(input: &Tensor, threshold: f64, value: f64) -> Result<Tensor> {
        try_threshold_opts(input, threshold, value, InplaceOpts { inplace: true })
    }
    activation_fn!(selu_, try_selu_, (input), {
        try_selu_opts(input, InplaceOpts { inplace: true })
    });
}
pub use inplace_activations::*;
