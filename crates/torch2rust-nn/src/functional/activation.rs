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

fn floating_activation(input: &Tensor, name: &str) -> Result<()> {
    torch_check_not_implemented!(
        input.dtype().is_floating_type(),
        "{name} not implemented for '{:?}'",
        input.dtype()
    );
    Ok(())
}

// Save the unmodified values for backward before copying the result into the input.
fn activation_result(
    input: &Tensor,
    inplace: bool,
    run: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    if !inplace {
        return run(input);
    }
    let output = run(&ops::clone::call(input, None)?)?;
    ops::copy_::call(input, &output, false)
}

fn activation_scalar(input: &Tensor, v: f64) -> Scalar {
    if input.dtype().is_integral_type(false) { Scalar::Long(v as i64) } else { v.into() }
}

fn bounded(x: &Tensor, lo: f64, hi: f64) -> Result<Tensor> {
    torch_check!(x.dtype() != ScalarType::Bool, "Bool inputs not supported for hardtanh");
    torch_check_not_implemented!(
        !x.dtype().is_complex_type(),
        "hardtanh does not support complex inputs"
    );
    let lo = activation_scalar(x, lo);
    let hi = activation_scalar(x, hi);
    let y = ops::where_scalarself::call(&ops::le_scalar::call(x, lo)?, lo, x)?;
    ops::where_scalarself::call(&ops::ge_scalar::call(&y, hi)?, hi, &y)
}

fn elu_impl(input: &Tensor, opts: EluOpts, scale: f64, input_scale: f64) -> Result<Tensor> {
    floating_activation(input, "elu_cpu")?;
    activation_result(input, opts.inplace, |x| {
        let positive = ops::gt_scalar::call(x, 0.into())?;
        let negative = ops::where_scalarself::call(&positive, 0.into(), x)?;
        let y = ops::expm1::call(&negative.try_mul_scalar(input_scale)?)?
            .try_mul_scalar(opts.alpha * scale)?;
        ops::where_self::call(&positive, &x.try_mul_scalar(scale)?, &y)
    })
}

// log(1 + exp(x)) without overflowing the exponential. At zero the nonpositive branch has slope 1/2.
fn log_one_plus_exp(x: &Tensor) -> Result<Tensor> {
    let positive = ops::gt_scalar::call(x, 0.into())?;
    let exponent = ops::where_self::call(&positive, &ops::neg::call(x)?, x)?;
    let small = ops::log1p::call(&ops::exp::call(&exponent)?)?;
    small.try_add(&ops::where_scalarother::call(&positive, x, 0.into())?)
}

functions! {
    fn threshold, try_threshold, threshold_opts, try_threshold_opts(input: &Tensor, threshold: f64, value: f64; opts: InplaceOpts) {
        torch_check_not_implemented!(input.dtype() != ScalarType::Bool && !input.dtype().is_complex_type(),
            "threshold_cpu not implemented for '{:?}'", input.dtype());
        activation_result(input, opts.inplace, |x| {
            ops::where_scalarself::call(
                &ops::le_scalar::call(x, activation_scalar(x, threshold))?,
                activation_scalar(x, value),
                x,
            )
        })
    }
    fn hardtanh, try_hardtanh, hardtanh_opts, try_hardtanh_opts(input: &Tensor; opts: HardtanhOpts) {
        torch_check_value!(opts.min_val <= opts.max_val, "min_val cannot be greater than max_val");
        activation_result(input, opts.inplace, |x| bounded(x, opts.min_val, opts.max_val))
    }
    fn relu6, try_relu6, relu6_opts, try_relu6_opts(input: &Tensor; opts: InplaceOpts) {
        activation_result(input, opts.inplace, |x| bounded(x, 0., 6.))
    }
    fn hardsigmoid, try_hardsigmoid, hardsigmoid_opts, try_hardsigmoid_opts(input: &Tensor; opts: InplaceOpts) {
        floating_activation(input, "hardsigmoid_cpu")?;
        activation_result(input, opts.inplace, |x| {
            bounded(x, -3., 3.)?.try_add_scalar(3.)?.try_div_scalar(6.)
        })
    }
    fn hardswish, try_hardswish, hardswish_opts, try_hardswish_opts(input: &Tensor; opts: InplaceOpts) {
        floating_activation(input, "hardswish_cpu")?;
        activation_result(input, opts.inplace, |x| x.try_mul(&try_hardsigmoid(x)?))
    }
    fn elu, try_elu, elu_opts, try_elu_opts(input: &Tensor; opts: EluOpts) {
        elu_impl(input, opts, 1., 1.)
    }
    fn celu, try_celu, celu_opts, try_celu_opts(input: &Tensor; opts: CeluOpts) {
        torch_check!(opts.alpha != 0., "ZeroDivisionError: alpha cannot be 0 for CELU");
        elu_impl(input, opts, 1., 1. / opts.alpha)
    }
    fn selu, try_selu, selu_opts, try_selu_opts(input: &Tensor; opts: InplaceOpts) {
        elu_impl(
            input,
            EluOpts { alpha: 1.6732632423543772, inplace: opts.inplace },
            1.0507009873554805,
            1.,
        )
    }
    fn mish, try_mish, mish_opts, try_mish_opts(input: &Tensor; opts: InplaceOpts) {
        floating_activation(input, "mish_cpu")?;
        activation_result(input, opts.inplace, |x| x.try_mul(&ops::tanh::call(&log_one_plus_exp(x)?)?))
    }
    fn glu, try_glu, glu_opts, try_glu_opts(input: &Tensor; opts: GluOpts) {
        torch_check!(
            input.dim() != 0,
            "glu does not support scalars because halving size must be even"
        );
        let n = input.try_size(opts.dim)?;
        torch_check!(
            n % 2 == 0,
            "Halving dimension must be even, but dimension {} is size {n}",
            opts.dim
        );
        floating_activation(input, "glu_cpu")?;
        let left = ops::narrow::call(input, opts.dim, 0, n / 2)?;
        let right = ops::narrow::call(input, opts.dim, n / 2, n / 2)?;
        left.try_mul(&ops::sigmoid::call(&right)?)
    }
    fn softplus, try_softplus, softplus_opts, try_softplus_opts(input: &Tensor; opts: SoftplusOpts) {
        floating_activation(input, "softplus_cpu")?;
        let scaled = input.try_mul_scalar(opts.beta)?;
        let result = log_one_plus_exp(&scaled)?.try_div_scalar(opts.beta)?;
        ops::where_self::call(&ops::gt_scalar::call(&scaled, opts.threshold.into())?, input, &result)
    }
    fn hardshrink, try_hardshrink, hardshrink_opts, try_hardshrink_opts(input: &Tensor; opts: ShrinkOpts) {
        floating_activation(input, "hardshrink_cpu")?;
        let inside = ops::logical_and::call(
            &ops::ge_scalar::call(input, (-opts.lambd).into())?,
            &ops::le_scalar::call(input, opts.lambd.into())?,
        )?;
        ops::where_scalarself::call(&inside, 0.into(), input)
    }
    fn softshrink, try_softshrink, softshrink_opts, try_softshrink_opts(input: &Tensor; opts: ShrinkOpts) {
        floating_activation(input, "softshrink_check")?;
        let l = opts.lambd;
        let max = match input.dtype() {
            ScalarType::Half => 65504.,
            ScalarType::Double => f64::MAX,
            ScalarType::BFloat16 => f32::from_bits(0x7f7f0000) as f64,
            _ => f32::MAX as f64,
        };
        torch_check!(
            (0.0..=max).contains(&l),
            "lambda must be in range [0, {max}] for input dtype {:?}, but found {l}",
            input.dtype()
        );
        let y = ops::where_scalarself::call(
            &ops::ge_scalar::call(input, (-l).into())?,
            0.into(),
            &input.try_add_scalar(l)?,
        )?;
        ops::where_self::call(&ops::gt_scalar::call(input, l.into())?, &input.try_sub_scalar(l)?, &y)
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
activation_fn!(logsigmoid, try_logsigmoid, (x), {
    floating_activation(x, "log_sigmoid_cpu")?;
    ops::neg::call(&log_one_plus_exp(&ops::neg::call(x)?)?)
});
activation_fn!(prelu, try_prelu, (input, weight), {
    torch_check!(
        input.dtype() == weight.dtype(),
        "prelu: Type promoting not supported. Got {:?} and {:?}",
        input.dtype(),
        weight.dtype()
    );
    torch_check!(
        weight.dim() <= 1,
        "prelu: Expected weight to be a scalar or 1D tensor, but got: ndim = {}",
        weight.dim()
    );
    let channels = if input.dim() > 1 { input.try_size(1)? } else { 1 };
    let count = weight.numel();
    torch_check!(
        count == 1 || count == channels,
        "Mismatch of parameter numbers and input channel size. Found parameter numbers = {count} and channel size = {channels}."
    );
    floating_activation(input, "prelu_cpu")?;
    let mut shape = vec![1; input.dim() as usize];
    if shape.len() > 1 {
        shape[1] = count;
    }
    let slope = ops::reshape::call(weight, &shape)?;
    ops::where_self::call(&ops::gt_scalar::call(input, 0.into())?, input, &input.try_mul(&slope)?)
});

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
            activation_result(input, true, |x| bounded(x,opts.min_val,opts.max_val))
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
