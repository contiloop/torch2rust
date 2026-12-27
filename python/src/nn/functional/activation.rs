// SPDX-License-Identifier: BSD-3-Clause

options! {
    EluOpts {alpha,inplace}
    HardtanhOpts {min_val,max_val,inplace}
    ShrinkOpts {lambd}
    GluOpts {dim}
    SoftplusOpts {beta,threshold}
    GumbelSoftmaxOpts {tau,hard,eps,dim}
}

with_options! {
    elu: try_elu_opts;
    celu: try_celu_opts;
    selu: try_selu_opts;
    hardsigmoid: try_hardsigmoid_opts;
    hardswish: try_hardswish_opts;
    hardtanh: try_hardtanh_opts;
    relu6: try_relu6_opts;
    mish: try_mish_opts;
    hardshrink: try_hardshrink_opts;
    softshrink: try_softshrink_opts;
    softplus: try_softplus_opts;
    glu: try_glu_opts;
    gumbel_softmax: try_gumbel_softmax_opts;
}

fn threshold_call<'py>(r: &PythonArgs<'_, 'py>, inplace: bool) -> PyResult<Object<'py>> {
    let (x, level, value) = (r.tensor(0)?, r.get::<f64>(1)?, r.get::<f64>(2)?);
    r.call(|| functional::try_threshold_opts(&x, level, value, InplaceOpts { inplace }))
}

fn threshold<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    threshold_call(r, r.truth(3)?)
}

fn threshold_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    threshold_call(r, true)
}

fn prelu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, weight) = (r.tensor(0)?, r.tensor(1)?);
    r.call(|| functional::try_prelu(&input, &weight))
}

fn hardtanh_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let opts = HardtanhOpts { min_val: r.get(1)?, max_val: r.get(2)?, inplace: true };
    r.call(|| functional::try_hardtanh_opts(&input, opts))
}

macro_rules! unary_activation {
    ($name:ident,$call:ident) => {
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let x = r.tensor(0)?;
            r.call(|| functional::$call(&x))
        }
    };
}
unary_activation!(logsigmoid, try_logsigmoid);
unary_activation!(softsign, try_softsign);
unary_activation!(tanhshrink, try_tanhshrink);

fn selu_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    r.call(|| functional::try_selu_opts(&x, InplaceOpts { inplace: true }))
}

macro_rules! inplace_elu {
    ($name:ident,$call:ident) => {
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let x = r.tensor(0)?;
            let opts = EluOpts { alpha: r.get(1)?, inplace: true };
            r.call(|| functional::$call(&x, opts))
        }
    };
}
inplace_elu!(elu_, try_elu_opts);
inplace_elu!(celu_, try_celu_opts);

fn activation_bindings() -> Vec<&'static Binding> {
    macro_rules! activation {
        ($name:literal,$start:literal,$ty:ty,$run:ident) => {
            binding!(Torch, $name, || signature_with::<$ty>($start), $run, "")
        };
    }
    vec![
        activation!(c"elu", "elu(Tensor input", EluOpts, elu),
        activation!(c"celu", "celu(Tensor input", EluOpts, celu),
        activation!(c"selu", "selu(Tensor input", InplaceOpts, selu),
        activation!(c"relu6", "relu6(Tensor input", InplaceOpts, relu6),
        activation!(c"hardsigmoid", "hardsigmoid(Tensor input", InplaceOpts, hardsigmoid),
        activation!(c"hardswish", "hardswish(Tensor input", InplaceOpts, hardswish),
        activation!(c"hardtanh", "hardtanh(Tensor input", HardtanhOpts, hardtanh),
        activation!(c"mish", "mish(Tensor input", InplaceOpts, mish),
        activation!(c"glu", "glu(Tensor input", GluOpts, glu),
        activation!(c"hardshrink", "hardshrink(Tensor input", ShrinkOpts, hardshrink),
        activation!(c"softshrink", "softshrink(Tensor input", ShrinkOpts, softshrink),
        activation!(c"softplus", "softplus(Tensor input", SoftplusOpts, softplus),
        activation!(
            c"gumbel_softmax",
            "gumbel_softmax(Tensor logits",
            GumbelSoftmaxOpts,
            gumbel_softmax
        ),
        binding!(
            Torch,
            c"threshold",
            ["threshold(Tensor input, double threshold, double value, PyObject* inplace=False)"],
            threshold
        ),
        binding!(
            Torch,
            c"threshold_",
            ["threshold_(Tensor input, double threshold, double value)"],
            threshold_
        ),
        binding!(Torch, c"elu_", ["elu_(Tensor input, double alpha=1.0)"], elu_),
        binding!(Torch, c"celu_", ["celu_(Tensor input, double alpha=1.0)"], celu_),
        binding!(Torch, c"selu_", ["selu_(Tensor input)"], selu_),
        binding!(
            Torch,
            c"hardtanh_",
            ["hardtanh_(Tensor input, double min_val=-1.0, double max_val=1.0)"],
            hardtanh_
        ),
        binding!(Torch, c"prelu", ["prelu(Tensor input, Tensor weight)"], prelu),
        binding!(Torch, c"logsigmoid", ["logsigmoid(Tensor input)"], logsigmoid),
        binding!(Torch, c"softsign", ["softsign(Tensor input)"], softsign),
        binding!(Torch, c"tanhshrink", ["tanhshrink(Tensor input)"], tanhshrink),
        binding!(
            Torch,
            c"softmin",
            [
                "softmin(Tensor input, int64_t? dim=None, int64_t _stacklevel=3, ScalarType? dtype=None)"
            ],
            softmin
        ),
    ]
}
