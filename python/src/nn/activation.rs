// SPDX-License-Identifier: BSD-3-Clause
//! Python construction and registration for activation modules.

use super::*;

options! {
    nn::MishOpts { inplace }
    nn::SELUOpts { inplace }
    nn::PReLUOpts { num_parameters, init } + device, dtype
}

fields! {
    ELU {alpha,inplace}
    CELU {alpha,inplace}
    GLU {dim}
    Hardshrink {lambd}
    Softshrink {lambd}
    Hardsigmoid {inplace}
    Hardswish {inplace}
    Hardtanh {min_val,max_val,inplace}
    ReLU6 {min_val,max_val,inplace}
    Mish {inplace}
    SELU {inplace}
    Threshold {threshold,value,inplace}
    PReLU {num_parameters,init,weight}
    Softplus {beta,threshold}
    Softmin {dim}
}

no_fields! { LogSigmoid Softmax2d Softsign Tanhshrink }
reset! { PReLU }

fn init_prelu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish_and_reset(r, move || nn::PReLU::try_uninit_opts(opts))
}

fn init_threshold<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (threshold, value, opts) = (r.get(0)?, r.get(1)?, Options::read(r, 2)?);
    finish(r, move || Ok(nn::Threshold::new_opts(threshold, value, opts)))
}

fn init_softmin<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let dim: Option<i64> = Optional::read(r, 0, None)?;
    finish(r, move || Ok(nn::Softmin::new(dim)))
}

fn hardtanh_signature() -> String {
    let mut signature = signature_with::<nn::HardtanhOpts>("__init__(");
    signature.pop();
    signature.push_str(", PyObject* min_value=None, PyObject* max_value=None)");
    signature
}

fn init_hardtanh<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let mut opts = nn::HardtanhOpts::read(r, 0)?;
    for (i, name, target) in [(3, "min", &mut opts.min_val), (4, "max", &mut opts.max_val)] {
        if r.object(i).is_some() {
            let message =
                format!("keyword argument `{name}_value` is deprecated and rename to `{name}_val`");
            PyErr::warn(
                r.py(),
                &r.py().get_type::<pyo3::exceptions::PyFutureWarning>(),
                &std::ffi::CString::new(message)?,
                1,
            )?;
            *target = Optional::read(r, i, *target)?;
        }
    }
    finish(r, move || nn::Hardtanh::try_new_opts(opts))
}

pub(super) fn register<'py>(file: &File<'_, 'py>, module: &Bound<'py, PyType>) -> PyResult<()> {
    macro_rules! simple {
        ($name:ident,$doc:literal) => {
            file.add(
                stringify!($name),
                module,
                $doc,
                vec![binding!(Class, c"forward", ["forward(Tensor input)"], forward::<nn::$name>)],
            )?;
        };
    }
    simple!(LogSigmoid, "The logarithm of the sigmoid.");
    simple!(Softsign, "Divide the input by one plus its absolute value.");
    simple!(Tanhshrink, "Subtract the hyperbolic tangent from the input.");
    simple!(Softmax2d, "Softmax over image channels.");

    macro_rules! configured {
        ($base:expr,$name:ident,$opts:ident,$doc:literal) => {{
            fn make<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                let opts = Options::read(r, 0)?;
                finish(r, move || Ok(nn::$name::new_opts(opts)))
            }
            let mut methods = layer!(nn::$name);
            methods.push(init!("", nn::$opts, make));
            file.add(stringify!($name), $base, $doc, methods)?;
        }};
    }
    configured!(module, ELU, ELUOpts, "Exponential linear unit.");
    configured!(module, CELU, CELUOpts, "Continuously differentiable exponential linear unit.");
    configured!(
        module,
        GLU,
        GLUOpts,
        "Split the input and gate the first half with the sigmoid of the second."
    );
    configured!(module, Hardshrink, HardshrinkOpts, "Zero values inside the specified interval.");
    configured!(module, Softshrink, SoftshrinkOpts, "Shrink magnitudes toward zero.");
    configured!(
        module,
        Hardsigmoid,
        HardsigmoidOpts,
        "Piecewise linear approximation to the sigmoid."
    );
    configured!(module, Hardswish, HardswishOpts, "Multiply by the hard sigmoid.");
    configured!(module, Mish, MishOpts, "Multiply by the hyperbolic tangent of softplus.");
    configured!(module, SELU, SELUOpts, "Scaled exponential linear unit.");
    configured!(module, Softplus, SoftplusOpts, "Smooth approximation to the positive part.");
    let mut methods = layer!(nn::Hardtanh);
    methods.push(binding!(Class, c"__init__", hardtanh_signature, init_hardtanh, ""));
    let base = file.add("Hardtanh", module, "Limit the input to an interval.", methods)?;
    configured!(&base, ReLU6, ReLU6Opts, "Limit the input to the interval from zero to six.");
    let mut methods = layer!(nn::Threshold);
    methods.push(init!("double threshold, double value", nn::ThresholdOpts, init_threshold));
    file.add("Threshold", module, "Replace inputs at or below a threshold.", methods)?;
    let mut methods = layer!(nn::Softmin);
    methods.push(binding!(Class, c"__init__", ["__init__(PyObject* dim=None)"], init_softmin));
    file.add("Softmin", module, "Softmax of the negated input.", methods)?;
    let mut methods = with_reset!(nn::PReLU, layer!(nn::PReLU));
    methods.push(init!("", nn::PReLUOpts, init_prelu));
    file.add("PReLU", module, "Learn a slope for nonpositive inputs.", methods)?;
    Ok(())
}
