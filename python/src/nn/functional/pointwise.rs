// SPDX-License-Identifier: BSD-3-Clause

options! {
    InplaceOpts { inplace }
    LeakyReluOpts { negative_slope, inplace }
}

with_options! {
    relu: try_relu_opts;
    silu: try_silu_opts;
    leaky_relu: try_leaky_relu_opts;
}

fn sigmoid<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    r.call(|| functional::try_sigmoid(&input))
}

fn tanh<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    r.call(|| functional::try_tanh(&input))
}

fn pointwise_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"relu",
            || signature_with::<InplaceOpts>("relu(Tensor input"),
            relu,
            "`max(0, x)`"
        ),
        binding!(
            Torch,
            c"silu",
            || signature_with::<InplaceOpts>("silu(Tensor input"),
            silu,
            "`x * sigmoid(x)`"
        ),
        binding!(
            Torch,
            c"leaky_relu",
            || signature_with::<LeakyReluOpts>("leaky_relu(Tensor input"),
            leaky_relu,
            "`x` where it is positive, and `negative_slope * x` elsewhere."
        ),
        binding!(Torch, c"sigmoid", ["sigmoid(Tensor input)"], sigmoid, "`1 / (1 + exp(-x))`"),
        binding!(Torch, c"tanh", ["tanh(Tensor input)"], tanh, "The hyperbolic tangent."),
    ]
}
