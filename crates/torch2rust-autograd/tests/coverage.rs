// SPDX-License-Identifier: BSD-3-Clause

//! Nothing is left out of the comparison with PyTorch without a reason that is written here.

use serde_json::Value;
use std::collections::BTreeSet;
use torch2rust_codegen::rust::naming::takes_dimname;
use torch2rust_codegen::tools::autograd::gen_variable_type::Plan;
use torch2rust_codegen::torchgen::api::autograd::DEFAULT_KEY;
use torch2rust_codegen::{Codegen, Model, Selection};
use torch2rust_parity::Suite;

/// The arguments for whose gradient there is a formula, as `mul.Tensor: self`.
fn formulas() -> BTreeSet<String> {
    let model = Model::load().unwrap();
    let codegen = Codegen::new(&model, &Selection::stage1()).unwrap();
    let mut result = BTreeSet::new();
    for operator in &codegen.operators {
        let func = &operator.f.func;
        if func.is_out_fn() || takes_dimname(func) {
            continue;
        }
        let plan = Plan::new(&codegen.differentiability[&func.name], DEFAULT_KEY).unwrap();
        if plan.requires_derivative && plan.node().is_some() {
            let name = |argument: &str| format!("{}: {argument}", func.name);
            result.extend(plan.args_with_derivatives.iter().map(|(argument, _)| name(argument)));
        }
    }
    result
}

/// The arguments that got a gradient in the suite.
fn compared() -> BTreeSet<String> {
    let mut result = complex_gradients();
    for case in Suite::load("autograd_ops").cases {
        let records: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
        for (call, record) in case.args["calls"].as_array().unwrap().iter().zip(&records) {
            let op = call["op"].as_str().unwrap().trim_end_matches(".default");
            let first = record["first"].as_object().into_iter().flatten();
            for (argument, _) in first.filter(|(_, grad)| grad.is_array()) {
                let argument = argument.split('.').next().unwrap();
                result.insert(format!("{op}: {argument}"));
            }
        }
    }
    result
}

#[test]
fn every_formula_is_compared_with_pytorch() {
    let (formulas, compared) = (formulas(), compared());
    println!("{} formulas", formulas.len());
    let expected = [
        // These formulas only say that there is no gradient, or return none.
        "native_layer_norm_backward: bias",
        "native_layer_norm_backward: mean",
        "native_layer_norm_backward: rstd",
        "native_batch_norm_backward: save_mean",
        "native_batch_norm_backward: save_invstd",
        // PyTorch has no kernel for these, only an error for the backends from outside that do not bring
        // one. `gradcheck.rs` covers them.
        "convolution_overrideable: input",
        "convolution_overrideable: weight",
        "convolution_overrideable: bias",
        "convolution_backward_overrideable: grad_output",
        "convolution_backward_overrideable: input",
        "convolution_backward_overrideable: weight",
        // Only GPUs use this one, in `scaled_dot_product_attention`. `gpu.rs` compares it there.
        "_scaled_dot_product_efficient_attention: query",
        "_scaled_dot_product_efficient_attention: key",
        "_scaled_dot_product_efficient_attention: value",
        "_scaled_dot_product_efficient_attention: attn_bias",
    ];
    let missing: Vec<_> =
        formulas.difference(&compared).filter(|x| !expected.contains(&x.as_str())).collect();
    assert!(missing.is_empty(), "{} are missing: {missing:#?}", missing.len());
}

/// Check the formulas with independent real and imaginary cotangents. The same cases
/// contribute to coverage only after their gradients have passed.
fn complex_gradients() -> BTreeSet<String> {
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_parity::{
        Tolerance,
        tensors::{assert_close, tensor},
    };
    torch2rust_cpu::register();
    torch2rust_autograd::register();
    let mut checked = BTreeSet::new();
    for case in Suite::load("complex_grad").cases {
        let x = tensor(&case.inputs["x"]).requires_grad_();
        let z = ops::view_as_complex::call(&x).unwrap();
        let result = match case.op.as_str() {
            "_conj" => z._conj(),
            "_neg_view" => z._neg_view(),
            "_conj_physical" => z._conj_physical(),
            "conj_physical_" => z.clone().conj_physical_(),
            "sgn_" => z.clone().sgn_(),
            "sgn" => z.sgn(),
            "angle" => z.angle(),
            "view_as_real" => ops::view_as_real::call(&z).unwrap(),
            "view_as_complex" => z,
            "complex" => ops::complex::call(&x.select(1, 0), &x.select(1, 1)).unwrap(),
            "polar" => ops::polar::call(&x.select(1, 0), &x.select(1, 1)).unwrap(),
            other => panic!("{other}"),
        };
        let result = if result.is_complex() {
            ops::view_as_real::call(&result.resolve_conj().resolve_neg()).unwrap()
        } else {
            result
        };
        let n = result.numel();
        let weights: Vec<_> = (0..n).map(|i| i as f64 / n as f64 + 0.5).collect();
        let weights = Tensor::from_slice(&weights, &result.sizes()[..]);
        result.mul(&weights).sum().backward();
        assert_close(&case.name, &x.grad().unwrap(), &case.grads["x"], Tolerance::cpu("float64"));
        let args: &[&str] = match case.op.as_str() {
            "complex" => &["real", "imag"],
            "polar" => &["abs", "angle"],
            _ => &["self"],
        };
        for arg in args {
            checked.insert(format!("{}: {arg}", case.op));
        }
    }
    checked
}
