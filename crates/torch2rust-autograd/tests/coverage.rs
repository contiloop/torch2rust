// SPDX-License-Identifier: BSD-3-Clause

//! Nothing is left out of the comparison with PyTorch without a reason that is written here.

use serde_json::Value;
use std::collections::BTreeSet;
use torch2rust_aten::native::registration::INCOMPLETE;
use torch2rust_codegen::rust::naming::takes_dimname;
use torch2rust_codegen::tools::autograd::gen_variable_type::Plan;
use torch2rust_codegen::torchgen::api::autograd::DEFAULT_KEY;
use torch2rust_codegen::{Codegen, Model, Selection};
use torch2rust_parity::Suite;

/// Whether a later task adds the kernels, which can have the name of the version with an output.
fn is_later(rust_name: &str) -> bool {
    let kernels = ["", "_out", "_grad_input"].map(|end| format!("{rust_name}{end}"));
    kernels.iter().any(|kernel| INCOMPLETE.contains(&kernel.as_str()))
}

/// The arguments for whose gradient there is a formula, as `mul.Tensor: self`.
fn formulas() -> BTreeSet<String> {
    let model = Model::load().unwrap();
    let codegen = Codegen::new(&model, &Selection::stage1()).unwrap();
    let mut result = BTreeSet::new();
    for operator in &codegen.operators {
        let func = &operator.f.func;
        if is_later(operator.rust_name) || func.is_out_fn() || takes_dimname(func) {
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
    let mut result = BTreeSet::new();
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
        // No operator makes a complex tensor yet, and a real one is its own conjugate.
        "_conj: self",
        // These formulas only say that there is no gradient, or return none.
        "native_layer_norm_backward: bias",
        "native_layer_norm_backward: mean",
        "native_layer_norm_backward: rstd",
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
