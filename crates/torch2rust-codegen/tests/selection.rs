// SPDX-License-Identifier: BSD-3-Clause

//! The selection of operators, their names and the text that is generated for them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use torch2rust_codegen::rust::formula::Expr;
use torch2rust_codegen::rust::naming::takes_dimname;
use torch2rust_codegen::rust::{api, naming};
use torch2rust_codegen::selection::{self, HAND_WRITTEN_METHODS};
use torch2rust_codegen::tools::autograd::gen_autograd_functions::translate;
use torch2rust_codegen::torchgen::model::DispatchKey;
use torch2rust_codegen::{Codegen, Model, Selection};

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| Model::load().unwrap())
}

fn stage1() -> Codegen<'static> {
    Codegen::new(model(), &Selection::stage1()).unwrap()
}

#[test]
fn stage_1_has_the_operators_of_the_specification() {
    let names: Vec<&str> = selection::names(selection::OPERATORS).collect();
    assert_eq!(names.len(), 228);
    assert_eq!(names.iter().collect::<BTreeSet<_>>().len(), 228);
    let variants: Vec<_> = model()
        .functions()
        .filter(|f| names.contains(&f.func.name.name.to_string().as_str()))
        .collect();
    assert_eq!(variants.len(), 547);
    assert_eq!(variants.iter().filter(|f| takes_dimname(&f.func)).count(), 60);
    let rust_names: BTreeSet<&String> =
        variants.iter().map(|f| &model().names[&f.func.name]).collect();
    assert_eq!(rust_names.len(), 547);
}

#[test]
fn operators_have_the_names_of_the_specification() {
    let by_name: BTreeMap<String, &String> =
        model().names.iter().map(|(name, rust)| (name.to_string(), rust)).collect();
    for (name, expected) in [
        // Without an overload name, then `Tensor`, then the first that is neither named nor out.
        ("max", "max"),
        ("add.Tensor", "add"),
        ("index.Tensor", "index"),
        ("softmax.int", "softmax"),
        ("transpose.int", "transpose"),
        ("select.int", "select"),
        ("empty.memory_format", "empty"),
        // The others get their overload name.
        ("sum.dim_IntList", "sum_dim_intlist"),
        ("add.Scalar", "add_scalar"),
        ("add.out", "add_out"),
        ("max.dim", "max_dim"),
        ("div.Tensor_mode", "div_tensor_mode"),
        ("softmax.Dimname", "softmax_dimname"),
        ("add_.Tensor", "add_"),
        ("add_.Scalar", "add__scalar"),
        // The exceptions.
        ("pow.Tensor_Scalar", "pow"),
        ("pow.Tensor_Tensor", "pow_tensor_tensor"),
        ("pow.Scalar", "pow_scalar"),
        ("norm.Scalar", "norm"),
        ("norm.ScalarOpt_dim", "norm_scalaropt_dim"),
        ("where.self", "where_self"),
        ("where", "where_condition"),
        ("where.ScalarSelf", "where_scalarself"),
    ] {
        assert_eq!(by_name[name], expected, "{name}");
    }
}

#[test]
fn no_two_operators_share_a_name() {
    let mut seen = BTreeMap::new();
    let mut collisions = Vec::new();
    for f in model().functions() {
        let name = &model().names[&f.func.name];
        if let Some(other) = seen.insert(name, &f.func.name) {
            collisions.push(format!("{name}: {other} and {}", f.func.name));
        }
    }
    // `scatter_reduce` is not selected. Whoever adds it has to give one of the two another name,
    // and the generator says so.
    assert_eq!(collisions, ["scatter_reduce: scatter.reduce and scatter_reduce.two"]);

    // With all four forms of the functions, for everything that is generated.
    let mut seen = BTreeSet::new();
    let mut options = BTreeSet::new();
    for o in &stage1().operators {
        let has_options = o.parameters.iter().any(|p| p.argument.default.is_some());
        for name in api::function_names(o.rust_name, has_options) {
            assert!(seen.insert(name.clone()), "{name} is there twice");
        }
        assert!(options.insert(api::options_name(o.rust_name)), "{} is ambiguous", o.rust_name);
    }
    assert!(seen.len() > 547 * 2);
}

#[test]
fn only_the_method_to_is_written_by_hand() {
    let code = stage1().aten().unwrap();
    assert_eq!(HAND_WRITTEN_METHODS, ["to"]);
    for name in ["to", "try_to", "to_device", "to_dtype"] {
        assert!(!code.contains(&format!("pub fn {name}(&self")), "{name}");
    }
    assert!(code.contains("pub mod to_dtype {"));
    assert!(code.contains("pub fn clone(&self) -> Tensor {"));
}

#[test]
fn a_wrong_name_stops_the_build_with_an_explanation() {
    let select = |names: &[&str]| {
        let operators = names.iter().map(|name| (*name).to_owned()).collect();
        Codegen::new(model(), &Selection { operators }).map(|codegen| codegen.operators.len())
    };
    let error = select(&["add", "adds"]).unwrap_err().to_string();
    assert!(error.contains("`adds`") && error.contains("selection.rs"), "{error}");
    let error = select(&["add", "add"]).unwrap_err().to_string();
    assert!(error.contains("`add`") && error.contains("twice"), "{error}");
    // `mul_` needs the structured `mul.out`, and its gradient `conj`-free operators like `clone`.
    let codegen = Codegen::new(model(), &Selection { operators: vec!["mul_".to_owned()] }).unwrap();
    let names: Vec<&str> = codegen.operators.iter().map(|o| o.rust_name).collect();
    assert!(["mul_", "mul_out", "clone"].iter().all(|name| names.contains(name)), "{names:?}");
    codegen.aten().unwrap();
    codegen.autograd().unwrap();
}

#[test]
fn the_same_input_gives_the_same_text() {
    let write = || {
        let model = Model::load().unwrap();
        let codegen = Codegen::new(&model, &Selection::stage1()).unwrap();
        (codegen.aten().unwrap(), codegen.autograd().unwrap(), codegen.manual_skeleton(&[]))
    };
    // Hash maps have another order in every instance, so this finds output that depends on one.
    let (first, second) = (write(), write());
    assert!(first == second, "the output differs between two runs");
}

#[test]
fn every_formula_is_read_and_translated() {
    let codegen = stage1();
    let (mut backward, mut forward) = (0, 0);
    for info in model().derivatives.values().flat_map(|by_key| by_key.values()) {
        for derivative in &info.derivatives {
            translate(&codegen.definitions, info, derivative).unwrap();
            backward += 1;
        }
        for derivative in &info.forward_derivatives {
            Expr::parse(&derivative.formula).unwrap();
            forward += 1;
        }
        for condition in info.output_differentiability_conditions.iter().flatten() {
            Expr::parse(condition).unwrap();
        }
    }
    assert_eq!((backward, forward), (816, 488));
}

#[test]
fn c10_has_every_dispatch_key() {
    for key in DispatchKey::ALL {
        let found = torch2rust_c10::DispatchKey::ALL.iter().any(|k| k.to_string() == key.name());
        assert!(found, "{key}");
    }
}

#[test]
fn variables_never_have_the_name_of_a_keyword() {
    assert_eq!(naming::variable("self"), "self_");
    assert_eq!(naming::variable("unsafe"), "unsafe_");
    assert_eq!(naming::variable("HxW"), "hxw");
    assert_eq!(naming::variable("dim"), "dim");
}

/// Otherwise the result would silently have no gradient.
#[test]
fn operators_without_a_formula_get_a_node_that_fails() {
    let model = Model::load().unwrap();
    let code = Codegen::new(&model, &Selection::stage1()).unwrap().autograd().unwrap();
    for (operator, name) in [("silu_backward", "silu_backward"), ("scatter_reduce", "scatter")] {
        assert!(code.contains(&format!("ops::{operator}::OP.register(DispatchKey::Autograd,")));
        assert!(code.contains(&format!("NotImplemented::new(base, \"{name}\")")));
    }
    // The type of a result may allow no gradient.
    assert!(code.contains("set_history(only_differentiable([Some(&result)]), &node)?;"));
}
