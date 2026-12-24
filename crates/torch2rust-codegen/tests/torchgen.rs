// SPDX-License-Identifier: BSD-3-Clause

//! Compares the model with that of the original torchgen, which runs in the Python environment of
//! the repository.

use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use torch2rust_codegen::rust::types::Ty;
use torch2rust_codegen::tools::autograd::gen_inplace_or_view_type::{
    get_view_info, modifies_arguments,
};
use torch2rust_codegen::tools::autograd::gen_python_functions::{Module, python_functions};
use torch2rust_codegen::tools::autograd::gen_trace_type::is_manual_autograd;
use torch2rust_codegen::tools::autograd::gen_variable_type::Plan;
use torch2rust_codegen::tools::autograd::load_derivatives::load_derivatives;
use torch2rust_codegen::torchgen::api::autograd::*;
use torch2rust_codegen::torchgen::api::cpp;
use torch2rust_codegen::torchgen::gen_::*;
use torch2rust_codegen::torchgen::model::*;
use torch2rust_codegen::yaml::Yaml;
use torch2rust_codegen::{DEPRECATED, DERIVATIVES, NATIVE_FUNCTIONS, TAGS};

fn to_json(node: &Yaml) -> Value {
    match node {
        Yaml::Null => Value::Null,
        Yaml::Bool(value) => json!(value),
        Yaml::String(value) => json!(value),
        Yaml::List(items) => items.iter().map(to_json).collect(),
        Yaml::Map(map) => {
            let entries: Vec<Value> =
                map.entries.iter().map(|(key, value)| json!([key, to_json(value)])).collect();
            json!({"line": map.line, "entries": entries})
        }
    }
}

fn reference() -> &'static Value {
    static REFERENCE: OnceLock<Value> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let documents = json!({
            "native_functions.yaml": to_json(&Yaml::parse(NATIVE_FUNCTIONS).unwrap()),
            "tags.yaml": to_json(&Yaml::parse(TAGS).unwrap()),
            "derivatives.yaml": to_json(&Yaml::parse(DERIVATIVES).unwrap()),
            "deprecated.yaml": to_json(&Yaml::parse(DEPRECATED).unwrap()),
        });
        let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
        let python = folder.join("../../.venv/bin/python");
        assert!(python.exists(), "no Python environment; run `cargo xtask setup`");
        let mut child = Command::new(python)
            .arg(folder.join("tests/torchgen_reference.py"))
            .arg(folder.join("upstream"))
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Python starts");
        let input = documents.to_string();
        child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "torchgen fails; see its message above");
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

fn parsed() -> &'static ParsedYaml {
    static PARSED: OnceLock<ParsedYaml> = OnceLock::new();
    PARSED
        .get_or_init(|| parse_native_yaml(NATIVE_FUNCTIONS, TAGS, "native_functions.yaml").unwrap())
}

fn derivatives() -> &'static (DifferentiabilityInfos, BTreeSet<String>) {
    static DERIVED: OnceLock<(DifferentiabilityInfos, BTreeSet<String>)> = OnceLock::new();
    DERIVED.get_or_init(|| load_derivatives(DERIVATIVES, &parsed().native_functions).unwrap())
}

/// Compares two lists entry by entry, so that a failure names the first difference.
fn compare(what: &str, actual: &[Value], expected: &Value) {
    let expected = expected.as_array().unwrap();
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        if let (Some(a), Some(e)) = (a.as_object(), e.as_object()) {
            for (key, value) in e {
                let id = ["schema", "name"].iter().find_map(|key| e.get(*key));
                assert_eq!(a.get(key), Some(value), "{what} {i} ({id:?}): {key}");
            }
            assert_eq!(a.len(), e.len(), "{what} {i}");
        }
        assert_eq!(a, e, "{what} {i}");
    }
    assert_eq!(actual.len(), expected.len(), "number of {what}");
}

fn strings<T: ToString>(items: impl IntoIterator<Item = T>) -> Vec<String> {
    items.into_iter().map(|item| item.to_string()).collect()
}

fn sorted(items: impl IntoIterator<Item = String>) -> Vec<String> {
    items.into_iter().collect::<BTreeSet<_>>().into_iter().collect()
}

fn describe(f: &NativeFunction) -> Value {
    let view_kind = match f.view_schema_kind().unwrap() {
        ViewSchemaKind::Aliasing => "aliasing",
        ViewSchemaKind::AliasingInplace => "aliasing_inplace",
        ViewSchemaKind::NonAliasing => "non_aliasing",
    };
    let stripped = SignatureOptions { strip_default: true, ..Default::default() };
    let precomputed = f.precomputed.as_ref();
    let replaced = precomputed.map(|p| {
        let line = |(name, list): &(String, Vec<Argument>)| {
            format!("{name} -> {}", strings(list).join(", "))
        };
        p.replace.iter().map(line).collect::<Vec<_>>()
    });
    let mut ufunc: Vec<_> = f.ufunc_inner_loop.iter().collect();
    ufunc.sort_by_key(|(key, _)| key.name());
    let ufunc: Vec<Value> = ufunc
        .into_iter()
        .map(|(key, u)| json!([key.name(), u.name, strings(&u.supported_dtypes)]))
        .collect();
    let mut kernels: Vec<[String; 3]> = parsed()
        .backend_indices
        .values()
        .filter_map(|index| {
            let kernel = index.get_kernel(f)?;
            let key = index.dispatch_key.to_string();
            Some([key, kernel.cpp_namespace.clone(), kernel.kernel.clone()])
        })
        .collect();
    kernels.sort();
    json!({
        "schema": f.func.to_string(),
        "line": f.loc.line,
        "namespace": f.namespace,
        "kind": f.func.kind().name(),
        "signature": f.func.signature().to_string(),
        "stripped_signature": f.func.signature_with(stripped).to_string(),
        "view_signature": f.func.view_signature().to_string(),
        "aliased_returns": f.func.aliased_return_names().unwrap(),
        "cpp_name": cpp::name(&f.func),
        "return_names": cpp::return_names(f),
        "variants": sorted(strings(&f.variants)),
        "structured": f.structured,
        "structured_delegate": strings(&f.structured_delegate).concat(),
        "structured_inherits": f.structured_inherits.clone().unwrap_or_default(),
        "precomputed": replaced.unwrap_or_default(),
        "precomputed_add": precomputed.map(|p| strings(&p.add)).unwrap_or_default(),
        "autogen": strings(&f.autogen),
        "ufunc": ufunc,
        "tags": f.tags,
        "python_module": f.python_module.clone().unwrap_or_default(),
        "category_override": f.category_override.clone().unwrap_or_default(),
        "manual_kernel_registration": f.manual_kernel_registration,
        "manual_cpp_binding": f.manual_cpp_binding,
        "device_guard": f.device_guard,
        "device_check": f.device_check.name(),
        "cpp_no_default_args": f.cpp_no_default_args,
        "is_abstract": f.is_abstract,
        "is_view_op": f.is_view_op(),
        "view_schema_kind": view_kind,
        "kernels": kernels,
    })
}

#[test]
fn every_definition_is_read_like_the_original() {
    let functions = &parsed().native_functions;
    assert_eq!(functions.iter().filter(|f| !f.is_generated()).count(), 2691);
    let actual: Vec<Value> = functions.iter().map(describe).collect();
    compare("function", &actual, &reference()["functions"]);
}

#[test]
fn functions_are_grouped_like_the_original() {
    fn describe<'a, G: 'a>(
        grouped: &'a [Grouped<'a, G>],
        members: impl Fn(&'a G) -> Vec<String>,
    ) -> Vec<Value> {
        let describe = |g: &'a Grouped<'a, G>| match g {
            Grouped::Single(f) => json!([f.func.name.to_string()]),
            Grouped::Group(g) => json!([vec!["group".to_owned()], members(g)].concat()),
        };
        grouped.iter().map(describe).collect()
    }
    let functions = &parsed().native_functions;
    let groups = get_grouped_native_functions(functions).unwrap();
    let actual = describe(&groups, |g| strings(g.functions().map(|f| &f.func.name)));
    compare("group", &actual, &reference()["groups"]);
    let groups = get_grouped_by_view_native_functions(functions).unwrap();
    let actual = describe(&groups, |g| strings(g.functions().map(|f| &f.func.name)));
    compare("view group", &actual, &reference()["view_groups"]);
}

/// Translates the C++ type of a saved attribute, in which the original tells symbolic integers
/// from others.
fn from_cpp(ty: &str) -> Ty {
    let inside = |prefix: &str| ty.strip_prefix(prefix).and_then(|ty| ty.strip_suffix('>'));
    if let Some(elem) = inside("::std::optional<") {
        return from_cpp(elem).optional();
    }
    for prefix in ["::std::vector<", "c10::List<", "at::ArrayRef<"] {
        if let Some(elem) = inside(prefix) {
            return from_cpp(elem).list();
        }
    }
    match ty {
        "at::Tensor" => Ty::Tensor,
        "at::Scalar" => Ty::Scalar,
        "int64_t" | "c10::SymInt" => Ty::Int,
        "double" => Ty::Float,
        "bool" => Ty::Bool,
        "c10::string_view" => Ty::Str,
        "at::ScalarType" => Ty::ScalarType,
        "at::Layout" => Ty::Layout,
        "at::TensorOptions" => Ty::TensorOptions,
        "at::TensorGeometry" => Ty::TensorGeometry,
        "torch::autograd::generated::TypeAndSize" => Ty::TypeAndSize,
        "at::IntArrayRef" | "c10::SymIntArrayRef" => Ty::Int.list(),
        "at::OptionalIntArrayRef" => Ty::Int.list().optional(),
        "at::TensorList" => Ty::Tensor.list(),
        other => panic!("unknown type {other}"),
    }
}

fn describe_info(info: &DifferentiabilityInfo) -> Value {
    let saved = |attributes: &[SavedAttribute]| -> Vec<Value> {
        attributes.iter().map(|a| json!([a.name, a.ty.to_string(), a.expr])).collect()
    };
    let derivatives: Vec<Value> = info
        .derivatives
        .iter()
        .map(|d| {
            json!({
                "formula": d.formula,
                "original_formula": d.original_formula,
                "var_names": d.var_names,
                "saved_inputs": saved(&d.saved_inputs),
                "saved_outputs": saved(&d.saved_outputs),
                "named_gradients": d.named_gradients,
            })
        })
        .collect();
    let forward: Vec<Value> = info
        .forward_derivatives
        .iter()
        .map(|d| {
            json!({
                "formula": d.formula,
                "var_names": d.var_names,
                "var_types": strings(&d.var_types),
                "required_inputs_fw_grad": d.required_inputs_fw_grad,
                "required_inputs_primal": d.required_inputs_primal,
                "required_original_self_value": false,
                "is_reusing_outplace_formula": false,
            })
        })
        .collect();
    json!({
        "name": info.name,
        "func": info.func.func.name.to_string(),
        "op": info.op.clone().unwrap_or_default(),
        "derivatives": derivatives,
        "forward_derivatives": forward,
        "all_saved_inputs": saved(&info.all_saved_inputs),
        "all_saved_outputs": saved(&info.all_saved_outputs),
        "available_named_gradients": info.available_named_gradients,
        "used_named_gradients": info.used_named_gradients,
        "args_with_derivatives":
            info.args_with_derivatives.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        "non_differentiable_arg_names": info.non_differentiable_arg_names,
        "output_differentiability": info.output_differentiability,
        "output_differentiability_conditions": info.output_differentiability_conditions,
    })
}

/// Replaces the C++ types in the reference, which differ in spelling only.
fn normalize_saved(info: &mut Value) {
    fn attributes(list: &mut Value) {
        for a in list.as_array_mut().unwrap() {
            a[1] = json!(from_cpp(a[1].as_str().unwrap()).to_string());
        }
    }
    for list in ["all_saved_inputs", "all_saved_outputs"] {
        attributes(&mut info[list]);
    }
    for d in info["derivatives"].as_array_mut().unwrap() {
        attributes(&mut d["saved_inputs"]);
        attributes(&mut d["saved_outputs"]);
    }
}

#[test]
fn every_derivative_is_read_like_the_original() {
    let (infos, used_keys) = derivatives();
    let expected = reference()["derivatives"].as_array().unwrap();
    for ((schema, by_key), expected) in infos.iter().zip(expected) {
        assert_eq!(schema.to_string(), expected[0]);
        let expected = expected[1].as_object().unwrap();
        for (key, info) in by_key.iter() {
            let mut expected = expected[key].clone();
            normalize_saved(&mut expected);
            let schema = format!("derivative of {schema} for {key}");
            compare(&schema, &[describe_info(info)], &json!([expected]));
        }
        assert_eq!(by_key.len(), expected.len(), "{schema}");
    }
    assert_eq!(infos.len(), expected.len());
    assert_eq!(json!(used_keys), reference()["used_keys"]);
}

#[test]
fn functions_find_their_derivatives_like_the_original() {
    let mut functions: Vec<&NativeFunction> = parsed().native_functions.iter().collect();
    functions.sort_by_key(|f| cpp::name(&f.func));
    let matched = match_differentiability_info(functions, &derivatives().0);
    let expected = reference()["matched"].as_array().unwrap();
    assert_eq!(matched.len(), expected.len());
    for (f, expected) in matched.iter().zip(expected) {
        let name = f.func.func.name.to_string();
        assert_eq!(expected["name"], json!(name));
        if is_foreach_func(f.func) {
            continue;
        }
        let expected_infos = expected["infos"].as_object().unwrap();
        for (key, op) in expected_infos {
            let info = f.info_for(key).unwrap_or_else(|| panic!("{name} has no {key}"));
            assert_eq!(json!(info.op.clone().unwrap_or_default()), *op, "{name}");
        }
        assert_eq!(f.info.map_or(0, |info| info.len()), expected_infos.len(), "{name}");
        for (key, outputs) in expected["outputs"].as_object().unwrap() {
            let actual = f.differentiable_outputs(key).unwrap();
            let actual: Vec<String> = actual.into_iter().map(|output| output.name).collect();
            assert_eq!(json!(actual), *outputs, "{name}");
        }
        let strategy = if f.uses_derived_kernel() { "use_derived" } else { "use_type" };
        assert_eq!(expected["dispatch_strategy"], strategy, "{name}");
    }
}

/// The decisions behind the kernel, in the form in which the reference reads them from C++.
fn describe_plan(f: &NativeFunction, plan: &Plan) -> Value {
    let names = |list: &[(String, Ty)]| -> Vec<String> {
        list.iter().map(|(name, _)| name.clone()).collect()
    };
    let is_out = f.func.kind() == SchemaKind::Out;
    let is_inplace = f.func.kind() == SchemaKind::Inplace;
    let is_active = plan.requires_derivative;
    let clones_self = is_active
        && is_inplace
        && plan.saves.iter().any(|s| {
            !s.is_output && s.attribute.expr == "self" && { s.attribute.ty == Ty::Tensor }
        });
    let save = |is_output: bool| {
        plan.saves.iter().filter(move |save| save.is_output == is_output).map(|save| {
            let suffix = if save.attribute.ty.is_tensor_like() { "_" } else { "" };
            let guard: Vec<String> =
                save.guard.iter().map(|i| format!("grad_fn->should_compute_output({i})")).collect();
            json!([format!("{}{suffix}", save.attribute.name), guard.join(" || ")])
        })
    };
    let has_formula = plan.node().is_some() && is_active && !is_out;
    let lists = plan
        .args_with_derivatives
        .iter()
        .filter(|(_, ty)| *ty == Ty::Tensor.list() && has_formula)
        .map(|(name, _)| json!([format!("{name}_size_"), ""]));
    let saves: Vec<Value> = save(false).chain(lists).chain(save(true)).collect();
    let outputs: Vec<&String> = plan.differentiable_outputs.iter().map(|o| &o.name).collect();
    let has_condition =
        plan.info.is_some_and(|info| info.output_differentiability_conditions.is_some());
    let is_rebased = modifies_arguments(f) && get_view_info(f).is_none();
    let node = match plan.node() {
        _ if !is_active => "",
        _ if is_out => "Node",
        Some(op) => op,
        None => "NotImplemented",
    };
    let if_active = |value: Value| if is_active { value } else { json!([]) };
    json!({
        "requires_grad": if_active(json!(names(&plan.args_with_derivatives))),
        "is_conditional": is_active && has_condition,
        "node": node,
        "check_inplace": is_active && is_inplace,
        "clones_self": clones_self,
        "saves": saves,
        "check_no_requires_grad": plan.check_no_requires_grad,
        "throws_for_out": is_active && is_out,
        "history": if_active(json!([if is_rebased { "rebase" } else { "set" }, outputs])),
        "complex": plan.check_complex.iter().map(|o| &o.name).collect::<Vec<_>>(),
        "guards_all": get_view_info(f).is_some() || modifies_arguments(f),
    })
}

#[test]
fn autograd_kernels_decide_like_the_original() {
    let functions = &parsed().native_functions;
    let matched = match_differentiability_info(functions, &derivatives().0);
    let expected: std::collections::HashMap<&str, &Value> = reference()["matched"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| (entry["name"].as_str().unwrap(), entry))
        .collect();
    let mut count = 0;
    for function in &matched {
        let f = function.func;
        let name = f.func.name.to_string();
        let expected = expected[name.as_str()];
        if is_foreach_func(f) {
            continue;
        }
        assert_eq!(
            expected["use_derived"],
            function.uses_derived_kernel() && !is_manual_autograd(&cpp::name(&f.func)),
            "{name}"
        );
        assert_eq!(expected["view_info"], get_view_info(f).unwrap_or_default(), "{name}");
        for (key, kernel) in expected["kernels"].as_object().unwrap() {
            let plan = Plan::new(function, key).unwrap();
            compare(&format!("{name} for {key}"), &[describe_plan(f, &plan)], &json!([kernel]));
            count += 1;
        }
    }
    assert!(count > 2000, "only {count} kernels were compared");
}

#[test]
fn python_tries_the_overloads_like_the_original() {
    for module in [Module::Tensor, Module::Torch, Module::Nn, Module::Linalg] {
        let functions =
            python_functions(&parsed().native_functions, DEPRECATED, module).unwrap();
        let described: Vec<Value> = functions
            .iter()
            .map(|function| {
                let overloads = function.overloads.iter().map(|group| {
                    let signature = group.signature.signature_str(false).unwrap();
                    let out = group.outplace.map(|f| f.func.name.to_string()).unwrap_or_default();
                    json!([signature, group.base.func.name.to_string(), out])
                });
                json!({"name": function.name, "overloads": overloads.collect::<Vec<_>>()})
            })
            .collect();
        compare(&format!("{module:?}"), &described, &reference()["python"][format!("{module:?}")]);
    }
}
