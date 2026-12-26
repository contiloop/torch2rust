// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  tools/autograd/load_derivatives.py

//! Reads `derivatives.yaml` and works out what each node has to save.

use crate::rust::types::Ty;
use crate::torchgen::api::autograd::*;
use crate::torchgen::api::cpp;
use crate::torchgen::gen_::{Grouped, get_grouped_by_view_native_functions};
use crate::torchgen::model::*;
use crate::torchgen::utils::{OrderedMap, has_ident, is_word, replace_ident, split_name_params};
use crate::yaml::{Map, Yaml};
use crate::{Context, Error, Result, bail, ensure};
use std::collections::{BTreeSet, HashMap};

/// Gives each `x_copy` the formulas of the view `x`, unless it has its own.
fn add_view_copy_derivatives(
    infos: &mut DifferentiabilityInfos,
    view_groups: &[NativeFunctionsViewGroup],
) {
    let by_view: HashMap<&OperatorName, &NativeFunctionsViewGroup> =
        view_groups.iter().map(|g| (&g.view.func.name, g)).collect();
    let mut copies: Vec<(FunctionSchema, InfoByKey)> = Vec::new();
    for by_key in infos.values() {
        let mut copy_by_key = InfoByKey::default();
        for (key, info) in by_key.iter() {
            let group = by_view.get(&info.func.func.name);
            if let Some(copy) = group.and_then(|g| info.create_view_copy_from_view_derivative(g)) {
                copy_by_key.insert(key.clone(), copy);
            }
        }
        if let Some(schema) = copy_by_key.values().last().map(|info| info.func.func.clone())
            && !infos.contains_key(&schema)
        {
            copies.push((schema, copy_by_key));
        }
    }
    for (schema, by_key) in copies {
        infos.insert(schema, by_key);
    }
}

/// Reads the entries. The second result is the set of autograd keys that have formulas.
pub fn load_derivatives(
    text: &str,
    native_functions: &[NativeFunction],
) -> Result<(DifferentiabilityInfos, BTreeSet<String>)> {
    let mut functions = Vec::new();
    let mut view_groups = Vec::new();
    for grouped in get_grouped_by_view_native_functions(native_functions)? {
        match grouped {
            Grouped::Single(f) => functions.push(f),
            Grouped::Group(g) => {
                functions.extend(g.functions());
                view_groups.push(g);
            }
        }
    }
    let mut functions_by_signature: OrderedMap<FunctionSchema, Vec<&NativeFunction>> =
        OrderedMap::default();
    let mut functions_by_schema: HashMap<&FunctionSchema, FunctionSchema> = HashMap::new();
    for f in functions {
        let signature = f.func.signature();
        functions_by_signature.get_or_default(signature.clone()).push(f);
        let previous = functions_by_schema.insert(&f.func, signature);
        ensure!(previous.is_none(), "duplicate function schema: {}", f.func);
    }

    let mut op_counter = HashMap::new();
    let mut infos = DifferentiabilityInfos::default();
    let mut used_keys = BTreeSet::new();
    for definition in Yaml::parse(text)?.into_list()? {
        let definition = definition.into_map()?;
        let line = definition.line;
        let (func, by_key) = create_differentiability_info(
            definition,
            &functions_by_signature,
            &functions_by_schema,
            &mut op_counter,
        )
        .context(|| format!("in derivatives.yaml:{line}"))?;
        used_keys.extend(by_key.iter().map(|(key, _)| key.clone()));
        infos.insert(func, by_key);
    }
    add_view_copy_derivatives(&mut infos, &view_groups);
    Ok((infos, used_keys))
}

/// The arguments under the names that formulas may use. The original collects the four options of
/// a new tensor into one argument.
fn cpp_arguments(f: &NativeFunction) -> Vec<(String, Ty)> {
    let a = &f.func.arguments;
    let argument = |a: &Argument| (a.name.clone(), Ty::from_schema(&a.type_));
    a.out
        .iter()
        .chain(a.flat_positional())
        .chain(&a.pre_tensor_options_kwarg_only)
        .map(argument)
        .chain(a.tensor_options.iter().map(|_| ("options".to_owned(), Ty::TensorOptions)))
        .chain(a.post_tensor_options_kwarg_only.iter().map(argument))
        .collect()
}

fn create_derivative(
    f: &NativeFunction,
    original_formula: &str,
    var_names: Vec<String>,
    available_named_gradients: &[String],
) -> Result<Derivative> {
    let results: Vec<(String, Ty)> = cpp::return_names(f)
        .into_iter()
        .map(|name| if name == "self" { "result".to_owned() } else { name })
        .zip(f.func.returns.iter().map(|r| Ty::from_schema(&r.type_)))
        .collect();
    let (formula, saved_inputs) =
        saved_variables(original_formula.to_owned(), &cpp_arguments(f), &var_names)?;
    let (formula, saved_outputs) = saved_variables(formula, &results, &var_names)?;
    for i in used_gradient_indices(&formula) {
        ensure!(i < f.func.returns.len(), "{} has no output {i}: {formula}", f.func.name);
    }
    let named_gradients = available_named_gradients
        .iter()
        .filter(|name| has_ident(&formula, name))
        .cloned()
        .collect();
    Ok(Derivative {
        formula,
        original_formula: original_formula.to_owned(),
        var_names,
        saved_inputs,
        saved_outputs,
        named_gradients,
    })
}

fn create_forward_derivative(
    f: &NativeFunction,
    formula: &str,
    var_names: Vec<String>,
) -> Result<ForwardDerivative> {
    let returns = &f.func.returns;
    let named = returns.iter().filter(|r| r.name.as_ref().is_some_and(|n| var_names.contains(n)));
    let mut var_types: Vec<Type> = named.map(|r| r.type_.clone()).collect();
    if var_types.is_empty() {
        if var_names == ["result"] {
            ensure!(returns.len() == 1, "`result` stands for several outputs");
            var_types.push(returns[0].type_.clone());
        } else {
            let index = |name: &String| name.strip_prefix("result")?.parse::<usize>().ok();
            let indices = var_names.iter().filter_map(index);
            var_types.extend(indices.filter_map(|i| returns.get(i)).map(|r| r.type_.clone()));
        }
    }
    ensure!(!var_types.is_empty(), "no output matches {var_names:?}");
    Ok(ForwardDerivative {
        formula: formula.to_owned(),
        var_names,
        var_types,
        required_inputs_fw_grad: BTreeSet::new(),
        required_inputs_primal: BTreeSet::new(),
    })
}

/// Replaces `auto_element_wise` and `auto_linear` by formulas, and finds what each formula needs.
fn postprocess_forward_derivatives(
    f: &NativeFunction,
    defn_name: &str,
    all_arg_names: &[String],
    derivatives: &[Derivative],
    forward_derivatives: &mut [ForwardDerivative],
    args_with_derivatives: &[(String, Ty)],
) -> Result<()> {
    let is_foreach = is_foreach_func(f);
    let find_required_inputs = |formula: &str, postfix: &str| {
        let mut required = BTreeSet::new();
        for (name, ty) in args_with_derivatives {
            if *ty == Ty::Tensor.list() && !is_foreach {
                continue;
            }
            ensure!(
                !has_ident(formula, name),
                "the forward formula must use {name}_p or {name}_t instead of {name}"
            );
            if has_ident(formula, &format!("{name}{postfix}")) {
                required.insert(name.clone());
            }
        }
        Ok(required)
    };
    let count = forward_derivatives.len();
    for derivative in forward_derivatives {
        let mut tangents = find_required_inputs(&derivative.formula, "_t")?;
        let has_one_output = count == 1 && derivative.var_names.len() == 1;
        match derivative.formula.as_str() {
            "auto_element_wise" => {
                let ([(input, _)], [backward], true) =
                    (args_with_derivatives, derivatives, has_one_output)
                else {
                    bail!("auto_element_wise needs one differentiable input and output");
                };
                ensure!(f.func.kind() != SchemaKind::Inplace, "not for in-place functions");
                // The Jacobian is diagonal, so the backward formula computes J * v as well.
                let formula = &backward.original_formula;
                let formula = replace_ident(formula, "grad", &format!("{input}_t.conj()"));
                let formula = replace_ident(&formula, input, &format!("{input}_p"));
                tangents = all_arg_names.iter().cloned().collect();
                derivative.formula = format!("({formula}).conj()");
            }
            "auto_linear" => {
                ensure!(has_one_output, "auto_linear needs one differentiable output");
                ensure!(!args_with_derivatives.is_empty(), "auto_linear needs an input");
                tangents = args_with_derivatives.iter().map(|(name, _)| name.clone()).collect();
                let mut args = all_arg_names.iter().map(|name| {
                    if tangents.contains(name) { format!("{name}_t") } else { name.clone() }
                });
                let suffix = if f.func.has_symint() { "_symint" } else { "" };
                derivative.formula = if f.variants.contains(&Variant::Function) {
                    let args: Vec<String> = args.collect();
                    format!("at::{defn_name}{suffix}({})", args.join(", "))
                } else {
                    let object = args.next().unwrap_or_default();
                    let args: Vec<String> = args.collect();
                    format!("{object}.{defn_name}{suffix}({})", args.join(", "))
                };
            }
            _ => {}
        }
        derivative.required_inputs_primal = find_required_inputs(&derivative.formula, "_p")?;
        derivative.required_inputs_fw_grad = tangents;
    }
    Ok(())
}

/// Finds mistakes in the use of gradients that would show only in a double backward pass.
fn check_grad_usage(derivatives: &[Derivative]) -> Result<()> {
    let uses_grad = derivatives.iter().any(|d| has_ident(&d.formula, "grad"));
    let uses_named_grads = derivatives.iter().any(|d| !d.named_gradients.is_empty());
    let num_grads_uses: usize = derivatives
        .iter()
        .map(|d| crate::torchgen::utils::find_ident(&d.formula, "grads").count())
        .sum();
    let indices: Vec<usize> =
        derivatives.iter().flat_map(|d| used_gradient_indices(&d.formula)).collect();
    ensure!(!(uses_grad && num_grads_uses > 0), "the formulas mix `grad` and `grads`");
    ensure!(
        num_grads_uses != indices.len() || indices.is_empty() || indices.iter().any(|i| *i != 0),
        "the formulas use only `grads[0]`; write `grad` if the other outputs have no gradient"
    );
    ensure!(
        !(uses_named_grads && (uses_grad || num_grads_uses > 0)),
        "the formulas mix gradients with and without names"
    );
    Ok(())
}

fn create_differentiability_info(
    mut definition: Map,
    functions_by_signature: &OrderedMap<FunctionSchema, Vec<&NativeFunction>>,
    functions_by_schema: &HashMap<&FunctionSchema, FunctionSchema>,
    op_counter: &mut HashMap<String, usize>,
) -> Result<(FunctionSchema, InfoByKey)> {
    let Some(Yaml::String(specification)) = definition.pop("name") else { bail!("no name") };
    let (defn_name, _) = split_name_params(&specification)?;
    let mut flags = None;
    let mut conditions = None;
    if let Some(entries) = definition.pop("output_differentiability") {
        let entries = entries.into_list()?;
        if entries.iter().any(|entry| entry.as_str().is_some()) {
            ensure!(entries.len() == 1, "a condition needs a function with one output");
            conditions =
                Some(entries.iter().filter_map(|e| Some(e.as_str()?.to_owned())).collect());
            flags = Some(vec![true]);
        } else {
            let is_true = |entry| match entry {
                Yaml::Bool(value) => Ok(value),
                other => bail!("illegal output_differentiability: {other:?}"),
            };
            flags = Some(entries.into_iter().map(is_true).collect::<Result<Vec<bool>>>()?);
        }
    }

    let signature = functions_by_schema
        .get(&FunctionSchema::parse(&specification)?)
        .ok_or_else(|| Error::new(format!("no operator has the schema {specification}")))?;
    let functions =
        functions_by_signature.get(signature).expect("both maps have the same functions");
    let canonical = canonical_function(functions, defn_name)?;
    let arguments = cpp_arguments(canonical);
    for reserved in ["grad_input_mask", "result"] {
        ensure!(
            arguments.iter().all(|(name, _)| name != reserved),
            "{defn_name} has an argument with the reserved name {reserved}"
        );
    }

    let by_dispatch_key = match definition.pop("dispatch") {
        Some(by_key) => {
            let entries = by_key.into_map()?.entries.into_iter();
            entries
                .map(|(key, map)| Ok((key.into_owned(), map.into_map()?)))
                .collect::<Result<_>>()?
        }
        None => vec![(DEFAULT_KEY.to_owned(), definition)],
    };
    let mut result = InfoByKey::default();
    for (key, formulas) in by_dispatch_key {
        ensure!(
            key == DEFAULT_KEY || DispatchKey::parse(&key)?.is_autograd_key_for_derivatives(),
            "invalid dispatch key {key}"
        );
        let mut info =
            set_up_derivatives(canonical, defn_name, &arguments, formulas, flags.as_deref())?;
        if info.has_derivatives() {
            let mut prefix = create_op_prefix(defn_name);
            if key != DEFAULT_KEY {
                prefix += &key;
            }
            let count = op_counter.entry(prefix.clone()).or_insert(0);
            info.op = Some(format!("{prefix}{count}"));
            *count += 1;
        }
        info.output_differentiability_conditions = conditions.clone();
        result.insert(key, info);
    }
    Ok((canonical.func.clone(), result))
}

/// The variant to which the formulas apply: the functional one or, if there is none, that in
/// place.
fn canonical_function<'a>(
    functions: &[&'a NativeFunction],
    name: &str,
) -> Result<&'a NativeFunction> {
    let functional = functions.iter().find(|f| {
        !f.func.is_functional_fn() && !f.func.is_out_fn() && f.func.name.name.to_string() == name
    });
    if let Some(f) = functional {
        return Ok(f);
    }
    ensure!(
        cpp::name(&functions[0].func) == format!("{name}_"),
        "expected the in-place function {name}_, got {}",
        functions[0].func.name
    );
    Ok(functions[0])
}

fn set_up_derivatives(
    f: &NativeFunction,
    defn_name: &str,
    arguments: &[(String, Ty)],
    formulas: Map,
    output_differentiability: Option<&[bool]>,
) -> Result<DifferentiabilityInfo> {
    let all_arg_names: Vec<String> = arguments.iter().map(|(name, _)| name.clone()).collect();
    let is_differentiable =
        |i: usize| output_differentiability.is_none_or(|flags| flags.get(i) == Some(&true));
    let available_named_gradients: Vec<String> = f
        .func
        .returns
        .iter()
        .enumerate()
        .filter(|(i, r)| is_differentiable(*i) && r.type_.is_tensor_like())
        .filter_map(|(_, r)| Some(format!("grad_{}", r.name.as_ref()?)))
        .collect();

    let mut derivatives = Vec::new();
    let mut forward_derivatives = Vec::new();
    let mut non_differentiable_arg_names = Vec::new();
    let mut entries = formulas.entries;
    entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    for (raw_names, formula) in &entries {
        let formula = formula
            .as_str()
            .ok_or_else(|| Error::new(format!("the formula of {raw_names} is no string")))?;
        let names: Vec<String> = raw_names.split(',').map(|name| name.trim().to_owned()).collect();
        for name in &names {
            let is_output = f.func.returns.iter().any(|r| r.name.as_ref() == Some(name));
            ensure!(!is_output || !all_arg_names.contains(name), "{name} is input and output");
        }
        if !all_arg_names.contains(&names[0]) {
            forward_derivatives.push(create_forward_derivative(f, formula, names)?);
        } else if formula.trim().eq_ignore_ascii_case("non_differentiable") {
            non_differentiable_arg_names.extend(names);
        } else {
            derivatives.push(create_derivative(f, formula, names, &available_named_gradients)?);
        }
    }

    let args_with_derivatives: Vec<(String, Ty)> = arguments
        .iter()
        .filter(|(name, _)| derivatives.iter().any(|d| d.var_names.contains(name)))
        .cloned()
        .collect();
    for (name, _) in &args_with_derivatives {
        ensure!(
            !non_differentiable_arg_names.contains(name),
            "{name} is both differentiable and not"
        );
    }
    postprocess_forward_derivatives(
        f,
        defn_name,
        &all_arg_names,
        &derivatives,
        &mut forward_derivatives,
        &args_with_derivatives,
    )?;
    check_grad_usage(&derivatives)?;

    let used_named_gradients =
        derivatives.iter().flat_map(|d| d.named_gradients.iter().cloned()).collect();
    let all_saved_inputs = dedup_vars(derivatives.iter().flat_map(|d| &d.saved_inputs));
    let all_saved_outputs = dedup_vars(derivatives.iter().flat_map(|d| &d.saved_outputs));
    Ok(DifferentiabilityInfo {
        name: defn_name.to_owned(),
        func: f.clone(),
        op: None,
        derivatives,
        forward_derivatives,
        all_saved_inputs,
        all_saved_outputs,
        available_named_gradients,
        used_named_gradients,
        args_with_derivatives,
        non_differentiable_arg_names,
        output_differentiability: output_differentiability.map(<[bool]>::to_vec),
        output_differentiability_conditions: None,
    })
}

/// The `i` of every `grads[i]`.
pub fn used_gradient_indices(formula: &str) -> Vec<usize> {
    crate::torchgen::utils::find_ident(formula, "grads")
        .filter_map(|start| {
            let index = formula[start..].strip_prefix("grads[")?.split_once(']')?.0;
            index.parse().ok()
        })
        .collect()
}

/// A property of a tensor that is saved instead of the tensor.
struct Replacement {
    /// The expression, in which `{}` stands for the argument.
    pattern: &'static str,
    suffix: &'static str,
    ty: fn() -> Ty,
    /// The expression that computes the property, if it is not the pattern itself.
    expr: Option<&'static str>,
    /// What the formula contains instead of the property, if it is not its name.
    result: Option<&'static str>,
}

const fn property(pattern: &'static str, suffix: &'static str, ty: fn() -> Ty) -> Replacement {
    Replacement { pattern, suffix, ty, expr: None, result: None }
}

const REPLACEMENTS: &[Replacement] = &[
    property("{}.sym_sizes()", "_sym_sizes", || Ty::Int.list()),
    Replacement {
        expr: Some(
            "{}.has_value() ? std::optional<c10::SymIntArrayRef>({}->sym_sizes()) : std::nullopt",
        ),
        ..property("{}->sym_sizes()", "_sym_sizes_opt", || Ty::Int.list().optional())
    },
    Replacement {
        expr: Some("at::sparse_csr::getSymIntBlockSize({})"),
        ..property("{}.sym_blocksize()", "_self_sym_blocksize_opt", || Ty::Int.list().optional())
    },
    property("{}.options()", "_options", || Ty::TensorOptions),
    Replacement {
        expr: Some("{}"),
        result: Some("{}_info.zeros()"),
        ..property("zeros_like({})", "_info", || Ty::TypeAndSize)
    },
    property("{}.sym_size(*)", "_sym_argsize_*", || Ty::Int),
    property("{}.numel()", "_numel", || Ty::Int),
    property("{}.sym_numel()", "_sym_numel", || Ty::Int),
    property("to_args_sizes({})", "_args_sizes", || Ty::Int.list().list()),
    property("to_args_sizes_symint({})", "_args_sizes_symint", || Ty::Int.list().list()),
    property("to_args_scalartypes({})", "_args_scalartypes", || Ty::ScalarType.list()),
    property("TensorGeometry({})", "_geometry", || Ty::TensorGeometry),
    property("{}.scalar_type()", "_scalar_type", || Ty::ScalarType),
    property("{}.dim()", "_dim", || Ty::Int),
    Replacement {
        expr: Some("strides_or_error({}, \"{}\")"),
        ..property("{}.sym_strides()", "_sym_strides", || Ty::Int.list())
    },
    property("{}.layout()", "_layout", || Ty::Layout),
    property("{}.is_conj()", "_conjugate", || Ty::Bool),
];

/// Finds the next place where the pattern matches, and what stands for its `*`: an integer or a
/// name, possibly with a minus sign.
fn find_pattern<'a>(text: &'a str, pattern: &str) -> Option<(usize, usize, &'a str)> {
    let Some((before, after)) = pattern.split_once('*') else {
        return text.find(pattern).map(|start| (start, start + pattern.len(), ""));
    };
    text.match_indices(before).find_map(|(start, _)| {
        let rest = &text[start + before.len()..];
        let sign = usize::from(rest.starts_with('-'));
        let length = sign + rest[sign..].bytes().take_while(|b| is_word(*b)).count();
        let is_match = length > sign && rest[length..].starts_with(after);
        is_match.then(|| (start, start + before.len() + length + after.len(), &rest[..length]))
    })
}

/// Replaces what can be computed in the forward pass by the names of saved attributes, and lists
/// everything that the formula needs from the given values.
fn saved_variables(
    mut formula: String,
    values: &[(String, Ty)],
    var_names: &[String],
) -> Result<(String, Vec<SavedAttribute>)> {
    for (forbidden, instead) in
        [("sizes()", "sym_sizes()"), ("strides()", "sym_strides()"), ("size(", "sym_size()")]
    {
        let is_used = [".", "->"].iter().any(|access| {
            let call = format!("{access}{forbidden}");
            formula.match_indices(&call).any(|(start, _)| {
                // `size()` of a list has no argument and is allowed.
                forbidden != "size("
                    || formula[start + call.len()..]
                        .starts_with(|c: char| c == '-' || c.is_ascii_digit())
            })
        });
        ensure!(!is_used, "use .{instead} instead of .{forbidden} in formulas: {formula}");
    }
    let mut saved = Vec::new();
    for (name, ty) in values {
        for replacement in REPLACEMENTS {
            let pattern = replacement.pattern.replace("{}", name);
            let mut result = String::new();
            let mut rest = formula.as_str();
            while let Some((start, end, argument)) = find_pattern(rest, &pattern) {
                ensure!(
                    replacement.suffix != "_sym_strides" || var_names == [name.as_str()],
                    "the strides of {name} can be used only in its own formula"
                );
                let suffix = replacement.suffix.replace('*', &argument.replace('-', "minus_"));
                let attribute = format!("{name}{suffix}");
                saved.push(SavedAttribute {
                    name: attribute.clone(),
                    ty: (replacement.ty)(),
                    expr: match replacement.expr {
                        Some(expr) => expr.replace("{}", name),
                        None => rest[start..end].to_owned(),
                    },
                });
                result.push_str(&rest[..start]);
                match replacement.result {
                    Some(text) => result.push_str(&text.replace("{}", name)),
                    None => result.push_str(&attribute),
                }
                rest = &rest[end..];
            }
            if !result.is_empty() {
                result.push_str(rest);
                formula = result;
            }
        }
        if *ty == Ty::Str.optional() {
            let view = format!(
                "{name}.has_value() ? std::optional<std::string_view>({name}.value()) : std::nullopt"
            );
            formula = replace_ident(&formula, name, &view);
        }
        // A qualified function such as at::real(grad) does not read the input named real.
        if has_ident(&formula.replace(&format!("at::{name}("), "("), name) {
            saved.push(SavedAttribute { name: name.clone(), ty: ty.clone(), expr: name.clone() });
        }
    }
    Ok((formula, saved))
}

/// The name of the node of a function: `AddBackward` for `add`.
fn create_op_prefix(name: &str) -> String {
    let mut camel_case = String::new();
    for part in name.split('_') {
        // `str.title`: a letter is a capital unless it follows another letter.
        let mut follows_letter = false;
        for c in part.chars() {
            let c = if follows_letter { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() };
            camel_case.push(c);
            follows_letter = c.is_ascii_alphabetic();
        }
    }
    (camel_case + "Backward").replace("ForwardBackward", "Backward")
}

fn dedup_vars<'a>(vars: impl Iterator<Item = &'a SavedAttribute>) -> Vec<SavedAttribute> {
    let mut saved: Vec<SavedAttribute> = Vec::new();
    for var in vars {
        if saved.iter().all(|other| other.name != var.name) {
            saved.push(var.clone());
        }
    }
    saved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_are_named_like_the_original() {
        assert_eq!(create_op_prefix("add"), "AddBackward");
        assert_eq!(create_op_prefix("avg_pool2d"), "AvgPool2DBackward");
        assert_eq!(create_op_prefix("_native_batch_norm_forward"), "NativeBatchNormBackward");
    }

    #[test]
    fn gradients_are_found_by_index() {
        assert_eq!(used_gradient_indices("foo(grads[0], my_grads[1], grads[12])"), [0, 12]);
    }

    #[test]
    fn properties_replace_tensors() {
        let values = [("self".to_owned(), Ty::Tensor), ("other".to_owned(), Ty::Tensor)];
        let save = |formula: &str| {
            let (formula, saved) =
                saved_variables(formula.to_owned(), &values, &["self".to_owned()]).unwrap();
            (formula, saved.into_iter().map(|s| (s.name, s.expr)).collect::<Vec<_>>())
        };
        let pair = |name: &str, expr: &str| (name.to_owned(), expr.to_owned());
        assert_eq!(
            save("f(grad, other, self.scalar_type())"),
            (
                "f(grad, other, self_scalar_type)".to_owned(),
                vec![pair("self_scalar_type", "self.scalar_type()"), pair("other", "other")]
            )
        );
        assert_eq!(
            save("f(self.sym_size(-1), zeros_like(other), self)"),
            (
                "f(self_sym_argsize_minus_1, other_info.zeros(), self)".to_owned(),
                vec![
                    pair("self_sym_argsize_minus_1", "self.sym_size(-1)"),
                    pair("self", "self"),
                    pair("other_info", "other")
                ]
            )
        );
        let error = saved_variables("other.sym_strides()".into(), &values, &["self".into()]);
        assert!(error.is_err());
        assert!(saved_variables("self.size(0)".into(), &values, &["self".into()]).is_err());
        assert!(saved_variables("self.size()".into(), &values, &["self".into()]).is_ok());
    }
}
