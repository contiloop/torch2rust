// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_autograd_functions.py (missing: compiled autograd, Python bindings, the loop over lists of _foreach functions)
//   replaced tools/autograd/templates/Functions.cpp
//   replaced tools/autograd/templates/Functions.h

//! Writes the nodes of the backward graph: what each saves, and how it computes gradients.

use crate::rust::naming::{derived_variable, variable};
use crate::rust::translate::{Definitions, Form, Scope, Translator, Value};
use crate::rust::types::Ty;
use crate::rust::writer::Writer;
use crate::torchgen::api::autograd::{Derivative, DifferentiabilityInfo, SavedAttribute};
use crate::{Error, Result, bail, ensure};

/// Whether the attribute is a tensor or a list of them, which knows how to detect changes.
pub fn is_saved_variable(ty: &Ty) -> bool {
    ty.is_tensor_like()
}

/// Everything that the node saves, inputs first.
pub fn saved_attributes(
    info: &DifferentiabilityInfo,
) -> impl Iterator<Item = (&SavedAttribute, bool)> {
    let inputs = info.all_saved_inputs.iter().map(|a| (a, false));
    inputs.chain(info.all_saved_outputs.iter().map(|a| (a, true)))
}

/// The code for a length of an output, which the node does not save because it has the output itself.
pub fn length_of_output(attribute: &SavedAttribute) -> Option<String> {
    let (output, dim) = attribute.expr.strip_suffix(')')?.split_once(".sym_size(")?;
    Some(format!("{}.try_size({dim})?", variable(output)))
}

/// The names that a formula can use inside of `apply`.
fn scope(info: &DifferentiabilityInfo, derivative: &Derivative) -> Scope {
    let mut scope = Scope::default();
    for (attribute, is_output) in saved_attributes(info) {
        let name = variable(&attribute.name);
        if is_output && let Some(length) = length_of_output(attribute) {
            scope.insert(&attribute.name, Value::new(length, Ty::Int, Form::Owned));
            continue;
        }
        if is_output && attribute.ty == Ty::Int {
            // Sequence lengths returned by attention become available only after dispatch.
            let value = format!("*self.{name}.get().expect(\"saved integer output\")");
            scope.insert(&attribute.name, Value::new(value, Ty::Int, Form::Owned));
            continue;
        }
        let value = match &attribute.ty {
            Ty::Tensor => Value::new(name, Ty::Tensor, Form::Borrowed),
            ty if ty.is_tensor_like() => Value::new(name, ty.clone(), Form::Place),
            ty => Value::new(format!("self.{name}"), ty.clone(), Form::Place),
        };
        scope.insert(&attribute.name, value);
    }
    let undefined = Ty::Tensor.optional();
    scope.insert("grad", Value::new("grad", Ty::Tensor, Form::Borrowed));
    scope.insert("grads", Value::new("grads", undefined.clone().list(), Form::Place));
    for (i, name) in info.available_named_gradients.iter().enumerate() {
        scope.insert(name, Value::new(format!("grads[{i}]"), undefined.clone(), Form::Place));
    }
    if info.name.starts_with("_foreach_") {
        // The original evaluates these formulas in a loop, for each gradient that is defined.
        scope.insert("i", Value::new("i", Ty::Int, Form::Owned));
        scope.insert("grads[i]", Value::new("grad", Ty::Tensor, Form::Borrowed));
    }
    let mask = Ty::Array(Box::new(Ty::Bool), derivative.var_names.len());
    scope.insert("grad_input_mask", Value::new("grad_input_mask", mask, Form::Owned));
    let retain = "self.retain_variables.load(::std::sync::atomic::Ordering::Relaxed)";
    scope.insert("retain_variables", Value::new(retain, Ty::Bool, Form::Owned));
    scope
}

/// Translates one formula. The translator tells what the formula uses.
pub fn translate<'a>(
    definitions: &'a Definitions<'a>,
    info: &DifferentiabilityInfo,
    derivative: &Derivative,
) -> Result<(Value, Translator<'a>)> {
    let mut translator = Translator::new(definitions, scope(info, derivative));
    let value = translator
        .translate(&derivative.formula)
        .map_err(|e| Error::new(format!("in the derivative of {}: {e}", info.func.func.name)))?;
    Ok((value, translator))
}

/// Writes the structure of a node and its `apply`.
pub fn write_node(
    w: &mut Writer,
    definitions: &Definitions,
    info: &DifferentiabilityInfo,
) -> Result<()> {
    let op = info.op.as_deref().expect("a node has a name");
    let saved: Vec<_> = saved_attributes(info)
        .filter(|(attribute, is_output)| !(*is_output && length_of_output(attribute).is_some()))
        .collect();
    let (variables, values): (Vec<_>, Vec<_>) =
        saved.iter().partition(|(attribute, _)| is_saved_variable(&attribute.ty));
    let lists = info.args_with_derivatives.iter().filter(|(_, ty)| *ty == Ty::Tensor.list());

    w.line("");
    w.doc(format!("Computes the gradients of `{}`.", info.func.func));
    // View-copy nodes retain PyTorch's public name, including the _copy suffix.
    if op.ends_with("_copy") {
        w.line("#[allow(non_camel_case_types)]");
    }
    w.line(format!("pub struct {op} {{"));
    w.line("pub base: NodeBase,");
    if !variables.is_empty() {
        w.line(format!("pub saved: Mutex<{op}Saved>,"));
    }
    for (attribute, is_output) in &values {
        let ty = if *is_output && attribute.ty == Ty::Int {
            "::std::sync::OnceLock<i64>".to_owned()
        } else {
            attribute.ty.owned()?
        };
        w.line(format!("pub {}: {ty},", variable(&attribute.name)));
    }
    for (name, _) in lists.clone() {
        w.line(format!("pub {}: usize,", derived_variable(name, "size")));
    }
    if info.uses_retain_variables() {
        w.line("pub retain_variables: ::std::sync::atomic::AtomicBool,");
    }
    w.line("}");

    if !variables.is_empty() {
        w.line("");
        w.line("#[derive(Clone, Default)]");
        if op.ends_with("_copy") {
            // PyTorch exposes the _copy suffix in grad_fn names.
            w.line("#[allow(non_camel_case_types)]");
        }
        w.line(format!("pub struct {op}Saved {{"));
        for (attribute, _) in &variables {
            let ty = match &attribute.ty {
                Ty::Tensor => "SavedVariable",
                ty if *ty == Ty::Tensor.optional() => "SavedVariable",
                ty if *ty == Ty::Tensor.optional().list() || *ty == Ty::Tensor.list() => {
                    "SavedVariableList"
                }
                ty => bail!("{op} saves {}, but nodes cannot save {ty} yet", attribute.name),
            };
            w.line(format!("pub {}: {ty},", variable(&attribute.name)));
        }
        w.line("}");
    }

    w.line("");
    w.line(format!("impl Node for {op} {{"));
    w.line("fn base(&self) -> &NodeBase {");
    w.line("&self.base");
    w.line("}");
    w.line("");
    w.line("fn name(&self) -> &'static str {");
    w.line(format!("\"{op}\""));
    w.line("}");
    if !variables.is_empty() {
        w.line("");
        w.line("fn release_variables(&self) {");
        w.line("let mut saved = self.saved.lock();");
        w.line("let old = saved.clone();");
        for (attribute, _) in &variables {
            w.line(format!("saved.{}.reset_data();", variable(&attribute.name)));
        }
        w.line("drop(saved);");
        w.line("drop(old);");
        w.line("}");
    }
    if info.uses_retain_variables() {
        w.line("");
        w.line("fn will_release_variables(&self) {");
        w.line("self.retain_variables.store(false, ::std::sync::atomic::Ordering::Relaxed);");
        w.line("}");
    }
    w.line("");
    // Some in-place operators only raise the error specified in derivatives.yaml.
    let arg = if info.derivatives.iter().all(|d| d.formula.starts_with("not_implemented(")) {
        "_grads"
    } else {
        "grads"
    };
    w.line(format!("fn apply(self: Arc<Self>, {arg}: VariableList) -> Result<VariableList> {{"));
    write_apply(w, definitions, info, &variables)?;
    w.line("}");
    w.line("}");
    Ok(())
}

fn write_apply(
    w: &mut Writer,
    definitions: &Definitions,
    info: &DifferentiabilityInfo,
    variables: &[(&SavedAttribute, bool)],
) -> Result<()> {
    // Translate first, to know which parts are needed.
    let mut blocks = Vec::new();
    for derivative in &info.derivatives {
        let (value, translator) = translate(definitions, info, derivative)?;
        blocks.push((derivative, value, translator));
    }

    if !variables.is_empty() {
        if variables.iter().any(|(_, is_output)| *is_output) {
            // An output gets this node back as the function that computed it.
            w.line("let node: Arc<dyn Node> = self.clone();");
        }
        w.line("let saved = self.saved.lock().clone();");
        for (attribute, is_output) in variables {
            let name = variable(&attribute.name);
            let node = if *is_output { "Some(&node)" } else { "None" };
            // torchgen saves the inputs named real and imag because their names also
            // occur as functions. Unpacking still has to check their version counters.
            // The batch norm reserve names occur in not_implemented messages,
            // not in the double-backward arithmetic. Still check their versions.
            let binding = match (info.name.as_str(), name.as_str()) {
                ("complex", _)
                | ("batch_norm_backward", "reserve")
                | ("cudnn_batch_norm_backward", "reservespace") => "_",
                _ => &name,
            };
            w.line(format!("let {binding} = saved.{name}.unpack({node})?;"));
            if attribute.ty == Ty::Tensor.list() {
                w.line(format!("let {binding} = {binding}.into_iter().map(|v| v.ok_or_else(|| torch_error!(Runtime, \"expected a saved tensor list element\"))).collect::<Result<Vec<_>>>()?;"));
            }
        }
        w.line("drop(saved);");
    }
    w.line("let mut ranges = functions_manual::IndexRangeGenerator::default();");
    for (name, ty) in &info.args_with_derivatives {
        let size = match ty {
            ty if *ty == Ty::Tensor.list() => {
                format!("self.{}", derived_variable(name, "size"))
            }
            _ => "1".to_owned(),
        };
        w.line(format!("let {} = ranges.range({size});", derived_variable(name, "ix")));
    }
    let index = |name: &str| {
        info.args_with_derivatives
            .iter()
            .position(|(other, _)| other == name)
            .expect("a derivative belongs to an argument")
    };
    w.line("let needs_input_grad = [");
    for (name, _) in &info.args_with_derivatives {
        let range = derived_variable(name, "ix");
        w.line(format!("self.base.task_should_compute_output({range}),"));
    }
    w.line("];");
    w.line("let mut grad_inputs: VariableList = ::std::vec![None; ranges.size()];");

    let checks_grads = |derivative: &Derivative, translator: &Translator| {
        !translator.variables.contains("grad") && !derivative.formula.contains("not_implemented")
    };
    if blocks.iter().any(|(d, _, t)| d.var_names.len() == 1 && checks_grads(d, t)) {
        w.line("let any_grad_defined = grads.iter().any(Option::is_some);");
    }
    for (derivative, value, translator) in &blocks {
        let needs: Vec<String> = derivative
            .var_names
            .iter()
            .map(|name| format!("needs_input_grad[{}]", index(name)))
            .collect();
        let mut condition = needs.join(" || ");
        let is_single = needs.len() == 1;
        // An undefined gradient stands for zeros, so the results are undefined as well. The
        // original checks this in the functions that it calls, where nothing else does.
        let extra = if translator.variables.contains("grad") {
            Some("let Some(grad) = &grads[0]")
        } else if is_single && checks_grads(derivative, translator) {
            Some("any_grad_defined")
        } else {
            None
        };
        if let Some(extra) = extra {
            condition = if is_single { condition } else { format!("({condition})") };
            condition = format!("{condition} && {extra}");
        }
        w.line(format!("if {condition} {{"));
        for (attribute, _) in variables.iter().filter(|(a, _)| a.ty == Ty::Tensor) {
            if translator.variables.contains(&attribute.name) {
                ensure!(
                    !translator.optional_variables.contains(&attribute.name),
                    "{} is used inside and outside of wrap_opt_if",
                    attribute.name
                );
                let name = variable(&attribute.name);
                w.line(format!("let {name} = defined({name}.as_ref())?;"));
            }
        }
        if derivative.formula.contains("grad_input_mask") {
            w.line(format!("let grad_input_mask = [{}];", needs.join(", ")));
        }
        let copy = |ty: &Ty, name: &str, code: &str| {
            let function = match ty {
                Ty::Tensor => "functions_manual::copy_range",
                ty if *ty == Ty::Tensor.optional() => "functions_manual::copy_range",
                ty if *ty == Ty::Tensor.list() => "functions_manual::copy_range_list",
                other => bail!("the gradient of {name} is {other}"),
            };
            let range = derived_variable(name, "ix");
            Ok(format!("{function}(&mut grad_inputs, {range}, {code});"))
        };
        w.line(format!("let grad_result = {};", value.own()));
        match (derivative.var_names.as_slice(), &value.ty) {
            ([name], ty) => w.line(copy(ty, name, "grad_result")?),
            (names, Ty::Tuple(items)) if names.len() == items.len() => {
                for (i, ((name, ty), needs)) in names.iter().zip(items).zip(&needs).enumerate() {
                    w.line(format!("if {needs} {{"));
                    w.line(copy(ty, name, &format!("grad_result.{i}"))?);
                    w.line("}");
                }
            }
            (names, ty) => bail!("a formula for {names:?} returns {ty}"),
        }
        w.line("}");
    }
    w.line("Ok(grad_inputs)");
    Ok(())
}
