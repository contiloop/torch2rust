// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_autograd.py (missing: Python bindings, trace_type, variable factories, view functions, main)

//! Writes everything that the autograd crate generates.

use crate::rust::functions_manual::ManualFunction;
use crate::rust::naming::{self, variable};
use crate::rust::operator::Operator;
use crate::rust::translate::Definitions;
use crate::rust::writer::Writer;
use crate::tools::autograd::gen_autograd_functions::{translate, write_node};
use crate::tools::autograd::gen_inplace_or_view_type::{self, has_inplace_or_view_kernel};
use crate::tools::autograd::gen_trace_type::{
    MANUAL_AUTOGRAD_AND_TRACER, MANUAL_INPLACE_OR_VIEW, is_manual_autograd,
};
use crate::tools::autograd::gen_variable_type::{self, Plan};
use crate::torchgen::api::autograd::{
    DEFAULT_KEY, DifferentiabilityInfos, NativeFunctionWithDifferentiabilityInfo, is_foreach_func,
};
use crate::torchgen::api::cpp;
use crate::torchgen::model::OperatorName;
use crate::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Whether an autograd kernel is generated for the function.
///
/// Formulas for operators that consist of others (`CompositeImplicitAutograd`) are left out. The
/// dispatcher prefers the parts of such an operator unless a backend has a kernel for the whole.
/// In the original only nested tensors and MPS do, and every device if the operator is structured,
/// as `silu_backward` is. The original derives the formulas of `_foreach_*` from those for one tensor,
/// which record the graph here themselves.
fn has_autograd_kernel(function: &NativeFunctionWithDifferentiabilityInfo) -> bool {
    let f = function.func;
    let consists_of_others = is_foreach_func(f)
        || f.has_composite_implicit_autograd_kernel && f.structured_delegate.is_none();
    function.uses_derived_kernel()
        && !is_manual_autograd(&cpp::name(&f.func))
        && !consists_of_others
        && f.func.arguments.flat_all().any(|a| a.type_.is_tensor_like())
}

fn has_view_kernel(function: &NativeFunctionWithDifferentiabilityInfo) -> bool {
    let f = function.func;
    function.uses_derived_kernel()
        && !is_foreach_func(f)
        && !is_manual_autograd(&cpp::name(&f.func))
        && has_inplace_or_view_kernel(f)
        && f.func.arguments.flat_all().any(|a| a.type_.is_tensor_like())
}

/// Finds the parameters of the functions in `FunctionsManual.h` that get an undefined tensor from
/// some formula. In C++ they have the same type as the others. All formulas are searched, so
/// that a signature does not depend on the selection of operators.
pub fn find_undefined_arguments(
    definitions: &mut Definitions,
    infos: &DifferentiabilityInfos,
) -> Result<()> {
    let mut found = BTreeSet::new();
    for info in infos.values().flat_map(|by_key| by_key.values()) {
        for derivative in &info.derivatives {
            found.extend(translate(definitions, info, derivative)?.1.undefined_arguments);
        }
        for derivative in &info.forward_derivatives {
            if let Ok((_, translator)) = gen_variable_type::translate_forward(
                definitions,
                &info.func,
                &info.args_with_derivatives,
                derivative,
            ) {
                found.extend(translator.undefined_arguments);
            }
        }
    }
    for (function, parameter) in found {
        let parameter = &mut definitions.manual[function].parameters[parameter];
        parameter.ty = parameter.ty.clone().optional();
    }
    Ok(())
}

/// What the autograd code for an operator calls: other operators, and functions of
/// `FunctionsManual` by index.
#[derive(Default)]
struct Calls {
    operators: BTreeSet<OperatorName>,
    manual_functions: BTreeSet<usize>,
}

fn find_calls(
    definitions: &Definitions,
    function: &NativeFunctionWithDifferentiabilityInfo,
) -> Result<Calls> {
    let mut calls = Calls::default();
    // An `out` function never has a gradient.
    if !has_autograd_kernel(function) || function.func.func.is_out_fn() {
        return Ok(calls);
    }
    let plan = Plan::new(function, DEFAULT_KEY)?;
    let mut translators =
        vec![gen_variable_type::translate_expressions(definitions, function.func, &plan)?];
    if let Some(info) = plan.info {
        for derivative in &info.forward_derivatives {
            translators.push(
                gen_variable_type::translate_forward(
                    definitions,
                    function.func,
                    &plan.args_with_derivatives,
                    derivative,
                )?
                .1,
            );
        }
        for derivative in &info.derivatives {
            translators.push(translate(definitions, info, derivative)?.1);
        }
    }
    for translator in translators {
        calls.operators.extend(translator.operators);
        calls.manual_functions.extend(translator.manual_functions);
    }
    Ok(calls)
}

/// The operators that the autograd code for the function calls.
pub fn called_operators(
    definitions: &Definitions,
    function: &NativeFunctionWithDifferentiabilityInfo,
) -> Result<BTreeSet<OperatorName>> {
    Ok(find_calls(definitions, function)?.operators)
}

/// The functions of `functions_manual` that the autograd code for the functions calls.
pub fn called_manual_functions<'d, 'f>(
    definitions: &'d Definitions,
    functions: impl IntoIterator<Item = &'f NativeFunctionWithDifferentiabilityInfo<'f>>,
) -> Result<Vec<&'d ManualFunction>> {
    let mut called = BTreeSet::new();
    for function in functions {
        if !naming::takes_dimname(&function.func.func) {
            called.extend(find_calls(definitions, function)?.manual_functions);
        }
    }
    let mut result: Vec<&ManualFunction> = Vec::new();
    for index in called {
        let function = &definitions.manual[index];
        // `reverse_list` and `reverse_list_symint` are the same here.
        match result.iter().find(|other| other.rust_name == function.rust_name) {
            None => result.push(function),
            Some(other) => ensure!(
                other.signature("")? == function.signature("")?,
                "{} and {} have the same name in Rust",
                other.name,
                function.name
            ),
        }
    }
    Ok(result)
}

/// Writes the nodes, the kernels and their registration.
pub fn write(
    w: &mut Writer,
    definitions: &Definitions,
    operators: &[Operator],
    functions: &BTreeMap<&OperatorName, NativeFunctionWithDifferentiabilityInfo>,
) -> Result<()> {
    let of = |operator: &Operator| &functions[&operator.f.func.name];
    let supported: Vec<&Operator> = operators.iter().filter(|o| !o.is_unsupported()).collect();
    let with_autograd: Vec<&Operator> =
        supported.iter().filter(|o| has_autograd_kernel(of(o))).copied().collect();
    let with_view: Vec<&Operator> =
        supported.iter().filter(|o| has_view_kernel(of(o))).copied().collect();
    let mut plans = Vec::new();
    for operator in &with_autograd {
        plans.push((*operator, Plan::new(of(operator), DEFAULT_KEY)?));
    }

    w.doc("The nodes of the backward graph.");
    w.line("#[allow(clippy::redundant_closure_call, clippy::type_complexity)]");
    w.line("pub mod functions {");
    w.line("use super::*;");
    let mut nodes = BTreeSet::new();
    for info in plans.iter().filter(|(o, _)| !o.f.func.is_out_fn()).filter_map(|(_, p)| p.info) {
        if let Some(op) = &info.op
            && nodes.insert(op.clone())
        {
            write_node(w, definitions, info)?;
        }
    }
    w.line("}");

    w.line("");
    w.doc("The kernels that record the backward graph.");
    w.line("#[allow(non_snake_case, clippy::too_many_arguments, clippy::type_complexity)]");
    w.line("pub(crate) mod variable_type {");
    w.line("use super::*;");
    for (operator, plan) in &plans {
        gen_variable_type::write_kernel(w, definitions, operator, plan)?;
    }
    w.line("}");

    w.line("");
    w.doc("The kernels that count changes in place and record views.");
    w.line("#[allow(non_snake_case, clippy::too_many_arguments, clippy::type_complexity)]");
    w.line("mod inplace_or_view_type {");
    w.line("use super::*;");
    for operator in &with_view {
        gen_inplace_or_view_type::write_kernel(w, operator, of(operator))?;
    }
    w.line("}");

    write_registration(w, &supported, &with_autograd, &with_view);
    write_helpers(w);
    write_manual_signatures(
        w,
        &called_manual_functions(definitions, supported.iter().map(|o| of(o)))?,
    )
}

fn write_registration(
    w: &mut Writer,
    supported: &[&Operator],
    with_autograd: &[&Operator],
    with_view: &[&Operator],
) {
    let manual = |names: &[&str]| -> Vec<&str> {
        let is_listed = |o: &&&Operator| names.contains(&cpp::name(&o.f.func).as_str());
        supported.iter().filter(is_listed).map(|o| o.rust_name).collect()
    };
    let sets = [
        ("Autograd", "variable_type", with_autograd, manual(MANUAL_AUTOGRAD_AND_TRACER)),
        ("ADInplaceOrView", "inplace_or_view_type", with_view, manual(MANUAL_INPLACE_OR_VIEW)),
    ];
    for (key, _, _, manual) in &sets {
        w.line("");
        w.doc(format!("The kernels for `{key}` that are written by hand."));
        w.line("#[allow(non_snake_case)]");
        w.line(format!("pub struct Manual{key}Kernels {{"));
        for name in manual {
            w.line(format!("pub {name}: ops::{name}::KeyedKernel,"));
        }
        w.line("}");
    }
    w.line("");
    w.doc("Registers every kernel of autograd.");
    w.line(
        "pub fn register(autograd: ManualAutogradKernels, \
         inplace_or_view: ManualADInplaceOrViewKernels) {",
    );
    for ((key, module, generated, manual), set) in sets.iter().zip(["autograd", "inplace_or_view"])
    {
        for name in manual {
            w.line(format!(
                "ops::{name}::OP.register(DispatchKey::{key}, \
                 KernelFunction::Keyed({set}.{name}));"
            ));
        }
        for operator in *generated {
            w.line(format!(
                "ops::{0}::OP.register(DispatchKey::{key}, KernelFunction::Keyed({module}::{0}));",
                operator.rust_name
            ));
        }
    }
    w.line("}");
}

fn write_helpers(w: &mut Writer) {
    w.line("");
    w.doc("A tensor that a formula needs. Only an undefined gradient can be missing.");
    w.line("fn defined(tensor: Option<&Tensor>) -> Result<&Tensor> {");
    w.line("tensor.ok_or_else(|| torch_error!(Runtime, \"a formula needs an undefined tensor\"))");
    w.line("}");
    w.line("");
    w.doc("How a view comes into being, which decides whether it can be changed in place later.");
    w.line("fn creation_meta_in_mode(original: CreationMeta) -> CreationMeta {");
    w.line("if InferenceMode::is_enabled() {");
    w.line("CreationMeta::InferenceMode");
    w.line("} else if GradMode::is_enabled() {");
    w.line("original");
    w.line("} else {");
    w.line("CreationMeta::NoGradMode");
    w.line("}");
    w.line("}");
}

/// Lists the functions that the crate has to provide in its module `functions_manual`.
fn write_manual_signatures(w: &mut Writer, functions: &[&ManualFunction]) -> Result<()> {
    w.line("");
    w.doc("The functions that the formulas call, with their signatures.");
    w.line("#[allow(clippy::type_complexity)]");
    w.line("const _: () = {");
    for function in functions {
        w.line(format!(
            "let _: {} = functions_manual::{};",
            function.pointer_type()?,
            function.rust_name
        ));
    }
    w.line("};");
    Ok(())
}

/// The functions of `functions_manual` that the generated code calls, each returning an error. It
/// is where the work on that module starts.
pub fn write_manual_skeleton<'f>(
    w: &mut Writer,
    functions: impl IntoIterator<Item = &'f ManualFunction>,
) -> Result<()> {
    for function in functions {
        w.line("");
        let arguments: Result<Vec<String>> = function
            .parameters
            .iter()
            .map(|p| Ok(format!("_{}: {}", variable(&p.name), p.ty.parameter()?)))
            .collect();
        w.line("#[allow(clippy::too_many_arguments)]");
        let tail = format!(" -> Result<{}> {{", function.result.owned()?);
        w.call(&format!("pub fn {}", function.rust_name), &arguments?, &tail);
        w.line(format!(
            "Err(torch_error!(NotImplemented, \"{} is not implemented\"))",
            function.name
        ));
        w.line("}");
    }
    Ok(())
}
