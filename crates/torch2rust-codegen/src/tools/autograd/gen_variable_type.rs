// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_variable_type.py (missing: in-place _foreach functions, checks of TensorImpl and Storage in debug builds)
//   replaced tools/autograd/templates/VariableType.cpp
//   replaced tools/autograd/templates/VariableType.h

//! Writes the autograd kernel of each operator. It creates the node of the backward graph, saves
//! what the node needs, calls the kernel below autograd and connects the result with the node.

use crate::rust::naming::{derived_variable, variable};
use crate::rust::operator::Operator;
use crate::rust::translate::{Definitions, Form, Scope, Translator, Value};
use crate::rust::types::Ty;
use crate::rust::writer::Writer;
use crate::tools::autograd::gen_autograd_functions::{
    is_saved_variable, length_of_output, saved_attributes,
};
use crate::tools::autograd::gen_inplace_or_view_type::{
    get_view_info, modifies_arguments, return_handles,
};
use crate::torchgen::api::autograd::*;
use crate::torchgen::api::cpp;
use crate::torchgen::model::{NativeFunction, SchemaKind};
use crate::{Error, Result, ensure};

/// Operators whose result has no gradient, although it is a tensor.
const DONT_REQUIRE_DERIVATIVE: &[&str] = &[
    "__and__",
    "__iand__",
    "__ilshift__",
    "__ior__",
    "__irshift__",
    "__ixor__",
    "__lshift__",
    "__or__",
    "__rshift__",
    "__xor__",
    "_coalesced_",
    "_nested_tensor_size",
    "_nested_tensor_storage_offsets",
    "_nested_tensor_strides",
    "_sobol_engine_draw",
    "_sobol_engine_ff",
    "_sobol_engine_initialize_state_",
    "_sobol_engine_scramble_",
    "allclose",
    "argmax",
    "argmin",
    "argsort",
    "bucketize",
    "empty_like",
    "full_like",
    "isin",
    "isinf",
    "isnan",
    "isneginf",
    "isposinf",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "new_empty",
    "new_empty_strided",
    "new_full",
    "new_ones",
    "new_zeros",
    "ones_like",
    "quantize_per_channel",
    "quantize_per_tensor",
    "rand_like",
    "randn_like",
    "record_stream",
    "searchsorted",
    "signbit",
    "zeros_like",
];

/// Operators whose gradient is right for complex numbers.
const GRADIENT_IMPLEMENTED_FOR_COMPLEX: &[&str] = &[
    "__radd__",
    "__rmul__",
    "_coalesce",
    "_conj",
    "_conj_physical",
    "_fft_c2c",
    "_fft_r2c",
    "_linalg_det",
    "_linalg_eigh",
    "_linalg_slogdet",
    "_linalg_solve_ex",
    "_linalg_svd",
    "_neg_view",
    "_reshape_alias",
    "_reshape_copy",
    "_sparse_addmm",
    "_sparse_coo_tensor_with_dims_and_tensors",
    "_sparse_sparse_matmul",
    "_to_copy",
    "_to_dense",
    "_unsafe_index",
    "_unsafe_index_put",
    "_unsafe_masked_index",
    "_unsafe_masked_index_put_accumulate",
    "_unsafe_view",
    "acos",
    "acosh",
    "add",
    "addbmm",
    "addcdiv",
    "addcmul",
    "addmm",
    "addmv",
    "addr",
    "alias",
    "alias_copy",
    "as_strided",
    "as_strided_copy",
    "as_strided_scatter",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "baddbmm",
    "block_diag",
    "bmm",
    "cat",
    "channel_shuffle",
    "cholesky",
    "cholesky_inverse",
    "cholesky_solve",
    "chunk",
    "clone",
    "coalesce",
    "col2im",
    "complex",
    "conj_physical_",
    "constant_pad_nd",
    "cos",
    "cosh",
    "cumprod",
    "cumsum",
    "cumulative_trapezoid",
    "diag",
    "diag_embed",
    "diagonal",
    "diagonal_backward",
    "diagonal_copy",
    "diagonal_scatter",
    "div",
    "dot",
    "eig",
    "eq_",
    "exp",
    "exp2",
    "expand",
    "expand_copy",
    "expm1",
    "fill",
    "fill_",
    "flip",
    "fliplr",
    "flipud",
    "gather",
    "im2col",
    "index",
    "index_add",
    "index_add_",
    "index_copy",
    "index_fill",
    "index_put",
    "index_select",
    "inverse",
    "ldexp",
    "lerp",
    "linalg_cholesky",
    "linalg_cholesky_ex",
    "linalg_cross",
    "linalg_eig",
    "linalg_householder_product",
    "linalg_inv",
    "linalg_inv_ex",
    "linalg_lstsq",
    "linalg_lu",
    "linalg_lu_factor_ex",
    "linalg_lu_solve",
    "linalg_matrix_exp",
    "linalg_pinv",
    "linalg_qr",
    "linalg_solve",
    "linalg_solve_triangular",
    "linalg_vector_norm",
    "linear",
    "log",
    "log10",
    "log1p",
    "log2",
    "logaddexp",
    "logcumsumexp",
    "logsumexp",
    "lu",
    "lu_solve",
    "lu_unpack",
    "masked_fill",
    "masked_scatter",
    "masked_scatter_backward",
    "masked_select",
    "matrix_exp",
    "mean",
    "mm",
    "mul",
    "mv",
    "nanmean",
    "nansum",
    "narrow_copy",
    "ne_",
    "neg",
    "nonzero",
    "ormqr",
    "outer",
    "permute",
    "permute_copy",
    "pixel_shuffle",
    "pixel_unshuffle",
    "polar",
    "pow",
    "prod",
    "put",
    "put_",
    "reciprocal",
    "reflection_pad1d",
    "reflection_pad1d_backward",
    "reflection_pad2d",
    "reflection_pad2d_backward",
    "reflection_pad3d",
    "reflection_pad3d_backward",
    "renorm",
    "repeat",
    "replication_pad1d",
    "replication_pad1d_backward",
    "replication_pad2d",
    "replication_pad2d_backward",
    "replication_pad3d",
    "replication_pad3d_backward",
    "reshape",
    "reshape_as",
    "resize",
    "resize_as",
    "roll",
    "rot90",
    "rsqrt",
    "rsub",
    "scatter",
    "scatter_add",
    "select",
    "select_backward",
    "sgn",
    "sigmoid",
    "sigmoid_backward",
    "sin",
    "sinc",
    "sinh",
    "slice",
    "slice_backward",
    "solve",
    "sparse_mask",
    "sparse_sampled_addmm",
    "split",
    "split_with_sizes",
    "split_with_sizes_backward",
    "sqrt",
    "squeeze",
    "squeeze_copy",
    "stack",
    "std_mean",
    "sub",
    "sum",
    "t",
    "t_copy",
    "take",
    "tan",
    "tanh",
    "tanh_backward",
    "to_sparse",
    "trace",
    "transpose",
    "transpose_copy",
    "trapezoid",
    "triangular_solve",
    "tril",
    "triu",
    "unbind",
    "unbind_copy",
    "unfold",
    "unfold_backward",
    "unfold_copy",
    "unsafe_split",
    "unsqueeze",
    "unsqueeze_copy",
    "values",
    "var_mean",
    "vdot",
    "view",
    "view_as",
    "view_as_complex",
    "view_copy",
    "where",
    "zero_",
];

/// A saved attribute and when it is needed.
#[derive(Debug, Clone, PartialEq)]
pub struct Save<'a> {
    pub attribute: &'a SavedAttribute,
    pub is_output: bool,
    /// The attribute is saved if any of these inputs needs a gradient, or always if there are
    /// none.
    pub guard: Vec<usize>,
}

/// What the autograd kernel of an operator does.
#[derive(Debug, Clone)]
pub struct Plan<'a> {
    pub info: Option<&'a DifferentiabilityInfo>,
    /// Whether the kernel looks at gradients at all.
    pub requires_derivative: bool,
    pub differentiable_inputs: Vec<(String, Ty)>,
    pub args_with_derivatives: Vec<(String, Ty)>,
    pub differentiable_outputs: Vec<DifferentiableOutput>,
    pub saves: Vec<Save<'a>>,
    /// The arguments that must not require a gradient, because there is no formula for them.
    pub check_no_requires_grad: Vec<String>,
    /// The outputs that must not be complex if they require a gradient, because the formula is
    /// known to be right only for real numbers. The original checks new tensors only.
    pub check_complex: Vec<DifferentiableOutput>,
}

impl<'a> Plan<'a> {
    pub fn new(
        function: &NativeFunctionWithDifferentiabilityInfo<'a>,
        key: &str,
    ) -> Result<Plan<'a>> {
        let f = function.func;
        let info = function.info_for(key);
        let base_name = f.root_name();
        let name = cpp::name(&f.func);
        let differentiable_inputs: Vec<(String, Ty)> = f
            .func
            .arguments
            .flat_non_out()
            .map(|a| (a.name.clone(), Ty::from_schema(&a.type_)))
            .filter(|(name, ty)| is_differentiable(name, ty, info))
            .collect();
        let with_derivatives = info.filter(|info| info.has_derivatives());
        let args_with_derivatives: Vec<(String, Ty)> = match with_derivatives {
            None => differentiable_inputs.clone(),
            Some(info) => {
                let has_formula =
                    |name: &String| info.derivatives.iter().any(|d| d.var_names.contains(name));
                let found: Vec<_> = differentiable_inputs
                    .iter()
                    .filter(|(name, _)| has_formula(name))
                    .cloned()
                    .collect();
                ensure!(
                    found.len() == info.args_with_derivatives.len(),
                    "{} lacks arguments for the derivatives of {}",
                    f.func.name,
                    info.name
                );
                found
            }
        };
        let differentiable_outputs = function.differentiable_outputs(key)?;
        let is_undifferentiable = DONT_REQUIRE_DERIVATIVE.contains(&base_name)
            || DONT_REQUIRE_DERIVATIVE.contains(&name.as_str());
        let requires_derivative = !is_undifferentiable
            && !differentiable_inputs.is_empty()
            && !differentiable_outputs.is_empty();
        ensure!(
            with_derivatives.is_none() || requires_derivative || f.func.returns.is_empty(),
            "{} has a formula, but no gradient",
            f.func.name
        );

        let checks_complex = requires_derivative
            && !modifies_arguments(f)
            && !GRADIENT_IMPLEMENTED_FOR_COMPLEX.contains(&base_name);
        let mut check_complex = differentiable_outputs.clone();
        check_complex.retain(|output| checks_complex && output.ty == Ty::Tensor);

        let is_out = f.func.kind() == SchemaKind::Out;
        let mut saves = Vec::new();
        let mut check_no_requires_grad = Vec::new();
        if requires_derivative && !is_out {
            for (attribute, is_output) in with_derivatives.iter().flat_map(|i| saved_attributes(i))
            {
                let guard = match with_derivatives {
                    Some(info) if !is_output => guard_for(info, attribute, &args_with_derivatives)?,
                    _ => Vec::new(),
                };
                saves.push(Save { attribute, is_output, guard });
            }
            saves.sort_by(|a, b| {
                (a.is_output, &a.attribute.name).cmp(&(b.is_output, &b.attribute.name))
            });
            for (name, _) in &differentiable_inputs {
                let is_known = args_with_derivatives.iter().any(|(other, _)| other == name)
                    // Formulas for double backward often take the output without a formula for it.
                    || name == "output";
                if !is_known {
                    check_no_requires_grad.push(name.clone());
                }
            }
        }
        Ok(Plan {
            info,
            requires_derivative,
            differentiable_inputs,
            args_with_derivatives,
            differentiable_outputs,
            saves,
            check_no_requires_grad,
            check_complex,
        })
    }

    /// The name of the node, if there is a formula.
    pub fn node(&self) -> Option<&'a str> {
        self.info?.op.as_deref()
    }
}

/// Finds the inputs whose gradient needs a saved tensor. The original leaves out this test where
/// it does not pay or is hard to do.
fn guard_for(
    info: &DifferentiabilityInfo,
    attribute: &SavedAttribute,
    args_with_derivatives: &[(String, Ty)],
) -> Result<Vec<usize>> {
    let has_list = args_with_derivatives.iter().any(|(_, ty)| *ty == Ty::Tensor.list());
    if has_list
        || info.name.contains("backward")
        || args_with_derivatives.len() <= 1
        || attribute.ty != Ty::Tensor
    {
        return Ok(Vec::new());
    }
    let mut used_in = info.derivatives.iter().filter(|d| d.saved_inputs.contains(attribute));
    let (Some(derivative), None) = (used_in.next(), used_in.next()) else {
        return Ok(Vec::new());
    };
    if let [name] = derivative.var_names.as_slice() {
        let index = args_with_derivatives.iter().position(|(other, _)| other == name);
        return Ok(index.into_iter().collect());
    }
    let Some(start) = derivative.formula.find(&format!("wrap_opt_if({}", attribute.name)) else {
        return Ok(Vec::new());
    };
    let call = &derivative.formula[start..];
    let condition = call.split_once(')').map_or(call, |(call, _)| call);
    condition
        .split("grad_input_mask[")
        .skip(1)
        .map(|rest| {
            let index = rest.split_once(']').and_then(|(index, _)| index.parse().ok());
            index.ok_or_else(|| Error::new(format!("illegal condition in {}", derivative.formula)))
        })
        .collect()
}

/// An iterator over tensor arguments, some of which may be missing.
fn tensors(arguments: &[(String, Ty)]) -> String {
    let mut single = Vec::new();
    let mut lists = Vec::new();
    for (name, ty) in arguments {
        let name = variable(name);
        match ty {
            Ty::Tensor => single.push(format!("Some({name})")),
            Ty::Optional(_) => single.push(name),
            Ty::List(elem) if **elem == Ty::Tensor => {
                lists.push(format!("{name}.iter().map(Some)"));
            }
            _ => lists.push(format!("{name}.iter().map(Option::as_ref)")),
        }
    }
    let mut parts = Vec::new();
    if !single.is_empty() || lists.is_empty() {
        parts.push(format!("[{}]", single.join(", ")));
        if !lists.is_empty() {
            parts[0].push_str(".into_iter()");
        }
    }
    parts.extend(lists);
    let chained: Vec<String> = parts[1..].iter().map(|part| format!(".chain({part})")).collect();
    format!("{}{}", parts[0], chained.concat())
}

/// The names that expressions for saved attributes and conditions can use.
fn scope(f: &NativeFunction) -> Scope {
    let mut scope = Scope::default();
    for a in f.func.schema_order_arguments() {
        let ty = Ty::from_schema(&a.type_);
        scope.insert(&a.name, Value::new(variable(&a.name), ty, Form::Borrowed));
    }
    scope
}

/// Translates everything that the kernel evaluates beside the formulas, for the sake of what it
/// calls.
pub fn translate_expressions<'d>(
    definitions: &'d Definitions<'d>,
    f: &NativeFunction,
    plan: &Plan,
) -> Result<Translator<'d>> {
    let mut translator = Translator::new(definitions, scope(f));
    for save in plan.saves.iter().filter(|save| !save.is_output) {
        translator.translate(&save.attribute.expr)?;
    }
    if f.func.name.name.inplace && plan.saves.iter().any(|save| changes_first(f, save)) {
        translator.translate(CLONE_SELF)?;
    }
    for condition in plan.info.iter().flat_map(|i| &i.output_differentiability_conditions).flatten()
    {
        translator.translate_condition(condition)?;
    }
    Ok(translator)
}

/// Whether the attribute is the value that an in-place operator is about to change.
fn changes_first(f: &NativeFunction, save: &Save) -> bool {
    f.func.name.name.inplace
        && !save.is_output
        && is_saved_variable(&save.attribute.ty)
        && save.attribute.expr == "self"
}

const CLONE_SELF: &str = "self.clone()";

/// Writes the kernel for the operator.
pub fn write_kernel(
    w: &mut Writer,
    definitions: &Definitions,
    operator: &Operator,
    plan: &Plan,
) -> Result<()> {
    let f = operator.f;
    let kind = f.func.kind();
    let is_inplace = kind == SchemaKind::Inplace;
    let name = cpp::name(&f.func);
    let base_name = f.root_name();
    let mut declarations = vec!["keys: DispatchKeySet".to_owned()];
    declarations.extend(operator.declarations()?);
    w.line("");
    w.doc(format!("`{}`", f.func));
    let tail = format!(" -> Result<{}> {{", operator.result.owned()?);
    w.call(&format!("pub fn {}", operator.rust_name), &declarations, &tail);

    let has_node = plan.requires_derivative && kind != SchemaKind::Out;
    if plan.requires_derivative && !has_node {
        let outputs: Vec<(String, Ty)> =
            plan.differentiable_outputs.iter().map(|o| (o.name.clone(), o.ty.clone())).collect();
        w.line(format!(
            "if compute_requires_grad({}) || compute_requires_grad({}) {{",
            tensors(&plan.differentiable_inputs),
            tensors(&outputs)
        ));
        w.line(format!("throw_error_out_requires_grad(\"{base_name}\")?;"));
        w.line("}");
    }
    // NaiveConvolutionTranspose2d resizes a contiguous 3D input to 4D
    // during dispatch. PyTorch saves a handle that sees this change, while
    // SavedVariable snapshots the metadata. Capture the final shape here,
    // including when only the weight requires a gradient.
    let save_after_dispatch = operator.rust_name == "slow_conv_transpose2d";
    if has_node && !save_after_dispatch {
        write_node_creation(w, definitions, operator, plan)?;
    }

    let forward = plan.info.map_or(&[][..], |info| info.forward_derivatives.as_slice());
    if plan.requires_derivative {
        let relevant: Vec<_> = plan
            .differentiable_inputs
            .iter()
            .filter(|(input, _)| {
                kind == SchemaKind::Out
                    || forward.is_empty()
                    || forward.iter().any(|d| {
                        d.required_inputs_fw_grad.is_empty()
                            || d.required_inputs_fw_grad.contains(input)
                    })
            })
            .cloned()
            .collect();
        let mut condition = format!("forward_ad::any({})", tensors(&relevant));
        if let Some([extra]) =
            plan.info.and_then(|info| info.output_differentiability_conditions.as_deref())
        {
            let mut translator = Translator::new(definitions, scope(f));
            condition = format!("{condition} && {}", translator.translate_condition(extra)?);
        }
        w.line(format!("let has_forward = {condition};"));
        if kind == SchemaKind::Out || forward.is_empty() {
            w.line(format!("if has_forward {{ forward_ad::unsupported(\"{name}\")?; }}"));
        } else if is_inplace
            && forward.iter().any(|d| {
                d.required_inputs_primal.contains("self") || d.formula.contains("original_self_p")
            })
        {
            w.line("let saved_primal = if has_forward { let _guard = forward_ad::disable(); Some(ops::clone::call(self_, None)?) } else { None };");
        }
    }
    let mut arguments = vec!["keys & AFTER_AUTOGRAD_KEYSET".to_owned()];
    arguments.extend(operator.arguments());
    let redispatch = format!("ops::{}::redispatch", operator.rust_name);
    // Views and changes in place still have to pass through `ADInplaceOrView`.
    let guard = if get_view_info(f).is_some() || modifies_arguments(f) {
        "let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET);"
    } else {
        "let _guard = \
         ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);"
    };
    let results: Vec<String> = cpp::return_names(f).iter().map(|name| variable(name)).collect();
    if operator.may_return_temporary() {
        w.line(guard);
        w.call(&redispatch, &arguments, "");
        w.line("}");
        return Ok(());
    }
    if modifies_arguments(f) || results.is_empty() {
        w.line("{");
        w.line(guard);
        w.call(&redispatch, &arguments, "?;");
        w.line("}");
    } else {
        let pattern = match results.as_slice() {
            [only] => only.clone(),
            results => format!("({})", results.join(", ")),
        };
        w.line(format!("let {pattern} = {{"));
        w.line(guard);
        w.call(&redispatch, &arguments, "?");
        w.line("};");
    }

    if has_node {
        if save_after_dispatch {
            write_node_creation(w, definitions, operator, plan)?;
        }
        // Publish scalar outputs before attaching the node to any tensor.
        for save in plan.saves.iter().filter(|s| {
            s.is_output && s.attribute.ty == Ty::Int && length_of_output(s.attribute).is_none()
        }) {
            let field = variable(&save.attribute.name);
            let result = variable(&save.attribute.expr);
            ensure!(results.contains(&result), "unknown integer result {result} of {name}");
            w.line("if let Some(grad_fn) = &grad_fn {");
            w.line(format!("grad_fn.{field}.set({result}).expect(\"integer output saved once\");"));
            w.line("}");
        }
        // Arguments are references already, and results are not.
        let reference = if is_inplace { "" } else { "&" };
        // The optional workspace is not one of the differentiable outputs.
        let is_optional =
            base_name != "mkldnn_rnn_layer" && operator.result.contains(&Ty::Tensor.optional());
        let optional_output = |name: &str| match &operator.result {
            Ty::Tuple(types) => {
                results.iter().zip(types).any(|(n, t)| n == name && *t == Ty::Tensor.optional())
            }
            _ => is_optional,
        };
        let flattened: Vec<String> = plan
            .differentiable_outputs
            .iter()
            .map(|output| {
                let name = variable(&output.name);
                match &output.ty {
                    Ty::Tensor if optional_output(&name) => format!("[{name}.as_ref()]"),
                    Ty::Tensor => format!("[Some({reference}{name})]"),
                    _ => format!("{name}.iter().map(Some)"),
                }
            })
            .collect();
        let outputs = match flattened.as_slice() {
            [only] => only.clone(),
            [first, rest @ ..] => {
                let rest: Vec<String> = rest.iter().map(|o| format!(".chain({o})")).collect();
                format!("{first}.into_iter(){}", rest.concat())
            }
            [] => unreachable!("a derivative needs an output"),
        };
        let history = if modifies_arguments(f) && get_view_info(f).is_none() {
            "rebase_history"
        } else {
            "set_history"
        };
        // An operator without a formula may have results that cannot have a gradient.
        let outputs = match plan.node() {
            Some(_) => outputs,
            // PyTorch attempts to attach history to the integer auxiliaries of
            // this inference-only operator, and rejects a differentiable input.
            None if operator.rust_name == "_embedding_bag_forward_only" => outputs,
            None => format!("only_differentiable({outputs})"),
        };
        w.line("if let Some(grad_fn) = &grad_fn {");
        w.line("let node: Arc<dyn Node> = grad_fn.clone();");
        w.line(format!("{history}({outputs}, &node)?;"));
        w.line("}");
        // PyTorch registers autogradNotImplementedFallback for this MPS operator
        // instead of the planned VariableType wrapper. The fallback attaches
        // NotImplemented to complex outputs and defers the error to backward.
        let boxed_fallback = plan.info.is_none() && base_name == "_copy_from_and_resize";
        for output in plan.check_complex.iter().filter(|_| !boxed_fallback) {
            let name = variable(&output.name);
            if optional_output(&name) {
                w.line(format!("if let Some({name}) = &{name} {{"));
                w.line(format!("throw_error_for_complex_autograd({name}, \"{base_name}\")?;"));
                w.line("}");
            } else {
                w.line(format!("throw_error_for_complex_autograd(&{name}, \"{base_name}\")?;"));
            }
        }
        if !forward.is_empty() {
            w.line("if has_forward {");
            w.line("let _guard = forward_ad::disable();");
            if is_inplace
                && forward.iter().any(|d| {
                    d.required_inputs_primal.contains("self")
                        || d.formula.contains("original_self_p")
                })
            {
                w.line("let original_self = defined(saved_primal.as_ref())?;");
            }
            for d in forward {
                let (value, translator) =
                    translate_forward(definitions, f, &plan.args_with_derivatives, d)?;
                let [out, more @ ..] = d.var_names.as_slice() else {
                    return Err(Error::new(format!("no forward output for {name}")));
                };
                ensure!(
                    more.is_empty() || !(is_inplace || is_optional),
                    "unsupported forward outputs for {name}"
                );
                let output = if is_inplace { "self_".to_owned() } else { variable(out) };
                let target = if is_inplace { output.clone() } else { format!("&{output}") };
                let optional = is_optional && !is_inplace;
                let mut conditions = Vec::new();
                if optional {
                    conditions.push(format!("let Some({output}) = &{output}"));
                }
                if forward.len() > 1 {
                    let inputs: Vec<_> = plan
                        .differentiable_inputs
                        .iter()
                        .filter(|(input, _)| d.required_inputs_fw_grad.contains(input))
                        .cloned()
                        .collect();
                    conditions.push(format!("forward_ad::any_defined({})", tensors(&inputs)));
                }
                if conditions.is_empty() {
                    w.line("{");
                } else {
                    w.line(format!("if {} {{", conditions.join(" && ")));
                }
                for (input, ty) in &plan.args_with_derivatives {
                    let t = format!("{input}_t");
                    if !translator.variables.contains(&t) {
                        continue;
                    }
                    let arg = variable(input);
                    let expr = match ty {
                        Ty::Tensor => format!("forward_ad::tangent_or_zero({arg})?"),
                        Ty::Optional(_) => {
                            format!("{arg}.map(forward_ad::tangent_or_zero).transpose()?")
                        }
                        Ty::List(_) => format!(
                            "{arg}.iter().map(forward_ad::tangent_or_zero).collect::<Result<Vec<_>>>()?"
                        ),
                        _ => {
                            return Err(Error::new(format!("unsupported tangent {ty} for {name}")));
                        }
                    };
                    w.line(format!("let {t} = {expr};"));
                }
                if translator.variables.contains("original_self_t") {
                    w.line("let original_self_t = ops::clone::call(&self_t, None)?;");
                }
                if base_name == "nll_loss2d_forward" {
                    w.line(format!(
                        "let tangent = functions_manual::nll_loss2d_jvp(self_t, weight, reduction, |self_t, weight| Ok({}))?;",
                        value.own()
                    ));
                } else {
                    w.line(format!("let tangent = {};", value.own()));
                }
                if !more.is_empty() {
                    let parts: Vec<String> = (0..=more.len()).map(|i| format!("t{i}")).collect();
                    w.line(format!("let ({}) = tangent;", parts.join(", ")));
                    let Ty::Tuple(types) = &value.ty else {
                        return Err(Error::new(format!("{} for several outputs", value.ty)));
                    };
                    for ((out, part), ty) in d.var_names.iter().zip(parts).zip(types) {
                        let out = variable(out);
                        w.line(if *ty == Ty::Tensor {
                            format!("forward_ad::set(&{out}, {part}, false)?;")
                        } else {
                            format!("if let Some({part}) = {part} {{ forward_ad::set(&{out}, {part}, false)?; }}")
                        });
                    }
                } else if value.ty == Ty::Tensor.list() {
                    w.line(format!("forward_ad::set_list(&{output}, tangent)?;"));
                } else {
                    let target = if optional { &output } else { &target };
                    if value.ty == Ty::Tensor.optional() {
                        w.line("if let Some(tangent) = tangent {");
                    }
                    w.line(format!("forward_ad::set({target}, tangent, {is_inplace})?;"));
                    if value.ty == Ty::Tensor.optional() {
                        if is_inplace {
                            w.line("} else {");
                            w.line(r#"return Err(torch_error!(Runtime, "Expected a proper Tensor but got None (or an undefined Tensor in C++) for argument #1 'src'"));"#);
                        }
                        w.line("}");
                    }
                }
                w.line("}");
            }
            w.line("}");
        }
        let saved: Vec<&Save> = plan
            .saves
            .iter()
            .filter(|save| save.is_output && is_saved_variable(&save.attribute.ty))
            .collect();
        if !saved.is_empty() {
            w.line("if let Some(grad_fn) = &grad_fn {");
            for save in saved {
                let field = variable(&save.attribute.name);
                if is_inplace {
                    ensure!(field == "result", "{name} saves {field}, but changes self");
                    w.line("let output_saved = SavedVariable::new_inplace_output(self_)?;");
                } else if base_name == "mkldnn_rnn_layer" && field == "result3" {
                    w.line("let output_saved = SavedVariable::new(result3.as_ref(), true)?;");
                } else {
                    w.line(format!(
                        "let output_saved = SavedVariable::new(Some(&{field}), true)?;"
                    ));
                }
                w.line(format!("grad_fn.saved.lock().{field} = output_saved;"));
            }
            w.line("}");
        }
    }

    w.line(if modifies_arguments(f) {
        return_handles(&results)
    } else if let [only] = results.as_slice() {
        format!("Ok({only})")
    } else {
        format!("Ok(({}))", results.join(", "))
    });
    w.line("}");
    Ok(())
}

/// Decides whether a gradient is needed, checks the arguments and creates the node.
fn write_node_creation(
    w: &mut Writer,
    definitions: &Definitions,
    operator: &Operator,
    plan: &Plan,
) -> Result<()> {
    let f = operator.f;
    let is_inplace = f.func.kind() == SchemaKind::Inplace;
    let name = cpp::name(&f.func);
    let mut condition = format!("compute_requires_grad({})", tensors(&plan.args_with_derivatives));
    if let Some([extra]) =
        plan.info.and_then(|info| info.output_differentiability_conditions.as_deref())
    {
        let mut translator = Translator::new(definitions, scope(f));
        condition = format!("{condition} && {}", translator.translate_condition(extra)?);
    }
    w.line(format!("let any_requires_grad = {condition};"));
    if is_inplace {
        for output in &plan.differentiable_outputs {
            w.line(format!("check_inplace({}, any_requires_grad)?;", variable(&output.name)));
        }
    }
    for argument in &plan.check_no_requires_grad {
        let ty = plan.differentiable_inputs.iter().find(|(name, _)| name == argument).cloned();
        w.line(format!(
            "check_no_requires_grad({}, \"{argument}\", \"{name}\")?;",
            tensors(ty.as_slice())
        ));
    }

    w.line("let grad_fn = if any_requires_grad {");
    let edges = tensors(&plan.args_with_derivatives);
    let Some(op) = plan.node() else {
        // basic_ops.h gives Error (including NotImplemented) highest priority,
        // without advancing the ordinary sequence counter.
        w.line(format!(
            "let base = NodeBase::with_sequence_nr(u64::MAX, collect_next_edges({edges})?);"
        ));
        w.line(format!("Some(Arc::new(NotImplemented::new(base, \"{name}\")))"));
        w.line("} else {");
        w.line("None");
        w.line("};");
        return Ok(());
    };
    w.line(format!("let base = NodeBase::new(collect_next_edges({edges})?);"));
    let mut fields = vec!["base".to_owned()];
    let variables: Vec<&Save> =
        plan.saves.iter().filter(|save| is_saved_variable(&save.attribute.ty)).collect();
    if !variables.is_empty() {
        if let Some(save) = variables.iter().find(|save| changes_first(f, save)) {
            // The value of `self` is needed, but about to change.
            let clone = format!(
                "Some({})",
                Translator::new(definitions, scope(f)).translate(CLONE_SELF)?.code
            );
            let clone = if save.guard.is_empty() {
                clone
            } else {
                format!("if {} {{ {clone} }} else {{ None }}", guard(&save.guard))
            };
            w.line(format!("let original_self = {clone};"));
        }
        w.line(format!("let saved = functions::{op}Saved {{"));
        for save in &variables {
            let field = variable(&save.attribute.name);
            if save.is_output {
                w.line(format!("{field}: SavedVariable::default(),"));
                continue;
            }
            let ty = &save.attribute.ty;
            let source = variable(&save.attribute.expr);
            let value = if changes_first(f, save) {
                "SavedVariable::new(original_self.as_ref(), false)?".to_owned()
            } else if *ty == Ty::Tensor {
                format!("SavedVariable::new(Some({source}), false)?")
            } else if *ty == Ty::Tensor.optional() {
                format!("SavedVariable::new({source}, false)?")
            } else {
                format!("SavedVariableList::new({}, false)?", tensors(&[(source, ty.clone())]))
            };
            if save.guard.is_empty() || changes_first(f, save) {
                w.line(format!("{field}: {value},"));
            } else {
                w.line(format!("{field}: if {} {{", guard(&save.guard)));
                w.line(value);
                w.line("} else {");
                w.line("SavedVariable::default()");
                w.line("},");
            }
        }
        w.line("};");
        fields.push("saved: Mutex::new(saved)".to_owned());
    }
    for save in plan.saves.iter().filter(|save| !is_saved_variable(&save.attribute.ty)) {
        let SavedAttribute { name: field, ty, expr } = save.attribute;
        if save.is_output && length_of_output(save.attribute).is_some() {
            continue;
        }
        if save.is_output && *ty == Ty::Int {
            fields.push(format!("{}: ::std::sync::OnceLock::new()", variable(field)));
            continue;
        }
        ensure!(!save.is_output, "{op} saves the result {field}, which is no tensor");
        let mut translator = Translator::new(definitions, scope(f));
        let value = translator.translate(expr)?;
        let value = if *ty == Ty::TypeAndSize {
            format!("TypeAndSize::new({})", value.borrow())
        } else {
            translator.owned(&value, ty)?
        };
        let field = variable(field);
        fields.push(if value == field { field } else { format!("{field}: {value}") });
    }
    for (name, _) in plan.args_with_derivatives.iter().filter(|(_, ty)| *ty == Ty::Tensor.list()) {
        fields.push(format!("{}: {}.len()", derived_variable(name, "size"), variable(name)));
    }
    if plan.info.is_some_and(|info| info.uses_retain_variables()) {
        fields.push("retain_variables: ::std::sync::atomic::AtomicBool::new(true)".to_owned());
    }
    w.line(format!("Some(Arc::new(functions::{op} {{"));
    for field in fields {
        w.line(format!("{field},"));
    }
    w.line("}))");
    w.line("} else {");
    w.line("None");
    w.line("};");
    Ok(())
}

fn guard(indices: &[usize]) -> String {
    let conditions: Vec<String> =
        indices.iter().map(|i| format!("base.should_compute_output({i})")).collect();
    conditions.join(" || ")
}

pub(super) fn translate_forward<'d>(
    definitions: &'d Definitions<'d>,
    f: &NativeFunction,
    inputs: &[(String, Ty)],
    d: &ForwardDerivative,
) -> Result<(Value, Translator<'d>)> {
    let mut names = scope(f);
    for (name, ty) in inputs {
        let primal = if name == "self" && f.func.name.name.inplace {
            "original_self".to_owned()
        } else {
            variable(name)
        };
        names.insert(&format!("{name}_p"), Value::new(primal, ty.clone(), Form::Borrowed));
        let tangent = format!("{name}_t");
        names.insert(&tangent, Value::new(&tangent, ty.clone(), Form::Place));
    }
    names.insert("original_self_p", Value::new("original_self", Ty::Tensor, Form::Borrowed));
    names.insert("original_self_t", Value::new("original_self_t", Ty::Tensor, Form::Place));
    if f.func.name.name.inplace {
        names.insert("result", Value::new("self_", Ty::Tensor, Form::Borrowed));
    } else {
        for (name, r) in cpp::return_names(f).iter().zip(&f.func.returns) {
            let form = if crate::rust::types::return_type(&f.func).contains(&Ty::Tensor.optional())
                && d.var_names.contains(name)
            {
                Form::Borrowed
            } else {
                Form::Place
            };
            names.insert(name, Value::new(variable(name), Ty::from_schema(&r.type_), form));
        }
    }
    let mut translator = Translator::new(definitions, names);
    let value = translator.translate(&d.formula)?;
    Ok((value, translator))
}
