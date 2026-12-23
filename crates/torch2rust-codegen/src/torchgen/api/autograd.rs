// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/api/autograd.py (missing: gen_foreach_derivativeinfo, is_reference_for_foreach, forward derivatives of in-place functions in match_differentiability_info)

//! What `derivatives.yaml` says about each operator, and which entry belongs to which.

use crate::rust::types::Ty;
use crate::torchgen::api::cpp;
use crate::torchgen::model::*;
use crate::torchgen::utils::{OrderedMap, has_ident};
use crate::{Result, ensure};
use std::collections::{BTreeSet, HashMap};

/// A value that a node keeps for the backward pass. It can be a property of an argument, such as
/// `other.scalar_type()`, which takes less memory than the argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedAttribute {
    pub name: String,
    pub ty: Ty,
    /// The C++ expression that reads the value in the forward pass.
    pub expr: String,
}

/// A formula for the gradient of one or more arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Derivative {
    /// The C++ expression, in which saved attributes have replaced the arguments.
    pub formula: String,
    pub original_formula: String,
    pub var_names: Vec<String>,
    pub saved_inputs: Vec<SavedAttribute>,
    pub saved_outputs: Vec<SavedAttribute>,
    pub named_gradients: BTreeSet<String>,
}

/// A formula for forward mode. torch2rust reads these, but emits no code for them yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardDerivative {
    pub formula: String,
    pub var_names: Vec<String>,
    pub var_types: Vec<Type>,
    pub required_inputs_fw_grad: BTreeSet<String>,
    pub required_inputs_primal: BTreeSet<String>,
}

/// An entry of `derivatives.yaml` for one autograd key.
#[derive(Debug, Clone, PartialEq)]
pub struct DifferentiabilityInfo {
    pub name: String,
    pub func: NativeFunction,
    /// The name of the node, such as `MulBackward0`. Missing when nothing is differentiable.
    pub op: Option<String>,
    pub derivatives: Vec<Derivative>,
    pub forward_derivatives: Vec<ForwardDerivative>,
    pub all_saved_inputs: Vec<SavedAttribute>,
    pub all_saved_outputs: Vec<SavedAttribute>,
    pub available_named_gradients: Vec<String>,
    pub used_named_gradients: BTreeSet<String>,
    /// The arguments with a formula, in the order of the schema.
    pub args_with_derivatives: Vec<(String, Ty)>,
    pub non_differentiable_arg_names: Vec<String>,
    pub output_differentiability: Option<Vec<bool>>,
    pub output_differentiability_conditions: Option<Vec<String>>,
}

impl DifferentiabilityInfo {
    pub fn has_derivatives(&self) -> bool {
        !self.args_with_derivatives.is_empty()
    }

    pub fn uses_ident(&self, ident: &str) -> bool {
        self.derivatives.iter().any(|d| has_ident(&d.formula, ident))
    }

    pub fn uses_retain_variables(&self) -> bool {
        self.uses_ident("retain_variables")
    }

    /// Whether the formulas name the gradient `grad`. Then only the first output is
    /// differentiable.
    pub fn uses_single_grad(&self) -> bool {
        self.uses_ident("grad")
    }

    /// The entry of `x_copy`, which has the formulas of the view `x`.
    pub fn create_view_copy_from_view_derivative(
        &self,
        g: &NativeFunctionsViewGroup,
    ) -> Option<DifferentiabilityInfo> {
        let func = g.view_copy?.clone();
        let (base, overload) = self.name.split_once('.').unwrap_or((&self.name, ""));
        Some(DifferentiabilityInfo {
            name: format!("{base}_copy.{overload}"),
            func,
            op: self.op.as_ref().map(|op| format!("{op}_copy")),
            ..self.clone()
        })
    }
}

/// The entries for one function, by autograd key. `Default` stands for every key.
pub type InfoByKey = OrderedMap<String, DifferentiabilityInfo>;

pub type DifferentiabilityInfos = OrderedMap<FunctionSchema, InfoByKey>;

pub const DEFAULT_KEY: &str = "Default";

/// A returned tensor that can have a gradient, with the name that the formulas give it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DifferentiableOutput {
    pub name: String,
    pub ty: Ty,
    /// Its place among all results.
    pub index: usize,
}

#[derive(Debug, Clone)]
pub struct NativeFunctionWithDifferentiabilityInfo<'a> {
    pub func: &'a NativeFunction,
    pub info: Option<&'a InfoByKey>,
}

impl<'a> NativeFunctionWithDifferentiabilityInfo<'a> {
    pub fn info_for(&self, key: &str) -> Option<&'a DifferentiabilityInfo> {
        self.info?.get(&key.to_owned())
    }

    /// Whether autograd wraps the kernel of a backend (`use_derived`). Otherwise the function
    /// consists of others that are differentiable themselves (`use_type`).
    pub fn uses_derived_kernel(&self) -> bool {
        self.func.is_abstract
            || self.info.is_some_and(|info| info.values().any(|i| i.has_derivatives()))
    }

    pub fn differentiable_outputs(&self, key: &str) -> Result<Vec<DifferentiableOutput>> {
        let info = self.info_for(key);
        let returns = &self.func.func.returns;
        let mut outputs: Vec<DifferentiableOutput> = cpp::return_names(self.func)
            .into_iter()
            .zip(returns)
            .enumerate()
            .map(|(index, (name, r))| DifferentiableOutput {
                name,
                ty: Ty::from_schema(&r.type_),
                index,
            })
            .collect();
        if let Some(flags) = info.and_then(|info| info.output_differentiability.as_ref()) {
            ensure!(flags.len() == outputs.len(), "{}: wrong number of flags", self.func.func.name);
            ensure!(
                self.func.func.kind() != SchemaKind::Inplace || flags.iter().all(|flag| *flag),
                "{}: the output of an in-place function is differentiable",
                self.func.func.name
            );
            outputs.retain(|output| flags[output.index]);
            return Ok(outputs);
        }
        outputs.retain(|output| is_differentiable(&output.name, &output.ty, info));
        if info.is_some_and(|info| info.uses_single_grad()) {
            outputs.truncate(1);
        }
        Ok(outputs)
    }
}

pub fn is_differentiable(name: &str, ty: &Ty, info: Option<&DifferentiabilityInfo>) -> bool {
    ty.is_tensor_like()
        && info.is_none_or(|info| info.non_differentiable_arg_names.iter().all(|n| n != name))
}

pub fn is_foreach_func(f: &NativeFunction) -> bool {
    f.func.name.name.base.starts_with("_foreach_")
}

/// Finds the entry of each function. An in-place or `out` function without one of its own uses
/// that of the functional variant. Functions on lists of tensors (`_foreach_*`) get none.
pub fn match_differentiability_info<'a>(
    native_functions: impl IntoIterator<Item = &'a NativeFunction>,
    differentiability_infos: &'a DifferentiabilityInfos,
) -> Vec<NativeFunctionWithDifferentiabilityInfo<'a>> {
    let options = SignatureOptions { strip_default: true, ..Default::default() };
    let mut functional = HashMap::new();
    let mut non_functional = HashMap::new();
    for (schema, info) in differentiability_infos.iter() {
        let is_functional = schema.kind() == SchemaKind::Functional;
        let by_signature = if is_functional { &mut functional } else { &mut non_functional };
        by_signature.insert(schema.signature_with(options), info);
    }
    let find_info = |f: &NativeFunction| {
        if f.is_generated() && f.func.kind() == SchemaKind::Out {
            return None;
        }
        differentiability_infos.get(&f.func).or_else(|| {
            let signature = f.func.signature_with(options);
            let own = functional.get(&signature).filter(|_| !is_foreach_func(f));
            own.or_else(|| non_functional.get(&signature).filter(|_| f.is_generated())).copied()
        })
    };
    native_functions
        .into_iter()
        .map(|func| NativeFunctionWithDifferentiabilityInfo { func, info: find_info(func) })
        .collect()
}
