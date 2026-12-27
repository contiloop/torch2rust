// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_python_functions.py (missing: the modules nested and sparse; `python/bindings.rs` writes the code)
//   ported  tools/autograd/deprecated.yaml

//! Which operators Python has, in which module, and which overloads it tries in which order.

use crate::torchgen::api::cpp;
use crate::torchgen::api::python::{
    Deprecated, PythonSignature, signature, signature_from_schema, structseq_fieldnames,
};
use crate::torchgen::model::{Argument, FunctionSchema, NativeFunction, Variant};
use crate::torchgen::utils::OrderedMap;
use crate::yaml::Yaml;
use crate::{Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Operators that Python does not have, or for which the original writes the binding by hand. `*`
/// stands for any text. The original has regular expressions, whose alternatives are lines here.
const SKIP_PYTHON_BINDINGS: &[&str] = &[
    "alias",
    "contiguous",
    "dim",
    "get_device",
    "is_contiguous",
    "is_cuda",
    "is_sparse",
    "is_sparse_csr",
    "numel",
    "size",
    "storage_offset",
    "stride",
    "sym_is_contiguous",
    "sym_size",
    "sym_stride",
    "sym_storage_offset",
    "sym_numel",
    "*_backward",
    "*_backward_out",
    "*_backward_input",
    "*_backward_weight",
    "*_backward_bias",
    "*_forward",
    "*_forward_out",
    "*_jvp",
    "_unsafe_view",
    "tensor",
    "sparse_coo_tensor*",
    "sparse_compressed_tensor*",
    "sparse_csr_tensor*",
    "sparse_csc_tensor*",
    "sparse_bsr_tensor*",
    "sparse_bsc_tensor*",
    "_sparse_coo_tensor*",
    "_sparse_compressed_tensor*",
    "_sparse_csr_tensor*",
    "_sparse_csc_tensor*",
    "_sparse_bsr_tensor*",
    "_sparse_bsc_tensor*",
    "_range*",
    "_sparse_add_out",
    "_sparse_div*",
    "_sparse_mul*",
    "_sparse_sub*",
    "_sparse_dense_add_out",
    "index",
    "index_out",
    "unique_dim_consecutive",
    "_cumsum*",
    "_cumprod*",
    "_sum*",
    "_prod*",
    "_th_*",
    "_thnn_*",
    "range*",
    "_solve*",
    "_inverse*",
    "_cholesky*",
    "_triangular_solve*",
    "_qr*",
    "_svd*",
    "slice",
    "item",
    "_local_scalar_dense",
    "to",
    "_to_copy",
    "_to_copy_out",
    "_reshape_copy",
    "_reshape_copy_out",
    "copy_sparse_to_sparse_",
    "copy_",
    "_foreach_copy",
    "numpy_T",
    "matrix_H",
    "mT",
    "mH",
    "nonzero",
    "nonzero_out",
    "nonzero_numpy",
    "set_data",
    "*_overrideable",
    "data",
    "is_leaf",
    "output_nr",
    "_version",
    "requires_grad_",
    "retains_grad",
    "set_",
    "_fw_primal",
    "fake_quantize_per_tensor_affine_cachemask",
    "fake_quantize_per_channel_affine_cachemask",
    "_new_zeros_with_same_feature_meta",
    "_has_same_storage_numel",
    "_reshape_alias",
    "replace_",
    "copy",
    "lift*",
    "normal_functional",
    "nbytes",
    "itemsize",
    "_batch_norm_with_update",
    "_batch_norm_with_update_out",
    "_batch_norm_no_update",
];

/// `_SKIP_PYTHON_BINDINGS_SIGNATURES`.
const SKIP_PYTHON_BINDINGS_SIGNATURES: &[&str] = &[
    "add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor",
    "add_.Scalar(Tensor(a!) self, Scalar other, Scalar alpha=1) -> Tensor(a!)",
    "sub.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor",
    "sub_.Scalar(Tensor(a!) self, Scalar other, Scalar alpha=1) -> Tensor(a!)",
    "mul.Scalar(Tensor self, Scalar other) -> Tensor",
    "mul_.Scalar(Tensor(a!) self, Scalar other) -> Tensor(a!)",
    "div.Scalar(Tensor self, Scalar other) -> Tensor",
    "div_.Scalar(Tensor(a!) self, Scalar other) -> Tensor(a!)",
];

/// Functions of `torch` whose binding `python_torch_functions_manual.cpp` writes by hand.
const MANUAL_TORCH_FUNCTIONS: &[&str] = &["nonzero", "nonzero_out"];

fn is_match(pattern: &str, name: &str) -> bool {
    match (pattern.strip_prefix('*'), pattern.strip_suffix('*')) {
        (Some(end), _) => name.ends_with(end),
        (_, Some(start)) => name.starts_with(start),
        _ => name == pattern,
    }
}

pub fn should_generate_py_binding(f: &NativeFunction) -> bool {
    if f.func.name.to_string() == "stft" {
        return false;
    }
    let name = cpp::name(&f.func);
    let is_generated = f.is_generated() && !f.tags.contains("view_copy");
    !is_generated && !SKIP_PYTHON_BINDINGS.iter().any(|pattern| is_match(pattern, &name))
}

/// Whether the operator is a function of the module `torch`, other than one for internal use, whose
/// name begins with an underscore.
pub fn is_py_torch_function(f: &NativeFunction) -> bool {
    let name = cpp::name(&f.func);
    f.python_module.is_none()
        && f.variants.contains(&Variant::Function)
        && !name.starts_with('_')
        && (should_generate_py_binding(f) || MANUAL_TORCH_FUNCTIONS.contains(&name.as_str()))
}

/// Whether Python has a binding for this overload. Numbers reach `add.Tensor` and the like as tensors,
/// so their overloads for numbers have none.
fn has_overload_in_python(f: &NativeFunction) -> bool {
    let signature = f.func.to_string();
    should_generate_py_binding(f) && !SKIP_PYTHON_BINDINGS_SIGNATURES.contains(&signature.as_str())
}

/// Where Python has the functions of a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Module {
    /// Methods of tensors.
    Tensor,
    /// `torch`.
    Torch,
    /// `torch._C._nn`, which `torch.nn.functional` uses.
    Nn,
    /// `torch._C._linalg`, which `torch.linalg` uses.
    Linalg,
    Fft,
    Special,
}

impl Module {
    fn has(self, f: &NativeFunction) -> bool {
        match self {
            Module::Tensor => f.python_module.is_none() && f.variants.contains(&Variant::Method),
            Module::Torch => f.python_module.is_none() && f.variants.contains(&Variant::Function),
            Module::Nn => f.python_module.as_deref() == Some("nn"),
            Module::Special => f.python_module.as_deref() == Some("special"),
            Module::Linalg => f.python_module.as_deref() == Some("linalg"),
            Module::Fft => f.python_module.as_deref() == Some("fft"),
        }
    }
}

struct Pair<'a> {
    signature: PythonSignature,
    function: &'a NativeFunction,
}

/// One way to call a function in Python. An operator and its form with `out` share it.
pub struct PythonSignatureGroup<'a> {
    pub signature: PythonSignature,
    pub base: &'a NativeFunction,
    pub outplace: Option<&'a NativeFunction>,
}

/// A function in Python with its overloads in the order in which their number counts.
pub struct PythonFunction<'a> {
    pub name: String,
    pub module: Module,
    pub overloads: Vec<PythonSignatureGroup<'a>>,
}

/// The functions of a module, sorted by name (`create_python_bindings`). `deprecated` is the text of
/// `deprecated.yaml`; what it says about functions that are not here is left out.
pub fn python_functions<'a>(
    functions: impl IntoIterator<Item = &'a NativeFunction>,
    deprecated: &str,
    module: Module,
) -> Result<Vec<PythonFunction<'a>>> {
    let method = module == Module::Tensor;
    let mut pairs = Vec::new();
    for function in functions.into_iter().filter(|f| has_overload_in_python(f)) {
        pairs.push(Pair { signature: signature(function, method)?, function });
    }
    pairs.extend(load_deprecated_signatures(&pairs, deprecated, method)?);
    let mut grouped: BTreeMap<String, Vec<Pair>> = BTreeMap::new();
    for pair in pairs.into_iter().filter(|pair| module.has(pair.function)) {
        grouped.entry(pair.function.func.name.name.to_string()).or_default().push(pair);
    }
    grouped
        .into_iter()
        .map(|(name, pairs)| {
            Ok(PythonFunction { name, module, overloads: group_overloads(pairs)? })
        })
        .collect()
}

/// Splits `add_out(out, self, other)` into the name and the arguments.
fn split_call(call: &str) -> Option<(&str, Vec<String>)> {
    let (name, arguments) = call.strip_suffix(')')?.split_once('(')?;
    Some((name, arguments.split(", ").map(str::to_owned).collect()))
}

fn load_deprecated_signatures<'a>(
    pairs: &[Pair<'a>],
    text: &str,
    method: bool,
) -> Result<Vec<Pair<'a>>> {
    let mut results = Vec::new();
    for entry in Yaml::parse(text)?.into_list()? {
        let entry = entry.into_map()?;
        let field = |name: &str| entry.get(name).and_then(Yaml::as_str);
        let (Some(schema), Some(call)) = (field("name"), field("aten")) else {
            bail!("line {}: a deprecated signature needs `name` and `aten`", entry.line);
        };
        let schema = FunctionSchema::parse(schema)?;
        let Some((name, call_args)) = split_call(call) else { bail!("cannot read `{call}`") };
        let is_out = name.ends_with("_out");
        let name = name.strip_suffix("_out").unwrap_or(name);
        let overloads: Vec<&Pair> = pairs.iter().filter(|p| p.signature.name == name).collect();
        let mut compatible = overloads
            .iter()
            .filter(|pair| is_schema_compatible(&schema, &call_args, is_out, &pair.function.func))
            .peekable();
        ensure!(
            overloads.is_empty() || compatible.peek().is_some(),
            "no native function with name {name} matched signature:\n  {schema}"
        );
        for pair in compatible {
            let category = pair.function.category_override.as_deref();
            let mut signature = signature_from_schema(&schema, category, method)?;
            signature.deprecated = Some(Deprecated { call_args: call_args.clone() });
            results.push(Pair { signature, function: pair.function });
        }
    }
    Ok(results)
}

/// Whether the arguments of a deprecated signature fit those of the operator that it calls.
fn is_schema_compatible(
    schema: &FunctionSchema,
    call_args: &[String],
    is_out: bool,
    aten: &FunctionSchema,
) -> bool {
    let arguments: Vec<&Argument> = if is_out {
        aten.arguments.out.iter().chain(aten.arguments.flat_non_out()).collect()
    } else {
        aten.arguments.flat_all().collect()
    };
    let fits = |(i, argument): (usize, &&Argument)| match call_args.get(i) {
        None => argument.default.is_some(),
        Some(constant) if constant == "1" => {
            argument.type_.to_string() == "Scalar" && argument.annotation.is_none()
        }
        Some(name) => schema.arguments.flat_all().any(|given| {
            given.name == *name
                && given.type_ == argument.type_
                && given.annotation == argument.annotation
        }),
    };
    arguments.iter().enumerate().all(fits) && schema.returns == aten.returns
}

/// Puts each operator together with its form with `out`.
fn group_overloads(pairs: Vec<Pair>) -> Result<Vec<PythonSignatureGroup>> {
    let mut bases: OrderedMap<String, Pair> = OrderedMap::default();
    let mut outplaces: OrderedMap<String, Pair> = OrderedMap::default();
    for pair in pairs {
        let text = pair.signature.signature_str(true)?;
        let map = if pair.function.func.is_out_fn() { &mut outplaces } else { &mut bases };
        ensure!(!map.contains_key(&text), "the signature {text} is defined twice");
        map.insert(text, pair);
    }
    for (text, pair) in outplaces.iter() {
        ensure!(bases.contains_key(text), "{} has no form without `out`", pair.function.func);
    }
    let mut groups = Vec::new();
    for (text, base) in bases.iter() {
        let out = outplaces.get(text);
        let mut signature = out.unwrap_or(base).signature.clone();
        // The options come from the form without `out`, where they have a default.
        signature.tensor_options_args = base.signature.tensor_options_args.clone();
        let outplace = out.map(|out| out.function);
        groups.push(PythonSignatureGroup { signature, base: base.function, outplace });
    }
    sort_overloads(groups)
}

/// Whether the parser has to try an argument of the second type before one of the first, because the
/// first accepts values that are meant for the second.
fn is_arg_smaller(first: &str, second: &str) -> bool {
    match first {
        "Scalar" => second == "Tensor",
        "Scalar?" => second == "Tensor?",
        "int[]" => matches!(second, "int" | "int?"),
        // The parser fails for a `Tensor[]` instead of going on to the next signature.
        "Tensor[]" => second.contains("[]"),
        "SymInt[]" => second == "int[]",
        "SymInt" | "int" => second == "Tensor",
        _ => first.contains("Dimname") && !second.contains("Dimname"),
    }
}

fn is_smaller(first: &PythonSignature, second: &PythonSignature) -> bool {
    let (first, second) = (first.arguments(true), second.arguments(true));
    let mut types = first.iter().zip(&second).map(|(a, b)| (&a.type_, &b.type_));
    first.len() == second.len()
        && first.iter().zip(&second).any(|(a, b)| a.type_ != b.type_)
        && types.all(|(a, b)| a == b || is_arg_smaller(&a.to_string(), &b.to_string()))
}

/// Sorts by the text of the signature, and moves a signature behind those that have to be tried before
/// it.
fn sort_overloads(groups: Vec<PythonSignatureGroup>) -> Result<Vec<PythonSignatureGroup>> {
    let mut keyed = Vec::new();
    for group in groups {
        keyed.push((group.signature.signature_str(false)?, group));
    }
    keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
    let groups: Vec<PythonSignatureGroup> = keyed.into_iter().map(|(_, group)| group).collect();

    let mut larger_than: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (i, first) in groups.iter().enumerate() {
        for (j, second) in groups.iter().enumerate() {
            if is_smaller(&first.signature, &second.signature) {
                larger_than.entry(i).or_default().insert(j);
            }
        }
    }
    let mut sorted: Vec<usize> =
        (0..groups.len()).filter(|i| !larger_than.contains_key(i)).collect();
    let mut next = 0;
    while let Some(&i) = sorted.get(next) {
        next += 1;
        larger_than.retain(|&j, larger| {
            larger.remove(&i);
            if larger.is_empty() {
                sorted.push(j);
            }
            !larger.is_empty()
        });
    }
    ensure!(sorted.len() == groups.len(), "the order of the overloads has a circle");
    let mut groups: Vec<Option<PythonSignatureGroup>> = groups.into_iter().map(Some).collect();
    Ok(sorted.into_iter().filter_map(|i| groups[i].take()).collect())
}

/// The name of a named tuple with the names of its fields, or `None` if the results have no names.
pub fn return_type(f: &NativeFunction) -> Result<Option<(String, Vec<&str>)>> {
    let fields = structseq_fieldnames(&f.func.returns)?;
    Ok((!fields.is_empty()).then(|| (cpp::name(&f.func), fields)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_match_whole_names() {
        assert!(is_match("*_backward", "nll_loss_backward"));
        assert!(!is_match("*_backward", "nll_loss_backward_out"));
        assert!(is_match("range*", "range") && is_match("range*", "range_out"));
        assert!(!is_match("range*", "arange") && !is_match("index", "index_select"));
    }
}
