// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/native_function_generation.py (missing: return_str, gather_nonaliased_inner_rets, gen_composite_functional_kernel, gen_composite_out_kernel)

//! The operators that the original adds to those of the yaml, so that every function has all of
//! its variants. The model contains them, but no code is emitted for them, because only
//! functionalization uses them.

use crate::torchgen::api::cpp;
use crate::torchgen::model::*;
use crate::torchgen::utils::OrderedMap;
use crate::{Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// `out` functions whose functional variant exists, but with another signature.
const OUT_OPS_THAT_DONT_GET_GROUPED_PROPERLY: &[&str] =
    &["adaptive_avg_pool3d_backward.grad_input", "_slow_conv2d_backward.grad_input"];

const MUTABLE_OPS_THAT_CANNOT_GET_AN_OUT_VARIANT: &[&str] = &["_cummax_helper", "_cummin_helper"];

/// Operators that return no tensor.
const FUNCTIONAL_OPS_THAT_CANNOT_GET_AN_OUT_VARIANT: &[&str] = &[
    "_assert_async",
    "_assert_async.msg",
    "_assert_tensor_metadata",
    "_cslt_sparse_mm_search",
    "_assert_scalar",
    "_dimI",
    "_dimV",
    "_has_same_storage_numel",
    "_linalg_check_errors",
    "_local_scalar_dense",
    "_nested_tensor_from_mask_left_aligned",
    "_nnz",
    "_use_cudnn_ctc_loss",
    "_use_cudnn_ctc_loss.Tensor",
    "_use_miopen_ctc_loss",
    "_use_miopen_ctc_loss.Tensor",
    "_validate_compressed_sparse_indices",
    "allclose",
    "dense_dim",
    "equal",
    "is_coalesced",
    "is_pinned",
    "is_same_size",
    "is_set_to",
    "q_per_channel_axis",
    "q_scale",
    "q_zero_point",
    "qscheme",
    "record_stream",
    "sparse_dim",
    "sym_constrain_range",
    "sym_constrain_range_for_size",
    "_nested_tensor_storage_offsets",
    "_chunk_grad_outputs_efficient_attention",
    "_fused_sdp_choice",
    "_print",
    "_sink_tokens",
    "_nested_get_ragged_idx",
];

/// Its argument before `self` keeps `polygamma_` apart from `polygamma`.
const INPLACE_OPS_THAT_DONT_GET_GROUPED_PROPERLY: &[&str] = &["polygamma_"];

pub type Kernels = BTreeMap<DispatchKey, BTreeMap<OperatorName, BackendMetadata>>;

/// Collects the variants of each function, such as `add.Tensor`, `add_.Tensor` and `add.out`.
pub fn pre_group_native_functions(
    native_functions: &[NativeFunction],
) -> Result<OrderedMap<FunctionSchema, BTreeMap<SchemaKind, &NativeFunction>>> {
    let mut groups: OrderedMap<FunctionSchema, BTreeMap<SchemaKind, &NativeFunction>> =
        OrderedMap::default();
    for f in native_functions {
        let kind = f.func.kind();
        let group = groups.get_or_default(f.func.signature());
        ensure!(group.insert(kind, f).is_none(), "{} is not the only {kind}", f.func);
    }
    Ok(groups)
}

fn expected_out_variant_overload_name(overload_name: &str) -> String {
    if overload_name.is_empty() { "out".to_owned() } else { format!("{overload_name}_out") }
}

fn self_to_out_signature(func: &FunctionSchema) -> Result<FunctionSchema> {
    let Some(self_arg) = &func.arguments.self_arg else { bail!("{func} has no self") };
    let out = Argument { name: "out".to_owned(), default: None, ..self_arg.clone() };
    Ok(FunctionSchema {
        name: out_name(func),
        arguments: func.arguments.remove_self_annotation().with_out_args(vec![out]),
        returns: func.returns.clone(),
    })
}

fn functional_to_out_signature(func: &FunctionSchema) -> Result<FunctionSchema> {
    let (returns, out) = generate_out_args_from_schema(func)?;
    let arguments = func.signature().arguments.with_out_args(out);
    Ok(FunctionSchema { name: out_name(func), arguments, returns })
}

fn mutable_to_out_signature(func: &FunctionSchema) -> Result<FunctionSchema> {
    let (returns, out) = generate_out_args_from_schema(func)?;
    let arguments = func.arguments.clone().with_out_args(out);
    Ok(FunctionSchema { name: out_name(func), arguments, returns })
}

fn out_name(func: &FunctionSchema) -> OperatorName {
    func.name.with_overload(&expected_out_variant_overload_name(&func.name.overload_name))
}

/// Turns the returned tensors into arguments. They are still returned if all returns are plain
/// tensors.
fn generate_out_args_from_schema(func: &FunctionSchema) -> Result<(Vec<Return>, Vec<Argument>)> {
    ensure!(func.returns.iter().all(|r| !r.is_write()), "{func} returns a mutable argument");
    ensure!(func.returns.iter().any(|r| r.type_.is_tensor_like()), "{func} returns no tensor");
    let used: BTreeSet<&str> = func
        .arguments
        .flat_all()
        .filter_map(|a| a.annotation.as_ref())
        .flat_map(|a| a.alias_set.iter().map(String::as_str))
        .collect();
    let mut free = (b'a'..=b'z')
        .map(|letter| char::from(letter).to_string())
        .filter(|letter| !used.contains(letter.as_str()));
    let all_are_tensors = func.returns.iter().all(|r| r.type_ == Type::TENSOR);
    let (mut returns, mut out) = (Vec::new(), Vec::new());
    for (i, r) in func.returns.iter().enumerate() {
        let letter = free.next().expect("no schema uses the whole alphabet");
        if !r.type_.is_tensor_like() {
            returns.push(r.clone());
            continue;
        }
        let name = if func.returns.len() == 1 { "out".to_owned() } else { format!("out{i}") };
        let annotation = Some(Annotation::parse(&format!("{letter}!"))?);
        if all_are_tensors {
            let annotation = annotation.clone();
            returns.push(Return { name: None, type_: r.type_.clone(), annotation });
        }
        out.push(Argument { name, type_: r.type_.clone(), default: None, annotation });
    }
    Ok((returns, out))
}

/// Derives the functional or the `out` variant from another one. Its kernel calls that one.
fn generate_function(
    f: &NativeFunction,
    k: SchemaKind,
) -> Result<(NativeFunction, BackendMetadata)> {
    let func = match (k, f.func.kind()) {
        (SchemaKind::Functional, kind) if kind != SchemaKind::Functional => {
            let name = OperatorName {
                name: BaseOperatorName {
                    base: f.func.name.name.base.clone(),
                    inplace: false,
                    dunder_method: f.func.name.name.dunder_method,
                    functional_overload: kind == SchemaKind::Mutable,
                },
                overload_name: f.func.name.overload_name.clone(),
            };
            let options = SignatureOptions { keep_return_names: true, ..Default::default() };
            f.func.signature_with(options).with_name(name)
        }
        (SchemaKind::Out, SchemaKind::Inplace) => self_to_out_signature(&f.func)?,
        (SchemaKind::Out, SchemaKind::Mutable) => mutable_to_out_signature(&f.func)?,
        (SchemaKind::Out, SchemaKind::Functional) => functional_to_out_signature(&f.func)?,
        (k, kind) => bail!("cannot generate {k} from {kind}: {}", f.func),
    };
    let kernel = if k == SchemaKind::Out { func.name.unambiguous_name() } else { cpp::name(&func) };
    let metadata = BackendMetadata {
        kernel: kernel + if f.func.has_symint() { "_symint" } else { "" },
        structured: false,
        cpp_namespace: DEFAULT_KERNEL_NAMESPACE.to_owned(),
    };
    let inherited = ["nondeterministic_seeded", "view_copy", "pt2_compliant_tag"];
    let mut tags: BTreeSet<String> =
        f.tags.iter().filter(|tag| inherited.contains(&tag.as_str())).cloned().collect();
    tags.insert("generated".to_owned());
    let function = NativeFunction {
        namespace: f.namespace.clone(),
        func,
        use_const_ref_for_mutable_tensors: f.use_const_ref_for_mutable_tensors,
        device_guard: false,
        device_check: DeviceCheckType::NoCheck,
        python_module: None,
        category_override: None,
        variants: [Variant::Function].into(),
        manual_kernel_registration: false,
        manual_cpp_binding: false,
        loc: f.loc.clone(),
        autogen: Vec::new(),
        ufunc_inner_loop: BTreeMap::new(),
        structured: false,
        structured_delegate: None,
        structured_inherits: None,
        precomputed: None,
        cpp_no_default_args: BTreeSet::new(),
        is_abstract: f.is_abstract,
        has_composite_implicit_autograd_kernel: false,
        has_composite_implicit_autograd_nested_tensor_kernel: false,
        has_composite_explicit_autograd_kernel: true,
        has_composite_explicit_autograd_non_functional_kernel: false,
        tags,
    };
    Ok((function, metadata))
}

/// Adds the missing variants to the functions and their kernels to the table.
pub fn add_generated_native_functions(
    rs: &mut Vec<NativeFunction>,
    kernels: &mut Kernels,
) -> Result<()> {
    let mut generated = Vec::new();
    for d in pre_group_native_functions(rs)?.values() {
        let has = |kind| d.contains_key(&kind);
        let is_core = d.values().any(|f| f.tags.contains("core"));
        let are_manual = d.values().all(|f| f.manual_cpp_binding);
        let has_view_ops =
            d.values().any(|f| f.is_view_op() && f.func.name.name.to_string() != "set_");
        let are_composite_implicit = d.values().all(|f| f.has_composite_implicit_autograd_kernel);
        if are_manual || has_view_ops || (are_composite_implicit && !is_core) {
            continue;
        }
        let is_listed = |f: &NativeFunction, list: &[&str]| {
            let name = f.func.name.to_string();
            list.contains(&name.as_str())
        };
        let has_out = has(SchemaKind::Out);
        if has_out && d.len() == 1 {
            let out = d[&SchemaKind::Out];
            ensure!(
                is_listed(out, OUT_OPS_THAT_DONT_GET_GROUPED_PROPERLY),
                "found no other variant of {}",
                out.func
            );
            continue;
        }
        if d.get(&SchemaKind::Inplace)
            .is_some_and(|f| is_listed(f, INPLACE_OPS_THAT_DONT_GET_GROUPED_PROPERLY))
        {
            continue;
        }
        let order =
            [SchemaKind::Mutable, SchemaKind::Inplace, SchemaKind::Out, SchemaKind::Functional];
        let Some(base_fn) = order.iter().find_map(|kind| d.get(kind)) else { continue };
        let base_fn_valid = base_fn.func.kind() == SchemaKind::Inplace
            || base_fn.func.returns.iter().any(|r| r.type_.is_tensor_like());
        let needs_out = base_fn.autogen.iter().any(|name| name.to_string().contains("out"));
        let gets_out_variant = !has_out && base_fn_valid && needs_out;
        ensure!(
            has_out
                || base_fn_valid
                || is_listed(base_fn, MUTABLE_OPS_THAT_CANNOT_GET_AN_OUT_VARIANT)
                || is_listed(base_fn, FUNCTIONAL_OPS_THAT_CANNOT_GET_AN_OUT_VARIANT),
            "{} returns no tensor and so has no out= variant; add it to the list",
            base_fn.func
        );
        let needs_functional = !has(SchemaKind::Functional) && (has_out || gets_out_variant);
        for (is_needed, kind) in
            [(gets_out_variant, SchemaKind::Out), (needs_functional, SchemaKind::Functional)]
        {
            if is_needed {
                let (function, metadata) = generate_function(base_fn, kind)?;
                let index = kernels.entry(DispatchKey::CompositeExplicitAutograd).or_default();
                let previous = index.insert(function.func.name.clone(), metadata);
                ensure!(previous.is_none(), "{} exists already", function.func.name);
                generated.push(function);
            }
        }
    }
    rs.extend(generated);
    Ok(())
}
