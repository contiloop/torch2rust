// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/templates/RegisterBackendSelect.cpp
//   replaced torchgen/dest/register_dispatch_key.py

//! Writes how kernels are registered.
//!
//! For every kind of kernel there is a structure with one function pointer per operator, and
//! registering takes the whole structure. A kernel that is missing is thus an error of the
//! compiler that names the operator.

use crate::rust::operator::{Operator, Parameter, State};
use crate::rust::types::Ty;
use crate::rust::writer::Writer;
use crate::selection::{FROM_EVERY_BACKEND, WITHOUT_GPU_KERNEL};
use crate::torchgen::api::structured;
use crate::torchgen::model::{DispatchKey, NativeFunctionsGroup, SchemaKind};
use crate::{Result, ensure};
use std::collections::HashMap;

/// A set of kernels that one crate provides.
struct KernelSet {
    name: &'static str,
    doc: &'static str,
    /// The keys whose entries in the dispatch tables ask for a kernel.
    keys: &'static [DispatchKey],
    target: Target,
}

/// The key under which the kernels of a set are registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// The key for which the definition names the kernel.
    Definition,
    /// The one that the caller gives. CUDA kernels serve every GPU. MPS-only kernels
    /// are registered just for MPS.
    Gpu,
    /// `Meta`, whose tensors have no memory. It has every operator of the CPU, although the
    /// original implements some of these in Python. Structured operators run only their shape
    /// function there, so the structure does not ask for them.
    Meta,
}

const KERNEL_SETS: &[KernelSet] = &[
    KernelSet {
        name: "CompositeImplicitAutogradKernels",
        doc: "Operators that consist of differentiable operators, on every backend.",
        keys: &[DispatchKey::CompositeImplicitAutograd],
        target: Target::Definition,
    },
    KernelSet {
        name: "CompositeExplicitAutogradKernels",
        doc: "Operators that consist of others, on every backend, and have a formula of their own.",
        keys: &[
            DispatchKey::CompositeExplicitAutograd,
            DispatchKey::CompositeExplicitAutogradNonFunctional,
        ],
        target: Target::Definition,
    },
    KernelSet {
        name: "CpuKernels",
        doc: "The kernels of the CPU.",
        keys: &[DispatchKey::CPU],
        target: Target::Definition,
    },
    KernelSet {
        name: "GpuKernels",
        doc: "The shared GPU kernels and those specific to MPS.",
        keys: &[DispatchKey::CUDA],
        target: Target::Gpu,
    },
    KernelSet {
        name: "MetaKernels",
        doc: "The operators on tensors without memory that are not structured. Registering them also \
              registers the structured ones, which need no kernel.",
        keys: &[DispatchKey::CPU],
        target: Target::Meta,
    },
];

impl KernelSet {
    /// The key under which the kernel of an operator belongs to this set.
    fn key(&self, operator: &Operator) -> Option<DispatchKey> {
        let base = operator.f.func.name.name.to_string();
        // The loops of `_foreach_*` call operators whose kernels each device has.
        let has_no_gpu_kernel =
            WITHOUT_GPU_KERNEL.contains(&base.as_str()) || base.starts_with("_foreach_");
        let is_exempt =
            operator.is_unsupported() || (self.target == Target::Gpu && has_no_gpu_kernel);
        // Nested tensor backends do not provide a kernel for ordinary tensors.
        // In particular, linear_backward is MPS-only for dense inputs.
        if self.target == Target::Gpu
            && !is_exempt
            && operator.kernels.contains(&DispatchKey::MPS)
            && operator.kernels.iter().all(|key| {
                matches!(
                    key,
                    DispatchKey::MPS
                        | DispatchKey::NestedTensorCPU
                        | DispatchKey::NestedTensorCUDA
                        | DispatchKey::NestedTensorHPU
                        | DispatchKey::NestedTensorXPU
                        | DispatchKey::NestedTensorMeta
                )
            })
        {
            return Some(DispatchKey::MPS);
        }
        // Some schemas are defined solely to resize the outputs of a meta kernel.
        if self.target == Target::Meta
            && !is_exempt
            && operator.kernels.len() == 1
            && operator.kernels.contains(&DispatchKey::Meta)
        {
            return Some(DispatchKey::Meta);
        }
        if FROM_EVERY_BACKEND.contains(&base.as_str())
            || FROM_EVERY_BACKEND.contains(&operator.f.func.name.to_string().as_str())
        {
            let is_backend_key =
                |key: &&DispatchKey| matches!(key, DispatchKey::CPU | DispatchKey::CUDA);
            return self.keys.iter().find(is_backend_key).copied();
        }
        self.keys.iter().find(|key| operator.kernels.contains(key) && !is_exempt).copied()
    }
}

pub fn write(w: &mut Writer, operators: &[Operator]) -> Result<()> {
    for operator in operators.iter().filter(|o| !o.is_unsupported()) {
        let has_set = KERNEL_SETS.iter().any(|set| set.key(operator).is_some());
        // Keep layout-specific schemas callable for dense tensors. The dispatcher
        // reports the missing backend, just as in the original.
        let layout_only = match operator.kernels.as_slice() {
            [
                DispatchKey::NestedTensorCPU,
                DispatchKey::NestedTensorCUDA,
                DispatchKey::NestedTensorHPU,
            ] => operator.rust_name == "matmul_backward",
            [DispatchKey::SparseCPU, DispatchKey::SparseCUDA, DispatchKey::SparseMPS] => {
                operator.f.func.name.name.base == "native_norm"
            }
            _ => false,
        };
        ensure!(
            has_set || layout_only || operator.f.structured_delegate.is_some(),
            "no backend of torch2rust has a kernel for {}, only {:?}",
            operator.f.func.name,
            operator.kernels
        );
    }
    let by_name: HashMap<String, &Operator> =
        operators.iter().map(|o| (o.f.func.name.to_string(), o)).collect();
    w.doc(
        "The registration of kernels.\n\n\
         Fill one of the structures and call its method `register`. While kernels are still \
         missing, complete it with `..incomplete()`; the operators then return an error.",
    );
    w.line("#[allow(non_snake_case, clippy::too_many_arguments, clippy::type_complexity)]");
    w.line("pub mod kernels {");
    w.line("use super::*;");
    w.line("");
    w.line("fn missing(info: &ops::OperatorInfo) -> Error {");
    w.line("torch_error!(NotImplemented, \"aten::{} is not implemented yet\", info.name)");
    w.line("}");
    w.line("");
    w.line("fn missing_on(info: &ops::OperatorInfo, device: Option<Device>) -> Error {");
    w.line("let device = device.map_or(\"unknown\".to_owned(), |d| d.device_type().to_string());");
    w.line("torch_error!(");
    w.line("NotImplemented,");
    w.line("\"Could not run 'aten::{}' on the device '{device}', because its backend has no kernel for it yet\",");
    w.line("info.name");
    w.line(")");
    w.line("}");
    write_shape_functions(w, operators)?;
    for set in KERNEL_SETS {
        w.line("");
        write_set(w, set, operators, &by_name)?;
    }
    w.line("");
    write_backend_select(w, operators)?;
    w.line("");
    w.doc(
        "The variants of structured operators. Each creates its outputs in its own way and runs \
         the same shape function and kernel.",
    );
    w.line("mod structured {");
    w.line("use super::*;");
    for operator in operators.iter().filter(|o| o.f.structured) {
        write_variants(w, operator, &by_name)?;
    }
    w.line("}");
    w.line("}");
    Ok(())
}

/// A closure with as many ignored parameters as the shape function has.
fn missing_shape_function(rust_name: &str, count: usize) -> String {
    format!("|{}| Err(missing(&ops::{rust_name}::INFO))", vec!["_"; count].join(", "))
}

/// A closure that takes the arguments of the kernel and returns an error. The error of a backend
/// names the device, which comes from the first tensor or from an argument.
fn missing_kernel(
    set: &KernelSet,
    operator: &Operator,
    key: DispatchKey,
    count: usize,
) -> Result<String> {
    let rust_name = operator.rust_name;
    let mut names = vec!["_"; count];
    if set.target == Target::Gpu {
        let own: Vec<Parameter>;
        let parameters = match &operator.group {
            Some(group) if is_structured(operator, key) => {
                own = structured::impl_arguments(group).into_iter().map(Parameter::new).collect();
                &own
            }
            _ => &operator.parameters,
        };
        let first = count - parameters.len();
        for (i, p) in parameters.iter().enumerate() {
            let device = match &p.ty {
                Ty::Tensor => "Some(x.device())",
                Ty::Optional(elem) if **elem == Ty::Device => "x",
                _ => continue,
            };
            names[first + i] = "x";
            return Ok(format!(
                "|{}| Err(missing_on(&ops::{rust_name}::INFO, {device}))",
                names.join(", ")
            ));
        }
    }
    Ok(missing_shape_function(rust_name, count))
}

fn write_shape_functions(w: &mut Writer, operators: &[Operator]) -> Result<()> {
    let structured: Vec<&Operator> = operators.iter().filter(|o| o.f.structured).collect();
    w.line("");
    w.doc("The functions that check the arguments of structured operators and create the outputs.");
    w.line("pub struct ShapeFunctions {");
    for operator in &structured {
        w.doc(format!("`{}`", operator.f.func));
        w.line(format!("pub {0}: ops::{0}::Meta,", operator.rust_name));
    }
    w.line("}");
    w.line("");
    w.line("impl ShapeFunctions {");
    w.line("pub fn incomplete() -> ShapeFunctions {");
    w.line("ShapeFunctions {");
    for operator in &structured {
        let group = operator.group.as_ref().expect("a structured operator is in a group");
        let count = 1 + structured::meta_arguments(group).len();
        let missing = missing_shape_function(operator.rust_name, count);
        w.line(format!("{}: {missing},", operator.rust_name));
    }
    w.line("}");
    w.line("}");
    w.line("");
    w.line("pub fn register(self) {");
    for operator in &structured {
        w.line(format!("ops::{0}::STRUCTURED.register_meta(self.{0});", operator.rust_name));
    }
    w.line("}");
    w.line("}");
    Ok(())
}

/// Whether the kernel for this key is that of a structured operator. A composite kernel for the
/// same operator is an ordinary one.
fn is_structured(operator: &Operator, key: DispatchKey) -> bool {
    operator.f.structured && key.is_structured()
}

/// The number of parameters of the kernel.
fn kernel_arity(operator: &Operator, key: DispatchKey) -> Result<usize> {
    Ok(match &operator.group {
        Some(group) if is_structured(operator, key) => {
            let has_iterator = State::of(group)?.has_iterator;
            usize::from(has_iterator) + structured::impl_arguments(group).len()
        }
        _ => operator.parameters.len(),
    })
}

fn write_set(
    w: &mut Writer,
    set: &KernelSet,
    operators: &[Operator],
    by_name: &HashMap<String, &Operator>,
) -> Result<()> {
    let members: Vec<(&Operator, DispatchKey)> =
        operators.iter().filter_map(|o| Some((o, set.key(o)?))).collect();
    let name = set.name;
    let is_field = |(operator, key): &&(&Operator, DispatchKey)| {
        set.target != Target::Meta || !is_structured(operator, *key)
    };
    w.doc(set.doc);
    w.line(format!("pub struct {name} {{"));
    for (operator, key) in members.iter().filter(is_field) {
        let rust_name = operator.rust_name;
        let kind = if is_structured(operator, *key) { "Impl" } else { "Kernel" };
        w.doc(format!("`{}`", operator.f.func));
        w.line(format!("pub {rust_name}: ops::{rust_name}::{kind},"));
    }
    w.line("}");
    w.line("");
    w.line(format!("impl {name} {{"));
    w.line(format!("pub fn incomplete() -> {name} {{"));
    w.line(format!("{name} {{"));
    for (operator, key) in members.iter().filter(is_field) {
        let count = kernel_arity(operator, *key)?;
        let missing = missing_kernel(set, operator, *key, count)?;
        w.line(format!("{}: {missing},", operator.rust_name));
    }
    w.line("}");
    w.line("}");
    w.line("");
    let key_parameter = if set.target == Target::Gpu { ", key: DispatchKey" } else { "" };
    w.line(format!("pub fn register(self{key_parameter}) {{"));
    for (operator, dispatch_key) in &members {
        let key = match set.target {
            Target::Definition => format!("DispatchKey::{dispatch_key}"),
            Target::Gpu => "key".to_owned(),
            Target::Meta => "DispatchKey::Meta".to_owned(),
        };
        let rust_name = operator.rust_name;
        let mps_only = set.target == Target::Gpu && *dispatch_key == DispatchKey::MPS;
        let cuda_cell = set.target == Target::Gpu && rust_name.starts_with("_thnn_fused_");
        if cuda_cell {
            w.line("if key == DispatchKey::CUDA {");
        } else if mps_only {
            w.line("if key == DispatchKey::MPS {");
        }
        if !is_structured(operator, *dispatch_key) {
            w.line(format!(
                "ops::{rust_name}::OP.register({key}, KernelFunction::Unkeyed(self.{rust_name}));"
            ));
        } else {
            let kernel = match set.target {
                Target::Meta => {
                    let ignored = vec!["_"; kernel_arity(operator, *dispatch_key)?].join(", ");
                    format!("|{ignored}| Ok(())")
                }
                _ => format!("self.{rust_name}"),
            };
            w.line(format!("ops::{rust_name}::STRUCTURED.register({key}, {kernel});"));
            for variant in variants(operator, by_name) {
                w.line(format!(
                    "ops::{0}::OP.register({key}, KernelFunction::Keyed(structured::{0}));",
                    variant.rust_name
                ));
            }
        }
        if mps_only || cuda_cell {
            w.line("}");
        }
    }
    w.line("}");
    w.line("}");
    Ok(())
}

/// The selected operators of a structured group. In-place operators can be missing, because they
/// have a name of their own.
fn variants<'o, 'a>(
    operator: &Operator<'a>,
    by_name: &HashMap<String, &'o Operator<'a>>,
) -> Vec<&'o Operator<'a>> {
    let group: &NativeFunctionsGroup =
        operator.group.as_ref().expect("a structured operator is in a group");
    group.functions().filter_map(|f| by_name.get(&f.func.name.to_string()).copied()).collect()
}

fn write_variants(
    w: &mut Writer,
    operator: &Operator,
    by_name: &HashMap<String, &Operator>,
) -> Result<()> {
    let group = operator.group.as_ref().expect("a structured operator is in a group");
    let state = State::of(group)?;
    let out = operator.rust_name;
    let inputs: Vec<_> = operator.parameters.iter().filter(|p| !p.argument.is_write()).collect();

    let mut declarations =
        vec!["keys: DispatchKeySet".to_owned(), "outputs: &mut StructuredOutputs".to_owned()];
    for p in &inputs {
        declarations.push(p.declaration()?);
    }
    w.line("");
    w.call(&format!("fn run_{out}"), &declarations, " -> Result<()> {");
    w.line(format!("let (meta, kernel) = ops::{out}::STRUCTURED.lookup(keys)?;"));
    let mut arguments = vec!["outputs".to_owned()];
    arguments.extend(inputs.iter().map(|p| p.name.clone()));
    let pattern = match (state.has_iterator, state.has_precomputed) {
        (true, true) => "let (mut iterator, precomputed) = ",
        (true, false) => "let mut iterator = ",
        (false, true) => "let precomputed = ",
        (false, false) => "",
    };
    w.call(&format!("{pattern}meta"), &arguments, "?;");
    let mut arguments = Vec::new();
    if state.has_iterator {
        arguments.push("&mut iterator".to_owned());
    }
    let mut output_index = 0;
    for a in structured::impl_arguments(group) {
        let p = crate::rust::operator::Parameter::new(a);
        let is_precomputed =
            group.out.precomputed.as_ref().is_some_and(|precomputed| {
                precomputed.values().any(|value| std::ptr::eq(value, a))
            });
        if is_precomputed {
            arguments.push(p.borrowed_from(&format!("precomputed.{}", p.name)));
        } else if a.is_write() {
            arguments.push(format!("outputs.get({output_index})?"));
            output_index += 1;
        } else {
            arguments.push(p.name);
        }
    }
    if state.has_iterator {
        w.call("kernel", &arguments, "?;");
        // The iterator may have given the kernel an output of another type.
        w.line("iterator.cast_outputs()");
    } else {
        w.call("kernel", &arguments, "");
    }
    w.line("}");

    for variant in variants(operator, by_name) {
        let mut declarations = vec!["keys: DispatchKeySet".to_owned()];
        declarations.extend(variant.declarations()?);
        let result = variant.result.owned()?;
        w.line("");
        let tail = format!(" -> Result<{result}> {{");
        w.call(&format!("pub fn {}", variant.rust_name), &declarations, &tail);
        let count = variant.f.func.returns.len();
        let outputs: Vec<&str> = variant
            .parameters
            .iter()
            .filter(|p| p.argument.is_write())
            .map(|p| p.name.as_str())
            .collect();
        w.line(match variant.f.func.kind() {
            SchemaKind::Functional => {
                format!("let mut outputs = StructuredOutputs::functional({count});")
            }
            SchemaKind::Inplace => "let mut outputs = StructuredOutputs::inplace(self_);".into(),
            _ => format!("let mut outputs = StructuredOutputs::out(&[{}]);", outputs.join(", ")),
        });
        let mut arguments = vec!["keys".to_owned(), "&mut outputs".to_owned()];
        let is_input = |name: &str| inputs.iter().any(|p| p.name == name);
        arguments.extend(variant.arguments().into_iter().filter(|name| is_input(name)));
        w.call(&format!("run_{out}"), &arguments, "?;");
        let names: Vec<String> = (0..count).map(|i| format!("r{i}")).collect();
        let names = names.join(", ");
        w.line(format!("let [{names}] = outputs.finish()?;"));
        w.line(if count == 1 { format!("Ok({names})") } else { format!("Ok(({names}))") });
        w.line("}");
    }
    Ok(())
}

/// Kernels that find the backend of a new tensor from its options, for operators that take them
/// (`RegisterBackendSelect.cpp`).
fn write_backend_select(w: &mut Writer, operators: &[Operator]) -> Result<()> {
    let is_selected = |o: &&Operator| {
        let name = o.f.func.name.name.to_string();
        o.f.func.arguments.tensor_options.is_some()
            && !name.ends_with("_like")
            && !name.starts_with("new_")
            && !o.is_unsupported()
    };
    let selected: Vec<&Operator> = operators.iter().filter(is_selected).collect();
    w.doc(
        "Registers the kernels that pick the backend of a new tensor by its options. No other \
         crate has to provide anything for them.",
    );
    w.line("pub fn register_backend_select() {");
    for operator in &selected {
        w.line(format!(
            "ops::{0}::OP.register(DispatchKey::BackendSelect, \
             KernelFunction::Unkeyed(backend_select::{0}));",
            operator.rust_name
        ));
    }
    w.line("}");
    w.line("");
    w.line("mod backend_select {");
    w.line("use super::*;");
    for operator in &selected {
        w.line("");
        let tail = format!(" -> Result<{}> {{", operator.result.owned()?);
        w.call(&format!("pub fn {}", operator.rust_name), &operator.declarations()?, &tail);
        w.line("let key = compute_dispatch_key(dtype, layout, device)?;");
        if operator.f.func.arguments.has_tensor_arg() {
            w.line(format!("let keys = DispatchKeySet::from(key) | {};", operator.key_set()));
            w.line("let local = tls_local_dispatch_key_set();");
            w.line("let keys = ((keys | local.included) - local.excluded)");
            w.line("& DispatchKeySet::full_after(DispatchKey::BackendSelect);");
        } else {
            w.line("let keys = DispatchKeySet::from(key);");
        }
        let mut arguments = vec!["keys".to_owned()];
        arguments.extend(operator.arguments());
        w.call(&format!("ops::{}::redispatch", operator.rust_name), &arguments, "");
        w.line("}");
    }
    w.line("}");
    Ok(())
}
