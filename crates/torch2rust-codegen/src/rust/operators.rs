// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/templates/Operators.cpp
//   replaced aten/src/ATen/templates/Operators.h
//   replaced aten/src/ATen/templates/RegisterSchema.cpp

//! Writes the module `ops`: for every operator its handle in the dispatcher and the functions that
//! call it (`Operators.h` in the original).

use crate::Result;
use crate::rust::operator::{Operator, Parameter, State};
use crate::rust::writer::Writer;
use crate::torchgen::api::structured;

pub fn write(w: &mut Writer, operators: &[Operator]) -> Result<()> {
    w.doc(
        "The operators, each in a module with the name of its function.\n\n\
         `call` picks a kernel by the arguments and the state of the thread, and `redispatch` by \
         the given keys. Kernels are registered with the handle `OP`.",
    );
    w.line("#[allow(non_snake_case, clippy::too_many_arguments, clippy::type_complexity)]");
    w.line("pub mod ops {");
    w.line("use super::*;");
    write_info(w);
    for operator in operators {
        w.line("");
        write_operator(w, operator)?;
    }
    w.line("");
    w.doc("Every operator, in the order of the definitions.");
    w.line("pub static OPERATORS: &[&OperatorInfo] = &[");
    for operator in operators {
        w.line(format!("&{}::INFO,", operator.rust_name));
    }
    w.line("];");
    w.line("}");
    Ok(())
}

fn write_info(w: &mut Writer) {
    w.line("");
    w.doc("What the definition says about an operator.");
    w.line("#[derive(Debug)]");
    w.line("pub struct OperatorInfo {");
    w.doc("The name in PyTorch, such as `add.Tensor`.");
    w.line("pub name: &'static str,");
    w.doc("The name of the function in Rust, and after a prefix in C.");
    w.line("pub rust_name: &'static str,");
    w.line("pub schema: &'static str,");
    w.line("pub tags: &'static [&'static str],");
    w.doc("The keys for which the original has a kernel.");
    w.line("pub kernels: &'static [DispatchKey],");
    w.doc("False for an operator that takes named dimensions. Its calls return an error.");
    w.line("pub is_supported: bool,");
    w.line("}");
}

fn write_operator(w: &mut Writer, operator: &Operator) -> Result<()> {
    let func = &operator.f.func;
    let is_supported = !operator.is_unsupported();
    let result = operator.result.owned()?;
    w.doc(format!("`{func}`"));
    w.line(format!("pub mod {} {{", operator.rust_name));
    w.line("use super::*;");
    w.line("");

    w.line("pub static INFO: OperatorInfo = OperatorInfo {");
    w.line(format!("name: \"{}\",", func.name));
    w.line(format!("rust_name: \"{}\",", operator.rust_name));
    w.line(format!("schema: {:?},", func.to_string()));
    let tags: Vec<String> = operator.f.tags.iter().map(|tag| format!("{tag:?}")).collect();
    w.line(format!("tags: &[{}],", tags.join(", ")));
    let kernels: Vec<String> =
        operator.kernels.iter().map(|key| format!("DispatchKey::{key}")).collect();
    w.line(format!("kernels: &[{}],", kernels.join(", ")));
    w.line(format!("is_supported: {is_supported},"));
    w.line("};");

    if !is_supported {
        w.line("");
        let types: Vec<String> = operator
            .parameters
            .iter()
            .map(|p| Ok(format!("_{}", p.declaration()?)))
            .collect::<Result<_>>()?;
        w.call("pub fn call", &types, &format!(" -> Result<{result}> {{"));
        w.line("Err(torch_error!(");
        w.line("NotImplemented,");
        w.line("\"aten::{} takes named dimensions, which torch2rust does not support\",");
        w.line("INFO.name");
        w.line("))");
        w.line("}");
        w.line("}");
        return Ok(());
    }

    w.line(format!("pub type Kernel = {};", operator.pointer_type(false)?));
    w.line(format!("pub type KeyedKernel = {};", operator.pointer_type(true)?));
    w.line("pub static OP: OperatorHandle<Kernel, KeyedKernel> = OperatorHandle::new(&INFO);");
    if operator.f.structured {
        write_structured(w, operator)?;
    }

    w.line("");
    w.line("#[inline]");
    let declarations = operator.declarations()?;
    let arguments = operator.arguments();
    w.call("pub fn call", &declarations, &format!(" -> Result<{result}> {{"));
    let mut all = vec!["keys".to_owned()];
    all.extend(arguments.iter().cloned());
    let tensors = operator.tensors();
    if !tensors.is_empty() {
        w.line("with_arguments(");
        w.line("|noted| {");
        for tensor in tensors {
            w.line(format!("noted.{tensor};"));
        }
        w.line("},");
        w.line("|| {");
    } else {
        // Factories have no tensor arguments to retry, but their kernels can warn.
        w.line("let _warnings = torch2rust_c10::warnings::defer();");
    }
    w.line(format!("let keys = OP.key_set({});", operator.key_set()));
    w.call("redispatch", &all, "");
    if !operator.tensors().is_empty() {
        w.line("},");
        w.line(")");
    }
    w.line("}");

    w.line("");
    w.line("#[inline]");
    let mut with_keys = vec!["keys: DispatchKeySet".to_owned()];
    with_keys.extend(declarations);
    w.call("pub fn redispatch", &with_keys, &format!(" -> Result<{result}> {{"));
    super::math_bits_fallback::write(w, operator);
    w.line("match OP.lookup(keys)? {");
    w.call("KernelFunction::Unkeyed(kernel) => kernel", &arguments, ",");
    w.call("KernelFunction::Keyed(kernel) => kernel", &all, ",");
    w.line("}");
    w.line("}");
    w.line("}");
    Ok(())
}

/// The two halves of a structured operator. They belong to its `out` variant.
fn write_structured(w: &mut Writer, operator: &Operator) -> Result<()> {
    let group = operator.group.as_ref().expect("a structured operator is in a group");
    let state = State::of(group)?;
    if let Some(precomputed) = &group.out.precomputed {
        w.line("");
        w.doc("What the shape function computes for the kernel.");
        w.line("#[derive(Debug, Clone)]");
        w.line("pub struct Precomputed {");
        for p in precomputed.values().map(Parameter::new) {
            w.line(format!("pub {}: {},", p.name, p.ty.owned()?));
        }
        w.line("}");
        w.line("");
    }
    let mut meta = vec!["&mut StructuredOutputs".to_owned()];
    for a in structured::meta_arguments(group) {
        meta.push(Parameter::new(a).ty.parameter()?);
    }
    w.doc("Checks the arguments and creates the outputs, on every backend.");
    w.line(format!("pub type Meta = fn({}) -> Result<{}>;", meta.join(", "), state.ty()));

    let mut kernel = Vec::new();
    if state.has_iterator {
        kernel.push("&mut TensorIterator".to_owned());
    }
    for a in structured::impl_arguments(group) {
        kernel.push(Parameter::new(a).ty.parameter()?);
    }
    w.doc("Writes the result into the outputs, which come last.");
    w.line(format!("pub type Impl = fn({}) -> Result<()>;", kernel.join(", ")));
    w.line("pub static STRUCTURED: StructuredHandle<Meta, Impl> = StructuredHandle::new(&INFO);");
    Ok(())
}
