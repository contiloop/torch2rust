// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/MathBitsFallback.h (missing: operators outside selection)
//   merged aten/src/ATen/ConjugateFallback.cpp
//   merged aten/src/ATen/native/NegateFallback.cpp
//   merged aten/src/ATen/native/MathBitFallThroughLists.h

//! Generate the typed equivalent of the boxed fallback, below autograd and view tracking.
use super::{operator::Operator, types::Ty, writer::Writer};

pub fn write(w: &mut Writer, op: &Operator) {
    if op.tensors().is_empty() {
        return;
    }
    let base = op.f.func.name.name.to_string();
    let handles = op.f.is_view_op()
        || matches!(
            base.as_str(),
            "clone"
                | "copy_"
                | "_unsafe_view"
                | "resize_"
                | "as_strided_"
                | "detach_"
                | "t_"
                | "transpose_"
                | "squeeze_"
                | "unsqueeze_"
                | "empty_like"
                | "zeros_like"
                | "ones_like"
                | "full_like"
                | "requires_grad_"
                | "is_complex"
                | "is_neg"
                | "is_conj"
                | "conj_physical"
                | "_conj_physical"
                | "conj_physical_"
                | "linalg_solve_triangular"
        );
    if handles {
        w.line("let keys = keys.remove(DispatchKey::Conjugate).remove(DispatchKey::Negative);");
        return;
    }
    w.line("if matches!(keys.highest_priority_type_id(), DispatchKey::Conjugate | DispatchKey::Negative) {");
    w.line("let flagged = |t: &Tensor| t.key_set().has(DispatchKey::Conjugate) || t.key_set().has(DispatchKey::Negative);");
    w.line("let resolve = |t: &Tensor| if flagged(t) { super::clone::call(t, None) } else { Ok(Clone::clone(t)) };");
    let mut args =
        vec!["keys.remove(DispatchKey::Conjugate).remove(DispatchKey::Negative)".to_owned()];
    let mut writes = Vec::new();
    for p in &op.parameters {
        let n = &p.name;
        if !p.ty.is_tensor_like() {
            args.push(n.clone());
            continue;
        }
        match &p.ty {
            Ty::Tensor => {
                w.line(format!("let resolved_{n} = resolve({n})?;"));
                args.push(format!("&resolved_{n}"));
                if p.argument.is_write() { writes.push(n); }
            }
            Ty::Optional(_) => args.push(format!("{n}.map(resolve).transpose()?.as_ref()")),
            Ty::List(elem) if **elem == Ty::Tensor => {
                if p.argument.is_write() {
                    w.line(format!("if {n}.iter().any(flagged) {{ return Err(torch_error!(Runtime, \"resolve conjugate and negative views before modifying a tensor list\")); }}"));
                }
                args.push(format!("&{n}.iter().map(resolve).collect::<Result<Vec<_>>>()?"));
            }
            _ => args.push(format!("&{n}.iter().map(|t| t.as_ref().map(resolve).transpose()).collect::<Result<Vec<_>>>()?")),
        }
    }
    if writes.is_empty() {
        w.call("return redispatch", &args, ";");
    } else if writes.len() == 1 && op.result == Ty::Tensor {
        let n = writes[0];
        w.call("let computed = redispatch", &args, "?;");
        w.line(format!("if flagged({n}) {{"));
        w.line(format!("if {n}.sizes() != computed.sizes() {{ super::resize_::call({n}, &computed.sizes(), None)?; }}"));
        w.line(format!("return super::copy_::call({n}, &computed, false);"));
        w.line("}");
        w.line("return Ok(computed);");
    } else {
        for n in writes {
            w.line(format!("if flagged({n}) {{ return Err(torch_error!(Runtime, \"resolve conjugate and negative views before writing multiple outputs\")); }}"));
        }
        w.call("return redispatch", &args, ";");
    }
    w.line("}");
}
