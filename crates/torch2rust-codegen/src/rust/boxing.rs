// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/core/boxing/impl/boxing.h
//   replaced aten/src/ATen/core/boxing/impl/make_boxed_from_unboxed_functor.h

//! Writes a function that calls any operator by its name, for tests and for bindings whose
//! arguments have no static types.

use crate::Result;
use crate::rust::operator::Operator;
use crate::rust::writer::Writer;

pub fn write(w: &mut Writer, operators: &[Operator]) -> Result<()> {
    w.doc(
        "Calls the operator with a name such as `add.Tensor`. `None` stands for an unknown name.\n\n\
         `get::<T>(name)` returns the argument with the name in the definition, in the type in which \
         a structure would own it. `find` does the same for an argument that has a default, which \
         `None` stands for. `results()` turns what the operator returns into a list.",
    );
    w.line("#[allow(clippy::too_many_lines)]");
    w.line("pub fn call_boxed(name: &str, arguments: &Arguments) -> Option<Result<Vec<IValue>>> {");
    w.line("Some(match name {");
    for operator in operators.iter().filter(|o| !o.is_unsupported()) {
        // Each operator is a function of its own, because one large function compiles slowly.
        w.line(format!("{:?} => by_name::{}(arguments),", operator.name(), operator.rust_name));
    }
    w.line("_ => return None,");
    w.line("})");
    w.line("}");
    w.line("");
    w.line("#[allow(non_snake_case, unused_parens, clippy::explicit_auto_deref, clippy::borrow_deref_ref)]");
    w.line("mod by_name {");
    w.line("use super::*;");
    for operator in operators.iter().filter(|o| !o.is_unsupported()) {
        w.line("");
        let head = format!("pub fn {}", operator.rust_name);
        w.line(format!("{head}(arguments: &Arguments) -> Result<Vec<IValue>> {{"));
        let mut values = Vec::new();
        for p in &operator.parameters {
            let (name, ty, original) = (&p.name, p.ty.owned()?, &p.argument.name);
            let Some(default) = p.default()? else {
                w.line(format!("let {name}: {ty} = arguments.get({original:?})?;"));
                values.push(p.borrowed_from(name));
                continue;
            };
            w.line(format!("let {name}: Option<{ty}> = arguments.find({original:?})?;"));
            let given = p.borrowed_from("(*value)");
            values.push(format!("match &{name} {{ Some(value) => {given}, None => {default} }}"));
        }
        w.call(
            &format!("ops::{}::call", operator.rust_name),
            &values,
            ".and_then(Results::results)",
        );
        w.line("}");
    }
    w.line("}");
    Ok(())
}
