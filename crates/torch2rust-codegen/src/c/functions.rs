// SPDX-License-Identifier: BSD-3-Clause

//! Writes the operators as functions with the C calling convention.
//!
//! The code expects these names in its scope: `ops`, the types of the interface (`t2r_tensor`,
//! `t2r_scalar`, …), the module `get` with a function for each kind of argument, which returns an error for
//! a wrong pointer, and `returning(outputs, closure)`, which runs the closure and hands its value to the
//! outputs.

use crate::rust::naming::takes_dimname;
use crate::rust::operator::{Operator, Parameter};
use crate::rust::types::{Ty, has_output_mask};
use crate::rust::writer::Writer;
use crate::selection::{self, HAND_WRITTEN_METHODS};
use crate::tools::autograd::gen_python_functions::is_py_torch_function;
use crate::torchgen::model::{Return, Variant};
use crate::{Result, bail, ensure};

/// The prefix of every name in C.
pub const PREFIX: &str = "t2r_";

/// The operators that C has: those that the project promises, and the others that a user finds in the Rust
/// API. They are in the order of their names, with the variants of an operator next to each other. `to` is
/// written by hand, as in Rust.
pub fn operators<'o, 'a>(operators: &'o [Operator<'a>]) -> Vec<&'o Operator<'a>> {
    let base = |o: &Operator| o.f.func.name.name.to_string();
    let is_public = |o: &Operator| {
        let is_method = o.f.variants.contains(&Variant::Method) && !o.rust_name.starts_with('_');
        (is_method || is_py_torch_function(o.f)) && !takes_dimname(&o.f.func)
    };
    let is_wanted = |o: &&Operator| {
        let base = base(o);
        !HAND_WRITTEN_METHODS.contains(&base.as_str())
            && (selection::names(selection::OPERATORS).any(|name| name == base) || is_public(o))
    };
    let mut wanted: Vec<&Operator> = operators.iter().filter(is_wanted).collect();
    wanted.sort_by_key(|o| base(o).trim_matches('_').to_owned());
    wanted
}

/// The part of the header with the operators.
pub const SECTION: &str = "\
# Operators

In the order of their names. An operator with several forms adds what PyTorch calls the form in
native_functions.yaml: t2r_sum() and t2r_sum_dim_intlist(). As in PyTorch, one whose name ends with `_`
changes its first tensor, and one with `out` writes its result there.

Above each function stands its definition in PyTorch. `x=1` is the default that Python has; C has none, so
every argument has to be passed. `int?` can be NULL. `int[2]` is a list of two numbers, and one alone stands
for both where PyTorch allows it. `Tensor(a!)` is changed, and tensors with the same letter share memory.
`SymInt` is an integer. What stands after `*` can only be given by name in Python.
";

/// The part with those that take named dimensions.
pub const SECTION_WITH_NAMES: &str = "\
# Operators with named dimensions

torch2rust has no named dimensions, so all of these return T2R_ERROR_NOT_IMPLEMENTED.
";

/// Writes the operators, or those that take named dimensions, which only return an error.
pub fn write(w: &mut Writer, all: &[Operator], with_names: bool) -> Result<()> {
    for operator in operators(all) {
        if takes_dimname(&operator.f.func) == with_names {
            write_function(w, operator, false)?;
            // Preserve the existing status-only ABI and offer the separate
            // returned handle as well when the operator can cast into out.
            if operator.may_return_temporary() {
                write_function(w, operator, true)?;
            }
        }
    }
    Ok(())
}

/// The name of an argument in C, which is that of the schema.
pub fn c_name(p: &Parameter) -> String {
    p.argument.name.clone()
}

/// Whether the operator changes the argument.
pub fn is_changed(operator: &Operator, p: &Parameter) -> bool {
    // In training, a batch norm updates these, which its schema does not say.
    let is_statistic = ["running_mean", "running_var"].contains(&p.argument.name.as_str())
        && operator.parameters.iter().any(|p| p.argument.name == "training");
    p.argument.is_write() || is_statistic
}

/// The results that a function returns. The others are arguments, which the caller has already.
pub fn new_results<'o>(operator: &'o Operator) -> Vec<(String, &'o Return, Ty)> {
    let returns = &operator.f.func.returns;
    let tys = match &operator.result {
        Ty::Tuple(items) => items.clone(),
        only => vec![only.clone()],
    };
    let is_new = |r: &Return| {
        operator.may_return_temporary() || !r.annotation.as_ref().is_some_and(|a| a.is_write)
    };
    let name = |i: usize, r: &Return| match (&r.name, returns.len()) {
        (Some(name), _) => name.clone(),
        (None, 1) => "result".to_owned(),
        (None, _) => format!("result{i}"),
    };
    let results = returns.iter().zip(tys).enumerate();
    results.filter(|(_, (r, _))| is_new(r)).map(|(i, (r, ty))| (name(i, r), r, ty)).collect()
}

struct Argument {
    /// Name and type in Rust of what C passes for it.
    declarations: Vec<(String, String)>,
    /// The value for the operator.
    value: String,
}

fn argument(operator: &Operator, p: &Parameter) -> Result<Argument> {
    let (name, label) = (&p.name, c_name(p));
    let length = format!("{label}_len");
    let one = |ty: &str, value: String| Argument {
        declarations: vec![(name.clone(), ty.to_owned())],
        value,
    };
    let list = |ty: &str, function: &str, form: [&str; 2]| Argument {
        declarations: vec![(name.clone(), ty.to_owned()), (length.clone(), "usize".to_owned())],
        value: format!("{}get::{function}({name}, {length}, \"{label}\")?{}", form[0], form[1]),
    };
    let get = |function: &str| format!("get::{function}({name}, \"{label}\")?");
    let tensor = if is_changed(operator, p) { "*mut t2r_tensor" } else { "*const t2r_tensor" };
    let tensors = "*const *mut t2r_tensor";
    let texts = "*const *const c_char";
    Ok(match &p.ty {
        Ty::Tensor => one(tensor, get("tensor")),
        Ty::Device => one(
            "*const t2r_device",
            format!(r#"get::device(*get::required({name}, "{label}")?, "{label}")?"#),
        ),
        Ty::Int if label == "reduction" => one("t2r_reduction", name.clone()),
        Ty::Int => one("i64", name.clone()),
        Ty::Float => one("f64", name.clone()),
        Ty::Bool => one("t2r_bool", format!("{name} != 0")),
        Ty::Scalar => one("t2r_scalar", get("scalar")),
        Ty::ScalarType => one("t2r_dtype", get("dtype")),
        Ty::MemoryFormat => one("t2r_memory_format", get("memory_format")),
        Ty::Str | Ty::Dimname => one("*const c_char", get("text")),
        Ty::Array(elem, size) if **elem == Ty::Bool => {
            one(&format!("*const [t2r_bool; {size}]"), get("flags"))
        }
        Ty::List(elem) => match &**elem {
            Ty::Int => list("*const i64", "list", ["", ""]),
            Ty::Float => list("*const f64", "list", ["", ""]),
            Ty::Tensor => list(tensors, "tensors", ["&", ""]),
            Ty::Scalar => list("*const t2r_scalar", "scalars", ["&", ""]),
            Ty::Optional(elem) if **elem == Ty::Tensor => {
                list(tensors, "optional_tensors", ["&", ""])
            }
            Ty::Dimname => list(texts, "texts", ["&", ""]),
            _ => bail!("C has no type for {}", p.ty),
        },
        Ty::Optional(elem) => match &**elem {
            Ty::Tensor => one(tensor, get("optional_tensor")),
            Ty::Int => one("*const i64", get("optional")),
            Ty::Float => one("*const f64", get("optional")),
            Ty::Bool => one("*const t2r_bool", get("optional_flag")),
            Ty::Scalar => one("*const t2r_scalar", get("optional_scalar")),
            Ty::ScalarType => one("*const t2r_dtype", get("optional_dtype")),
            Ty::Layout => one("*const t2r_layout", get("optional_layout")),
            Ty::Device => one("*const t2r_device", get("optional_device")),
            Ty::MemoryFormat => one("*const t2r_memory_format", get("optional_memory_format")),
            Ty::Generator => one("*mut t2r_generator", get("optional_generator")),
            Ty::Str => one("*const c_char", get("optional_text")),
            Ty::List(elem) if **elem == Ty::Int => list("*const i64", "optional_list", ["", ""]),
            Ty::List(elem) if **elem == Ty::Float => list("*const f64", "optional_list", ["", ""]),
            Ty::List(elem) if **elem == Ty::Dimname => {
                list(texts, "optional_texts", ["", ".as_deref()"])
            }
            _ => bail!("C has no type for {}", p.ty),
        },
        _ => bail!("C has no type for {}", p.ty),
    })
}

fn output(name: &str, ty: &Ty) -> Result<Vec<(String, String)>> {
    let one = |ty: &str| vec![(name.to_owned(), ty.to_owned())];
    Ok(match ty {
        Ty::Tensor => one("*mut *mut t2r_tensor"),
        Ty::Optional(elem) if **elem == Ty::Tensor => one("*mut *mut t2r_tensor"),
        Ty::List(elem) if **elem == Ty::Tensor => vec![
            (name.to_owned(), "*mut *mut *mut t2r_tensor".to_owned()),
            (format!("{name}_len"), "*mut usize".to_owned()),
        ],
        Ty::Int => one("*mut i64"),
        Ty::Bool => one("*mut t2r_bool"),
        Ty::Scalar => one("*mut t2r_scalar"),
        _ => bail!("C has no type for the result {ty}"),
    })
}

pub(super) fn write_function(w: &mut Writer, operator: &Operator, with_result: bool) -> Result<()> {
    let func = &operator.f.func;
    let mut declarations = Vec::new();
    let mut values = Vec::new();
    for p in &operator.parameters {
        let argument = argument(operator, p)?;
        declarations.extend(argument.declarations);
        values.push(argument.value);
    }
    let results = if operator.may_return_temporary() && !with_result {
        Vec::new()
    } else {
        new_results(operator)
    };
    ensure!(
        results.is_empty() || results.len() == func.returns.len(),
        "{func} returns both arguments and new values"
    );
    let mut outputs = Vec::new();
    for (name, _, ty) in &results {
        let output = output(name, ty)?;
        // A list uses two C pointers but occupies one slot in a tuple of results.
        let names: Vec<_> = output.iter().map(|(name, _)| name.as_str()).collect();
        outputs.push(match names.as_slice() {
            [only] => (*only).to_owned(),
            _ => format!("({})", names.join(", ")),
        });
        declarations.extend(output);
    }
    for (i, (name, _)) in declarations.iter().enumerate() {
        ensure!(
            declarations[..i].iter().all(|(other, _)| other != name),
            "two parameters of {PREFIX}{} have the name {name}",
            operator.rust_name
        );
    }

    w.line("");
    w.doc(wrapped(&func.to_string()));
    let notes = notes(operator, &results);
    if !notes.is_empty() {
        w.doc(format!("\n{}", notes.join("\n")));
    }
    w.line("#[unsafe(no_mangle)]");
    let parameters: Vec<String> =
        declarations.iter().map(|(name, ty)| format!("{name}: {ty}")).collect();
    let suffix = if with_result { "_result" } else { "" };
    let head = format!("pub unsafe extern \"C\" fn {PREFIX}{}{suffix}", operator.rust_name);
    w.call(&head, &parameters, " -> t2r_status {");
    w.line("// SAFETY: the caller keeps the rules at the beginning of the header.");
    w.line("unsafe {");
    let outputs = match outputs.as_slice() {
        [only] => only.clone(),
        outputs => format!("({})", outputs.join(", ")),
    };
    w.line(format!("returning({outputs}, || {{"));
    let tail = if results.is_empty() { ".map(drop)" } else { "" };
    w.call(&format!("ops::{}::call", operator.rust_name), &values, tail);
    w.line("})");
    w.line("}");
    w.line("}");
    Ok(())
}

/// The definition in lines that the header can have.
fn wrapped(schema: &str) -> String {
    const WIDTH: usize = 96;
    let mut lines = vec![String::new()];
    for part in schema.split_inclusive(", ") {
        let line = lines.last_mut().expect("there is one from the start");
        if !line.trim().is_empty() && line.len() + part.trim_end().len() > WIDTH {
            line.truncate(line.trim_end().len());
            lines.push(format!("    {part}"));
        } else {
            line.push_str(part);
        }
    }
    lines.join("\n")
}

/// What the types do not say.
fn notes(operator: &Operator, results: &[(String, &Return, Ty)]) -> Vec<String> {
    let mut notes = Vec::new();
    let list = |names: &[String]| match names {
        [] => String::new(),
        [only] => format!("`{only}`"),
        [first @ .., last] => {
            let first: Vec<String> = first.iter().map(|name| format!("`{name}`")).collect();
            format!("{} and `{last}`", first.join(", "))
        }
    };
    for p in &operator.parameters {
        if let Some(values) = known_values(p) {
            notes.push(format!("`{}` is {values}.", c_name(p)));
        }
    }
    let is_optional = |p: &&Parameter| matches!(p.ty, Ty::Optional(_));
    let optional: Vec<String> =
        operator.parameters.iter().filter(is_optional).map(c_name).collect();
    if !optional.is_empty() {
        notes.push(format!("{} can be NULL, which is None.", list(&optional)));
    }
    for p in &operator.parameters {
        if p.ty == Ty::Tensor.optional().list() {
            notes.push(format!("A tensor in `{}` can be NULL, which is None.", c_name(p)));
        }
    }
    let changed: Vec<String> =
        operator.parameters.iter().filter(|p| is_changed(operator, p)).map(c_name).collect();
    if !changed.is_empty() && !takes_dimname(&operator.f.func) {
        notes.push(format!("Changes {}.", list(&changed)));
    }
    if operator.rust_name == "_native_multi_head_attention" {
        notes.push(
            "The attention weights are NULL if need_weights is false or the input is empty."
                .to_owned(),
        );
    }
    if has_output_mask(&operator.f.func) {
        notes.push("A result that `output_mask` does not ask for is NULL.".to_owned());
    }
    for (name, r, _) in results {
        let is_shared = |p: &&Parameter| {
            r.annotation.is_some()
                && p.argument.annotation.as_ref().map(|a| &a.alias_set)
                    == r.annotation.as_ref().map(|a| &a.alias_set)
        };
        if let Some(p) = operator.parameters.iter().find(is_shared) {
            notes.push(format!("`{name}` can share its memory with `{}`.", c_name(p)));
        }
    }
    let owned = |is_list: bool| -> Vec<String> {
        let names = results
            .iter()
            .filter(|(_, _, ty)| ty.is_tensor_like() && matches!(ty, Ty::List(_)) == is_list);
        names.map(|(name, _, _)| name.clone()).collect()
    };
    for (names, function) in
        [(owned(false), "t2r_tensor_free"), (owned(true), "t2r_tensor_list_free")]
    {
        if !names.is_empty() {
            notes.push(format!("Free {} with {function}().", list(&names)));
        }
    }
    notes
}

/// The values of an argument whose type is wider than what the operators accept.
fn known_values(p: &Parameter) -> Option<&'static str> {
    Some(match (&p.ty, p.argument.name.as_str()) {
        (Ty::Int, "reduction") => "T2R_REDUCTION_NONE, T2R_REDUCTION_MEAN or T2R_REDUCTION_SUM",
        (Ty::Str, "approximate") => "\"none\" or \"tanh\"",
        (Ty::Str, "padding") => "\"valid\" or \"same\"",
        (Ty::Str, "reduce") => "\"add\" or \"multiply\"",
        (Ty::Optional(_), "rounding_mode") => "\"trunc\" or \"floor\"",
        _ => return None,
    })
}
