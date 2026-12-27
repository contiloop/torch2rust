// SPDX-License-Identifier: BSD-3-Clause

//! Writes what users call: methods of `Tensor`, free functions and the structures for optional
//! arguments.

use crate::Result;
use crate::rust::defaults;
use crate::rust::naming::{camel_case, takes_dimname};
use crate::rust::operator::{Operator, Parameter};
use crate::rust::types::Ty;
use crate::rust::writer::Writer;
use crate::selection::HAND_WRITTEN_METHODS;
use crate::tools::autograd::gen_python_functions::is_py_torch_function;
use crate::torchgen::model::Variant;

/// The functions of an operator, without those that have the same name in the module `ops`.
pub fn function_names(rust_name: &str, has_options: bool) -> Vec<String> {
    let mut names = vec![rust_name.to_owned(), format!("try_{rust_name}")];
    if has_options {
        names.push(format!("{rust_name}_opts"));
        names.push(format!("try_{rust_name}_opts"));
    }
    names
}

pub fn options_name(rust_name: &str) -> String {
    format!("{}Opts", camel_case(rust_name))
}

fn is_hand_written(operator: &Operator) -> bool {
    HAND_WRITTEN_METHODS.contains(&operator.f.func.name.name.to_string().as_str())
}

pub fn write(w: &mut Writer, operators: &[Operator]) -> Result<()> {
    let operators: Vec<&Operator> = operators.iter().filter(|o| !is_hand_written(o)).collect();
    w.doc("The optional arguments of the functions whose names end with `_opts`.");
    w.line("pub mod options {");
    w.line("use super::*;");
    for operator in &operators {
        write_options(w, operator)?;
    }
    w.line("}");
    w.line("");
    w.line("#[allow(non_snake_case, clippy::should_implement_trait, clippy::too_many_arguments)]");
    w.line("#[allow(clippy::wrong_self_convention)]");
    w.line("mod methods {");
    w.line("use super::options::*;");
    w.line("use super::*;");
    w.line("");
    w.line("impl Tensor {");
    // Python adds Tensor.unique_consecutive as a wrapper around the function.
    for operator in operators
        .iter()
        .filter(|o| o.f.variants.contains(&Variant::Method) || o.rust_name == "unique_consecutive")
    {
        write_functions(w, operator, Variant::Method)?;
    }
    w.line("}");
    w.line("}");
    w.line("");
    w.doc("The operators as functions that take every tensor as an argument.");
    w.line("#[allow(non_snake_case, clippy::too_many_arguments, clippy::type_complexity)]");
    w.line("pub mod functions {");
    w.line("use super::options::*;");
    w.line("use super::*;");
    for operator in operators.iter().filter(|o| o.f.variants.contains(&Variant::Function)) {
        write_functions(w, operator, Variant::Function)?;
    }
    w.line("}");
    w.line("");
    write_torch(w, &operators)?;
    w.line("");
    w.doc("Panics with the message of the error, at the place of the caller.");
    w.line("#[track_caller]");
    w.line("#[inline]");
    w.line("fn unwrap<T>(result: Result<T>) -> T {");
    w.line("match result {");
    w.line("Ok(value) => value,");
    w.line("Err(error) => panic!(\"{error}\"),");
    w.line("}");
    w.line("}");
    Ok(())
}

/// Writes the module that has what Python has in `torch`, and no more. The others are in `torch.nn` and
/// `torch.linalg` there, or for internal use.
fn write_torch(w: &mut Writer, operators: &[&Operator]) -> Result<()> {
    let (mut functions, mut options) = (Vec::new(), Vec::new());
    for operator in operators.iter().filter(|o| !takes_dimname(&o.f.func)) {
        // unique_dim is native only. The public interface is unique with dim.
        let is_function = is_py_torch_function(operator.f) && operator.rust_name != "unique_dim";
        let is_method = operator.f.variants.contains(&Variant::Method);
        let has_options = options_type(operator)?.is_some();
        if is_function {
            functions.extend(function_names(operator.rust_name, has_options));
        }
        if has_options && (is_function || is_method) && !operator.rust_name.starts_with('_') {
            options.push(options_name(operator.rust_name));
        }
    }
    w.doc(
        "The functions that Python has in the module `torch`, with the optional arguments of these",
    );
    w.doc("functions and of the methods.");
    w.line("pub mod torch {");
    w.line("#[doc(inline)]");
    w.line(format!("pub use super::functions::{{{}}};", functions.join(", ")));
    w.line("#[doc(inline)]");
    w.line(format!("pub use super::options::{{{}}};", options.join(", ")));
    w.line("}");
    Ok(())
}

/// How a user gives an argument.
struct ApiType {
    declared: String,
    has_lifetime: bool,
    /// Whether the function first converts the argument with `into`.
    is_converted: bool,
}

/// The type of a parameter. It accepts more than the operator takes: any number for a `Scalar`,
/// an array for a list, and one integer for a list with a fixed length.
fn parameter_type(p: &Parameter) -> Result<ApiType> {
    let converted = |ty: String, has_lifetime| ApiType {
        declared: format!("impl Into<{ty}>"),
        has_lifetime,
        is_converted: true,
    };
    Ok(match (&p.ty, p.size) {
        (Ty::Scalar, _) => converted("Scalar".to_owned(), false),
        (Ty::List(elem), None) if **elem == Ty::Int => converted("IntArrayRef<'a>".into(), true),
        (Ty::List(elem), Some(size)) if **elem == Ty::Int => {
            converted(format!("ExpandingArray<'a, {size}>"), true)
        }
        (Ty::Optional(elem), size) if **elem == Ty::Int.list() => match size {
            None => converted("OptionalIntArrayRef<'a>".to_owned(), true),
            Some(size) => converted(format!("OptionalExpandingArray<'a, {size}>"), true),
        },
        (ty, _) => ApiType { declared: ty.parameter()?, has_lifetime: false, is_converted: false },
    })
}

/// The argument of the operator, from a value that a user gave.
fn pass(p: &Parameter, value: &str) -> String {
    match &p.ty {
        Ty::List(elem) if **elem == Ty::Int => format!("&{value}"),
        Ty::Optional(elem) if **elem == Ty::Int.list() => format!("{value}.as_deref()"),
        _ => value.to_owned(),
    }
}

fn field_type(p: &Parameter) -> Result<String> {
    Ok(match (&p.ty, p.size) {
        (Ty::List(elem), size) if **elem == Ty::Int => match size {
            None => "IntArrayRef<'a>".to_owned(),
            Some(size) => format!("ExpandingArray<'a, {size}>"),
        },
        (Ty::Optional(elem), size) if **elem == Ty::Int.list() => match size {
            None => "Option<IntArrayRef<'a>>".to_owned(),
            Some(size) => format!("Option<ExpandingArray<'a, {size}>>"),
        },
        (ty, _) => ty.field()?,
    })
}

fn field_default(p: &Parameter) -> Result<String> {
    let default = defaults::parameter(p.argument)?;
    Ok(match (&p.ty, p.size) {
        (Ty::List(elem), size) if **elem == Ty::Int => match default.strip_prefix('&') {
            Some("[]") if size.is_some() => "ExpandingArray::default()".to_owned(),
            Some("[]") => "IntArrayRef::default()".to_owned(),
            _ if size.is_some() && !p.argument.default.as_deref().unwrap_or("").contains('[') => {
                format!("ExpandingArray::from({})", p.argument.default.as_deref().unwrap_or(""))
            }
            Some(items) => format!("{items}.into()"),
            None => default,
        },
        _ => default,
    })
}

fn optional<'p, 'a>(operator: &'p Operator<'a>) -> impl Iterator<Item = &'p Parameter<'a>> {
    operator.parameters.iter().filter(|p| p.argument.default.is_some())
}

/// The type of the structure for the optional arguments, if there are any.
fn options_type(operator: &Operator) -> Result<Option<String>> {
    let mut fields = Vec::new();
    for p in optional(operator) {
        fields.push(field_type(p)?);
    }
    let name = options_name(operator.rust_name);
    let lifetime = if fields.iter().any(|ty| ty.contains("'a")) { "<'a>" } else { "" };
    Ok((!fields.is_empty()).then(|| format!("{name}{lifetime}")))
}

/// Leaves overloads with named dimensions out of the documentation, because they only return an error.
fn hide_from_users(w: &mut Writer, operator: &Operator) {
    if takes_dimname(&operator.f.func) {
        w.line("#[doc(hidden)]");
    }
}

fn write_options(w: &mut Writer, operator: &Operator) -> Result<()> {
    let Some(ty) = options_type(operator)? else { return Ok(()) };
    let mut defaults = Vec::new();
    for p in optional(operator) {
        defaults.push((p, field_default(p)?));
    }
    let is_derived = defaults.iter().all(|(_, default)| {
        let empty = ["None", "false", "0", "0.0", "\"\""];
        empty.contains(&default.as_str()) || default.ends_with("::default()")
    });
    w.line("");
    w.doc(format!("Optional arguments of `{}`.", operator.f.func));
    hide_from_users(w, operator);
    w.line(if is_derived { "#[derive(Clone, Default)]" } else { "#[derive(Clone)]" });
    w.line(format!("pub struct {ty} {{"));
    for (p, _) in &defaults {
        w.line(format!("pub {}: {},", p.name, field_type(p)?));
    }
    w.line("}");
    if is_derived {
        return Ok(());
    }
    w.line("");
    let anonymous = ty.replace("'a", "'_");
    w.line(format!("impl Default for {anonymous} {{"));
    w.line("fn default() -> Self {");
    w.line(format!("{} {{", options_name(operator.rust_name)));
    for (p, default) in &defaults {
        w.line(format!("{}: {default},", p.name));
    }
    w.line("}");
    w.line("}");
    w.line("}");
    Ok(())
}

fn write_functions(w: &mut Writer, operator: &Operator, variant: Variant) -> Result<()> {
    let options = options_type(operator)?;
    write_pair(w, operator, variant, None)?;
    if let Some(options) = options {
        write_pair(w, operator, variant, Some(&options))?;
    }
    Ok(())
}

/// Writes the function that panics and the one that returns the error.
fn write_pair(
    w: &mut Writer,
    operator: &Operator,
    variant: Variant,
    options: Option<&str>,
) -> Result<()> {
    let is_method = variant == Variant::Method;
    // The plain function takes only the vector of repeat counts. A method
    // already has an input, so its plain form takes the scalar count.
    let rust_name = if is_method && operator.rust_name == "repeat_interleave_self_int" {
        "repeat_interleave"
    } else {
        operator.rust_name
    };
    let suffix = if options.is_some() { "_opts" } else { "" };
    let mut declarations = Vec::new();
    let mut forwarded = Vec::new();
    let mut conversions = Vec::new();
    let mut arguments = Vec::new();
    let mut has_lifetime = options.is_some_and(|ty| ty.contains("'a"));
    for p in &operator.parameters {
        if let Some(default) = p.default()? {
            arguments.push(match options {
                None => default,
                Some(_) => pass(p, &format!("opts.{}", p.name)),
            });
        } else if is_method && p.argument.name == "self" {
            declarations.push("&self".to_owned());
            arguments.push("self".to_owned());
        } else {
            let ty = parameter_type(p)?;
            has_lifetime |= ty.has_lifetime;
            declarations.push(format!("{}: {}", p.name, ty.declared));
            forwarded.push(p.name.clone());
            if ty.is_converted && p.ty != Ty::Scalar {
                conversions.push(format!("let {0} = {0}.into();", p.name));
                arguments.push(pass(p, &p.name));
            } else {
                let into = if ty.is_converted { ".into()" } else { "" };
                arguments.push(format!("{}{into}", p.name));
            }
        }
    }
    // `self` comes first in a method, although `where.self` has the condition before it.
    declarations.sort_by_key(|declaration| declaration != "&self");
    if let Some(options) = options {
        declarations.push(format!("opts: {options}"));
        forwarded.push("opts".to_owned());
    }
    let lifetime = if has_lifetime { "<'a>" } else { "" };
    let result = operator.result.owned()?;
    let receiver = if is_method { "self." } else { "" };
    let path = if is_method { "Tensor::" } else { "" };

    w.line("");
    w.doc(format!("`{}`", operator.f.func));
    hide_from_users(w, operator);
    w.line("#[track_caller]");
    let head = format!("pub fn {rust_name}{suffix}{lifetime}");
    let returns = if result == "()" { String::new() } else { format!(" -> {result}") };
    w.call(&head, &declarations, &format!("{returns} {{"));
    w.line(format!("unwrap({receiver}try_{rust_name}{suffix}({}))", forwarded.join(", ")));
    w.line("}");
    w.line("");
    w.doc(format!("Like [`{path}{rust_name}{suffix}()`], but returns the error."));
    hide_from_users(w, operator);
    let head = format!("pub fn try_{rust_name}{suffix}{lifetime}");
    w.call(&head, &declarations, &format!(" -> Result<{result}> {{"));
    for conversion in conversions {
        w.line(conversion);
    }
    w.call(&format!("ops::{}::call", operator.rust_name), &arguments, "");
    w.line("}");
    Ok(())
}
