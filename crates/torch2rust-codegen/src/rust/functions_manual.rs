// SPDX-License-Identifier: BSD-3-Clause

//! The signatures of the functions in `FunctionsManual.h`, which the formulas call and the autograd
//! crate writes by hand.
//!
//! They are read from the original header. It is a list of plain declarations, so this needs little
//! of C++.

use crate::rust::naming;
use crate::rust::types::Ty;
use crate::{Error, Result, bail};
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    pub name: String,
    pub ty: Ty,
    /// The text of the default in C++.
    pub default: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManualFunction {
    /// The name in the original. Overloads share it.
    pub name: String,
    pub rust_name: String,
    pub parameters: Vec<Parameter>,
    pub result: Ty,
}

/// Names for the overloads after the first, in the order of the header. The two instances of a
/// template count as overloads, first the one for `Tensor` and then that for `Scalar`.
const OVERLOADS: &[(&str, &[&str])] = &[
    ("norm_backward", &["norm_backward_dim"]),
    ("norm_jvp", &["norm_jvp_dim"]),
    ("pow_backward_exponent", &["pow_backward_exponent_scalar"]),
    ("mul_tensor_backward", &["mul_tensor_backward_scalar"]),
    ("div_tensor_self_backward", &["div_tensor_self_backward_scalar"]),
    ("sum_backward", &["sum_backward_dims"]),
    ("prod_backward", &["prod_backward_dim"]),
    ("unsqueeze_to", &["unsqueeze_to_dim", "unsqueeze_to_dims"]),
    ("clamp_backward", &["clamp_backward_tensor"]),
    ("clamp_jvp", &["clamp_jvp_tensor"]),
    ("copy_range", &["copy_range_list"]),
];

/// Functions that return an undefined tensor for some arguments, which the declaration does not say.
const MAYBE_UNDEFINED: &[&str] =
    &["linalg_vector_norm_backward", "norm_backward", "scatter_reduce_jvp"];

impl ManualFunction {
    /// Reads all declarations of the header.
    pub fn parse_header(text: &str) -> Result<Vec<ManualFunction>> {
        let mut functions: Vec<ManualFunction> = Vec::new();
        for declaration in declarations(text) {
            let context =
                |e: Error| Error::new(format!("in FunctionsManual.h: {declaration}: {e}"));
            for instance in instances(&declaration) {
                let Some(function) = parse_declaration(&instance).map_err(context)? else {
                    continue;
                };
                functions.push(function);
            }
        }
        for i in 0..functions.len() {
            let earlier = functions[..i].iter().filter(|f| f.name == functions[i].name).count();
            if earlier > 0 {
                let name = &functions[i].name;
                let overload = OVERLOADS
                    .iter()
                    .find(|(overloaded, _)| overloaded == name)
                    .and_then(|(_, names)| names.get(earlier - 1));
                let Some(overload) = overload else {
                    bail!("overload {} of {name} in FunctionsManual.h needs a name", earlier + 1);
                };
                functions[i].rust_name = (*overload).to_owned();
            }
        }
        Ok(functions)
    }

    /// `(a: &Tensor, b: i64) -> Result<Tensor>`.
    pub fn signature(&self, prefix: &str) -> Result<String> {
        let mut signature = String::from("(");
        for (i, p) in self.parameters.iter().enumerate() {
            let separator = if i == 0 { "" } else { ", " };
            let name = naming::variable(&p.name);
            write!(signature, "{separator}{prefix}{name}: {}", p.ty.parameter()?)
                .expect("a string can be written");
        }
        Ok(format!("{signature}) -> Result<{}>", self.result.owned()?))
    }

    /// The type of a pointer to the function.
    pub fn pointer_type(&self) -> Result<String> {
        let types = self.parameters.iter().map(|p| p.ty.parameter()).collect::<Result<Vec<_>>>()?;
        Ok(format!("fn({}) -> Result<{}>", types.join(", "), self.result.owned()?))
    }
}

/// Splits the header at the semicolons outside of braces and drops comments, directives and
/// anything with a body.
fn declarations(text: &str) -> Vec<String> {
    let mut plain = String::new();
    for line in text.lines().filter(|line| !line.trim_start().starts_with('#')) {
        let line = line.split_once("//").map_or(line, |(code, _)| code);
        plain.push_str(line);
        plain.push(' ');
    }
    while let Some(start) = plain.find("/*") {
        let end = plain[start..].find("*/").map_or(plain.len(), |end| start + end + 2);
        plain.replace_range(start..end, "");
    }
    let inside = plain.split_once("namespace torch::autograd::generated::details {");
    let mut result = Vec::new();
    let mut current = String::new();
    let mut depth = 0i32;
    for c in inside.map_or("", |(_, inside)| inside).chars() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                current.clear();
            }
            ';' if depth == 0 => result.push(std::mem::take(&mut current)),
            c => current.push(c),
        }
    }
    let words = |text: String| text.split_whitespace().collect::<Vec<_>>().join(" ");
    result.into_iter().map(words).filter(|text| text.contains('(')).collect()
}

fn instances(declaration: &str) -> Vec<String> {
    match declaration.strip_prefix("template <typename T> ") {
        Some(generic) => ["const Tensor&", "const Scalar&"]
            .iter()
            .map(|ty| generic.replace(" T ", &format!(" {ty} ")))
            .collect(),
        None => vec![declaration.to_owned()],
    }
}

fn parse_declaration(text: &str) -> Result<Option<ManualFunction>> {
    let text = text.strip_prefix("TORCH_API ").unwrap_or(text);
    let (head, parameters) = text
        .strip_suffix(')')
        .and_then(|text| text.split_once('('))
        .ok_or_else(|| Error::new("not a declaration"))?;
    let (result, name) = head.rsplit_once(' ').ok_or_else(|| Error::new("no result"))?;
    if result == "void" {
        return Ok(None);
    }
    let mut parsed = Vec::new();
    for (i, parameter) in split_outside_brackets(parameters).into_iter().enumerate() {
        let (parameter, default) = match parameter.split_once('=') {
            Some((parameter, default)) => (parameter.trim(), Some(default.trim().to_owned())),
            None => (parameter, None),
        };
        let (ty, name) = match parameter.rsplit_once(' ') {
            Some((ty, name)) if !name.ends_with(['&', '>']) => (ty, name.to_owned()),
            // Only a comment names the parameter.
            _ => (parameter, format!("argument{i}")),
        };
        let ty = parse_type(ty)?;
        parsed.push(Parameter { name, ty, default });
    }
    // The elements of a tuple belong to inputs that may need no gradient.
    let result = match parse_type(result)? {
        Ty::Tuple(items) => Ty::Tuple(
            items.into_iter().map(|ty| if ty == Ty::Tensor { ty.optional() } else { ty }).collect(),
        ),
        Ty::Tensor if MAYBE_UNDEFINED.contains(&name) => Ty::Tensor.optional(),
        ty => ty,
    };
    let name = name.to_owned();
    Ok(Some(ManualFunction { rust_name: rust_name(&name), name, parameters: parsed, result }))
}

/// There are no symbolic integers here, so nothing needs to tell the two kinds apart.
fn rust_name(name: &str) -> String {
    naming::variable(name.strip_suffix("_symint").unwrap_or(name))
}

fn split_outside_brackets(text: &str) -> Vec<&str> {
    let (mut depth, mut start, mut parts) = (0, 0, Vec::new());
    for (i, c) in text.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(text[start..].trim());
    parts.retain(|part| !part.is_empty());
    parts
}

fn parse_type(text: &str) -> Result<Ty> {
    let text = text.trim().trim_end_matches('&').trim();
    let text = text.strip_suffix(" const").unwrap_or(text);
    let text = text.strip_prefix("const ").unwrap_or(text).trim_start_matches("::");
    let name = ["torch::autograd::", "torch::", "at::", "c10::", "std::"]
        .iter()
        .find_map(|namespace| text.strip_prefix(namespace))
        .unwrap_or(text);
    if let Some((template, arguments)) = name.strip_suffix('>').and_then(|n| n.split_once('<')) {
        let arguments = split_outside_brackets(arguments);
        return Ok(match (template, arguments.as_slice()) {
            ("optional", [elem]) => parse_type(elem)?.optional(),
            ("OptionalArrayRef", [elem]) => parse_type(elem)?.list().optional(),
            // A list of gradients, some of which can be undefined.
            ("vector", [elem]) if elem.ends_with("Variable") => Ty::Tensor.optional().list(),
            ("vector" | "ArrayRef" | "List", [elem]) => parse_type(elem)?.list(),
            ("array", [elem, size]) => {
                let size = size.parse().map_err(|_| Error::new(format!("size {size}")))?;
                Ty::Array(Box::new(parse_type(elem)?), size)
            }
            ("tuple", items) => {
                Ty::Tuple(items.iter().map(|item| parse_type(item)).collect::<Result<_>>()?)
            }
            _ => bail!("unknown type `{text}`"),
        });
    }
    Ok(match name {
        "Tensor" => Ty::Tensor,
        "variable_list" => Ty::Tensor.optional().list(),
        "TensorList" | "ITensorListRef" => Ty::Tensor.list(),
        "Scalar" => Ty::Scalar,
        "int64_t" | "int" | "size_t" | "SymInt" => Ty::Int,
        "double" => Ty::Float,
        "bool" => Ty::Bool,
        "string_view" | "char*" => Ty::Str,
        "ScalarType" => Ty::ScalarType,
        "Layout" => Ty::Layout,
        "MemoryFormat" => Ty::MemoryFormat,
        "TensorOptions" => Ty::TensorOptions,
        "TensorGeometry" => Ty::TensorGeometry,
        "IntArrayRef" | "SymIntArrayRef" => Ty::Int.list(),
        "OptionalIntArrayRef" => Ty::Int.list().optional(),
        _ => bail!("unknown type `{text}`"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarations_become_signatures() {
        let functions = ManualFunction::parse_header(crate::FUNCTIONS_MANUAL).unwrap();
        let signature = |name: &str| {
            let f = functions.iter().find(|f| f.rust_name == name).unwrap();
            f.signature("").unwrap()
        };
        assert_eq!(
            signature("mul_tensor_backward_scalar"),
            "(grad: &Tensor, other: Scalar, self_st: ScalarType) -> Result<Tensor>"
        );
        assert_eq!(
            signature("split_backward"),
            "(grads: &[Option<Tensor>], split_size: i64, dim: i64, sizes: &[i64], \
             options: TensorOptions) -> Result<Tensor>"
        );
        assert_eq!(
            signature("clamp_backward_min_max"),
            "(grad: &Tensor, self_: &Tensor, min: &Tensor, max: &Tensor, argument4: [bool; 2]) -> \
             Result<(Option<Tensor>, Option<Tensor>)>"
        );
        assert_eq!(
            signature("cat_tensors_backward"),
            "(grad: &Tensor, sizes: &[DimVector], dtypes: &[ScalarType], dim: i64) -> \
             Result<Vec<Tensor>>"
        );
        assert!(signature("norm_backward_dim").ends_with("-> Result<Option<Tensor>>"));
        assert_eq!(functions.iter().filter(|f| f.name == "unsqueeze_to").count(), 3);
    }
}
