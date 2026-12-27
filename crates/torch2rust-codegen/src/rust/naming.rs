// SPDX-License-Identifier: BSD-3-Clause

//! The names of operators in Rust, C and Python.
//!
//! Rust has no overloading. Among the overloads of an operator one gets the plain name: the one
//! without an overload name, else `Tensor`, else the first that neither takes named dimensions nor
//! writes into an `out` argument. The others append their overload name in lower case, as in
//! `sum_dim_intlist` for `sum.dim_IntList`. This also gives `add__scalar` for `add_.Scalar`.

use crate::torchgen::model::{BaseTy, FunctionSchema, NativeFunction, OperatorName};
use crate::torchgen::utils::OrderedMap;
use std::collections::HashMap;

/// Operators for which another overload is more useful under the plain name.
const PREFERRED_OVERLOADS: &[(&str, &str)] =
    &[("pow", "Tensor_Scalar"), ("norm", "Scalar"), ("stft", "center")];

/// Names that would be keywords.
const RENAMED: &[(&str, &str)] = &[("where", "where_condition")];

pub fn takes_dimname(func: &FunctionSchema) -> bool {
    func.schema_order_arguments().any(|a| a.type_.is_base_ty_like(BaseTy::Dimname))
}

/// The name of every operator. The functions must be in the order of the yaml.
pub fn rust_names<'a>(
    functions: impl IntoIterator<Item = &'a NativeFunction>,
) -> HashMap<OperatorName, String> {
    let mut overloads: OrderedMap<String, Vec<&FunctionSchema>> = OrderedMap::default();
    for f in functions {
        overloads.get_or_default(f.func.name.name.to_string()).push(&f.func);
    }
    let mut names = HashMap::new();
    for (base, overloads) in overloads.iter() {
        let find = |name: &str| overloads.iter().find(|func| func.name.overload_name == name);
        let preferred = PREFERRED_OVERLOADS.iter().find(|(name, _)| name == base);
        let plain = preferred
            .and_then(|(_, overload)| find(overload))
            .or_else(|| find(""))
            .or_else(|| find("Tensor"))
            .or_else(|| overloads.iter().find(|f| !takes_dimname(f) && !f.is_out_fn()));
        for func in overloads {
            let overload = &func.name.overload_name;
            // Keep the plain name for Python's Tensor.scatter_reduce (scatter_reduce.two).
            let name = if base == "stft" && overload.is_empty() {
                "_stft".to_owned()
            } else if base == "scatter" && overload == "reduce" {
                "scatter_with_reduce".to_owned()
            } else if plain.is_some_and(|plain| plain.name == func.name) {
                let renamed = RENAMED.iter().find(|(name, _)| name == base);
                renamed.map_or(base.as_str(), |(_, name)| name).to_owned()
            } else if overload.is_empty() {
                base.clone()
            } else {
                format!("{base}_{}", overload.to_lowercase())
            };
            names.insert(func.name.clone(), name);
        }
    }
    names
}

/// The keywords of Rust, also those that are only reserved.
const KEYWORDS: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
    "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl",
    "in", "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref",
    "return", "self", "static", "struct", "super", "trait", "true", "try", "type", "typeof",
    "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
];

/// The name of an argument or a local variable. `self` cannot be the name of an ordinary
/// argument, and capitals are for types.
pub fn variable(name: &str) -> String {
    let name = name.to_lowercase();
    if KEYWORDS.contains(&name.as_str()) { format!("{name}_") } else { name }
}

/// The name of something that belongs to an argument, such as `self_ix`.
pub fn derived_variable(name: &str, suffix: &str) -> String {
    format!("{}_{suffix}", name.trim_end_matches('_').to_lowercase())
}

/// The name of a type that belongs to an operator: `SumDimIntlist` for `sum_dim_intlist` and
/// `AddInplaceScalar` for `add__scalar`.
pub fn camel_case(name: &str) -> String {
    // `_conj` and `conj` are different operators.
    let rest = name.trim_start_matches('_');
    let mut result = "_".repeat(name.len() - rest.len());
    for part in rest.split('_') {
        // The underscore at the end of an in-place operator leaves an empty part.
        let part = if part.is_empty() { "inplace" } else { part };
        let mut chars = part.chars();
        result.extend(chars.next().map(|c| c.to_ascii_uppercase()));
        result.push_str(chars.as_str());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_have_camel_case_names() {
        for (name, expected) in [
            ("softmax", "Softmax"),
            ("sum_dim_intlist", "SumDimIntlist"),
            ("_log_softmax", "_LogSoftmax"),
            ("add_", "AddInplace"),
            ("add__scalar", "AddInplaceScalar"),
        ] {
            assert_eq!(camel_case(name), expected);
        }
    }
}
