// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/gen.py (missing: everything that emits C++ or YAML, SelectiveBuilder, get_ns_grouped_kernels)

//! Reads the definitions and checks what no single entry can check. The Rust code is emitted by
//! [`crate::rust`].

use crate::torchgen::model::*;
use crate::torchgen::native_function_generation::{
    Kernels, add_generated_native_functions, pre_group_native_functions,
};
use crate::torchgen::utils::OrderedMap;
use crate::yaml::Yaml;
use crate::{Context, Error, Result, ensure};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub struct ParsedYaml {
    /// The entries of the yaml in their order, followed by the generated ones.
    pub native_functions: Vec<NativeFunction>,
    pub backend_indices: BTreeMap<DispatchKey, BackendIndex>,
}

/// The names of the tags in `tags.yaml`.
pub fn parse_tags_yaml(text: &str) -> Result<BTreeSet<String>> {
    let mut tags = BTreeSet::new();
    for entry in Yaml::parse(text)?.into_list()? {
        let entry = entry.into_map()?;
        let tag = entry.get("tag").and_then(Yaml::as_str);
        let tag = tag.ok_or_else(|| Error::new(format!("line {}: no tag", entry.line)))?;
        let desc = entry.get("desc").and_then(Yaml::as_str).unwrap_or_default();
        ensure!(!desc.is_empty(), "tag `{tag}` must have a description");
        tags.insert(tag.to_owned());
    }
    Ok(tags)
}

pub fn parse_native_yaml(text: &str, tags: &str, path: &'static str) -> Result<ParsedYaml> {
    let valid_tags = parse_tags_yaml(tags)?;
    let mut native_functions = Vec::new();
    let mut kernels = Kernels::new();
    for entry in Yaml::parse(text)?.into_list()? {
        let entry = entry.into_map()?;
        let line = entry.line;
        let func = entry.get("func").and_then(Yaml::as_str).unwrap_or("?").to_owned();
        let (function, dispatch) = NativeFunction::from_yaml(entry, path, &valid_tags)
            .context(|| format!("in {path}:{line}: {func}"))?;
        for (key, metadata) in dispatch {
            let previous =
                kernels.entry(key).or_default().insert(function.func.name.clone(), metadata);
            ensure!(previous.is_none(), "duplicate operator {}", function.func.name);
        }
        native_functions.push(function);
    }
    error_check_native_functions(&native_functions)?;
    add_generated_native_functions(&mut native_functions, &mut kernels)?;
    let backend_indices = kernels
        .into_iter()
        .map(|(key, index)| {
            (key, BackendIndex { dispatch_key: key, use_out_as_primary: true, index })
        })
        .collect();
    Ok(ParsedYaml { native_functions, backend_indices })
}

/// Checks that delegates and the views behind in-place views exist.
fn error_check_native_functions(funcs: &[NativeFunction]) -> Result<()> {
    let by_name: HashMap<&OperatorName, &NativeFunction> =
        funcs.iter().map(|f| (&f.func.name, f)).collect();
    let base_names: BTreeSet<&BaseOperatorName> = funcs.iter().map(|f| &f.func.name.name).collect();
    for f in funcs {
        let name = &f.func.name;
        if let Some(delegate) = &f.structured_delegate {
            let is_structured = by_name.get(delegate).is_some_and(|f| f.structured);
            ensure!(is_structured, "{name} delegates to {delegate}, which is not structured");
        }
        let is_exempt = ["resize_", "resize_as_"].contains(&name.to_string().as_str())
            || name.name.to_string() == "set_";
        if f.tags.contains("inplace_view") && !is_exempt {
            ensure!(name.name.inplace, "{name} has the tag inplace_view, but is not in place");
            let view = BaseOperatorName { inplace: false, ..name.name.clone() };
            ensure!(base_names.contains(&view), "{name} is an in-place view without `{view}`");
        }
    }
    Ok(())
}

/// A function with those that belong to it.
#[derive(Debug, Clone, PartialEq)]
pub enum Grouped<'a, G> {
    Single(&'a NativeFunction),
    Group(G),
}

pub fn get_grouped_by_view_native_functions(
    native_functions: &[NativeFunction],
) -> Result<Vec<Grouped<'_, NativeFunctionsViewGroup<'_>>>> {
    #[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug)]
    enum Kind {
        View(ViewSchemaKind),
        Schema(SchemaKind),
    }
    // The order of the functions in a group matters, because the functions that belong to no view
    // are listed in it.
    let mut groups: OrderedMap<FunctionSchema, Vec<(Kind, &NativeFunction)>> =
        OrderedMap::default();
    for f in native_functions {
        let kind = match f.view_schema_kind()? {
            ViewSchemaKind::NonAliasing => Kind::Schema(f.func.kind()),
            kind => Kind::View(kind),
        };
        let group = groups.get_or_default(f.func.view_signature());
        ensure!(group.iter().all(|(k, _)| *k != kind), "{} is not the only {kind:?}", f.func);
        group.push((kind, f));
    }
    let mut result = Vec::new();
    for group in groups.values_mut() {
        let mut pop = |kind: Kind| {
            let index = group.iter().position(|(k, _)| *k == kind)?;
            Some(group.remove(index).1)
        };
        if let Some(view) = pop(Kind::View(ViewSchemaKind::Aliasing)) {
            let view_inplace = pop(Kind::View(ViewSchemaKind::AliasingInplace));
            let view_copy = pop(Kind::Schema(SchemaKind::Functional));
            let group = NativeFunctionsViewGroup::new(view, view_copy, view_inplace)?;
            result.push(Grouped::Group(group));
        }
        result.extend(group.iter().map(|(_, f)| Grouped::Single(f)));
    }
    Ok(result)
}

pub fn get_grouped_native_functions(
    native_functions: &[NativeFunction],
) -> Result<Vec<Grouped<'_, NativeFunctionsGroup<'_>>>> {
    let mut result = Vec::new();
    for d in pre_group_native_functions(native_functions)?.values() {
        match NativeFunctionsGroup::from_dict(d)? {
            Some(group) => result.push(Grouped::Group(group)),
            None => {
                let mut functions: Vec<_> = d.values().copied().collect();
                functions.sort_by_key(|f| f.loc.line);
                for f in functions {
                    ensure!(!f.is_generated(), "{} belongs to no group", f.func);
                    result.push(Grouped::Single(f));
                }
            }
        }
    }
    Ok(result)
}
