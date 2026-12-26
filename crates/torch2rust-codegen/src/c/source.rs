// SPDX-License-Identifier: BSD-3-Clause

//! Reads from Rust code what a program in C can use.
//!
//! These become declarations:
//!
//! - `extern "C"` functions with `#[unsafe(no_mangle)]`,
//! - `#[repr(C)]` structures, whose fields C can see, and other public structures, of which it only has
//!   pointers,
//! - public aliases of integers and of functions,
//! - public constants that are integers.
//!
//! All of them have names that begin with `t2r_` or `T2R_`. Documentation becomes comments. Anything public
//! with such a name that has no counterpart in C is an error.

use crate::{Error, Result, bail, ensure};
use syn::{Attribute, Expr, Field, Fields, FnArg, ItemFn, Lit, Meta, Pat, ReturnType, Visibility};

/// A file: its documentation and its declarations, in their order.
pub struct Source {
    pub doc: Vec<String>,
    pub items: Vec<Item>,
}

pub struct Item {
    pub doc: Vec<String>,
    pub name: String,
    pub kind: Kind,
}

pub enum Kind {
    Constant {
        value: String,
    },
    /// Another name for a number.
    Alias {
        ty: String,
    },
    /// A function that the program passes.
    Callback {
        result: String,
        parameters: Vec<String>,
    },
    Opaque,
    Structure {
        fields: Vec<Item>,
    },
    /// A field of a structure, as C declares it.
    Field {
        declaration: String,
    },
    Function {
        result: String,
        parameters: Vec<String>,
    },
}

/// Whether the name belongs to the interface.
fn is_ours(name: &str) -> bool {
    name.to_ascii_lowercase().starts_with(super::functions::PREFIX)
}

impl Source {
    pub fn parse(code: &str) -> Result<Source> {
        let file = syn::parse_file(code).map_err(|error| Error::new(error.to_string()))?;
        let mut items = Vec::new();
        for item in &file.items {
            items.extend(parse_item(item)?);
        }
        Ok(Source { doc: doc(&file.attrs), items })
    }
}

fn parse_item(item: &syn::Item) -> Result<Option<Item>> {
    let is_public = |visibility: &Visibility| matches!(visibility, Visibility::Public(_));
    let (attrs, name, kind) = match item {
        syn::Item::Fn(function) if has_no_mangle(&function.attrs) => {
            (&function.attrs, function.sig.ident.to_string(), parse_function(function)?)
        }
        syn::Item::Fn(function) if is_public(&function.vis) => {
            let name = function.sig.ident.to_string();
            ensure!(!is_ours(&name), "{name} is not exported");
            return Ok(None);
        }
        syn::Item::Const(constant) if is_public(&constant.vis) => {
            let value = match &*constant.expr {
                Expr::Lit(literal) => match &literal.lit {
                    Lit::Int(value) => value.base10_digits().to_owned(),
                    _ => bail!("{} is no integer", constant.ident),
                },
                _ => bail!("{} is not written as an integer", constant.ident),
            };
            (&constant.attrs, constant.ident.to_string(), Kind::Constant { value })
        }
        syn::Item::Type(alias) if is_public(&alias.vis) => {
            let name = alias.ident.to_string();
            let kind = match callback(&alias.ty) {
                Some(function) => Kind::Callback {
                    result: return_type(&function.output)?,
                    parameters: function
                        .inputs
                        .iter()
                        .map(|input| {
                            let Some((ident, _)) = &input.name else {
                                bail!("a parameter of {name} has no name")
                            };
                            declare(&input.ty, &c_name(&ident.to_string()))
                        })
                        .collect::<Result<_>>()?,
                },
                None => Kind::Alias { ty: c_type(&alias.ty)? },
            };
            (&alias.attrs, name, kind)
        }
        syn::Item::Struct(structure) if is_public(&structure.vis) => {
            let is_visible = structure.attrs.iter().any(|a| {
                a.path().is_ident("repr")
                    && a.parse_args::<syn::Path>().is_ok_and(|path| path.is_ident("C"))
            });
            let kind = match &structure.fields {
                Fields::Named(fields) if is_visible => Kind::Structure {
                    fields: fields.named.iter().map(parse_field).collect::<Result<_>>()?,
                },
                _ => Kind::Opaque,
            };
            (&structure.attrs, structure.ident.to_string(), kind)
        }
        syn::Item::Union(union) if is_public(&union.vis) => {
            bail!("the union {} has to be inside of a structure", union.ident)
        }
        syn::Item::Static(item) if is_public(&item.vis) => {
            bail!("{} would be a variable of the library", item.ident)
        }
        _ => return Ok(None),
    };
    ensure!(is_ours(&name), "{name} does not begin with {}", super::functions::PREFIX);
    Ok(Some(Item { doc: doc(attrs), name, kind }))
}

fn has_no_mangle(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        a.path().is_ident("no_mangle")
            || (a.path().is_ident("unsafe")
                && a.parse_args::<syn::Path>().is_ok_and(|path| path.is_ident("no_mangle")))
    })
}

fn parse_function(function: &ItemFn) -> Result<Kind> {
    let signature = &function.sig;
    let abi = signature.abi.as_ref().and_then(|abi| abi.name.as_ref());
    ensure!(
        abi.is_some_and(|abi| abi.value() == "C"),
        "{} has not the calling convention of C",
        signature.ident
    );
    let mut parameters = Vec::new();
    for input in &signature.inputs {
        let FnArg::Typed(input) = input else { bail!("{} has a receiver", signature.ident) };
        let Pat::Ident(name) = &*input.pat else {
            bail!("a parameter of {} has no name", signature.ident)
        };
        parameters.push(declare(&input.ty, &c_name(&name.ident.to_string()))?);
    }
    Ok(Kind::Function { result: return_type(&signature.output)?, parameters })
}

fn parse_field(field: &Field) -> Result<Item> {
    let name = field.ident.as_ref().map(|name| c_name(&name.to_string())).unwrap_or_default();
    let declaration = declare(&field.ty, &name)?;
    Ok(Item { doc: doc(&field.attrs), name, kind: Kind::Field { declaration } })
}

/// The name without what Rust needs for words such as `self` and `type`.
fn c_name(name: &str) -> String {
    let name = name.strip_prefix("r#").unwrap_or(name);
    name.strip_suffix('_').unwrap_or(name).to_owned()
}

fn return_type(output: &ReturnType) -> Result<String> {
    match output {
        ReturnType::Default => Ok("void".to_owned()),
        ReturnType::Type(_, ty) => c_type(ty),
    }
}

/// The function in `Option<unsafe extern "C" fn(…)>`.
fn callback(ty: &syn::Type) -> Option<&syn::TypeBareFn> {
    let syn::Type::Path(path) = ty else { return None };
    let last = path.path.segments.last().filter(|segment| segment.ident == "Option")?;
    let syn::PathArguments::AngleBracketed(arguments) = &last.arguments else { return None };
    match arguments.args.first()? {
        syn::GenericArgument::Type(syn::Type::BareFn(function)) => Some(function),
        _ => None,
    }
}

/// `int64_t dim` or `const t2r_bool output_mask[3]`.
fn declare(ty: &syn::Type, name: &str) -> Result<String> {
    if let syn::Type::Array(array) = ty {
        return declare_array(array, "", name);
    }
    if let syn::Type::Ptr(pointer) = ty
        && let syn::Type::Array(array) = &*pointer.elem
    {
        // C passes the address of the first element for it.
        let constness = if pointer.mutability.is_none() { "const " } else { "" };
        return declare_array(array, constness, name);
    }
    Ok(format!("{} {name}", c_type(ty)?))
}

fn declare_array(array: &syn::TypeArray, constness: &str, name: &str) -> Result<String> {
    let Expr::Lit(syn::ExprLit { lit: Lit::Int(size), .. }) = &array.len else {
        bail!("the length of {name} is not written as an integer")
    };
    Ok(format!("{constness}{} {name}[{}]", c_type(&array.elem)?, size.base10_digits()))
}

fn c_type(ty: &syn::Type) -> Result<String> {
    match ty {
        syn::Type::Ptr(pointer) => {
            let target = c_type(&pointer.elem)?;
            Ok(match (pointer.mutability.is_none(), &*pointer.elem) {
                (false, _) => format!("{target}*"),
                // `const` stands on the right of a pointer that does not change.
                (true, syn::Type::Ptr(_)) => format!("{target} const*"),
                (true, _) => format!("const {target}*"),
            })
        }
        syn::Type::Path(path) => {
            let segment = path.path.segments.last();
            let name = segment.map(|segment| segment.ident.to_string()).unwrap_or_default();
            Ok(match name.as_str() {
                "i32" => "int32_t",
                "u32" => "uint32_t",
                "i64" => "int64_t",
                "u64" => "uint64_t",
                "f32" => "float",
                "f64" => "double",
                "usize" => "size_t",
                "c_char" => "char",
                "c_void" => "void",
                name if name.starts_with(super::functions::PREFIX) => name,
                other => bail!("the interface has no type for {other}"),
            }
            .to_owned())
        }
        _ => bail!("the interface has a type that C does not have"),
    }
}

/// The lines of a documentation comment.
fn doc(attrs: &[Attribute]) -> Vec<String> {
    let mut lines = Vec::new();
    for attribute in attrs.iter().filter(|a| a.path().is_ident("doc")) {
        if let Meta::NameValue(value) = &attribute.meta
            && let Expr::Lit(syn::ExprLit { lit: Lit::Str(text), .. }) = &value.value
        {
            let text = text.value();
            lines
                .extend(text.lines().map(|line| line.strip_prefix(' ').unwrap_or(line).to_owned()));
            if text.is_empty() {
                lines.push(String::new());
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn functions(code: &str) -> Vec<String> {
        let source = Source::parse(code).unwrap();
        let text = |item: &Item| match &item.kind {
            Kind::Function { result, parameters } => {
                format!("{result} {}({})", item.name, parameters.join(", "))
            }
            _ => item.name.clone(),
        };
        source.items.iter().map(text).collect()
    }

    #[test]
    fn signatures_become_those_of_c() {
        let code = "#[unsafe(no_mangle)]
            pub unsafe extern \"C\" fn t2r_f(
                self_: *const t2r_tensor, sizes: *const i64, sizes_len: usize,
                items: *const *mut t2r_tensor, names: *const *const c_char, r#type: i32,
                mask: *const [t2r_bool; 3], pair: *mut [i64; 2], result: *mut *mut *mut t2r_tensor,
                all: *mut *mut *const c_char, data: *mut c_void,
            ) -> t2r_status { 0 }
            #[unsafe(no_mangle)]
            pub extern \"C\" fn t2r_free(x: *mut t2r_tensor) {}
            fn helper() {}";
        assert_eq!(
            functions(code),
            [
                "t2r_status t2r_f(const t2r_tensor* self, const int64_t* sizes, size_t sizes_len, \
                 t2r_tensor* const* items, const char* const* names, int32_t type, \
                 const t2r_bool mask[3], int64_t pair[2], t2r_tensor*** result, \
                 const char*** all, void* data)",
                "void t2r_free(t2r_tensor* x)"
            ]
        );
    }

    #[test]
    fn what_c_cannot_have_is_an_error() {
        for code in [
            "#[unsafe(no_mangle)] pub extern \"C\" fn other(x: i32) {}",
            "#[unsafe(no_mangle)] pub fn t2r_f(x: i32) {}",
            "#[unsafe(no_mangle)] pub extern \"C\" fn t2r_f(x: bool) {}",
            "#[unsafe(no_mangle)] pub extern \"C\" fn t2r_f(x: &i64) {}",
            "pub extern \"C\" fn t2r_f(x: i32) {}",
            "pub const T2R_X: i32 = 1 + 1;",
            "pub struct Other;",
        ] {
            assert!(Source::parse(code).is_err(), "{code}");
        }
    }
}
