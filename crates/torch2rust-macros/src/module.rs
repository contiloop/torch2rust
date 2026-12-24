// SPDX-License-Identifier: BSD-3-Clause

//! `#[derive(Module)]`.

use crate::error;
use proc_macro2::TokenStream;
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::{
    Attribute, Data, DeriveInput, Expr, Field, Fields, GenericParam, Generics, Ident, Path, Result,
    parse_quote,
};

/// `#[module(...)]` at the structure.
struct Options {
    /// `crate = "path"`: where the trait is.
    path: Path,
    /// `version = 2`: what [`Module::version`] returns.
    version: Option<Expr>,
    /// `extra_repr`: the structure has a method of this name.
    has_extra_repr: bool,
    /// `upgrade_state`: as above.
    has_upgrade_state: bool,
}

impl Options {
    fn parse(attributes: &[Attribute], default_path: Path) -> Result<Options> {
        let mut options = Options {
            path: default_path,
            version: None,
            has_extra_repr: false,
            has_upgrade_state: false,
        };
        for attribute in attributes.iter().filter(|a| a.path().is_ident("module")) {
            attribute.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    options.path = meta.value()?.parse::<syn::LitStr>()?.parse()?;
                } else if meta.path.is_ident("version") {
                    options.version = Some(meta.value()?.parse()?);
                } else if meta.path.is_ident("extra_repr") {
                    options.has_extra_repr = true;
                } else if meta.path.is_ident("upgrade_state") {
                    options.has_upgrade_state = true;
                } else {
                    return Err(meta.error(
                        "a structure can have `#[module(version = 2)]`, `#[module(extra_repr)]`, \
                         `#[module(upgrade_state)]` and `#[module(crate = \"path\")]`; \
                         `#[module(skip)]` belongs to a field",
                    ));
                }
                Ok(())
            })?;
        }
        Ok(options)
    }
}

/// Whether the field has `#[module(skip)]`.
fn is_skipped(field: &Field) -> Result<bool> {
    let mut is_skipped = false;
    for attribute in field.attrs.iter().filter(|a| a.path().is_ident("module")) {
        attribute.parse_nested_meta(|meta| {
            if !meta.path.is_ident("skip") {
                return Err(meta.error("a field can only have `#[module(skip)]`"));
            }
            is_skipped = true;
            Ok(())
        })?;
    }
    Ok(is_skipped)
}

/// Looks for the type parameters of the structure in the type of a field.
struct FindParameters<'a> {
    parameters: &'a [&'a Ident],
    is_found: bool,
}

impl Visit<'_> for FindParameters<'_> {
    fn visit_ident(&mut self, ident: &Ident) {
        self.is_found |= self.parameters.contains(&ident);
    }
}

/// Adds what a type parameter must fulfil, so that `struct Residual<M>(M)` needs no bounds.
fn add_bounds(generics: &mut Generics, fields: &[&Field], path: &Path) {
    let own = generics.clone();
    let parameters: Vec<&Ident> = own.type_params().map(|parameter| &parameter.ident).collect();
    let predicates = &mut generics.make_where_clause().predicates;
    for parameter in &parameters {
        predicates
            .push(parse_quote!(#parameter: ::core::marker::Send + ::core::marker::Sync + 'static));
    }
    for ty in fields.iter().map(|field| &field.ty) {
        let mut find = FindParameters { parameters: &parameters, is_found: false };
        find.visit_type(ty);
        if find.is_found {
            predicates.push(parse_quote!(#ty: #path::ModuleField));
        }
    }
}

pub fn expand(input: &DeriveInput, default_path: Path) -> Result<TokenStream> {
    let Options { path, version, has_extra_repr, has_upgrade_state } =
        Options::parse(&input.attrs, default_path)?;
    let Data::Struct(data) = &input.data else {
        return Err(error(
            "`Module` can only be derived for a `struct`. To choose between modules when the program \
             runs, use a field of the type `Arc<dyn Layer>`",
        ));
    };
    if let Some(parameter) = input.generics.params.iter().find_map(|parameter| match parameter {
        GenericParam::Lifetime(parameter) => Some(parameter),
        _ => None,
    }) {
        let message = "a module owns its parameters, so it cannot have a lifetime";
        return Err(syn::Error::new(parameter.span(), message));
    }

    let mut visits = Vec::new();
    let mut registered = Vec::new();
    for (index, field) in data.fields.iter().enumerate() {
        if is_skipped(field)? {
            continue;
        }
        registered.push(field);
        let index = syn::Index::from(index);
        let (member, name) = match &field.ident {
            Some(ident) => {
                let name = ident.to_string();
                (quote!(#ident), name.strip_prefix("r#").unwrap_or(&name).to_owned())
            }
            None => (quote!(#index), index.index.to_string()),
        };
        // An error about the type points to the type.
        visits.push(quote_spanned! {field.ty.span()=>
            #path::ModuleField::visit(&self.#member, #name, __visit);
        });
    }
    if matches!(data.fields, Fields::Unit) || visits.is_empty() {
        visits.push(quote!(let _ = __visit;));
    }

    let mut generics = input.generics.clone();
    add_bounds(&mut generics, &registered, &path);
    let (impl_generics, _, where_clause) = generics.split_for_impl();
    let (_, type_generics, _) = input.generics.split_for_impl();
    let ident = &input.ident;
    let name = ident.to_string();
    let version = version.map(|version| {
        quote! {
            fn version(&self) -> i64 {
                #version
            }
        }
    });
    let extra_repr = has_extra_repr.then(|| {
        quote! {
            fn extra_repr(&self) -> ::std::string::String {
                #ident::extra_repr(self)
            }
        }
    });
    let upgrade_state = has_upgrade_state.then(|| {
        quote! {
            fn upgrade_state(
                &self,
                __state: &mut #path::__private::Dict,
                __version: ::core::option::Option<i64>,
            ) -> #path::__private::Result<()> {
                #ident::upgrade_state(self, __state, __version)
            }
        }
    });
    Ok(quote! {
        #[automatically_derived]
        impl #impl_generics #path::Module for #ident #type_generics #where_clause {
            fn module_name(&self) -> &str {
                #name
            }

            fn as_module(&self) -> &dyn #path::Module {
                self
            }

            fn visit_members<'__members>(
                &'__members self,
                __visit: &mut dyn ::core::ops::FnMut(&str, #path::Member<'__members>),
            ) {
                #(#visits)*
            }

            #version
            #extra_repr
            #upgrade_state
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(input: &str) -> String {
        let input = syn::parse_str(input).unwrap();
        expand(&input, parse_quote!(::torch2rust::nn)).unwrap_err().to_string()
    }

    #[test]
    fn what_cannot_be_a_module_says_why() {
        for (input, expected) in [
            ("enum Act { Relu, Tanh }", "Arc<dyn Layer>"),
            ("struct Net<'a> { x: &'a f64 }", "lifetime"),
            ("struct Net { #[module(ignore)] x: f64 }", "`#[module(skip)]`"),
            ("#[module(skip)] struct Net { x: f64 }", "belongs to a field"),
            ("#[module(version)] struct Net { x: f64 }", "expected `=`"),
        ] {
            let message = message(input);
            assert!(message.contains(expected), "{message}");
        }
    }

    #[test]
    fn the_path_of_the_trait_can_be_given() {
        let input = syn::parse_str(r#"#[module(crate = "::t2r::nn")] struct Net { r#type: f64 }"#);
        let code = expand(&input.unwrap(), parse_quote!(::torch2rust::nn)).unwrap().to_string();
        assert!(code.contains(":: t2r :: nn :: ModuleField :: visit (& self . r#type , \"type\""));
        assert!(!code.contains("torch2rust"));
    }
}
