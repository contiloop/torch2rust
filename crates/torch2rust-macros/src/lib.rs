// SPDX-License-Identifier: BSD-3-Clause

//! Derive macros for torch2rust modules.
//!
//! The macro exists twice, because the code that it writes has to name the trait by a path. The crate
//! `torch2rust-nn` and the top crate `torch2rust` each export the one with their own path, both under
//! the name `Module`. Its documentation is at the trait.

mod module;

use proc_macro::TokenStream;
use proc_macro2::Span;
use syn::{DeriveInput, parse_macro_input};

fn expand(input: DeriveInput, default_path: &str) -> TokenStream {
    let path = syn::parse_str(default_path).expect("the path is one");
    module::expand(&input, path).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// The derive macro for programs that use the crate `torch2rust`.
#[proc_macro_derive(Module, attributes(module))]
pub fn module(input: TokenStream) -> TokenStream {
    expand(parse_macro_input!(input as DeriveInput), "::torch2rust::nn")
}

/// The derive macro for the crates of torch2rust itself, which use `torch2rust-nn`.
#[proc_macro_derive(ModuleInWorkspace, attributes(module))]
pub fn module_in_workspace(input: TokenStream) -> TokenStream {
    expand(parse_macro_input!(input as DeriveInput), "::torch2rust_nn")
}

/// An error at the whole macro.
fn error(message: &str) -> syn::Error {
    syn::Error::new(Span::call_site(), message)
}
