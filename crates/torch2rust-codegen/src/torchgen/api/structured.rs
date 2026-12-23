// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/api/structured.py (missing: argumenttype_type, argument_type, argument)

//! The arguments of the two halves of a structured operator: the function that computes the shape
//! of the result, and the kernel of a backend.

use crate::torchgen::model::{Argument, NativeFunctionsGroup};

/// The kernel gets precomputed values instead of some arguments, and the outputs at the end.
pub fn impl_arguments<'a>(g: &NativeFunctionsGroup<'a>) -> Vec<&'a Argument> {
    let arguments = &g.out.func.arguments;
    let mut result = Vec::new();
    for a in arguments.flat_non_out() {
        let precomputed = g.out.precomputed.as_ref();
        match precomputed.and_then(|p| p.replace.iter().find(|(name, _)| *name == a.name)) {
            Some((_, replacements)) => result.extend(replacements),
            None => result.push(a),
        }
    }
    result.extend(g.out.precomputed.iter().flat_map(|p| &p.add));
    result.extend(&arguments.out);
    result
}

pub fn meta_arguments<'a>(g: &NativeFunctionsGroup<'a>) -> Vec<&'a Argument> {
    g.functional.func.arguments.flat_non_out().collect()
}

pub fn out_arguments<'a>(g: &NativeFunctionsGroup<'a>) -> &'a [Argument] {
    &g.out.func.arguments.out
}
