// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_python_functions.py (missing: the code of the bindings, _SKIP_PYTHON_BINDINGS_SIGNATURES, the modules fft and nested and sparse and special)

//! Which operators Python has, and in which module.

use crate::torchgen::api::cpp;
use crate::torchgen::model::{NativeFunction, Variant};

/// Operators that Python does not have, or for which the original writes the binding by hand. `*`
/// stands for any text. The original has regular expressions, whose alternatives are lines here.
const SKIP_PYTHON_BINDINGS: &[&str] = &[
    "alias",
    "contiguous",
    "dim",
    "get_device",
    "is_contiguous",
    "is_cuda",
    "is_sparse",
    "is_sparse_csr",
    "numel",
    "size",
    "storage_offset",
    "stride",
    "sym_is_contiguous",
    "sym_size",
    "sym_stride",
    "sym_storage_offset",
    "sym_numel",
    "*_backward",
    "*_backward_out",
    "*_backward_input",
    "*_backward_weight",
    "*_backward_bias",
    "*_forward",
    "*_forward_out",
    "*_jvp",
    "_unsafe_view",
    "tensor",
    "sparse_coo_tensor*",
    "sparse_compressed_tensor*",
    "sparse_csr_tensor*",
    "sparse_csc_tensor*",
    "sparse_bsr_tensor*",
    "sparse_bsc_tensor*",
    "_sparse_coo_tensor*",
    "_sparse_compressed_tensor*",
    "_sparse_csr_tensor*",
    "_sparse_csc_tensor*",
    "_sparse_bsr_tensor*",
    "_sparse_bsc_tensor*",
    "_range*",
    "_sparse_add_out",
    "_sparse_div*",
    "_sparse_mul*",
    "_sparse_sub*",
    "_sparse_dense_add_out",
    "index",
    "index_out",
    "unique_dim_consecutive",
    "_cumsum*",
    "_cumprod*",
    "_sum*",
    "_prod*",
    "_th_*",
    "_thnn_*",
    "range*",
    "_solve*",
    "_inverse*",
    "_cholesky*",
    "_triangular_solve*",
    "_qr*",
    "_svd*",
    "slice",
    "item",
    "_local_scalar_dense",
    "to",
    "_to_copy",
    "_to_copy_out",
    "_reshape_copy",
    "_reshape_copy_out",
    "copy_sparse_to_sparse_",
    "copy_",
    "_foreach_copy",
    "numpy_T",
    "matrix_H",
    "mT",
    "mH",
    "nonzero",
    "nonzero_out",
    "nonzero_numpy",
    "set_data",
    "*_overrideable",
    "data",
    "is_leaf",
    "output_nr",
    "_version",
    "requires_grad_",
    "retains_grad",
    "set_",
    "_fw_primal",
    "fake_quantize_per_tensor_affine_cachemask",
    "fake_quantize_per_channel_affine_cachemask",
    "_new_zeros_with_same_feature_meta",
    "_has_same_storage_numel",
    "_reshape_alias",
    "replace_",
    "copy",
    "lift*",
    "normal_functional",
    "nbytes",
    "itemsize",
    "_batch_norm_with_update",
    "_batch_norm_with_update_out",
    "_batch_norm_no_update",
];

/// Functions of `torch` whose binding `python_torch_functions_manual.cpp` writes by hand.
const MANUAL_TORCH_FUNCTIONS: &[&str] = &["nonzero", "nonzero_out"];

fn is_match(pattern: &str, name: &str) -> bool {
    match (pattern.strip_prefix('*'), pattern.strip_suffix('*')) {
        (Some(end), _) => name.ends_with(end),
        (_, Some(start)) => name.starts_with(start),
        _ => name == pattern,
    }
}

pub fn should_generate_py_binding(f: &NativeFunction) -> bool {
    let name = cpp::name(&f.func);
    !f.is_generated() && !SKIP_PYTHON_BINDINGS.iter().any(|pattern| is_match(pattern, &name))
}

/// Whether the operator is a function of the module `torch`, other than one for internal use, whose
/// name begins with an underscore.
pub fn is_py_torch_function(f: &NativeFunction) -> bool {
    let name = cpp::name(&f.func);
    f.python_module.is_none()
        && f.variants.contains(&Variant::Function)
        && !name.starts_with('_')
        && (should_generate_py_binding(f) || MANUAL_TORCH_FUNCTIONS.contains(&name.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_match_whole_names() {
        assert!(is_match("*_backward", "nll_loss_backward"));
        assert!(!is_match("*_backward", "nll_loss_backward_out"));
        assert!(is_match("range*", "range") && is_match("range*", "range_out"));
        assert!(!is_match("range*", "arange") && !is_match("index", "index_select"));
    }
}
