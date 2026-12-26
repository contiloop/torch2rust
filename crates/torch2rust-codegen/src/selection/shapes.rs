// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
empty zeros ones full arange linspace eye tensor_split zeros_like ones_like full_like empty_like
zero_ fill_ copy_ clone contiguous view reshape flatten transpose permute t squeeze unsqueeze expand
expand_as select slice narrow split chunk unbind cat stack index index_put_ index_select gather
scatter_ scatter_add_ tril triu repeat movedim flip roll as_strided unfold as_strided_ copy fill
view_as_real view_as_complex _neg_view
index_put scatter scatter_add squeeze_ t_ transpose_ tril_ triu_ unsqueeze_
";
pub const INTERNAL_OPERATORS: &str = "
empty_strided resize_ alias _unsafe_view _reshape_alias new_empty nonzero nonzero_numpy diagonal
split_with_sizes slice_backward _index_put_impl_ index_add index_add_
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &["unfold", "view_as_real", "view_as_complex"];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (64, 133, 21);
