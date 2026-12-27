// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
empty zeros ones full arange linspace eye tensor_split zeros_like ones_like full_like empty_like
zero_ fill_ copy_ clone contiguous view reshape flatten transpose permute t squeeze unsqueeze expand
expand_as select slice narrow split chunk unbind cat stack index index_put_ index_select gather
scatter_ scatter_add_ tril triu repeat movedim flip roll as_strided unfold as_strided_ copy fill
view_as_real view_as_complex _neg_view
index_put scatter scatter_add squeeze_ t_ transpose_ tril_ triu_ unsqueeze_
view_as broadcast_to ravel unflatten tile swapaxes swapaxes_ swapdims
swapdims_ moveaxis fliplr flipud rot90 atleast_1d atleast_2d atleast_3d
broadcast_tensors hstack vstack dstack column_stack row_stack concat concatenate
hsplit vsplit dsplit
select_scatter slice_scatter diagonal_scatter
masked_select masked_scatter masked_scatter_ take put put_ reshape_as argwhere nonzero_static
view_copy _reshape_copy as_strided_copy _neg_view_copy _reshape_alias_copy
diagonal_copy expand_copy permute_copy select_copy slice_copy
squeeze_copy unsqueeze_copy t_copy transpose_copy unfold_copy
narrow_copy unbind_copy split_copy split_with_sizes_copy diag
diag_embed diagflat view_as_real_copy view_as_complex_copy
empty_permuted new_empty_strided new_ones new_full is_same_size dim numel storage_offset size stride
adjoint mT mH numpy_T _reshape_from_tensor _shape_as_tensor _dim_arange
flatten_dense_tensors unflatten_dense_tensors fill_diagonal_ meshgrid cartesian_prod combinations block_diag diff
index_copy index_copy_ index_fill index_fill_
scatter_reduce scatter_reduce_ index_reduce index_reduce_
unsafe_chunk unsafe_split unsafe_split_with_sizes _stack slice_inverse resize_as_ _copy_from_and_resize
_unsafe_index _unsafe_index_put _unsafe_masked_index _unsafe_masked_index_put_accumulate
as_strided_scatter _chunk_cat repeat_interleave take_along_dim
hann_window hamming_window blackman_window bartlett_window kaiser_window vander
range logspace tril_indices triu_indices
_resize_output_ _masked_scale
constant_pad_nd pad _pad_circular _pad_enum
reflection_pad1d reflection_pad1d_backward
reflection_pad2d reflection_pad2d_backward
reflection_pad3d reflection_pad3d_backward
replication_pad1d replication_pad1d_backward
replication_pad2d replication_pad2d_backward
replication_pad3d replication_pad3d_backward
";
pub const INTERNAL_OPERATORS: &str = "
empty_strided resize_ alias _unsafe_view _reshape_alias new_empty nonzero nonzero_numpy diagonal
split_with_sizes slice_backward _index_put_impl_ index_add index_add_
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &["unfold"];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &["dim","numel","storage_offset","size","stride","is_same_size"];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (203, 352, 34);
