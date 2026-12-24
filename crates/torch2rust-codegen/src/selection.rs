// SPDX-License-Identifier: BSD-3-Clause

//! The operators for which code is emitted. To support another operator, add its name here.

/// The operators of stage 1, with all of their overloads. The part after the empty line has the
/// in-place and out-of-place counterparts of the part before it.
pub const OPERATORS: &str = "
empty zeros ones full arange linspace eye rand randn randint randperm tensor_split zeros_like ones_like full_like empty_like rand_like randn_like
add sub mul div neg pow sqrt rsqrt exp log log1p abs sin cos tanh sigmoid relu gelu silu leaky_relu clamp clamp_min clamp_max reciprocal square sign floor ceil round
add_ sub_ mul_ div_ zero_ fill_ copy_ addcmul_ addcdiv_ lerp_ uniform_ normal_ bernoulli_ requires_grad_ detach detach_ clone contiguous to _to_copy
eq ne lt le gt ge logical_and logical_or logical_not where masked_fill masked_fill_ maximum minimum isnan isfinite
sum mean var std max min amax amin argmax argmin prod cumsum any all norm linalg_vector_norm topk sort
mm bmm matmul addmm baddbmm dot mv einsum linear outer
view reshape flatten transpose permute t squeeze unsqueeze expand expand_as select slice narrow split chunk unbind cat stack index index_put_ index_select gather scatter_ scatter_add_ tril triu repeat movedim flip roll as_strided unfold
softmax _softmax log_softmax _log_softmax nll_loss cross_entropy_loss mse_loss binary_cross_entropy_with_logits l1_loss
conv1d conv2d _convolution convolution_backward max_pool2d avg_pool2d adaptive_avg_pool2d batch_norm native_batch_norm layer_norm native_layer_norm group_norm embedding dropout scaled_dot_product_attention one_hot
item _local_scalar_dense equal allclose multinomial

abs_ addcdiv addcmul addmm_ as_strided_ baddbmm_ bernoulli ceil_ clamp_ clamp_max_ clamp_min_ copy cos_ cumsum_ dropout_ eq_ exp_ fill floor_ ge_ gelu_ gt_ index_put le_ leaky_relu_ lerp log1p_ log_ logical_and_ logical_not_ logical_or_ lt_ ne_ neg_ normal pow_ reciprocal_ relu_ round_ rsqrt_ scatter scatter_add sigmoid_ sign_ silu_ sin_ sqrt_ square_ squeeze_ t_ tanh_ transpose_ tril_ triu_ unsqueeze_
";

/// The operators that the kernels above, the functions in `FunctionsManual` and the optimizers call in
/// the original. Operators that a formula in `derivatives.yaml` calls need no entry; the generator
/// finds them.
///
/// The task that implements an operator may find that its kernel does without one of these, or
/// needs another. Change the list then.
pub const INTERNAL_OPERATORS: &str = "
empty_strided resize_ alias _conj _unsafe_view _reshape_alias random_ new_empty
addmv addmv_ isclose nonzero nonzero_numpy diagonal split_with_sizes slice_backward
_index_put_impl_ index_add index_add_ cumprod
max_pool2d_with_indices _adaptive_avg_pool2d convolution _convolution_mode
convolution_overrideable convolution_backward_overrideable
_batch_norm_impl_index native_group_norm embedding_dense_backward
nll_loss_forward nll_loss_nd nll_loss2d nll_loss2d_forward log_sigmoid log_sigmoid_forward
_safe_softmax
_scaled_dot_product_attention_math _scaled_dot_product_flash_attention_for_cpu _scaled_dot_product_efficient_attention
_fused_sgd_ _fused_adam_ _fused_adamw_
";

/// Operators that GPUs do not support in stage 1, so that a missing kernel is no mistake.
pub const WITHOUT_GPU_KERNEL: &[&str] =
    &["sort", "topk", "cumsum", "cumsum_", "prod", "multinomial", "unfold", "cumprod"];

/// Operators whose kernel in the original only says that a backend from outside has to bring its own.
/// Here every backend does, so they are fields of its structure.
pub const FROM_EVERY_BACKEND: &[&str] =
    &["convolution_overrideable", "convolution_backward_overrideable"];

/// Operators whose methods are written by hand, because one method stands for all overloads.
pub const HAND_WRITTEN_METHODS: &[&str] = &["to"];

pub fn names(list: &str) -> impl Iterator<Item = &str> {
    list.split_whitespace()
}
