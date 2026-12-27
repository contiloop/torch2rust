// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
nll_loss cross_entropy_loss mse_loss binary_cross_entropy_with_logits l1_loss batch_norm
native_batch_norm layer_norm native_layer_norm group_norm embedding embedding_renorm_ scaled_dot_product_attention
one_hot embedding_bag ctc_loss cosine_similarity cosine_embedding_loss hinge_embedding_loss
kl_div margin_ranking_loss triplet_margin_loss poisson_nll_loss
_fused_sdp_choice
channel_shuffle native_channel_shuffle
gru lstm rnn_relu rnn_tanh gru_cell lstm_cell rnn_relu_cell rnn_tanh_cell
_native_multi_head_attention _transform_bias_rescale_qkv
_transformer_encoder_layer_fwd
";
pub const INTERNAL_OPERATORS: &str = "
_ctc_loss _ctc_loss_backward _cudnn_ctc_loss _use_cudnn_ctc_loss
binary_cross_entropy binary_cross_entropy_backward smooth_l1_loss smooth_l1_loss_backward huber_loss huber_loss_backward
soft_margin_loss soft_margin_loss_backward
multi_margin_loss multi_margin_loss_backward multilabel_margin_loss multilabel_margin_loss_forward multilabel_margin_loss_backward
_embedding_bag _embedding_bag_forward_only _embedding_bag_backward _embedding_bag_dense_backward _embedding_bag_per_sample_weights_backward
_batch_norm_impl_index native_group_norm embedding_dense_backward nll_loss_forward nll_loss_nd
nll_loss2d nll_loss2d_forward _scaled_dot_product_attention_math
_scaled_dot_product_flash_attention_for_cpu _scaled_dot_product_efficient_attention
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (37, 46, 0);
