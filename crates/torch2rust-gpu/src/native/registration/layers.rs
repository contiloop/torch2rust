// SPDX-License-Identifier: BSD-3-Clause

#[path = "../Attention.rs"]
mod attention_kernels;
#[path = "../Loss.rs"]
mod loss_kernels;
#[path = "../Normalization.rs"]
mod normalization;

kernel_family! { layers
    GpuKernels {
        _cudnn_ctc_loss: torch2rust_aten::native::cuda_ctc::list,
        _cudnn_ctc_loss_tensor: torch2rust_aten::native::cuda_ctc::tensor,
        _use_cudnn_ctc_loss: torch2rust_aten::native::cuda_ctc::use_list,
        _use_cudnn_ctc_loss_tensor: torch2rust_aten::native::cuda_ctc::use_tensor,
        embedding_renorm_: torch2rust_aten::native::embedding::embedding_renorm_,
        multi_margin_loss: torch2rust_aten::native::loss_multi::multi_margin_loss,
        multi_margin_loss_out: torch2rust_aten::native::loss_multi::multi_margin_loss_out,
        multi_margin_loss_backward: torch2rust_aten::native::loss_multi::multi_margin_loss_backward,
        multi_margin_loss_backward_grad_input: torch2rust_aten::native::loss_multi::multi_margin_loss_backward_grad_input,
        multilabel_margin_loss_forward: torch2rust_aten::native::loss_multi::multilabel_margin_loss_forward,
        multilabel_margin_loss_forward_output: torch2rust_aten::native::loss_multi::multilabel_margin_loss_forward_output,
        multilabel_margin_loss_backward: torch2rust_aten::native::loss_multi::multilabel_margin_loss_backward,
        multilabel_margin_loss_backward_grad_input: torch2rust_aten::native::loss_multi::multilabel_margin_loss_backward_grad_input,
        binary_cross_entropy: torch2rust_aten::native::loss_pointwise::binary_cross_entropy,
        binary_cross_entropy_out: torch2rust_aten::native::loss_pointwise::binary_cross_entropy_out,
        binary_cross_entropy_backward: torch2rust_aten::native::loss_pointwise::binary_cross_entropy_backward,
        binary_cross_entropy_backward_grad_input: torch2rust_aten::native::loss_pointwise::binary_cross_entropy_backward_grad_input,
        smooth_l1_loss_backward_grad_input: torch2rust_aten::native::loss_pointwise::smooth_l1_loss_backward_grad_input,
        huber_loss: torch2rust_aten::native::loss_pointwise::huber_loss,
        huber_loss_out: torch2rust_aten::native::loss_pointwise::huber_loss_out,
        huber_loss_backward_out: torch2rust_aten::native::loss_pointwise::huber_loss_backward_out,
        smooth_l1_loss_out: torch2rust_aten::native::loss_pointwise::smooth_l1_loss_out,
        _ctc_loss: torch2rust_aten::native::loss_ctc::forward,
        _ctc_loss_tensor: torch2rust_aten::native::loss_ctc::forward_tensor,
        _ctc_loss_backward: torch2rust_aten::native::loss_ctc::backward,
        _ctc_loss_backward_tensor: torch2rust_aten::native::loss_ctc::backward_tensor,
        _embedding_bag: torch2rust_aten::native::embedding_bag::forward,
        _embedding_bag_forward_only: torch2rust_aten::native::embedding_bag::forward_only,
        _embedding_bag_backward: torch2rust_aten::native::embedding_bag::backward,
        _embedding_bag_dense_backward: torch2rust_aten::native::embedding_bag::dense_backward,
        _embedding_bag_per_sample_weights_backward: torch2rust_aten::native::embedding_bag::sample_backward,
        _transformer_encoder_layer_fwd: torch2rust_aten::native::transformers::transformer::transformer_encoder_layer_forward,
        _native_multi_head_attention: attention::native_multi_head_attention,
        _transform_bias_rescale_qkv: attention::transform_bias_rescale_qkv,
        _fused_sdp_choice: attention::fused_sdp_choice,
        channel_shuffle: torch2rust_aten::native::channel_shuffle::channel_shuffle,
        _native_batch_norm_legit: torch2rust_aten::native::norm_ops::legit,
        _native_batch_norm_legit_out: torch2rust_aten::native::norm_ops::legit_out,
        _native_batch_norm_legit_no_stats: torch2rust_aten::native::norm_ops::no_stats,
        _native_batch_norm_legit_no_stats_out: torch2rust_aten::native::norm_ops::no_stats_out,
        batch_norm_update_stats: torch2rust_aten::native::norm_ops::update_stats,
        _batch_norm_with_update: torch2rust_aten::native::norm_ops::with_update,
        _batch_norm_with_update_out: torch2rust_aten::native::norm_ops::with_update_out,
        batch_norm_backward: torch2rust_aten::native::norm_ops::backward,
        _fused_rms_norm: torch2rust_aten::native::norm_ops::_fused_rms_norm,
        _fused_rms_norm_backward: torch2rust_aten::native::norm_ops::rms_backward,
        batch_norm_stats: torch2rust_aten::native::norm_ops::stats,
        batch_norm_elemt: torch2rust_aten::native::norm_ops::elemt,
        batch_norm_elemt_out: torch2rust_aten::native::norm_ops::elemt_out,
        batch_norm_gather_stats: torch2rust_aten::native::norm_ops::gather,
        batch_norm_gather_stats_with_counts: torch2rust_aten::native::norm_ops::gather_counts,
        batch_norm_backward_reduce: torch2rust_aten::native::norm_ops::backward_reduce,
        batch_norm_backward_elemt: torch2rust_aten::native::norm_ops::backward_elemt,
        cudnn_batch_norm: torch2rust_aten::native::norm_ops::cudnn,
        cudnn_batch_norm_out: torch2rust_aten::native::norm_ops::cudnn_out,
        cudnn_batch_norm_backward: torch2rust_aten::native::norm_ops::cudnn_backward,
        _lstm_mps: aten::rnn_ops::_lstm_mps,
        lstm_mps_backward: aten::rnn_ops::lstm_mps_backward,
        _thnn_fused_gru_cell: aten::rnn_cell::_thnn_fused_gru_cell,
        _thnn_fused_gru_cell_backward: aten::rnn_cell::_thnn_fused_gru_cell_backward,
        _thnn_fused_lstm_cell: aten::rnn_cell::_thnn_fused_lstm_cell,
        _thnn_fused_lstm_cell_backward_impl: aten::rnn_cell::_thnn_fused_lstm_cell_backward_impl,
        mse_loss_backward: aten::loss::mse_loss_backward,
        mse_loss_backward_grad_input: |grad_output, self_, target, reduction, grad_input| {
            aten::loss::mse_loss_backward_out(
                grad_output,
                self_,
                target,
                reduction,
                grad_input,
                |iter, norm| activation_kernel(iter, Activation::MseLossBackward, &[norm.into()]),
            )
        },
        mse_loss_out: |iter, self_, target, reduction, out| {
            aten::loss::mse_loss_out(iter, self_, target, reduction, out, |iter| {
                real_binary_kernel(iter, RealBinary::SquaredDifference)
            })
        },
        nll_loss2d_backward: aten::loss_nll2d::nll_loss2d_backward,
        nll_loss2d_backward_grad_input: |grad_output,
                                         self_,
                                         target,
                                         weight,
                                         reduction,
                                         ignore_index,
                                         total_weight,
                                         grad_input| {
            aten::loss_nll2d::nll_loss2d_backward_out(
                grad_output,
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                total_weight,
                grad_input,
                loss_kernels::nll_backward_kernel,
            )
        },
        nll_loss2d_forward: aten::loss_nll2d::nll_loss2d_forward,
        nll_loss2d_forward_output: |self_, target, weight, reduction, ignore_index, out, total| {
            aten::loss_nll2d::nll_loss2d_forward_out(
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                out,
                total,
                loss_kernels::nll_kernel,
            )
        },
        nll_loss_backward_grad_input: |grad_output,
                                       self_,
                                       target,
                                       weight,
                                       reduction,
                                       ignore_index,
                                       total_weight,
                                       grad_input| {
            let inputs = aten::loss_nll::nll_loss_backward_inputs(
                grad_output,
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                total_weight,
            )?;
            loss_kernels::nll_gradient_kernel(&inputs, grad_output, total_weight, grad_input)
        },
        nll_loss_forward_output: |self_, target, weight, reduction, ignore_index, out, total| {
            aten::loss_nll::nll_loss_forward_out(
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                out,
                total,
                loss_kernels::nll_kernel,
            )
        },
        native_batch_norm: |x, weight, bias, mean, var, training, momentum, eps| {
            let kernel = normalization::batch_norm_kernel;
            aten::normalization::native_batch_norm(
                x, weight, bias, mean, var, training, momentum, eps, kernel,
            )
        },
        native_batch_norm_out: |x, w, b, mean, var, training, momentum, eps, out, m, i| {
            let kernel = normalization::batch_norm_kernel;
            aten::normalization::native_batch_norm_out(
                x, w, b, mean, var, training, momentum, eps, out, m, i, kernel,
            )
        },
        native_batch_norm_backward: |grad, x, w, mean, var, m, i, train, eps, mask| {
            let kernel = normalization::batch_norm_backward_kernel;
            aten::normalization::native_batch_norm_backward(
                grad, x, w, mean, var, m, i, train, eps, mask, kernel,
            )
        },
        _scaled_dot_product_efficient_attention:
            |query, key, value, bias, needs_sums, p, causal, scale| {
                attention::efficient_attention(
                    query,
                    key,
                    value,
                    bias,
                    needs_sums,
                    p,
                    causal,
                    scale,
                    attention_kernels::attention_kernel,
                )
            },
        _scaled_dot_product_efficient_attention_backward:
            |grad, query, key, value, bias, out, sums, _, _, p, mask, causal, scale| {
                attention::efficient_attention_backward(
                    grad,
                    query,
                    key,
                    value,
                    bias,
                    out,
                    sums,
                    p,
                    mask,
                    causal,
                    scale,
                    attention_kernels::attention_backward_kernel,
                )
            },
        embedding_dense_backward: |grad, indices, num_weights, padding_idx, by_freq| {
            aten::embedding::embedding_dense_backward(
                grad,
                indices,
                num_weights,
                padding_idx,
                by_freq,
                aten::embedding::add_rows,
            )
        },
        native_group_norm: |input, weight, bias, n, c, hxw, group, eps| {
            let kernel = normalization::norm_kernel::<true>;
            aten::group_norm::native_group_norm(input, weight, bias, n, c, hxw, group, eps, kernel)
        },
        native_group_norm_backward: |grad, input, mean, rstd, weight, n, c, hxw, group, mask| {
            aten::group_norm::native_group_norm_backward(
                grad,
                input,
                mean,
                rstd,
                weight,
                n,
                c,
                hxw,
                group,
                mask,
                |inputs, grads| normalization::norm_backward_kernel(inputs, grads, false),
            )
        },
        native_layer_norm: |input, shape, weight, bias, eps| {
            let kernel = normalization::norm_kernel::<false>;
            aten::layer_norm::native_layer_norm(input, shape, weight, bias, eps, kernel)
        },
        native_layer_norm_backward: |grad, input, shape, mean, rstd, weight, bias, mask| {
            aten::layer_norm::native_layer_norm_backward(
                grad,
                input,
                shape,
                mean,
                rstd,
                weight,
                bias,
                mask,
                |inputs, grads| normalization::norm_backward_kernel(inputs, grads, true),
            )
        },
    }
}
