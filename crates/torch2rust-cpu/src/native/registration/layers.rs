// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { layers
    CpuKernels {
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
        native_channel_shuffle: torch2rust_aten::native::channel_shuffle::channel_shuffle_cpu,
        _native_batch_norm_legit: torch2rust_aten::native::norm_ops::legit,
        _native_batch_norm_legit_out: torch2rust_aten::native::norm_ops::legit_out,
        _native_batch_norm_legit_no_stats: torch2rust_aten::native::norm_ops::no_stats,
        _native_batch_norm_legit_no_stats_out: torch2rust_aten::native::norm_ops::no_stats_out,
        batch_norm_update_stats: torch2rust_aten::native::norm_ops::update_stats,
        _batch_norm_with_update: torch2rust_aten::native::norm_ops::with_update,
        _batch_norm_with_update_out: torch2rust_aten::native::norm_ops::with_update_out,
        batch_norm_backward: torch2rust_aten::native::norm_ops::backward,
        mkldnn_rnn_layer: torch2rust_aten::native::mkldnn_rnn::mkldnn_rnn_layer,
        mkldnn_rnn_layer_backward: torch2rust_aten::native::mkldnn_rnn::mkldnn_rnn_layer_backward,
        native_batch_norm: |x, weight, bias, mean, var, training, momentum, eps| {
            let kernel = batch_norm_kernel;
            normalization::native_batch_norm(
                x, weight, bias, mean, var, training, momentum, eps, kernel,
            )
        },
        native_batch_norm_out: |x, w, b, mean, var, training, momentum, eps, out, m, i| {
            let kernel = batch_norm_kernel;
            normalization::native_batch_norm_out(
                x, w, b, mean, var, training, momentum, eps, out, m, i, kernel,
            )
        },
        native_batch_norm_backward: |grad, x, w, mean, var, m, i, train, eps, mask| {
            let kernel = batch_norm_backward_kernel;
            normalization::native_batch_norm_backward(
                grad, x, w, mean, var, m, i, train, eps, mask, kernel,
            )
        },

        // Losses.
        mse_loss_out: |iter, a, target, reduction, out| {
            loss::mse_loss_out(iter, a, target, reduction, out, mse_kernel)
        },
        mse_loss_backward: loss::mse_loss_backward,
        mse_loss_backward_grad_input: |grad, a, target, reduction, out| {
            loss::mse_loss_backward_out(grad, a, target, reduction, out, mse_backward_cpu_kernel)
        },
        nll_loss_forward_output: |a, target, weight, reduction, ignored, out, total| {
            let kernel = nll_loss_out_frame;
            loss_nll::nll_loss_forward_out(
                a, target, weight, reduction, ignored, out, total, kernel,
            )
        },
        nll_loss_backward_grad_input: |grad, a, target, weight, reduction, ignored, total, out| {
            let kernel = nll_loss_backward_out_frame;
            loss_nll::nll_loss_backward_out(
                grad, a, target, weight, reduction, ignored, total, out, kernel,
            )
        },
        nll_loss2d_forward: loss_nll2d::nll_loss2d_forward,
        nll_loss2d_forward_output: |a, target, weight, reduction, ignored, out, total| {
            let kernel = nll_loss_out_frame;
            loss_nll2d::nll_loss2d_forward_out(
                a, target, weight, reduction, ignored, out, total, kernel,
            )
        },
        nll_loss2d_backward: loss_nll2d::nll_loss2d_backward,
        nll_loss2d_backward_grad_input: |grad,
                                         a,
                                         target,
                                         weight,
                                         reduction,
                                         ignored,
                                         total,
                                         out| {
            let kernel = nll_loss_backward_out_frame;
            loss_nll2d::nll_loss2d_backward_out(
                grad, a, target, weight, reduction, ignored, total, out, kernel,
            )
        },

        // Normalization.
        native_layer_norm: |x, shape, weight, bias, eps| {
            layer_norm::native_layer_norm(x, shape, weight, bias, eps, |inputs, y, mean, rstd| {
                norm_kernel(inputs, y, mean, rstd, "LayerNormKernelImpl")
            })
        },
        native_layer_norm_backward: |grad, x, shape, mean, rstd, weight, bias, mask| {
            layer_norm::native_layer_norm_backward(
                grad,
                x,
                shape,
                mean,
                rstd,
                weight,
                bias,
                mask,
                |inputs, grads| norm_backward_kernel(inputs, grads, "LayerNormBackwardKernelImpl"),
            )
        },
        native_group_norm: |x, weight, bias, n, c, hxw, group, eps| {
            group_norm::native_group_norm(
                x,
                weight,
                bias,
                n,
                c,
                hxw,
                group,
                eps,
                |inputs, y, mean, rstd| norm_kernel(inputs, y, mean, rstd, "GroupNormKernelImpl"),
            )
        },
        native_group_norm_backward: |grad, x, mean, rstd, weight, n, c, hxw, group, mask| {
            group_norm::native_group_norm_backward(
                grad,
                x,
                mean,
                rstd,
                weight,
                n,
                c,
                hxw,
                group,
                mask,
                |inputs, grads| norm_backward_kernel(inputs, grads, "GroupNormBackwardKernelImpl"),
            )
        },

        // Attention.
        _scaled_dot_product_flash_attention_for_cpu: |query, key, value, p, causal, mask, scale| {
            let kernel = flash_attention_kernel;
            attention::flash_attention_for_cpu(query, key, value, p, causal, mask, scale, kernel)
        },
        _scaled_dot_product_flash_attention_for_cpu_backward:
            |grad, query, key, value, out, sums, p, causal, mask, scale| {
                let kernel = flash_attention_backward_kernel;
                attention::flash_attention_for_cpu_backward(
                    grad, query, key, value, out, sums, p, causal, mask, scale, kernel,
                )
            },

        // Elements at given places.
        embedding_dense_backward: |grad, indices, num_weights, padding_idx, by_freq| {
            let kernel = embedding_dense_backward_cpu;
            embedding::embedding_dense_backward(
                grad,
                indices,
                num_weights,
                padding_idx,
                by_freq,
                kernel,
            )
        },
    }
}
