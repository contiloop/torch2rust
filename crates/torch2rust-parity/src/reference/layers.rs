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
        mkldnn_rnn_layer: mkldnn_rnn::mkldnn_rnn_layer,
        mkldnn_rnn_layer_backward: mkldnn_rnn::mkldnn_rnn_layer_backward,
        _scaled_dot_product_flash_attention_for_cpu: |query, key, value, p, causal, mask, scale| {
            let kernel = attention_kernel;
            attention::flash_attention_for_cpu(query, key, value, p, causal, mask, scale, kernel)
        },
        _scaled_dot_product_flash_attention_for_cpu_backward:
            |grad, query, key, value, out, sums, p, causal, mask, scale| {
                let kernel = attention_backward_kernel;
                attention::flash_attention_for_cpu_backward(
                    grad, query, key, value, out, sums, p, causal, mask, scale, kernel,
                )
            },
        native_group_norm: |input, weight, bias, n, c, hxw, group, eps| {
            let kernel = norm_kernel;
            group_norm::native_group_norm(input, weight, bias, n, c, hxw, group, eps, kernel)
        },
        native_group_norm_backward: |grad, input, mean, rstd, weight, n, c, hxw, group, mask| {
            group_norm::native_group_norm_backward(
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
                norm_backward,
            )
        },
        native_layer_norm: |input, shape, weight, bias, eps| {
            layer_norm::native_layer_norm(input, shape, weight, bias, eps, norm_kernel)
        },
        native_layer_norm_backward: |grad, input, shape, mean, rstd, weight, bias, mask| {
            layer_norm::native_layer_norm_backward(
                grad,
                input,
                shape,
                mean,
                rstd,
                weight,
                bias,
                mask,
                norm_backward,
            )
        },
        nll_loss2d_backward: loss_nll2d::nll_loss2d_backward,
        nll_loss2d_backward_grad_input: |grad_output,
                                         self_,
                                         target,
                                         weight,
                                         reduction,
                                         ignore_index,
                                         total_weight,
                                         grad_input| {
            loss_nll2d::nll_loss2d_backward_out(
                grad_output,
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                total_weight,
                grad_input,
                nll_backward,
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
            loss_nll::nll_loss_backward_out(
                grad_output,
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                total_weight,
                grad_input,
                nll_backward,
            )
        },
        embedding_dense_backward: |grad, indices, num_weights, padding_idx, by_freq| {
            let kernel = embedding_backward;
            embedding::embedding_dense_backward(
                grad,
                indices,
                num_weights,
                padding_idx,
                by_freq,
                kernel,
            )
        },
        mse_loss_backward: loss::mse_loss_backward,
        mse_loss_backward_grad_input: |grad_output, self_, target, reduction, grad_input| {
            loss::mse_loss_backward_out(
                grad_output,
                self_,
                target,
                reduction,
                grad_input,
                |iter, norm| {
                    elementwise(iter, |x| {
                        let [a, b, grad] = [x[0], x[1], x[2]].map(f64::from_scalar);
                        Scalar::Double(norm * (a - b) * grad)
                    })
                },
            )
        },
        mse_loss_out: |iter, self_, target, reduction, out| {
            loss::mse_loss_out(iter, self_, target, reduction, out, |iter| {
                elementwise(iter, |x| {
                    Scalar::Double((f64::from_scalar(x[0]) - f64::from_scalar(x[1])).powi(2))
                })
            })
        },
        nll_loss2d_forward: loss_nll2d::nll_loss2d_forward,
        nll_loss2d_forward_output: |self_, target, weight, reduction, ignore_index, out, total| {
            loss_nll2d::nll_loss2d_forward_out(
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                out,
                total,
                nll,
            )
        },
        nll_loss_forward_output: |self_, target, weight, reduction, ignore_index, out, total| {
            loss_nll::nll_loss_forward_out(
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                out,
                total,
                nll,
            )
        },
        native_batch_norm: |x, weight, bias, mean, var, training, momentum, eps| {
            let kernel = images::batch_norm;
            normalization::native_batch_norm(
                x, weight, bias, mean, var, training, momentum, eps, kernel,
            )
        },
        native_batch_norm_out: |x, w, b, mean, var, training, momentum, eps, out, m, i| {
            let kernel = images::batch_norm;
            normalization::native_batch_norm_out(
                x, w, b, mean, var, training, momentum, eps, out, m, i, kernel,
            )
        },
        native_batch_norm_backward: |grad, x, w, mean, var, m, i, train, eps, mask| {
            let kernel = images::batch_norm_backward;
            normalization::native_batch_norm_backward(
                grad, x, w, mean, var, m, i, train, eps, mask, kernel,
            )
        },
    }
}
