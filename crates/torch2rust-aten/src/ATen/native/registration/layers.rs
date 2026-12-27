// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { layers
    ShapeFunctions {
        smooth_l1_loss_out: loss_pointwise::smooth_shape,
        mse_loss_out: loss::mse_loss_shape,
        nll_loss_backward_grad_input: loss_nll::nll_loss_backward_shape,
        nll_loss_forward_output: loss_nll::nll_loss_forward_shape,
    }
    CompositeImplicitAutogradKernels {
        multilabel_margin_loss: loss_multi::multilabel_margin_loss,
        multilabel_margin_loss_out: loss_multi::multilabel_margin_loss_out,
        cosine_similarity: loss_composites::cosine_similarity,
        cosine_embedding_loss: loss_composites::cosine_embedding_loss,
        hinge_embedding_loss: loss_composites::hinge_embedding_loss,
        kl_div: loss_composites::kl_div,
        poisson_nll_loss: loss_composites::poisson_nll_loss,
        triplet_margin_loss: loss_composites::triplet_margin_loss,
        margin_ranking_loss: loss_composites::margin_ranking_loss,
        native_channel_shuffle: channel_shuffle::math_channel_shuffle,
        _batch_norm_impl_index: normalization::_batch_norm_impl_index,
        batch_norm: normalization::batch_norm,
        _scaled_dot_product_attention_math: attention::_scaled_dot_product_attention_math,
        ctc_loss: loss_ctc::ctc_loss,
        ctc_loss_intlist: loss_ctc::ctc_loss_intlist,
        cross_entropy_loss: loss_nll::cross_entropy_loss,
        embedding_bag: embedding_bag::embedding_bag,
        embedding_bag_padding_idx: embedding_bag::embedding_bag_padding_idx,
        embedding_backward: embedding::embedding_backward,
        group_norm: group_norm::group_norm,
        l1_loss: loss::l1_loss,
        layer_norm: layer_norm::layer_norm,
        nll_loss: loss_nll::nll_loss,
        nll_loss2d: loss_nll2d::nll_loss2d,
        nll_loss2d_out: loss_nll2d::nll_loss2d_out,
        nll_loss_nd: loss_nll::nll_loss_nd,
        nll_loss_out: loss_nll::nll_loss_out,
        one_hot: onehot::one_hot,
        scaled_dot_product_attention: attention::scaled_dot_product_attention,
    }
    CompositeExplicitAutogradKernels {
        smooth_l1_loss_backward: loss_pointwise::smooth_l1_loss_backward,
        huber_loss_backward: loss_pointwise::huber_loss_backward,
        soft_margin_loss_out: loss_pointwise::soft_margin_loss_out,
        soft_margin_loss: loss_pointwise::soft_margin_loss,
        soft_margin_loss_backward_grad_input: loss_pointwise::soft_margin_loss_backward_grad_input,
        soft_margin_loss_backward: loss_pointwise::soft_margin_loss_backward,
        binary_cross_entropy_with_logits: loss::binary_cross_entropy_with_logits,
        embedding: embedding::embedding,
        native_group_norm: group_norm::math_group_norm,
        native_layer_norm: layer_norm::math_native_layer_norm,
    }
    MetaKernels {
        multi_margin_loss: crate::native::loss_multi::multi_margin_loss,
        multi_margin_loss_out: crate::native::loss_multi::multi_margin_loss_out,
        multi_margin_loss_backward: crate::native::loss_multi::multi_margin_loss_backward,
        multi_margin_loss_backward_grad_input: crate::native::loss_multi::multi_margin_loss_backward_grad_input,
        multilabel_margin_loss_forward: crate::native::loss_multi::multilabel_margin_loss_forward,
        multilabel_margin_loss_forward_output: crate::native::loss_multi::multilabel_margin_loss_forward_output,
        multilabel_margin_loss_backward: crate::native::loss_multi::multilabel_margin_loss_backward,
        multilabel_margin_loss_backward_grad_input: crate::native::loss_multi::multilabel_margin_loss_backward_grad_input,
        binary_cross_entropy: crate::native::loss_pointwise::binary_cross_entropy,
        binary_cross_entropy_out: crate::native::loss_pointwise::binary_cross_entropy_out,
        binary_cross_entropy_backward: crate::native::loss_pointwise::binary_cross_entropy_backward,
        binary_cross_entropy_backward_grad_input: crate::native::loss_pointwise::binary_cross_entropy_backward_grad_input,
        smooth_l1_loss_backward_grad_input: crate::native::loss_pointwise::smooth_l1_loss_backward_grad_input,
        huber_loss: crate::native::loss_pointwise::huber_loss,
        huber_loss_out: crate::native::loss_pointwise::huber_loss_out,
        huber_loss_backward_out: crate::native::loss_pointwise::huber_loss_backward_out,
        _ctc_loss: crate::native::loss_ctc::forward,
        _ctc_loss_tensor: crate::native::loss_ctc::forward_tensor,
        _ctc_loss_backward: crate::native::loss_ctc::backward,
        _ctc_loss_backward_tensor: crate::native::loss_ctc::backward_tensor,
        _embedding_bag: crate::native::embedding_bag::forward,
        _embedding_bag_forward_only: crate::native::embedding_bag::forward,
        _embedding_bag_backward: crate::native::embedding_bag::backward,
        _embedding_bag_dense_backward: crate::native::embedding_bag::dense_backward,
        _embedding_bag_per_sample_weights_backward: crate::native::embedding_bag::sample_backward,
        _fused_sdp_choice: attention::fused_sdp_choice,
        channel_shuffle: channel_shuffle::channel_shuffle,
        native_channel_shuffle: channel_shuffle::channel_shuffle_cpu,
        _scaled_dot_product_flash_attention_for_cpu: |query, key, value, p, causal, mask, scale| {
            attention::flash_attention_for_cpu(
                query,
                key,
                value,
                p,
                causal,
                mask,
                scale,
                |_, _, _| Ok(()),
            )
        },
        _scaled_dot_product_flash_attention_for_cpu_backward:
            |grad_out, query, key, value, out, logsumexp, dropout_p, is_causal, attn_mask, scale| {
                attention::flash_attention_for_cpu_backward(
                    grad_out,
                    query,
                    key,
                    value,
                    out,
                    logsumexp,
                    dropout_p,
                    is_causal,
                    attn_mask,
                    scale,
                    |_, _| Ok(()),
                )
            },
        embedding_dense_backward: |grad, indices, num_weights, padding_idx, by_freq| {
            let kernel = |_: &embedding::EmbeddingGrads, _: &_| Ok(());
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
                |_, _| Ok(()),
            )
        },
        native_batch_norm: |input, weight, bias, mean, var, training, momentum, eps| {
            normalization::native_batch_norm(
                input,
                weight,
                bias,
                mean,
                var,
                training,
                momentum,
                eps,
                |_| Ok(()),
            )
        },
        native_batch_norm_backward: |grad_out,
                                     input,
                                     weight,
                                     running_mean,
                                     running_var,
                                     save_mean,
                                     save_invstd,
                                     train,
                                     eps,
                                     output_mask| {
            normalization::native_batch_norm_backward(
                grad_out,
                input,
                weight,
                running_mean,
                running_var,
                save_mean,
                save_invstd,
                train,
                eps,
                output_mask,
                |_| Ok(()),
            )
        },
        native_batch_norm_out: |input,
                                weight,
                                bias,
                                running_mean,
                                running_var,
                                training,
                                momentum,
                                eps,
                                out,
                                save_mean,
                                save_invstd| {
            normalization::native_batch_norm_out(
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
                out,
                save_mean,
                save_invstd,
                |_| Ok(()),
            )
        },
        native_group_norm: |input, weight, bias, n, c, hxw, group, eps| {
            let kernel = |_: &group_norm::NormInputs, _: &_, _: &_, _: &_| Ok(());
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
                |_, _| Ok(()),
            )
        },
        native_layer_norm: |input, normalized_shape, weight, bias, eps| {
            let kernel = |_: &group_norm::NormInputs, _: &_, _: &_, _: &_| Ok(());
            layer_norm::native_layer_norm(input, normalized_shape, weight, bias, eps, kernel)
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
                |_, _| Ok(()),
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
                |_, _, _, _| Ok(()),
            )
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
                |_, _, _| Ok(()),
            )
        },
    }
}
