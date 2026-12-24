// SPDX-License-Identifier: BSD-3-Clause

//! Registers what every backend shares: the shape functions, the composite operators, and the
//! operators on tensors without memory.

use super::foreach_utils::NoKernels;
use super::transformers::attention;
use super::*;
use crate::kernels::{
    CompositeExplicitAutogradKernels, CompositeImplicitAutogradKernels, MetaKernels,
    ShapeFunctions, register_backend_select,
};
use torch2rust_c10::{Error, torch_error};

/// Registers everything. The dispatcher calls it once, before the first operator runs.
pub(crate) fn register() {
    register_backend_select();
    shape_functions().register();
    composite_implicit().register();
    composite_explicit().register();
    meta_kernels().register();
}

fn shape_functions() -> ShapeFunctions {
    use binary_ops::{comparison_op_shape, comparison_scalar_shape};
    use unary_ops::{unary_float_op_shape, unary_op_shape, unary_real_op_shape};
    ShapeFunctions {
        _log_softmax_backward_data_out: soft_max::log_softmax_backward_data_shape,
        _log_softmax_out: soft_max::softmax_shape,
        _softmax_backward_data_out: soft_max::softmax_backward_data_shape,
        _softmax_out: soft_max::softmax_shape,
        add_out: binary_ops::add_shape,
        addcdiv_out: pointwise_ops::addcdiv_shape,
        addcmul_out: pointwise_ops::addcmul_shape,
        addmm_out: linear_algebra::addmm_shape,
        addmv_out: linear_algebra::addmv_shape,
        all_all_out: reduce_ops::all_any_all_shape,
        all_dims_out: reduce_ops::all_any_dims_shape,
        all_out: reduce_ops::all_any_dim_shape,
        amax_out: reduce_ops::amax_amin_shape,
        amin_out: reduce_ops::amax_amin_shape,
        any_all_out: reduce_ops::all_any_all_shape,
        any_dims_out: reduce_ops::all_any_dims_shape,
        any_out: reduce_ops::all_any_dim_shape,
        argmax_out: reduce_ops::argmax_argmin_shape,
        argmin_out: reduce_ops::argmax_argmin_shape,
        avg_pool2d_backward_grad_input: average_pool2d::avg_pool2d_backward_shape,
        avg_pool2d_out: average_pool2d::avg_pool2d_shape,
        baddbmm_out: linear_algebra::baddbmm_shape,
        bmm_out: linear_algebra::bmm_shape,
        cat_out: tensor_shape::cat_shape,
        ceil_out: unary_real_op_shape,
        clamp_max_out: tensor_compare::clamp_limit_shape,
        clamp_max_tensor_out: binary_ops::binary_op_shape,
        clamp_min_out: tensor_compare::clamp_limit_shape,
        clamp_min_tensor_out: binary_ops::binary_op_shape,
        clamp_out: tensor_compare::clamp_shape,
        clamp_tensor_out: tensor_compare::clamp_tensor_shape,
        cos_out: unary_float_op_shape,
        cumprod_out: reduce_ops::cum_op_shape,
        cumsum_out: reduce_ops::cum_op_shape,
        div_out: binary_ops::binary_float_op_shape,
        div_out_mode: binary_ops::div_mode_shape,
        eq_scalar_out: comparison_scalar_shape,
        eq_tensor_out: comparison_op_shape,
        exp_out: unary_float_op_shape,
        floor_out: unary_real_op_shape,
        gather_out: tensor_advanced_indexing::gather_shape,
        ge_scalar_out: comparison_scalar_shape,
        ge_tensor_out: comparison_op_shape,
        gelu_backward_grad_input: activation::gelu_backward_shape,
        gelu_out: activation::gelu_shape,
        gt_scalar_out: comparison_scalar_shape,
        gt_tensor_out: comparison_op_shape,
        index_add_out: tensor_advanced_indexing::index_add_shape,
        index_tensor_out: tensor_advanced_indexing::index_shape,
        le_scalar_out: comparison_scalar_shape,
        le_tensor_out: comparison_op_shape,
        leaky_relu_backward_grad_input: activation::leaky_relu_backward_shape,
        leaky_relu_out: activation::leaky_relu_shape,
        lerp_scalar_out: lerp::lerp_scalar_shape,
        lerp_tensor_out: lerp::lerp_tensor_shape,
        linalg_vector_norm_out: linear_algebra::linalg_vector_norm_shape,
        log1p_out: unary_float_op_shape,
        log_out: unary_float_op_shape,
        lt_scalar_out: comparison_scalar_shape,
        lt_tensor_out: comparison_op_shape,
        max_dim_max: tensor_compare::max_dim_shape,
        max_pool2d_with_indices_backward_grad_input:
            dilated_max_pool2d::max_pool2d_with_indices_backward_shape,
        max_pool2d_with_indices_out: dilated_max_pool2d::max_pool2d_with_indices_shape,
        maximum_out: binary_ops::binary_op_shape,
        mean_out: reduce_ops::mean_shape,
        min_dim_min: tensor_compare::min_dim_shape,
        minimum_out: binary_ops::binary_op_shape,
        mm_out: linear_algebra::mm_shape,
        mse_loss_out: loss::mse_loss_shape,
        mul_out: binary_ops::binary_op_shape,
        ne_scalar_out: comparison_scalar_shape,
        ne_tensor_out: comparison_op_shape,
        neg_out: unary_ops::neg_shape,
        nll_loss_backward_grad_input: loss_nll::nll_loss_backward_shape,
        nll_loss_forward_output: loss_nll::nll_loss_forward_shape,
        norm_dtype_out: reduce_ops::norm_dtype_shape,
        norm_out: reduce_ops::norm_shape,
        pow_scalar_out: pow::pow_scalar_shape,
        pow_tensor_scalar_out: pow::pow_tensor_scalar_shape,
        pow_tensor_tensor_out: binary_ops::binary_op_shape,
        prod_int_out: reduce_ops::prod_shape,
        reciprocal_out: unary_float_op_shape,
        round_decimals_out: unary_ops::round_decimals_shape,
        round_out: unary_op_shape,
        rsqrt_out: unary_float_op_shape,
        scatter_add_out: tensor_advanced_indexing::scatter_src_shape,
        scatter_reduce_out: tensor_advanced_indexing::scatter_reduce_shape,
        scatter_src_out: tensor_advanced_indexing::scatter_src_shape,
        scatter_value_out: tensor_advanced_indexing::scatter_value_shape,
        scatter_value_reduce_out: tensor_advanced_indexing::scatter_value_reduce_shape,
        sgn_out: unary_op_shape,
        sigmoid_backward_grad_input: binary_ops::binary_op_shape,
        sigmoid_out: unary_float_op_shape,
        sign_out: unary_real_op_shape,
        silu_backward_grad_input: binary_ops::binary_op_shape,
        silu_out: unary_op_shape,
        sin_out: unary_float_op_shape,
        sort_values_stable: sorting::sort_stable_shape,
        sqrt_out: unary_float_op_shape,
        sub_out: binary_ops::sub_shape,
        sum_intlist_out: reduce_ops::sum_shape,
        tanh_backward_grad_input: binary_ops::binary_op_shape,
        tanh_out: unary_float_op_shape,
        threshold_backward_grad_input: activation::threshold_backward_shape,
        topk_values: sorting::topk_shape,
        tril_out: triangular_ops::triangle_shape,
        triu_out: triangular_ops::triangle_shape,
    }
}

fn composite_implicit() -> CompositeImplicitAutogradKernels {
    CompositeImplicitAutogradKernels {
        _batch_norm_impl_index: normalization::_batch_norm_impl_index,
        _convolution_deprecated: convolution::_convolution_deprecated,
        _convolution_double_backward: convolution::_convolution_double_backward,
        _convolution_mode: convolution::_convolution_mode,
        adaptive_avg_pool2d: adaptive_average_pooling::adaptive_avg_pool2d,
        batch_norm: normalization::batch_norm,
        _scaled_dot_product_attention_math: attention::_scaled_dot_product_attention_math,
        chunk: tensor_shape::chunk,
        conj: unary_ops::conj,
        contiguous: tensor_properties::contiguous,
        conv1d: convolution::conv1d,
        conv1d_padding: convolution::conv1d_padding,
        conv2d: convolution::conv2d,
        conv2d_padding: convolution::conv2d_padding,
        cross_entropy_loss: loss_nll::cross_entropy_loss,
        cumprod_backward: reduce_ops::cumprod_backward,
        dropout: dropout::dropout,
        dropout_: dropout::dropout_,
        einsum: linear::einsum,
        embedding_backward: embedding::embedding_backward,
        empty_out: tensor_factories::empty_out,
        expand_as: tensor_shape::expand_as,
        flatten: tensor_shape::flatten,
        gather_backward: tensor_advanced_indexing::gather_backward,
        ger: linear_algebra::outer,
        ger_out: linear_algebra::outer_out,
        group_norm: group_norm::group_norm,
        index_select_backward: tensor_advanced_indexing::index_select_backward,
        isclose: tensor_compare::isclose,
        isfinite: tensor_compare::isfinite,
        item: scalar::item,
        l1_loss: loss::l1_loss,
        layer_norm: layer_norm::layer_norm,
        linear: linear::linear,
        log_sigmoid: activation::log_sigmoid,
        log_sigmoid_out: activation::log_sigmoid_out,
        log_softmax: soft_max::log_softmax,
        matmul: linear_algebra::matmul,
        matmul_out: linear_algebra::matmul_out,
        max_other: binary_ops::max_other,
        max_out: binary_ops::max_out,
        max_pool2d: pooling::max_pool2d,
        min_other: binary_ops::min_other,
        min_out: binary_ops::min_out,
        movedim: tensor_shape::movedim,
        movedim_int: tensor_shape::movedim_int,
        narrow: tensor_shape::narrow,
        narrow_tensor: tensor_shape::narrow_tensor,
        nll_loss: loss_nll::nll_loss,
        nll_loss2d: loss_nll2d::nll_loss2d,
        nll_loss2d_out: loss_nll2d::nll_loss2d_out,
        nll_loss_nd: loss_nll::nll_loss_nd,
        nll_loss_out: loss_nll::nll_loss_out,
        nonzero_numpy: tensor_advanced_indexing::nonzero_numpy,
        one_hot: onehot::one_hot,
        outer: linear_algebra::outer,
        outer_out: linear_algebra::outer_out,
        rand_generator_out: tensor_factories::rand_generator_out,
        randn_generator_out: tensor_factories::randn_generator_out,
        randn_out: tensor_factories::randn_out,
        requires_grad_: variable_method_stubs::requires_grad_,
        reshape: tensor_shape::reshape,
        scaled_dot_product_attention: attention::scaled_dot_product_attention,
        silu_backward: activation::silu_backward,
        softmax: soft_max::softmax,
        split_sizes: tensor_shape::split_sizes,
        square: unary_ops::square,
        square_: unary_ops::square_,
        square_out: unary_ops::square_out,
        std: reduce_ops::std,
        std_dim: reduce_ops::std_dim,
        std_out: reduce_ops::std_out,
        tensor_split: tensor_shape::tensor_split,
        tensor_split_indices: tensor_shape::tensor_split_indices,
        tensor_split_tensor_indices_or_sections:
            tensor_shape::tensor_split_tensor_indices_or_sections,
        to: tensor_conversions::to,
        to_device: tensor_conversions::to_device,
        to_dtype: tensor_conversions::to_dtype,
        to_other: tensor_conversions::to_other,
        value_selecting_reduction_backward: reduce_ops::value_selecting_reduction_backward,
        var: reduce_ops::var,
        var_dim: reduce_ops::var_dim,
        var_out: reduce_ops::var_out,
        where_condition: tensor_compare::where_condition,
        where_scalar: tensor_compare::where_scalar,
        where_scalarother: tensor_compare::where_scalarother,
        where_scalarself: tensor_compare::where_scalarself,
    }
}

fn composite_explicit() -> CompositeExplicitAutogradKernels {
    CompositeExplicitAutogradKernels {
        _conj: unary_ops::_conj,
        _convolution: convolution::_convolution,
        _safe_softmax: attention::_safe_softmax,
        _to_copy: tensor_conversions::_to_copy,
        _unsafe_view: tensor_shape::_unsafe_view,
        abs: unary_ops::abs,
        abs_: unary_ops::abs_,
        add__scalar: binary_ops::add__scalar,
        add_scalar: binary_ops::add_scalar,
        alias: tensor_shape::alias,
        all_dims: reduce_ops::all_dims,
        all_dims_out: reduce_ops::all_dims_out,
        allclose: tensor_compare::allclose,
        any_dims: reduce_ops::any_dims,
        any_dims_out: reduce_ops::any_dims_out,
        arange: range_factories::arange,
        arange_out: range_factories::arange_out,
        arange_start: range_factories::arange_start,
        arange_start_step: range_factories::arange_start_step,
        as_strided_: resize::as_strided_,
        bernoulli: distributions::bernoulli,
        bernoulli_p: distributions::bernoulli_p,
        binary_cross_entropy_with_logits: loss::binary_cross_entropy_with_logits,
        clone: tensor_factories::clone,
        convolution: convolution::convolution,
        convolution_backward: convolution::convolution_backward,
        copy: copy::copy,
        copy_: copy::copy_,
        detach: tensor_shape::detach,
        detach_: tensor_shape::detach_,
        diagonal: tensor_shape::diagonal,
        diagonal_backward: tensor_shape::diagonal_backward,
        div__scalar: binary_ops::div__scalar,
        div__scalar_mode: binary_ops::div__scalar_mode,
        div_scalar: binary_ops::div_scalar,
        div_scalar_mode: binary_ops::div_scalar_mode,
        dot_out: linear_algebra::dot_out,
        embedding: embedding::embedding,
        empty_like: tensor_factories::empty_like,
        expand: tensor_shape::expand,
        eye: tensor_factories::eye,
        eye_m: tensor_factories::eye_m,
        fill: fill::fill,
        fill_scalar: fill::fill_scalar,
        full: tensor_factories::full,
        full_like: tensor_factories::full_like,
        full_out: tensor_factories::full_out,
        index_put: tensor_advanced_indexing::index_put,
        index_put_: tensor_advanced_indexing::index_put_,
        linear_out: linear::linear_out,
        linspace: range_factories::linspace,
        linspace_scalar_tensor: range_factories::linspace_scalar_tensor,
        linspace_scalar_tensor_out: range_factories::linspace_scalar_tensor_out,
        linspace_tensor_scalar: range_factories::linspace_tensor_scalar,
        linspace_tensor_scalar_out: range_factories::linspace_tensor_scalar_out,
        linspace_tensor_tensor: range_factories::linspace_tensor_tensor,
        linspace_tensor_tensor_out: range_factories::linspace_tensor_tensor_out,
        log_softmax_int_out: soft_max::log_softmax_int_out,
        logical_and: binary_ops::logical_and,
        logical_and_: binary_ops::logical_and_,
        logical_not: unary_ops::logical_not,
        logical_not_: unary_ops::logical_not_,
        logical_or: binary_ops::logical_or,
        logical_or_: binary_ops::logical_or_,
        masked_fill: tensor_advanced_indexing::masked_fill,
        masked_fill_scalar: tensor_advanced_indexing::masked_fill_scalar,
        mean: reduce_ops::mean,
        mean_dtype_out: reduce_ops::mean_dtype_out,
        mul__scalar: binary_ops::mul__scalar,
        mul_scalar: binary_ops::mul_scalar,
        mv: linear_algebra::mv,
        mv_out: linear_algebra::mv_out,
        native_group_norm: group_norm::math_group_norm,
        native_layer_norm: layer_norm::math_native_layer_norm,
        new_empty: tensor_factories::new_empty,
        new_zeros: tensor_factories::new_zeros,
        norm: reduce_ops::norm,
        norm_scalaropt_dtype: reduce_ops::norm_scalaropt_dtype,
        normal_float_float: tensor_factories::normal_float_float,
        normal_float_float_out: tensor_factories::normal_float_float_out,
        ones: tensor_factories::ones,
        ones_like: tensor_factories::ones_like,
        ones_out: tensor_factories::ones_out,
        permute: tensor_shape::permute,
        rand: tensor_factories::rand,
        rand_generator: tensor_factories::rand_generator,
        rand_like: tensor_factories::rand_like,
        rand_like_generator: tensor_factories::rand_like_generator,
        rand_out: tensor_factories::rand_out,
        randint: tensor_factories::randint,
        randint_generator: tensor_factories::randint_generator,
        randint_generator_out: tensor_factories::randint_generator_out,
        randint_low: tensor_factories::randint_low,
        randint_low_generator: tensor_factories::randint_low_generator,
        randint_low_generator_out: tensor_factories::randint_low_generator_out,
        randint_low_out: tensor_factories::randint_low_out,
        randint_out: tensor_factories::randint_out,
        randn: tensor_factories::randn,
        randn_generator: tensor_factories::randn_generator,
        randn_like: tensor_factories::randn_like,
        randn_like_generator: tensor_factories::randn_like_generator,
        randperm: tensor_factories::randperm,
        randperm_generator: tensor_factories::randperm_generator,
        randperm_out: tensor_factories::randperm_out,
        repeat: tensor_shape::repeat,
        scalar_tensor: tensor_factories::scalar_tensor,
        select: tensor_shape::select,
        select_backward: tensor_shape::select_backward,
        slice: tensor_shape::slice,
        slice_backward: tensor_shape::slice_backward,
        softmax_int_out: soft_max::softmax_int_out,
        sort: sorting::sort,
        sort_values: sorting::sort_values,
        split: tensor_shape::split,
        split_with_sizes: tensor_shape::split_with_sizes,
        squeeze: tensor_shape::squeeze,
        squeeze_: tensor_shape::squeeze_,
        squeeze__dim: tensor_shape::squeeze__dim,
        squeeze__dims: tensor_shape::squeeze__dims,
        squeeze_dim: tensor_shape::squeeze_dim,
        squeeze_dims: tensor_shape::squeeze_dims,
        stack: tensor_shape::stack,
        stack_out: tensor_shape::stack_out,
        sub__scalar: binary_ops::sub__scalar,
        sub_scalar: binary_ops::sub_scalar,
        sum: reduce_ops::sum,
        t: tensor_shape::t,
        t_: tensor_shape::t_,
        transpose: tensor_shape::transpose,
        transpose_: tensor_shape::transpose_,
        unbind: tensor_shape::unbind,
        unsqueeze: tensor_shape::unsqueeze,
        unsqueeze_: tensor_shape::unsqueeze_,
        view_dtype: tensor_conversions::view_dtype,
        zeros: tensor_factories::zeros,
        zeros_like: tensor_factories::zeros_like,
        zeros_out: tensor_factories::zeros_out,
    }
}

/// The error of an operator whose result depends on elements.
#[cold]
fn no_data(name: &str) -> Error {
    torch_error!(
        NotImplemented,
        "aten::{name} needs the elements of its input, which tensors on the meta device do not have"
    )
}

/// There is nothing to compute, so every kernel is a function that does nothing. This is also an
/// example of how a backend fills its structure.
fn meta_kernels() -> MetaKernels {
    use distributions as random;
    use tensor_advanced_indexing as indexing;
    MetaKernels {
        _adaptive_avg_pool2d: |self_, output_size| {
            adaptive_average_pooling::_adaptive_avg_pool2d(self_, output_size, |_, _, _| Ok(()))
        },
        _adaptive_avg_pool2d_backward: |grad_output, self_| {
            let kernel = |_: &_, _: &_, _: &_| Ok(());
            adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad_output, self_, kernel)
        },
        _fused_adam_: fused_adam::_fused_adam_::<NoKernels>,
        _fused_adam__tensor_lr: fused_adam::_fused_adam__tensor_lr::<NoKernels>,
        _fused_adamw_: fused_adam::_fused_adamw_::<NoKernels>,
        _fused_adamw__tensor_lr: fused_adam::_fused_adamw__tensor_lr::<NoKernels>,
        _fused_sgd_: fused_sgd::_fused_sgd_::<NoKernels>,
        _fused_sgd__tensor_lr: fused_sgd::_fused_sgd__tensor_lr::<NoKernels>,
        _index_put_impl_: |self_, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(self_, indices, values, accumulate, |_, _, _, _| Ok(()))
        },
        _local_scalar_dense: |_| {
            Err(torch_error!(Runtime, "Tensor.item() cannot be called on meta tensors"))
        },
        _reshape_alias: tensor_shape::_reshape_alias,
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
        abs_out: |self_, out| unary_ops::abs_out(self_, out, |_| Ok(())),
        adaptive_avg_pool2d_out: |self_, output_size, out| {
            let kernel = |_: &_, _: &_, _: &_| Ok(());
            adaptive_average_pooling::adaptive_avg_pool2d_out(self_, output_size, out, kernel)
        },
        arange_start_out: |start, end, step, out| {
            range_factories::arange_start_out(start, end, step, out, |_| Ok(()))
        },
        as_strided: tensor_shape::as_strided,
        bernoulli_: |self_, p, generator| random::bernoulli_(self_, p, generator, |_, _| Ok(())),
        bernoulli__float: |self_, p, generator| {
            random::bernoulli__float(self_, p, generator, |_, _, _| Ok(()))
        },
        bernoulli_out: random::bernoulli_out,
        convolution_backward_overrideable:
            |grad_output,
             input,
             weight,
             stride,
             padding,
             dilation,
             transposed,
             output_padding,
             groups,
             output_mask| {
                convolution::convolution_backward_overrideable(
                    grad_output,
                    input,
                    weight,
                    stride,
                    padding,
                    dilation,
                    transposed,
                    output_padding,
                    groups,
                    output_mask,
                    |_, _, _, _, _| Ok(()),
                )
            },
        convolution_overrideable: |input,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   transposed,
                                   output_padding,
                                   groups| {
            convolution::convolution_overrideable(
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                transposed,
                output_padding,
                groups,
                |_, _, _, _, _| Ok(()),
            )
        },
        dot: |self_, tensor| linear_algebra::dot(self_, tensor, |_, _, _| Ok(())),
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
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        equal: |_, _| Err(no_data("equal")),
        eye_m_out: tensor_factories::eye_m_out,
        eye_out: tensor_factories::eye_out,
        fill_: fill::fill_,
        fill__scalar: |self_, value| fill::fill__scalar(self_, value, |_, _| Ok(())),
        flip: |self_, dims| tensor_transformations::flip(self_, dims, |_| Ok(())),
        index_select: indexing::index_select,
        index_select_out: |self_, dim, index, out| {
            indexing::index_select_out(self_, dim, index, out, |_, _, _, _| Ok(()))
        },
        isnan: tensor_compare::isnan,
        linspace_out: |start, end, steps, out| {
            range_factories::linspace_out(start, end, steps, out, |_| Ok(()))
        },
        log_sigmoid_backward: activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad_output, self_, buffer, grad_input| {
            activation::log_sigmoid_backward_out(grad_output, self_, buffer, grad_input, |_| Ok(()))
        },
        log_sigmoid_forward: activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |self_, output, buffer| {
            activation::log_sigmoid_forward_out(self_, output, buffer, |_| Ok(()))
        },
        logical_and_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |_| Ok(()))
        },
        logical_not_out: |self_, out| unary_ops::logical_not_out(self_, out, |_| Ok(())),
        logical_or_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |_| Ok(()))
        },
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |self_, mask, value| {
            indexing::masked_fill__scalar(self_, mask, value, |_, _| Ok(()))
        },
        max: |self_| reduce_ops::max(self_, |_, _| Ok(())),
        max_unary_out: |self_, out| reduce_ops::max_unary_out(self_, out, |_, _| Ok(())),
        min: |self_| reduce_ops::min(self_, |_, _| Ok(())),
        min_unary_out: |self_, out| reduce_ops::min_unary_out(self_, out, |_, _| Ok(())),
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
        multinomial: random::multinomial,
        multinomial_out: |self_, num_samples, replacement, generator, out| {
            random::multinomial_out(
                self_,
                num_samples,
                replacement,
                generator,
                out,
                |_, _, _, _, _| Ok(()),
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
        nonzero: |_| Err(no_data("nonzero")),
        nonzero_out: |_, _| Err(no_data("nonzero")),
        normal: random::normal_tensor_float,
        normal_: |self_, mean, std, generator| {
            random::normal_(self_, mean, std, generator, |_, _, _, _| Ok(()))
        },
        normal_float_tensor: random::normal_float_tensor,
        normal_float_tensor_out: random::normal_float_tensor_out,
        normal_tensor_float_out: random::normal_tensor_float_out,
        normal_tensor_tensor: random::normal_tensor_tensor,
        normal_tensor_tensor_out: random::normal_tensor_tensor_out,
        prod: |self_, dtype| reduce_ops::prod(self_, dtype, |_| Ok(())),
        random_: |self_, _| Ok(self_.shallow_clone()),
        random__from: |self_, _, _, _| Ok(self_.shallow_clone()),
        random__to: |self_, _, _| Ok(self_.shallow_clone()),
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(n, generator, out, |_, _| Ok(()))
        },
        relu: activation::relu,
        relu_: activation::relu_,
        resize_: resize::resize_,
        roll: tensor_transformations::roll,
        std_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var(self_, dim, correction, keepdim, |_, _| Ok(()))
        },
        std_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out(self_, dim, correction, keepdim, out, |_, _| Ok(()))
        },
        unfold: tensor_shape::unfold,
        unfold_backward: unfold_backward::unfold_backward,
        uniform_: |self_, from, to, generator| {
            random::uniform_(self_, from, to, generator, |_, _, _, _| Ok(()))
        },
        var_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var(self_, dim, correction, keepdim, |_, _| Ok(()))
        },
        var_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out(self_, dim, correction, keepdim, out, |_, _| Ok(()))
        },
        view: tensor_shape::view,
        where_self: |condition, self_, other| {
            tensor_compare::where_self(condition, self_, other, |_| Ok(()))
        },
        where_self_out: |condition, self_, other, out| {
            tensor_compare::where_self_out(condition, self_, other, out, |_| Ok(()))
        },
        zero_: fill::zero_,
    }
}
