// SPDX-License-Identifier: BSD-3-Clause

//! Makes the kernels known to the dispatcher.

use super::convolution_mm2d::{convolution_backward_kernel, convolution_kernel};
use super::cpu::activation::*;
use super::cpu::avg_pool_kernel::*;
use super::cpu::batch_norm_kernel::*;
use super::cpu::binary_ops_kernel::*;
use super::cpu::copy_kernel::copy_kernel;
use super::cpu::distribution_kernels as random;
use super::cpu::fill_kernel::fill_kernel;
use super::cpu::flash_attention_kernel::{flash_attention_backward_kernel, flash_attention_kernel};
use super::cpu::fused_adam_kernel::fused_adam_kernel;
use super::cpu::fused_sgd_kernel::fused_sgd_kernel;
use super::cpu::group_norm_kernel::{norm_backward_kernel, norm_kernel};
use super::cpu::index_kernel::*;
use super::cpu::lerp_kernel::*;
use super::cpu::max_pool_kernel::{max_pool2d_backward_kernel_impl, max_pool2d_kernel_impl};
use super::cpu::multinomial_kernel::multinomial_kernel;
use super::cpu::pointwise_ops_kernel::*;
use super::cpu::pow_kernel::*;
use super::cpu::range_factories_kernel::*;
use super::cpu::reduce_all_ops_kernel::*;
use super::cpu::reduce_ops_kernel::*;
use super::cpu::scatter_gather_kernel::*;
use super::cpu::soft_max_kernel::*;
use super::cpu::sorting_kernel::*;
use super::cpu::sum_kernel::sum_kernel_impl;
use super::cpu::tensor_compare_kernel::*;
use super::cpu::unary_ops_kernel::*;
use super::embedding::embedding_dense_backward_cpu;
use super::linear_algebra::*;
use super::loss_nll::*;
use super::tensor_advanced_indexing as slices;
use super::tensor_shape::{cat_out_cpu, is_simple};
use super::triangular_ops::triu_tril_cpu;
use std::sync::Once;
use torch2rust_aten::kernels::CpuKernels;
use torch2rust_aten::native::activation::GeluType;
use torch2rust_aten::native::binary_ops::RoundingMode;
use torch2rust_aten::native::foreach_utils::FusedKernels;
use torch2rust_aten::native::fused_adam::{self, AdamStep, BiasCorrection};
use torch2rust_aten::native::fused_sgd::{self, SgdStep};
use torch2rust_aten::native::indexing_utils::ReductionType;
use torch2rust_aten::native::transformers::attention;
use torch2rust_aten::native::{
    activation, adaptive_average_pooling, average_pool2d, binary_ops, convolution,
    dilated_max_pool2d, distributions, embedding, fill, group_norm, layer_norm, linear_algebra,
    loss, loss_nll, loss_nll2d, normalization, pow, range_factories, reduce_ops, resize, scalar,
    soft_max, sorting, tensor_advanced_indexing, tensor_compare, tensor_factories, tensor_shape,
    tensor_transformations, unary_ops, unfold_backward,
};
use torch2rust_aten::{
    Backend, Generator, KernelOperands, TensorIterator, context, register_backend,
};
use torch2rust_c10::{Device, DeviceType, Result};

struct Cpu;

impl Backend for Cpu {
    fn device_type(&self) -> DeviceType {
        DeviceType::CPU
    }

    fn device_count(&self) -> usize {
        1
    }

    fn current_device(&self) -> Device {
        DeviceType::CPU.into()
    }

    fn copy(&self, iterator: &mut TensorIterator, _non_blocking: bool) -> Result<()> {
        copy_kernel(iterator)
    }

    fn synchronize(&self, _device: Device) -> Result<()> {
        Ok(())
    }

    fn default_generator(&self, device: Device) -> Result<Generator> {
        context::default_generator(device)
    }

    fn new_generator(&self, device: Device) -> Result<Generator> {
        context::make_generator(device)
    }
}

/// The kernels of optimizers.
struct Fused;

impl FusedKernels for Fused {
    fn sgd(operands: &[KernelOperands], step: &SgdStep) -> Result<()> {
        fused_sgd_kernel(operands, step)
    }

    fn adam(
        operands: &[KernelOperands],
        corrections: &[BiasCorrection],
        step: &AdamStep,
    ) -> Result<()> {
        fused_adam_kernel(operands, corrections, step)
    }
}

/// Makes operators on the CPU work. Call it before the first operator runs. Further calls do nothing.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        crate::engine::fork::register();
        register_backend(&Cpu, || cpu_kernels().register());
    });
}

/// Every kernel of the CPU.
pub fn cpu_kernels() -> CpuKernels {
    use tensor_advanced_indexing as indexing;
    CpuKernels {
        // Elementwise arithmetic, comparison and logic.
        add_out: |iter, _, _, alpha, _| add_kernel(iter, alpha),
        sub_out: |iter, _, _, alpha, _| add_kernel(iter, alpha.negate()?),
        mul_out: |iter, _, _, _| mul_kernel(iter),
        div_out: |iter, _, _, _| div_true_kernel(iter),
        div_out_mode: |iter, _, _, mode, _| div_kernel(iter, RoundingMode::parse(mode)?),
        maximum_out: |iter, _, _, _| maximum_kernel(iter),
        minimum_out: |iter, _, _, _| minimum_kernel(iter),
        eq_tensor_out: |iter, _, _, _| eq_kernel(iter),
        eq_scalar_out: |iter, _, _, _| eq_kernel(iter),
        ne_tensor_out: |iter, _, _, _| ne_kernel(iter),
        ne_scalar_out: |iter, _, _, _| ne_kernel(iter),
        lt_tensor_out: |iter, _, _, _| lt_kernel(iter),
        lt_scalar_out: |iter, _, _, _| lt_kernel(iter),
        le_tensor_out: |iter, _, _, _| le_kernel(iter),
        le_scalar_out: |iter, _, _, _| le_kernel(iter),
        gt_tensor_out: |iter, _, _, _| gt_kernel(iter),
        gt_scalar_out: |iter, _, _, _| gt_kernel(iter),
        ge_tensor_out: |iter, _, _, _| ge_kernel(iter),
        ge_scalar_out: |iter, _, _, _| ge_kernel(iter),
        logical_and_out: |a, b, out| binary_ops::comparison_op_out(a, b, out, logical_and_kernel),
        logical_or_out: |a, b, out| binary_ops::comparison_op_out(a, b, out, logical_or_kernel),
        logical_not_out: |a, out| unary_ops::logical_not_out(a, out, logical_not_kernel),
        pow_tensor_tensor_out: |iter, _, _, _| pow_tensor_tensor_kernel(iter),
        pow_tensor_scalar_out: |iter, a, exponent, out| {
            pow::pow_tensor_scalar_out(iter, a, exponent, out, pow_tensor_scalar_kernel)
        },
        pow_scalar_out: pow::pow_scalar_out,
        addcmul_out: |iter, _, _, _, value, _| addcmul_cpu_kernel(iter, value),
        addcdiv_out: |iter, _, _, _, value, _| addcdiv_cpu_kernel(iter, value),
        lerp_scalar_out: |iter, _, _, weight, _| lerp_scalar_kernel(iter, weight),
        lerp_tensor_out: |iter, _, _, _, _| lerp_tensor_kernel(iter),
        clamp_out: |iter, _, min, max, out| {
            tensor_compare::clamp_out(iter, min, max, out, clamp_scalar_kernel_impl)
        },
        clamp_min_out: |iter, _, min, out| {
            tensor_compare::clamp_out(iter, Some(min), None, out, clamp_scalar_kernel_impl)
        },
        clamp_max_out: |iter, _, max, out| {
            tensor_compare::clamp_out(iter, None, Some(max), out, clamp_scalar_kernel_impl)
        },
        clamp_tensor_out: |iter, _, min, max, _| {
            clamp_kernel_impl(iter, min.is_some(), max.is_some())
        },
        clamp_min_tensor_out: |iter, _, _, _| maximum_kernel(iter),
        clamp_max_tensor_out: |iter, _, _, _| minimum_kernel(iter),
        where_self: |condition, a, b| {
            tensor_compare::where_self(condition, a, b, where_kernel_impl)
        },
        where_self_out: |condition, a, b, out| {
            tensor_compare::where_self_out(condition, a, b, out, where_kernel_impl)
        },
        isnan: tensor_compare::isnan,

        // Functions of one operand.
        abs_out: |a, out| unary_ops::abs_out(a, out, abs_kernel),
        neg_out: |iter, _, _| neg_kernel(iter),
        sign_out: |iter, _, _| sign_kernel(iter),
        sgn_out: |iter, _, _| sign_kernel(iter),
        ceil_out: |iter, a, out| unary_ops::integer_no_op_out(iter, a, out, ceil_kernel),
        floor_out: |iter, a, out| unary_ops::integer_no_op_out(iter, a, out, floor_kernel),
        round_out: |iter, a, out| unary_ops::integer_no_op_out(iter, a, out, round_kernel),
        round_decimals_out: |iter, _, decimals, _| round_decimals_kernel(iter, decimals),
        reciprocal_out: |iter, _, _| reciprocal_kernel(iter),
        sqrt_out: |iter, _, _| sqrt_kernel(iter),
        rsqrt_out: |iter, _, _| rsqrt_kernel(iter),
        exp_out: |iter, _, _| exp_kernel(iter),
        log_out: |iter, _, _| log_kernel(iter),
        log1p_out: |iter, _, _| log1p_kernel(iter),
        sin_out: |iter, _, _| sin_kernel(iter),
        cos_out: |iter, _, _| cos_kernel(iter),
        tanh_out: |iter, _, _| tanh_kernel(iter),
        tanh_backward_grad_input: |iter, _, _, _| tanh_backward_kernel(iter),
        sigmoid_out: |iter, _, _| sigmoid_kernel(iter),
        sigmoid_backward_grad_input: |iter, _, _, _| sigmoid_backward_kernel(iter),

        // Activation functions.
        relu: activation::relu,
        relu_: activation::relu_,
        threshold_backward_grad_input: |iter, _, _, threshold, _| {
            threshold_backward_kernel(iter, threshold)
        },
        leaky_relu_out: |iter, _, slope, _| leaky_relu_kernel(iter, slope),
        leaky_relu_backward_grad_input: |iter, _, _, slope, _, _| {
            leaky_relu_backward_kernel(iter, slope)
        },
        gelu_out: |iter, _, approximate, _| gelu_kernel_impl(iter, GeluType::parse(approximate)?),
        gelu_backward_grad_input: |iter, _, _, approximate, _| {
            gelu_backward_kernel_impl(iter, GeluType::parse(approximate)?)
        },
        silu_out: |iter, _, _| silu_kernel(iter),
        silu_backward_grad_input: |iter, _, _, _| silu_backward_kernel(iter),
        log_sigmoid_forward: activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |a, output, buffer| {
            activation::log_sigmoid_forward_out(a, output, buffer, log_sigmoid_cpu_kernel)
        },
        log_sigmoid_backward: activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad, a, buffer, out| {
            let kernel = log_sigmoid_backward_cpu_kernel;
            activation::log_sigmoid_backward_out(grad, a, buffer, out, kernel)
        },
        _softmax_out: |a, dim, half_to_float, out| {
            soft_max::softmax_out(a, dim, half_to_float, out, softmax_kernel)
        },
        _log_softmax_out: |a, dim, half_to_float, out| {
            soft_max::softmax_out(a, dim, half_to_float, out, log_softmax_kernel)
        },
        _softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, softmax_backward_kernel)
        },
        _log_softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, log_softmax_backward_kernel)
        },

        // Reductions.
        sum_intlist_out: |a, dim, keepdim, _, out| {
            reduce_ops::sum_out(a, dim, keepdim, out, sum_kernel_impl)
        },
        mean_out: |a, dim, keepdim, _, out| {
            reduce_ops::mean_out_with(a, dim, keepdim, out, mean_kernel_impl)
        },
        prod: |a, dtype| reduce_ops::prod(a, dtype, prod_kernel_impl),
        prod_int_out: |a, dim, keepdim, _, out| {
            reduce_ops::prod_out(a, dim, keepdim, out, prod_kernel_impl)
        },
        all_all_out: |a, out| reduce_ops::all_any_out(a, None, false, out, true, and_kernel_impl),
        all_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, Some(&[dim]), keepdim, out, true, and_kernel_impl)
        },
        all_dims_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, dim, keepdim, out, true, and_kernel_impl)
        },
        any_all_out: |a, out| reduce_ops::all_any_out(a, None, false, out, false, or_kernel_impl),
        any_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, Some(&[dim]), keepdim, out, false, or_kernel_impl)
        },
        any_dims_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, dim, keepdim, out, false, or_kernel_impl)
        },
        amax_out: |a, dim, keepdim, out| {
            reduce_ops::amax_amin_out(a, dim, keepdim, out, max_values_kernel_impl)
        },
        amin_out: |a, dim, keepdim, out| {
            reduce_ops::amax_amin_out(a, dim, keepdim, out, min_values_kernel_impl)
        },
        max: |a| reduce_ops::max(a, max_all_kernel_impl),
        max_unary_out: |a, out| reduce_ops::max_unary_out(a, out, max_all_kernel_impl),
        min: |a| reduce_ops::min(a, min_all_kernel_impl),
        min_unary_out: |a, out| reduce_ops::min_unary_out(a, out, min_all_kernel_impl),
        max_dim_max: |a, dim, keepdim, values, indices| {
            tensor_compare::minmax_out(a, dim, keepdim, values, indices, max_kernel_impl)
        },
        min_dim_min: |a, dim, keepdim, values, indices| {
            tensor_compare::minmax_out(a, dim, keepdim, values, indices, min_kernel_impl)
        },
        argmax_out: |a, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(a, dim, keepdim, out, argmax_kernel_impl)
        },
        argmin_out: |a, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(a, dim, keepdim, out, argmin_kernel_impl)
        },
        norm_out: |a, p, dim, keepdim, out| reduce_ops::norm_out(a, p, dim, keepdim, None, out),
        norm_dtype_out: |a, p, dim, keepdim, dtype, out| {
            reduce_ops::norm_out(a, p, dim, keepdim, Some(dtype), out)
        },
        linalg_vector_norm_out: |a, order, dim, keepdim, _, out| {
            let kernel = norm_kernel_tensor_iterator_impl;
            linear_algebra::linalg_vector_norm_out(a, order, dim, keepdim, out, kernel)
        },
        std_correction: |a, dim, correction, keepdim| {
            reduce_ops::std_var(a, dim, correction, keepdim, std_kernel)
        },
        std_correction_out: |a, dim, correction, keepdim, out| {
            reduce_ops::std_var_out(a, dim, correction, keepdim, out, std_kernel)
        },
        var_correction: |a, dim, correction, keepdim| {
            reduce_ops::std_var(a, dim, correction, keepdim, var_kernel)
        },
        var_correction_out: |a, dim, correction, keepdim, out| {
            reduce_ops::std_var_out(a, dim, correction, keepdim, out, var_kernel)
        },
        cumsum_out: |a, dim, _, out| reduce_ops::cum_op_out(a, dim, out, cumsum_cpu_kernel),
        cumprod_out: |a, dim, _, out| reduce_ops::cum_op_out(a, dim, out, cumprod_cpu_kernel),
        equal: |a, b| reduce_ops::equal(a, b, equal_kernel),
        sort_values_stable: |a, stable, dim, descending, values, indices| {
            let kernel = sort_kernel;
            sorting::sort_stable_out(a, stable, dim, descending, values, indices, kernel)
        },
        topk_values: |a, k, dim, largest, sorted, values, indices| {
            sorting::topk_out(a, k, dim, largest, sorted, values, indices, topk_kernel)
        },

        // Products.
        mm_out: mm_out_cpu,
        addmm_out: addmm_out_cpu,
        bmm_out: bmm_out_cpu,
        baddbmm_out: baddbmm_out_cpu,
        addmv_out: addmv_out_cpu,
        dot: |a, b| linear_algebra::dot(a, b, dot_kernel),

        // Images.
        convolution_overrideable: |x,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   t,
                                   out_pad,
                                   groups| {
            let kernel = convolution_kernel;
            convolution::convolution_overrideable(
                x, weight, bias, stride, padding, dilation, t, out_pad, groups, kernel,
            )
        },
        convolution_backward_overrideable: |grad, x, w, stride, pad, dil, t, out_pad, g, mask| {
            let kernel = convolution_backward_kernel;
            convolution::convolution_backward_overrideable(
                grad, x, w, stride, pad, dil, t, out_pad, g, mask, kernel,
            )
        },
        max_pool2d_with_indices_out: |x, size, stride, padding, dilation, _, out, indices| {
            let kernel = max_pool2d_kernel_impl;
            dilated_max_pool2d::max_pool2d_with_indices_out(
                x, size, stride, padding, dilation, out, indices, kernel,
            )
        },
        max_pool2d_with_indices_backward_grad_input: |grad, _, _, _, _, _, _, indices, out| {
            let kernel = max_pool2d_backward_kernel_impl;
            dilated_max_pool2d::max_pool2d_with_indices_backward_out(grad, indices, out, kernel)
        },
        avg_pool2d_out: |x, kh, kw, dh, dw, padh, padw, _, include, divisor, out| {
            let (size, stride, padding) = ([kh, kw], [dh, dw], [padh, padw]);
            let kernel = avg_pool2d_kernel_impl;
            average_pool2d::avg_pool2d_out(x, size, stride, padding, include, divisor, out, kernel)
        },
        avg_pool2d_backward_grad_input: |grad,
                                         x,
                                         size,
                                         stride,
                                         padding,
                                         _,
                                         include,
                                         divisor,
                                         out| {
            let kernel = avg_pool2d_backward_kernel_impl;
            average_pool2d::avg_pool2d_backward_out(
                grad, x, size, stride, padding, include, divisor, out, kernel,
            )
        },
        adaptive_avg_pool2d_out: |x, size, out| {
            adaptive_average_pooling::adaptive_avg_pool2d_out(x, size, out, avg_pool2d_kernel_impl)
        },
        _adaptive_avg_pool2d: |x, size| {
            adaptive_average_pooling::_adaptive_avg_pool2d(x, size, avg_pool2d_kernel_impl)
        },
        _adaptive_avg_pool2d_backward: |grad, x| {
            let kernel = avg_pool2d_backward_kernel_impl;
            adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad, x, kernel)
        },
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
        index_tensor_out: |iter, _, sizes, strides, _| index_kernel(iter, sizes, strides),
        _index_put_impl_: |a, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(a, indices, values, accumulate, index_put_kernel)
        },
        index_select: indexing::index_select,
        index_select_out: |a, dim, index, out| {
            indexing::index_select_out(a, dim, index, out, slices::index_select_out_cpu_)
        },
        index_add_out: |a, dim, index, source, alpha, out| {
            indexing::index_add_out(a, dim, index, out, |out, dim, index| {
                slices::index_add_cpu_(out, dim, index, source, alpha)
            })
        },
        gather_out: |a, dim, index, _, out| {
            indexing::gather_out(a, dim, index, out, gather_cpu_kernel)
        },
        scatter_src_out: |a, dim, index, src, out| {
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_cpu_kernel(out, dim, index, src)
            })
        },
        scatter_value_out: |a, dim, index, value, out| {
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_fill_cpu_kernel(out, dim, index, value)
            })
        },
        scatter_reduce_out: |a, dim, index, src, reduce, out| {
            let reduction = ReductionType::parse(reduce)?;
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_reduce_cpu_kernel(out, dim, index, src, reduction)
            })
        },
        scatter_value_reduce_out: |a, dim, index, value, reduce, out| {
            let reduction = ReductionType::parse(reduce)?;
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_scalar_reduce_cpu_kernel(out, dim, index, value, reduction)
            })
        },
        scatter_add_out: |a, dim, index, src, out| {
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_reduce_cpu_kernel(out, dim, index, src, ReductionType::Sum)
            })
        },
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |a, mask, value| {
            indexing::masked_fill__scalar(a, mask, value, masked_fill_kernel)
        },
        nonzero: indexing::nonzero,
        nonzero_out: |a, out| {
            indexing::nonzero_out(a, out, slices::count_nonzero_impl, slices::nonzero_out_cpu)
        },
        tril_out: |a, diagonal, out| triu_tril_cpu(a, diagonal, out, false),
        triu_out: |a, diagonal, out| triu_tril_cpu(a, diagonal, out, true),
        flip: |a, dims| tensor_transformations::flip(a, dims, flip_kernel),
        roll: tensor_transformations::roll,
        cat_out: |tensors, dim, _, all_contiguous, all_same_dtype, _, format, out| {
            let is_simple = is_simple(all_contiguous, all_same_dtype, format);
            cat_out_cpu(tensors, dim, is_simple, out)
        },
        unfold_backward: unfold_backward::unfold_backward,

        // Optimizers.
        _fused_sgd_: fused_sgd::_fused_sgd_::<Fused>,
        _fused_sgd__tensor_lr: fused_sgd::_fused_sgd__tensor_lr::<Fused>,
        _fused_adam_: fused_adam::_fused_adam_::<Fused>,
        _fused_adam__tensor_lr: fused_adam::_fused_adam__tensor_lr::<Fused>,
        _fused_adamw_: fused_adam::_fused_adamw_::<Fused>,
        _fused_adamw__tensor_lr: fused_adam::_fused_adamw__tensor_lr::<Fused>,

        // New tensors and numbers.
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        fill_: fill::fill_,
        fill__scalar: |a, value| fill::fill__scalar(a, value, fill_kernel),
        zero_: fill::zero_,
        eye_out: tensor_factories::eye_out,
        eye_m_out: tensor_factories::eye_m_out,
        arange_start_out: |start, end, step, out| {
            range_factories::arange_start_out(start, end, step, out, |iter| {
                arange_kernel(iter, start, step)
            })
        },
        linspace_out: |start, end, steps, out| {
            range_factories::linspace_out(start, end, steps, out, |iter| {
                linspace_kernel(iter, start, end, steps)
            })
        },
        _local_scalar_dense: scalar::local_scalar_dense_cpu,

        // Random numbers.
        random_: |a, generator| distributions::random_(a, generator, random::random_kernel),
        random__from: |a, from, to, generator| {
            distributions::random__from(a, from, to, generator, random::random_kernel)
        },
        random__to: |a, to, generator| {
            distributions::random__to(a, to, generator, random::random_kernel)
        },
        uniform_: |a, from, to, generator| {
            distributions::uniform_(a, from, to, generator, random::uniform_kernel)
        },
        normal_: |a, mean, std, generator| {
            distributions::normal_(a, mean, std, generator, random::normal_kernel)
        },
        normal: distributions::normal_tensor_float,
        normal_tensor_float_out: distributions::normal_tensor_float_out,
        normal_float_tensor: distributions::normal_float_tensor,
        normal_float_tensor_out: distributions::normal_float_tensor_out,
        normal_tensor_tensor: distributions::normal_tensor_tensor,
        normal_tensor_tensor_out: distributions::normal_tensor_tensor_out,
        bernoulli_: |a, p, generator| {
            distributions::bernoulli_(a, p, generator, random::bernoulli_tensor_kernel)
        },
        bernoulli__float: |a, p, generator| {
            distributions::bernoulli__float(a, p, generator, random::bernoulli_scalar_kernel)
        },
        bernoulli_out: distributions::bernoulli_out,
        multinomial: distributions::multinomial,
        multinomial_out: |a, samples, replacement, generator, out| {
            let kernel = multinomial_kernel;
            distributions::multinomial_out(a, samples, replacement, generator, out, kernel)
        },
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(n, generator, out, random::randperm_kernel)
        },

        // Views and other operators that touch no element.
        as_strided: tensor_shape::as_strided,
        view: tensor_shape::view,
        _reshape_alias: tensor_shape::_reshape_alias,
        unfold: tensor_shape::unfold,
        resize_: resize::resize_,
    }
}
