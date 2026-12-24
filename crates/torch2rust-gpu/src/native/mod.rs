// SPDX-License-Identifier: BSD-3-Clause

//! The kernels, and which operator uses which.
//!
//! [`kernels`] fills the table. The files have the names of those files of the original that contain
//! the same operators, and one file here often replaces several there: the Metal kernel, the code
//! that calls it, and the kernel for CUDA.

#[path = "Activation.rs"]
mod activation;
#[path = "Attention.rs"]
mod attention_kernels;
#[path = "BinaryKernel.rs"]
mod binary_kernels;
#[path = "Convolution.rs"]
mod convolution_kernels;
#[path = "Copy.rs"]
pub(crate) mod copy;
mod dims;
#[path = "Distributions.rs"]
mod distribution_kernels;
mod elem;
#[path = "FusedOptimizerOps.rs"]
mod fused_optimizer_ops;
#[path = "Indexing.rs"]
mod indexing_kernels;
mod last_step;
#[path = "LinearAlgebra.rs"]
mod linear_algebra;
#[path = "Loops.rs"]
pub(crate) mod loops;
#[path = "Loss.rs"]
mod loss_kernels;
#[path = "Nonzero.rs"]
mod nonzero;
#[path = "Normalization.rs"]
mod normalization;
mod planes;
#[path = "PointwiseOpsKernel.rs"]
mod pointwise_kernels;
#[path = "Pooling.rs"]
mod pooling_kernels;
#[path = "RangeFactories.rs"]
mod range_factories;
#[path = "ReduceOps.rs"]
mod reduce_ops;
#[path = "Shape.rs"]
mod shape;
#[path = "TensorCompare.rs"]
mod tensor_compare_kernels;
#[path = "UnaryOps.rs"]
mod unary_ops;

use activation::{Activation, activation_kernel};
use binary_kernels::{Binary, RealBinary, binary_kernel, real_binary_kernel};
use indexing_kernels::{Update, scatter_kernel};
use tensor_compare_kernels::{clamp_kernel, in_type};
use torch2rust_aten::kernels::GpuKernels;
use torch2rust_aten::native::foreach_utils::FusedKernels;
use torch2rust_aten::native::fused_adam::{self, AdamStep, BiasCorrection};
use torch2rust_aten::native::fused_sgd::{self, SgdStep};
use torch2rust_aten::native::pool::Pool2dParams;
use torch2rust_aten::native::transformers::attention;
use torch2rust_aten::native::{
    self as aten, distributions, fill, resize, tensor_advanced_indexing as indexing,
    tensor_compare, tensor_factories, tensor_shape, tensor_transformations,
};
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Result, Scalar, ScalarType, get_default_dtype};
use unary_ops::{Real, Unary, real_kernel, unary_kernel};

/// The kernels of optimizers.
struct Fused;

impl FusedKernels for Fused {
    fn sgd(operands: &[KernelOperands], step: &SgdStep) -> Result<()> {
        fused_optimizer_ops::fused_sgd_kernel(operands, step)
    }

    fn adam(
        operands: &[KernelOperands],
        corrections: &[BiasCorrection],
        step: &AdamStep,
    ) -> Result<()> {
        fused_optimizer_ops::fused_adam_kernel(operands, corrections, step)
    }
}

/// The kernels of the operators that work the same way for `mps` and `cuda`.
pub(crate) fn kernels() -> GpuKernels {
    GpuKernels {
        _fused_adam_: fused_adam::_fused_adam_::<Fused>,
        _fused_adam__tensor_lr: fused_adam::_fused_adam__tensor_lr::<Fused>,
        _fused_adamw_: fused_adam::_fused_adamw_::<Fused>,
        _fused_adamw__tensor_lr: fused_adam::_fused_adamw__tensor_lr::<Fused>,
        _fused_sgd_: fused_sgd::_fused_sgd_::<Fused>,
        _fused_sgd__tensor_lr: fused_sgd::_fused_sgd__tensor_lr::<Fused>,
        _local_scalar_dense: copy::local_scalar_dense,
        _reshape_alias: tensor_shape::_reshape_alias,
        abs_out: |self_, out| {
            aten::unary_ops::abs_out(self_, out, |iter| unary_ops::abs_kernel(iter))
        },
        add_out: |iter, _, _, alpha, _| binary_kernels::add_kernel(iter, alpha),
        addcdiv_out: |iter, _, _, _, value, _| pointwise_kernels::addcdiv_kernel(iter, value),
        addcmul_out: |iter, _, _, _, value, _| pointwise_kernels::addcmul_kernel(iter, value),
        arange_start_out: |start, end, step, out| {
            aten::range_factories::arange_start_out(start, end, step, out, |iter| {
                range_factories::arange_kernel(iter, start, step)
            })
        },
        as_strided: tensor_shape::as_strided,
        bernoulli_out: distributions::bernoulli_out,
        ceil_out: |iter, self_, out| {
            aten::unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                real_kernel(iter, Real::Ceil)
            })
        },
        clamp_max_out: |iter, _, max, out| {
            tensor_compare::clamp_out(iter, None, Some(max), out, |iter, _, _| {
                clamp_kernel(iter, &[in_type(max, iter)?], false, true)
            })
        },
        clamp_max_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Minimum),
        clamp_min_out: |iter, _, min, out| {
            tensor_compare::clamp_out(iter, Some(min), None, out, |iter, _, _| {
                clamp_kernel(iter, &[in_type(min, iter)?], true, false)
            })
        },
        clamp_min_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Maximum),
        clamp_out: |iter, _, min, max, out| {
            tensor_compare::clamp_out(iter, min, max, out, |iter, min, max| {
                let limits = min.into_iter().chain(max).map(|limit| in_type(limit, iter));
                let limits = limits.collect::<torch2rust_c10::Result<Vec<_>>>()?;
                clamp_kernel(iter, &limits, min.is_some(), max.is_some())
            })
        },
        clamp_tensor_out: |iter, _, min, max, _| {
            clamp_kernel(iter, &[], min.is_some(), max.is_some())
        },
        cos_out: |iter, _, _| real_kernel(iter, Real::Cos),
        div_out: |iter, _, _, _| real_binary_kernel(iter, RealBinary::Div),
        div_out_mode: |iter, _, _, mode, _| {
            binary_kernels::div_mode_kernel(iter, aten::binary_ops::RoundingMode::parse(mode)?)
        },
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        eq_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Eq),
        eq_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Eq),
        exp_out: |iter, _, _| real_kernel(iter, Real::Exp),
        eye_m_out: tensor_factories::eye_m_out,
        eye_out: tensor_factories::eye_out,
        fill_: fill::fill_,
        fill__scalar: |self_, value| {
            fill::fill__scalar(self_, value, |iter, value| {
                pointwise_kernels::fill_kernel(iter, value)
            })
        },
        flip: |self_, dims| {
            tensor_transformations::flip(self_, dims, |iter| {
                // The third operand only marks dimensions.
                iter.nest_mut().remove_operand(2);
                copy::copy_kernel(iter)
            })
        },
        floor_out: |iter, self_, out| {
            aten::unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                real_kernel(iter, Real::Floor)
            })
        },
        ge_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Ge),
        ge_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Ge),
        gelu_backward_grad_input: |iter, _, _, approximate, _| {
            activation::gelu_backward_kernel(iter, approximate)
        },
        gelu_out: |iter, _, approximate, _| activation::gelu_kernel(iter, approximate),
        gt_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Gt),
        gt_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Gt),
        index_select: indexing::index_select,
        isnan: tensor_compare::isnan,
        le_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Le),
        le_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Le),
        leaky_relu_backward_grad_input: |iter, _, _, slope, _, _| {
            activation_kernel(iter, Activation::LeakyReluBackward, &[slope])
        },
        leaky_relu_out: |iter, _, slope, _| {
            activation_kernel(iter, Activation::LeakyRelu, &[slope])
        },
        lerp_scalar_out: |iter, _, _, weight, _| pointwise_kernels::lerp_kernel(iter, Some(weight)),
        lerp_tensor_out: |iter, _, _, _, _| pointwise_kernels::lerp_kernel(iter, None),
        linspace_out: |start, end, steps, out| {
            aten::range_factories::linspace_out(start, end, steps, out, |iter| {
                range_factories::linspace_kernel(iter, start, end, steps)
            })
        },
        log1p_out: |iter, _, _| real_kernel(iter, Real::Log1p),
        log_out: |iter, _, _| real_kernel(iter, Real::Log),
        log_sigmoid_backward: aten::activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad_output, self_, buffer, grad_input| {
            aten::activation::log_sigmoid_backward_out(
                grad_output,
                self_,
                buffer,
                grad_input,
                |iter| activation_kernel(iter, Activation::LogSigmoidBackward, &[]),
            )
        },
        log_sigmoid_forward: aten::activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |self_, output, buffer| {
            aten::activation::log_sigmoid_forward_out(self_, output, buffer, |iter| {
                activation::log_sigmoid_kernel(iter)
            })
        },
        logical_and_out: |self_, other, out| {
            aten::binary_ops::comparison_op_out(self_, other, out, |iter| {
                binary_kernel(iter, Binary::LogicalAnd)
            })
        },
        logical_not_out: |self_, out| {
            aten::unary_ops::logical_not_out(self_, out, |iter| {
                unary_kernel(iter, Unary::LogicalNot)
            })
        },
        logical_or_out: |self_, other, out| {
            aten::binary_ops::comparison_op_out(self_, other, out, |iter| {
                binary_kernel(iter, Binary::LogicalOr)
            })
        },
        lt_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Lt),
        lt_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Lt),
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |self_, mask, value| {
            indexing::masked_fill__scalar(self_, mask, value, |iter, value| {
                pointwise_kernels::masked_fill_kernel(iter, value)
            })
        },
        maximum_out: |iter, _, _, _| binary_kernel(iter, Binary::Maximum),
        minimum_out: |iter, _, _, _| binary_kernel(iter, Binary::Minimum),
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
        mul_out: |iter, _, _, _| binary_kernel(iter, Binary::Mul),
        ne_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Ne),
        ne_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Ne),
        neg_out: |iter, _, _| unary_kernel(iter, Unary::Neg),
        normal: distributions::normal_tensor_float,
        normal_float_tensor: distributions::normal_float_tensor,
        normal_float_tensor_out: distributions::normal_float_tensor_out,
        normal_tensor_float_out: distributions::normal_tensor_float_out,
        normal_tensor_tensor: distributions::normal_tensor_tensor,
        normal_tensor_tensor_out: distributions::normal_tensor_tensor_out,
        pow_scalar_out: binary_kernels::pow_scalar_out,
        pow_tensor_scalar_out: |iter, self_, exponent, out| {
            aten::pow::pow_tensor_scalar_out(iter, self_, exponent, out, |iter, exponent| {
                binary_kernels::pow_scalar_kernel(iter, exponent)
            })
        },
        pow_tensor_tensor_out: |iter, _, _, _| binary_kernels::pow_kernel(iter),
        reciprocal_out: |iter, _, _| real_kernel(iter, Real::Reciprocal),
        relu: aten::activation::relu,
        relu_: aten::activation::relu_,
        resize_: resize::resize_,
        roll: tensor_transformations::roll,
        round_decimals_out: |iter, _, decimals, _| unary_ops::round_decimals_kernel(iter, decimals),
        round_out: |iter, self_, out| {
            aten::unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                real_kernel(iter, Real::Round)
            })
        },
        rsqrt_out: |iter, _, _| real_kernel(iter, Real::Rsqrt),
        sgn_out: |iter, _, _| unary_kernel(iter, Unary::Sign),
        sigmoid_backward_grad_input: |iter, _, _, _| {
            real_binary_kernel(iter, RealBinary::SigmoidBackward)
        },
        sigmoid_out: |iter, _, _| real_kernel(iter, Real::Sigmoid),
        sign_out: |iter, _, _| unary_kernel(iter, Unary::Sign),
        silu_backward_grad_input: |iter, _, _, _| {
            activation_kernel(iter, Activation::SiluBackward, &[])
        },
        silu_out: |iter, _, _| activation_kernel(iter, Activation::Silu, &[]),
        sin_out: |iter, _, _| real_kernel(iter, Real::Sin),
        sqrt_out: |iter, _, _| real_kernel(iter, Real::Sqrt),
        sub_out: |iter, _, _, alpha, _| binary_kernels::add_kernel(iter, alpha.negate()?),
        tanh_backward_grad_input: |iter, _, _, _| {
            real_binary_kernel(iter, RealBinary::TanhBackward)
        },
        tanh_out: |iter, _, _| real_kernel(iter, Real::Tanh),
        threshold_backward_grad_input: |iter, _, _, threshold, _| {
            activation::threshold_backward_kernel(iter, threshold)
        },
        view: tensor_shape::view,
        where_self: |condition, self_, other| {
            tensor_compare::where_self(condition, self_, other, |iter| {
                tensor_compare_kernels::where_kernel(iter)
            })
        },
        where_self_out: |condition, self_, other, out| {
            tensor_compare::where_self_out(condition, self_, other, out, |iter| {
                tensor_compare_kernels::where_kernel(iter)
            })
        },
        zero_: fill::zero_,
        all_all_out: |self_, out| {
            aten::reduce_ops::all_any_out(self_, None, false, out, true, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        all_dims_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, dim, keepdim, out, true, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        all_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, true, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        amax_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        amin_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        any_all_out: |self_, out| {
            aten::reduce_ops::all_any_out(self_, None, false, out, false, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        any_dims_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, dim, keepdim, out, false, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        any_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, false, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        dot: |self_, tensor| aten::linear_algebra::dot(self_, tensor, reduce_ops::dot_kernel),
        equal: |self_, other| {
            aten::reduce_ops::equal(self_, other, |iter| reduce_ops::equal_kernel(iter))
        },
        linalg_vector_norm_out: |self_, order, dim, keepdim, _, out| {
            aten::linear_algebra::linalg_vector_norm_out(
                self_,
                order,
                dim,
                keepdim,
                out,
                |iter, order| reduce_ops::norm_kernel(iter, order),
            )
        },
        max: |self_| {
            aten::reduce_ops::max(self_, |x, out| reduce_ops::extremum_all_kernel(x, out, true))
        },
        max_unary_out: |self_, out| {
            aten::reduce_ops::max_unary_out(self_, out, |x, out| {
                reduce_ops::extremum_all_kernel(x, out, true)
            })
        },
        mean_out: |self_, dim, keepdim, _, out| reduce_ops::mean_out(self_, dim, keepdim, out),
        min: |self_| {
            aten::reduce_ops::min(self_, |x, out| reduce_ops::extremum_all_kernel(x, out, false))
        },
        min_unary_out: |self_, out| {
            aten::reduce_ops::min_unary_out(self_, out, |x, out| {
                reduce_ops::extremum_all_kernel(x, out, false)
            })
        },
        norm_dtype_out: |self_, p, dim, keepdim, dtype, out| {
            aten::reduce_ops::norm_out(self_, p, dim, keepdim, Some(dtype), out)
        },
        norm_out: |self_, p, dim, keepdim, out| {
            aten::reduce_ops::norm_out(self_, p, dim, keepdim, None, out)
        },
        std_correction: |self_, dim, correction, keepdim| {
            aten::reduce_ops::std_var(self_, dim, correction, keepdim, |iter, correction| {
                reduce_ops::variance_kernel(iter, correction, true)
            })
        },
        std_correction_out: |self_, dim, correction, keepdim, out| {
            aten::reduce_ops::std_var_out(
                self_,
                dim,
                correction,
                keepdim,
                out,
                |iter, correction| reduce_ops::variance_kernel(iter, correction, true),
            )
        },
        sum_intlist_out: |self_, dim, keepdim, _, out| {
            aten::reduce_ops::sum_out(self_, dim, keepdim, out, |iter| reduce_ops::sum_kernel(iter))
        },
        var_correction: |self_, dim, correction, keepdim| {
            aten::reduce_ops::std_var(self_, dim, correction, keepdim, |iter, correction| {
                reduce_ops::variance_kernel(iter, correction, false)
            })
        },
        var_correction_out: |self_, dim, correction, keepdim, out| {
            aten::reduce_ops::std_var_out(
                self_,
                dim,
                correction,
                keepdim,
                out,
                |iter, correction| reduce_ops::variance_kernel(iter, correction, false),
            )
        },
        argmax_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                tensor_compare_kernels::arg_kernel(iter, true)
            })
        },
        argmin_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                tensor_compare_kernels::arg_kernel(iter, false)
            })
        },
        max_dim_max: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim, keepdim, values: &Tensor, indices: &Tensor| {
                tensor_compare_kernels::extremum_dim_kernel(x, dim, keepdim, values, indices, true)
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        min_dim_min: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim, keepdim, values: &Tensor, indices: &Tensor| {
                tensor_compare_kernels::extremum_dim_kernel(x, dim, keepdim, values, indices, false)
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        _index_put_impl_: |self_, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(
                self_,
                indices,
                values,
                accumulate,
                |iter, sizes, strides, accumulate| {
                    indexing_kernels::index_put_kernel(iter, sizes, strides, accumulate)
                },
            )
        },
        cat_out: |tensors, dim, _, _, _, _, _, out| shape::cat_kernel(tensors, dim, out),
        gather_out: |self_, dim, index, _, out| {
            indexing::gather_out(self_, dim, index, out, indexing_kernels::gather_kernel)
        },
        index_add_out: |self_, dim, index, source, alpha, out| {
            indexing::index_add_out(self_, dim, index, out, |out, dim, index| {
                indexing_kernels::index_add_kernel(out, dim, index, source, alpha)
            })
        },
        index_select_out: |self_, dim, index, out| {
            indexing::index_select_out(
                self_,
                dim,
                index,
                out,
                indexing_kernels::index_select_kernel,
            )
        },
        index_tensor_out: |iter, _, sizes, strides, _| {
            indexing_kernels::index_kernel(iter, sizes, strides)
        },
        scatter_add_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Ok(src), Update::Add)
            })
        },
        scatter_reduce_out: |self_, dim, index, src, reduce, out| {
            let update = reduction(reduce)?;
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Ok(src), update)
            })
        },
        scatter_src_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Ok(src), Update::Replace)
            })
        },
        scatter_value_out: |self_, dim, index, value, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Err(value), Update::Replace)
            })
        },
        scatter_value_reduce_out: |self_, dim, index, value, reduce, out| {
            let update = reduction(reduce)?;
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Err(value), update)
            })
        },
        tril_out: |self_, k, out| shape::triangle_kernel(self_, k, out, false),
        triu_out: |self_, k, out| shape::triangle_kernel(self_, k, out, true),
        _log_softmax_backward_data_out: |grad, output, dim, _, out| {
            aten::soft_max::softmax_backward_out(
                grad,
                output,
                dim,
                out,
                normalization::log_softmax_backward_kernel,
            )
        },
        _log_softmax_out: |self_, dim, half_to_float, out| {
            aten::soft_max::softmax_out(
                self_,
                dim,
                half_to_float,
                out,
                normalization::log_softmax_kernel,
            )
        },
        _softmax_backward_data_out: |grad, output, dim, _, out| {
            aten::soft_max::softmax_backward_out(
                grad,
                output,
                dim,
                out,
                normalization::softmax_backward_kernel,
            )
        },
        _softmax_out: |self_, dim, half_to_float, out| {
            aten::soft_max::softmax_out(
                self_,
                dim,
                half_to_float,
                out,
                normalization::softmax_kernel,
            )
        },
        bernoulli_: |self_, p, generator| {
            distributions::bernoulli_(self_, p, generator, |iter, generator| {
                distribution_kernels::bernoulli_tensor_kernel(iter, generator)
            })
        },
        bernoulli__float: |self_, p, generator| {
            distributions::bernoulli__float(self_, p, generator, |iter, p, generator| {
                distribution_kernels::bernoulli_kernel(iter, p, generator)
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
        nonzero: indexing::nonzero,
        nonzero_out: nonzero::nonzero_out,
        normal_: |self_, mean, std, generator| {
            distributions::normal_(self_, mean, std, generator, distribution_kernels::normal_kernel)
        },
        random_: |self_, generator| {
            distributions::random_(self_, generator, |iter, range, generator| {
                distribution_kernels::random_kernel(iter, range, generator)
            })
        },
        random__from: |self_, from, to, generator| {
            distributions::random__from(self_, from, to, generator, |iter, range, generator| {
                distribution_kernels::random_kernel(iter, range, generator)
            })
        },
        random__to: |self_, to, generator| {
            distributions::random__to(self_, to, generator, |iter, range, generator| {
                distribution_kernels::random_kernel(iter, range, generator)
            })
        },
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(
                n,
                generator,
                out,
                distribution_kernels::randperm_kernel,
            )
        },
        uniform_: |self_, from, to, generator| {
            distributions::uniform_(self_, from, to, generator, |iter, from, to, generator| {
                distribution_kernels::uniform_kernel(iter, from, to, generator)
            })
        },
        addmm_out: |self_, mat1, mat2, beta, alpha, out| {
            linear_algebra::multiply(Some((self_, beta)), mat1, mat2, alpha, out)
        },
        addmv_out: |self_, mat, vec, beta, alpha, out| {
            linear_algebra::multiply(Some((self_, beta)), mat, vec, alpha, out)
        },
        baddbmm_out: |self_, batch1, batch2, beta, alpha, out| {
            linear_algebra::multiply(Some((self_, beta)), batch1, batch2, alpha, out)
        },
        bmm_out: |self_, mat2, out| {
            linear_algebra::multiply(None, self_, mat2, Scalar::Long(1), out)
        },
        mm_out: |self_, mat2, out| {
            linear_algebra::multiply(None, self_, mat2, Scalar::Long(1), out)
        },
        addmm_dtype: |self_, mat1, mat2, out_dtype, beta, alpha| {
            linear_algebra::multiply_as(Some((self_, beta)), mat1, mat2, out_dtype, alpha, None)
        },
        addmm_dtype_out: |self_, mat1, mat2, out_dtype, beta, alpha, out| {
            let old = Some((self_, beta));
            linear_algebra::multiply_as(old, mat1, mat2, out_dtype, alpha, Some(out))
        },
        baddbmm_dtype: |self_, batch1, batch2, out_dtype, beta, alpha| {
            linear_algebra::multiply_as(Some((self_, beta)), batch1, batch2, out_dtype, alpha, None)
        },
        baddbmm_dtype_out: |self_, batch1, batch2, out_dtype, beta, alpha, out| {
            let old = Some((self_, beta));
            linear_algebra::multiply_as(old, batch1, batch2, out_dtype, alpha, Some(out))
        },
        bmm_dtype: |self_, mat2, out_dtype| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), None)
        },
        bmm_dtype_out: |self_, mat2, out_dtype, out| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), Some(out))
        },
        mm_dtype: |self_, mat2, out_dtype| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), None)
        },
        mm_dtype_out: |self_, mat2, out_dtype, out| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), Some(out))
        },
        unfold_backward: aten::unfold_backward::unfold_backward,
        convolution_backward: aten::convolution::convolution_backward,
        convolution_overrideable: |x,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   t,
                                   out_pad,
                                   groups| {
            let kernel = convolution_kernels::convolution_kernel;
            aten::convolution::convolution_overrideable(
                x, weight, bias, stride, padding, dilation, t, out_pad, groups, kernel,
            )
        },
        convolution_backward_overrideable: |grad, x, w, stride, pad, dil, t, out_pad, g, mask| {
            let kernel = convolution_kernels::convolution_backward_kernel;
            aten::convolution::convolution_backward_overrideable(
                grad, x, w, stride, pad, dil, t, out_pad, g, mask, kernel,
            )
        },
        max_pool2d_with_indices_out: |x, size, stride, padding, dilation, _, out, indices| {
            let kernel = pooling_kernels::max_pool2d_kernel;
            aten::dilated_max_pool2d::max_pool2d_with_indices_out(
                x, size, stride, padding, dilation, out, indices, kernel,
            )
        },
        max_pool2d_with_indices_backward_grad_input:
            |grad, _, size, stride, padding, dilation, _, indices, out| {
                let params = Pool2dParams::new("max_pool2d", size, stride, padding, dilation)?;
                aten::dilated_max_pool2d::max_pool2d_with_indices_backward_out(
                    grad,
                    indices,
                    out,
                    |grad, indices, out| {
                        pooling_kernels::max_pool2d_backward_kernel(&params, grad, indices, out)
                    },
                )
            },
        avg_pool2d_out: |x, kh, kw, dh, dw, padh, padw, _, include, divisor, out| {
            let (size, stride, padding) = ([kh, kw], [dh, dw], [padh, padw]);
            let kernel = pooling_kernels::avg_pool2d_kernel;
            aten::average_pool2d::avg_pool2d_out(
                x, size, stride, padding, include, divisor, out, kernel,
            )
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
            let kernel = pooling_kernels::avg_pool2d_backward_kernel;
            aten::average_pool2d::avg_pool2d_backward_out(
                grad, x, size, stride, padding, include, divisor, out, kernel,
            )
        },
        adaptive_avg_pool2d_out: |x, size, out| {
            let kernel = pooling_kernels::avg_pool2d_kernel;
            aten::adaptive_average_pooling::adaptive_avg_pool2d_out(x, size, out, kernel)
        },
        _adaptive_avg_pool2d: |x, size| {
            let kernel = pooling_kernels::avg_pool2d_kernel;
            aten::adaptive_average_pooling::_adaptive_avg_pool2d(x, size, kernel)
        },
        _adaptive_avg_pool2d_backward: |grad, x| {
            let kernel = pooling_kernels::avg_pool2d_backward_kernel;
            aten::adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad, x, kernel)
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
            let kernel = normalization::norm_kernel;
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
                normalization::norm_backward_kernel,
            )
        },
        native_layer_norm: |input, shape, weight, bias, eps| {
            let kernel = normalization::norm_kernel;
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
                normalization::norm_backward_kernel,
            )
        },
    }
}

/// The kernels for `cuda`. The original has `float64` there, but none of these kernels does, so already the
/// operators that every new tensor comes from refuse it.
pub(crate) fn kernels_without_float64() -> GpuKernels {
    fn check(dtype: Option<ScalarType>, name: &str) -> Result<()> {
        let dtype = dtype.unwrap_or_else(get_default_dtype);
        if dtype == ScalarType::Double { Err(elem::no_float64_on_cuda(name)) } else { Ok(()) }
    }
    GpuKernels {
        empty: |size, dtype, layout, device, pin_memory, format| {
            check(dtype, "empty")?;
            tensor_factories::empty(size, dtype, layout, device, pin_memory, format)
        },
        empty_strided: |size, stride, dtype, layout, device, pin_memory| {
            check(dtype, "empty_strided")?;
            tensor_factories::empty_strided(size, stride, dtype, layout, device, pin_memory)
        },
        ..kernels()
    }
}

/// The argument `reduce` of `scatter`.
fn reduction(reduce: &str) -> torch2rust_c10::Result<Update> {
    use torch2rust_aten::native::indexing_utils::ReductionType;
    Ok(match ReductionType::parse(reduce)? {
        ReductionType::Sum => Update::Add,
        ReductionType::Prod => Update::Multiply,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_c10::{DeviceType, DispatchKey, Result, Scalar, ScalarType};

    /// The kernels of convolution. The original leaves them to backends from outside, and calls its own
    /// ones by other names.
    const FROM_EVERY_BACKEND: [&str; 2] =
        ["convolution_overrideable", "convolution_backward_overrideable"];

    /// The requirements leave these to the CPU, although the original has kernels for GPUs. The
    /// generated structure has no fields for them.
    const ONLY_ON_CPU: &[&str] = &[
        "cumprod_out",
        "cumsum_out",
        "multinomial",
        "multinomial_out",
        "prod",
        "prod_int_out",
        "sort_values_stable",
        "topk_values",
        "unfold",
    ];

    #[test]
    fn every_operator_has_a_kernel() {
        let source = include_str!("mod.rs");
        let (_, table) = source.split_once("    GpuKernels {\n").unwrap();
        let (table, _) = table.split_once("\n    }\n}\n").unwrap();
        // The fields are the lines with an indentation of eight.
        let fields = table.lines().filter_map(|line| line.strip_prefix("        "));
        let fields = fields.filter(|line| line.starts_with(|c: char| c == '_' || c.is_lowercase()));
        let filled: BTreeSet<&str> =
            fields.map(|line| line.split([':', ',']).next().unwrap()).collect();
        let on_gpus = ops::OPERATORS
            .iter()
            .filter(|info| info.is_supported && info.kernels.contains(&DispatchKey::CUDA));
        let expected: BTreeSet<&str> = on_gpus
            .map(|info| info.rust_name)
            .chain(FROM_EVERY_BACKEND)
            .filter(|name| !ONLY_ON_CPU.contains(name))
            .collect();
        assert!(expected.len() > 150);
        assert_eq!(filled, expected);
    }

    /// One step of training a network with two layers.
    fn step(batch: i64, w1: &Tensor, w2: &Tensor) -> Result<f64> {
        let device = Some(DeviceType::MPS.into());
        let x = ops::ones::call(&[batch, 784], Some(ScalarType::Float), None, device, None)?;
        let target = ops::zeros::call(&[batch], Some(ScalarType::Long), None, device, None)?;
        let hidden = ops::relu::call(&ops::mm::call(&x, w1)?)?;
        let y = ops::log_softmax::call(&ops::mm::call(&hidden, w2)?, 1, None)?;
        let (loss, total) = ops::nll_loss_forward::call(&y, &target, None, 1, -100)?;
        let one = ops::ones_like::call(&loss, None, None, None, None, None)?;
        let grad = ops::nll_loss_backward::call(&one, &y, &target, None, 1, -100, &total)?;
        let grad = ops::_log_softmax_backward_data::call(&grad, &y, 1, ScalarType::Float)?;
        let grad_w2 = ops::mm::call(&ops::t::call(&hidden)?, &grad)?;
        let grad = ops::mm::call(&grad, &ops::t::call(w2)?)?;
        let grad = ops::threshold_backward::call(&grad, &hidden, 0.into())?;
        let grad_w1 = ops::mm::call(&ops::t::call(&x)?, &grad)?;
        ops::add_::call(w1, &grad_w1, Scalar::Double(-0.1))?;
        ops::add_::call(w2, &grad_w2, Scalar::Double(-0.1))?;
        ops::item::call(&loss)?.to::<f64>()
    }

    #[test]
    fn a_training_loop_compiles_nothing_after_its_first_step() {
        crate::register();
        if !crate::mps::is_available() {
            return println!("skipped, because this machine has no GPU for torch2rust");
        }
        let weights = |sizes: [i64; 2]| {
            let x = Tensor::from_vec(vec![0.01f32; (sizes[0] * sizes[1]) as usize], sizes);
            x.to(DeviceType::MPS)
        };
        let (w1, w2) = (weights([784, 128]), weights([128, 10]));
        // Otherwise joined kernels follow after some steps (`tests/joining.rs`).
        crate::commands::set_joining(crate::commands::Joining::AtOnce);
        let programs = || crate::stream::gpu(DeviceType::MPS).unwrap().lock().num_programs();
        let first = step(64, &w1, &w2).unwrap();
        let compiled = programs();
        let mut last = first;
        for _ in 0..5 {
            last = step(64, &w1, &w2).unwrap();
        }
        assert!(last < first);
        // The last batch of a data set is often smaller.
        step(40, &w1, &w2).unwrap();
        assert_eq!(programs(), compiled);
    }
}
