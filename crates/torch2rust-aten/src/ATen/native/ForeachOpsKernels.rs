// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/ForeachOpsKernels.cpp
//   replaced aten/src/ATen/native/cuda/ForeachBinaryOpList.cu
//   replaced aten/src/ATen/native/cuda/ForeachBinaryOpScalar.cu
//   replaced aten/src/ATen/native/cuda/ForeachBinaryOpScalarList.cu
//   replaced aten/src/ATen/native/cuda/ForeachBinaryOpScalarTensor.cu
//   replaced aten/src/ATen/native/cuda/ForeachFunctors.cuh
//   replaced aten/src/ATen/native/cuda/ForeachMinMaxFunctors.cuh
//   replaced aten/src/ATen/native/cuda/ForeachPointwiseOp.cu
//   replaced aten/src/ATen/native/cuda/ForeachReduceOp.cu
//   replaced aten/src/ATen/native/cuda/ForeachTernaryOp.cu
//   replaced aten/src/ATen/native/cuda/ForeachUnaryOp.cu

//! The operators that do the same to every tensor of a list.
//!
//! Each calls the operator for one tensor in turn, on every device. On a GPU the commands wait in the
//! queue and are sent together, which is what the kernels of the original for CUDA are for. The gradients
//! are those of the operators for one tensor.

use super::foreach_utils::{
    check_foreach_api_restrictions, check_same_number, convert_tensor_to_scalar_list,
};
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, ScalarType, get_default_dtype, torch_check};

/// The function that returns new tensors and the one that changes the first list.
///
/// `each` binds the arguments that differ from tensor to tensor, `with` those that do not.
macro_rules! foreach {
    ($(
        $name:ident $inplace:ident
        ($($each:ident: $each_type:ty),*) with ($($same:ident: $same_type:ty),*)
        = $op:ident $op_:ident ($($arg:expr),*);
    )*) => { $(
        pub fn $name(
            tensors: &[Tensor] $(, $each: &[$each_type])* $(, $same: $same_type)*
        ) -> Result<Vec<Tensor>> {
            check_foreach_api_restrictions(tensors)?;
            $(check_same_number(tensors, $each)?;)*
            let each = 0..tensors.len();
            each.map(|_i| {
                $(let $each = &$each[_i];)*
                ops::$op::call(&tensors[_i] $(, $arg)*)
            })
            .collect()
        }

        pub fn $inplace(
            tensors: &[Tensor] $(, $each: &[$each_type])* $(, $same: $same_type)*
        ) -> Result<()> {
            check_foreach_api_restrictions(tensors)?;
            $(check_same_number(tensors, $each)?;)*
            for (_i, tensor) in tensors.iter().enumerate() {
                $(let $each = &$each[_i];)*
                ops::$op_::call(tensor $(, $arg)*)?;
            }
            Ok(())
        }
    )* };
}

foreach! {
    _foreach_abs _foreach_abs_ () with () = abs abs_ ();
    _foreach_acos _foreach_acos_ () with () = acos acos_ ();
    _foreach_asin _foreach_asin_ () with () = asin asin_ ();
    _foreach_atan _foreach_atan_ () with () = atan atan_ ();
    _foreach_ceil _foreach_ceil_ () with () = ceil ceil_ ();
    _foreach_cos _foreach_cos_ () with () = cos cos_ ();
    _foreach_cosh _foreach_cosh_ () with () = cosh cosh_ ();
    _foreach_erf _foreach_erf_ () with () = erf erf_ ();
    _foreach_erfc _foreach_erfc_ () with () = erfc erfc_ ();
    _foreach_exp _foreach_exp_ () with () = exp exp_ ();
    _foreach_expm1 _foreach_expm1_ () with () = expm1 expm1_ ();
    _foreach_floor _foreach_floor_ () with () = floor floor_ ();
    _foreach_frac _foreach_frac_ () with () = frac frac_ ();
    _foreach_lgamma _foreach_lgamma_ () with () = lgamma lgamma_ ();
    _foreach_log _foreach_log_ () with () = log log_ ();
    _foreach_log10 _foreach_log10_ () with () = log10 log10_ ();
    _foreach_log1p _foreach_log1p_ () with () = log1p log1p_ ();
    _foreach_log2 _foreach_log2_ () with () = log2 log2_ ();
    _foreach_neg _foreach_neg_ () with () = neg neg_ ();
    _foreach_reciprocal _foreach_reciprocal_ () with () = reciprocal reciprocal_ ();
    _foreach_round _foreach_round_ () with () = round round_ ();
    _foreach_rsqrt _foreach_rsqrt_ () with () = rsqrt rsqrt_ ();
    _foreach_sigmoid _foreach_sigmoid_ () with () = sigmoid sigmoid_ ();
    _foreach_sign _foreach_sign_ () with () = sign sign_ ();
    _foreach_sin _foreach_sin_ () with () = sin sin_ ();
    _foreach_sinh _foreach_sinh_ () with () = sinh sinh_ ();
    _foreach_sqrt _foreach_sqrt_ () with () = sqrt sqrt_ ();
    _foreach_tan _foreach_tan_ () with () = tan tan_ ();
    _foreach_tanh _foreach_tanh_ () with () = tanh tanh_ ();
    _foreach_trunc _foreach_trunc_ () with () = trunc trunc_ ();

    _foreach_add_scalar _foreach_add__scalar
        () with (scalar: Scalar) = add_scalar add__scalar (scalar, 1.into());
    _foreach_sub_scalar _foreach_sub__scalar
        () with (scalar: Scalar) = sub_scalar sub__scalar (scalar, 1.into());
    _foreach_mul_scalar _foreach_mul__scalar
        () with (scalar: Scalar) = mul_scalar mul__scalar (scalar);
    _foreach_div_scalar _foreach_div__scalar
        () with (scalar: Scalar) = div_scalar div__scalar (scalar);
    _foreach_clamp_min_scalar _foreach_clamp_min__scalar
        () with (scalar: Scalar) = clamp_min clamp_min_ (scalar);
    _foreach_clamp_max_scalar _foreach_clamp_max__scalar
        () with (scalar: Scalar) = clamp_max clamp_max_ (scalar);
    _foreach_pow_scalar _foreach_pow__scalar
        () with (exponent: Scalar) = pow pow__scalar (exponent);

    _foreach_add_scalarlist _foreach_add__scalarlist
        (scalar: Scalar) with () = add_scalar add__scalar (*scalar, 1.into());
    _foreach_sub_scalarlist _foreach_sub__scalarlist
        (scalar: Scalar) with () = sub_scalar sub__scalar (*scalar, 1.into());
    _foreach_mul_scalarlist _foreach_mul__scalarlist
        (scalar: Scalar) with () = mul_scalar mul__scalar (*scalar);
    _foreach_div_scalarlist _foreach_div__scalarlist
        (scalar: Scalar) with () = div_scalar div__scalar (*scalar);
    _foreach_clamp_min_scalarlist _foreach_clamp_min__scalarlist
        (scalar: Scalar) with () = clamp_min clamp_min_ (*scalar);
    _foreach_clamp_max_scalarlist _foreach_clamp_max__scalarlist
        (scalar: Scalar) with () = clamp_max clamp_max_ (*scalar);
    _foreach_pow_scalarlist _foreach_pow__scalarlist
        (exponent: Scalar) with () = pow pow__scalar (*exponent);

    _foreach_add_list _foreach_add__list
        (other: Tensor) with (alpha: Scalar) = add add_ (other, alpha);
    _foreach_sub_list _foreach_sub__list
        (other: Tensor) with (alpha: Scalar) = sub sub_ (other, alpha);
    _foreach_mul_list _foreach_mul__list
        (other: Tensor) with () = mul mul_ (other);
    _foreach_div_list _foreach_div__list
        (other: Tensor) with () = div div_ (other);
    _foreach_clamp_min_list _foreach_clamp_min__list
        (other: Tensor) with () = clamp_min_tensor clamp_min__tensor (other);
    _foreach_clamp_max_list _foreach_clamp_max__list
        (other: Tensor) with () = clamp_max_tensor clamp_max__tensor (other);
    _foreach_pow_list _foreach_pow__list
        (exponent: Tensor) with () = pow_tensor_tensor pow_ (exponent);

    _foreach_addcdiv_scalar _foreach_addcdiv__scalar
        (tensor1: Tensor, tensor2: Tensor) with (value: Scalar)
        = addcdiv addcdiv_ (tensor1, tensor2, value);
    _foreach_addcdiv_scalarlist _foreach_addcdiv__scalarlist
        (tensor1: Tensor, tensor2: Tensor, value: Scalar) with ()
        = addcdiv addcdiv_ (tensor1, tensor2, *value);
    _foreach_addcmul_scalar _foreach_addcmul__scalar
        (tensor1: Tensor, tensor2: Tensor) with (value: Scalar)
        = addcmul addcmul_ (tensor1, tensor2, value);
    _foreach_addcmul_scalarlist _foreach_addcmul__scalarlist
        (tensor1: Tensor, tensor2: Tensor, value: Scalar) with ()
        = addcmul addcmul_ (tensor1, tensor2, *value);

    _foreach_lerp_scalar _foreach_lerp__scalar
        (end: Tensor) with (weight: Scalar) = lerp_scalar lerp__scalar (end, weight);
    _foreach_lerp_scalarlist _foreach_lerp__scalarlist
        (end: Tensor, weight: Scalar) with () = lerp_scalar lerp__scalar (end, *weight);
    _foreach_lerp_list _foreach_lerp__list
        (end: Tensor, weight: Tensor) with () = lerp lerp_ (end, weight);
}

fn check_scalar_tensor(scalar: &Tensor) -> Result<()> {
    torch_check!(
        scalar.dim() == 0 && scalar.numel() == 1,
        "scalar tensor expected to be 0 dim but it has {} dimensions and {} elements.",
        scalar.dim(),
        scalar.numel()
    );
    Ok(())
}

/// The operators with one tensor for the whole list, which must be a number.
macro_rules! foreach_with_tensor {
    ($(
        $name:ident $inplace:ident ($($alpha:ident)?) = $op:ident $op_:ident;
    )*) => { $(
        pub fn $name(
            tensors: &[Tensor], scalar: &Tensor $(, $alpha: Scalar)?
        ) -> Result<Vec<Tensor>> {
            check_scalar_tensor(scalar)?;
            check_foreach_api_restrictions(tensors)?;
            tensors.iter().map(|tensor| ops::$op::call(tensor, scalar $(, $alpha)?)).collect()
        }

        pub fn $inplace(tensors: &[Tensor], scalar: &Tensor $(, $alpha: Scalar)?) -> Result<()> {
            check_scalar_tensor(scalar)?;
            check_foreach_api_restrictions(tensors)?;
            tensors.iter().try_for_each(|tensor| {
                ops::$op_::call(tensor, scalar $(, $alpha)?).map(drop)
            })
        }
    )* };
}

foreach_with_tensor! {
    _foreach_add_tensor _foreach_add__tensor (alpha) = add add_;
    _foreach_mul_tensor _foreach_mul__tensor () = mul mul_;
    _foreach_div_tensor _foreach_div__tensor () = div div_;
}

/// The operators whose factors are the elements of one tensor.
macro_rules! foreach_with_packed_scalars {
    ($($name:ident = $with_list:ident -> $result:ty;)*) => { $(
        pub fn $name(
            input: &[Tensor], tensors1: &[Tensor], tensors2: &[Tensor], scalars: &Tensor,
        ) -> Result<$result> {
            let scalars = convert_tensor_to_scalar_list(scalars, input.len())?;
            $with_list(input, tensors1, tensors2, &scalars)
        }
    )* };
}

foreach_with_packed_scalars! {
    _foreach_addcdiv_tensor = _foreach_addcdiv_scalarlist -> Vec<Tensor>;
    _foreach_addcdiv__tensor = _foreach_addcdiv__scalarlist -> ();
    _foreach_addcmul_tensor = _foreach_addcmul_scalarlist -> Vec<Tensor>;
    _foreach_addcmul__tensor = _foreach_addcmul__scalarlist -> ();
}

pub fn _foreach_clone(
    tensors: &[Tensor],
    memory_format: Option<MemoryFormat>,
) -> Result<Vec<Tensor>> {
    check_foreach_api_restrictions(tensors)?;
    tensors.iter().map(|tensor| ops::clone::call(tensor, memory_format)).collect()
}

pub fn _foreach_copy_(tensors: &[Tensor], src: &[Tensor], non_blocking: bool) -> Result<()> {
    check_foreach_api_restrictions(tensors)?;
    check_same_number(tensors, src)?;
    for (tensor, src) in tensors.iter().zip(src) {
        ops::copy_::call(tensor, src, non_blocking)?;
    }
    Ok(())
}

/// Copies with the types and sizes of `tensors`. The original generates this from `_foreach_copy_`.
pub fn _foreach_copy(
    tensors: &[Tensor],
    src: &[Tensor],
    non_blocking: bool,
) -> Result<Vec<Tensor>> {
    let copies = _foreach_clone(tensors, None)?;
    _foreach_copy_(&copies, src, non_blocking)?;
    Ok(copies)
}

pub fn _foreach_zero_(tensors: &[Tensor]) -> Result<()> {
    check_foreach_api_restrictions(tensors)?;
    tensors.iter().try_for_each(|tensor| ops::zero_::call(tensor).map(drop))
}

pub fn _foreach_norm_scalar(
    tensors: &[Tensor],
    ord: Scalar,
    dtype: Option<ScalarType>,
) -> Result<Vec<Tensor>> {
    check_foreach_api_restrictions(tensors)?;
    torch_check!(
        ord.is_integral(false) || ord.is_floating_point(),
        "foreach_tensor_norm_slow expects ord to be integer or float"
    );
    let is_infinity = ord.to::<f64>()? == f64::INFINITY;
    let norm = |tensor: &Tensor| {
        torch_check!(
            !is_infinity || tensor.numel() > 0,
            "_foreach_norm cannot compute the infinity norm on an empty tensor because the operation \
             does not have an identity"
        );
        ops::linalg_vector_norm::call(tensor, ord, None, false, dtype)
    };
    tensors.iter().map(norm).collect()
}

/// The sums of the powers of the absolute values.
pub fn _foreach_powsum_scalar(
    tensors: &[Tensor],
    ord: Scalar,
    dtype: Option<ScalarType>,
) -> Result<Vec<Tensor>> {
    check_foreach_api_restrictions(tensors)?;
    tensors.iter().map(|tensor| powsum(tensor, ord, dtype)).collect()
}

/// `linalg__powsum` over all dimensions.
fn powsum(tensor: &Tensor, ord: Scalar, dtype: Option<ScalarType>) -> Result<Tensor> {
    let dtype = match dtype {
        Some(dtype) => dtype,
        None if tensor.is_floating_point() || tensor.is_complex() => tensor.dtype(),
        None => get_default_dtype(),
    };
    // The powers of reduced types are not rounded before the sum.
    let compute = if dtype.is_reduced_floating_type() { ScalarType::Float } else { dtype };
    let powers = ops::pow::call(&ops::abs::call(&tensor.try_to(compute)?)?, ord)?;
    ops::sum::call(&powers, Some(dtype.to_real_value_type()))
}

pub fn _foreach_max(tensors: &[Tensor]) -> Result<Vec<Tensor>> {
    check_foreach_api_restrictions(tensors)?;
    tensors.iter().map(ops::max::call).collect()
}

pub fn _foreach_pow_scalarandtensor(base: Scalar, exponent: &[Tensor]) -> Result<Vec<Tensor>> {
    check_foreach_api_restrictions(exponent)?;
    exponent.iter().map(|exponent| ops::pow_scalar::call(base, exponent)).collect()
}
