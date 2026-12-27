// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/TensorCompare.h (missing: get_clamp_limits)
//   partial aten/src/ATen/native/TensorCompare.cpp (missing: operators outside selection.rs, mode_out)

//! Comparisons that are more than one step: `clamp`, `where`, `isclose`, and the largest or smallest
//! element along a dimension.

use crate::native::reduce_ops_utils::{resize_reduction_with_indices, zero_numel_check_dims};
use crate::native::type_properties::{ResultTypeState, TypeSource, result_type};
use crate::native::unary_ops::empty_out;
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    DeviceType, Result, Scalar, ScalarType, TensorOptions, get_default_dtype, maybe_wrap_dim,
    torch_check, torch_check_not_implemented,
};

fn check_clamp_dtype(dtype: ScalarType) -> Result<()> {
    torch_check_not_implemented!(
        !dtype.is_complex_type(),
        "clamp is not supported for complex types"
    );
    Ok(())
}

/// The iterator for a tensor and limits that are numbers. A limit can raise the type of integers.
fn clamp_scalars(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    limits: impl IntoIterator<Item = Scalar>,
) -> Result<TensorIterator> {
    let dtype = self_.dtype();
    check_clamp_dtype(dtype)?;
    let mut common = dtype;
    if !dtype.is_floating_type() {
        let mut state = ResultTypeState::default();
        state.update(&self_.meta())?;
        for limit in limits {
            state.update_scalar(limit)?;
        }
        common = state.result_type()?;
        let is_inplace = outputs.maybe_get_output(0).is_some_and(|output| output.is_same(self_));
        torch_check!(
            common == dtype || !is_inplace,
            "result type {common} can't be cast to the desired output type {dtype}"
        );
        check_clamp_dtype(common)?;
    }
    let input = ops::to_dtype::call(self_, common, false, false, None)?;
    TensorIteratorConfig::unary_op(outputs.maybe_get_output(0), &input).build_structured(outputs)
}

const NO_LIMIT: &str = "torch.clamp: At least one of 'min' or 'max' must not be None";

pub fn clamp_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    min: Option<Scalar>,
    max: Option<Scalar>,
) -> Result<TensorIterator> {
    torch_check!(min.is_some() || max.is_some(), "{NO_LIMIT}");
    clamp_scalars(outputs, self_, min.into_iter().chain(max))
}

/// The shape function of `clamp_min` and `clamp_max` with a number.
pub fn clamp_limit_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    limit: Scalar,
) -> Result<TensorIterator> {
    check_clamp_dtype(limit.scalar_type())?;
    clamp_scalars(outputs, self_, [limit])
}

/// The inputs of the iterator are the tensor and then the limits that are there.
pub fn clamp_tensor_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
) -> Result<TensorIterator> {
    torch_check!(min.is_some() || max.is_some(), "{NO_LIMIT}");
    check_clamp_dtype(self_.dtype())?;
    let config = TensorIteratorConfig::new()
        .promote_inputs_to_common_dtype(true)
        .cast_common_dtype_to_outputs(true)
        .enforce_safe_casting_to_output(true)
        .add_output(outputs.maybe_get_output(0))
        .add_const_input(self_);
    let config = min.into_iter().chain(max).fold(config, TensorIteratorConfig::add_const_input);
    config.build_structured(outputs)
}

/// `clamp.out`, `clamp_min.out` or `clamp_max.out` with the kernel of a backend, which gets limits
/// that are numbers. A limit that is NaN makes every element NaN.
pub fn clamp_out(
    iter: &mut TensorIterator,
    min: Option<Scalar>,
    max: Option<Scalar>,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, Option<Scalar>, Option<Scalar>) -> Result<()>,
) -> Result<()> {
    let is_nan =
        |limit: Option<Scalar>| matches!(limit, Some(Scalar::Double(value)) if value.is_nan());
    if is_nan(min) || is_nan(max) {
        ops::fill__scalar::call(out, Scalar::Double(f64::NAN))?;
        return Ok(());
    }
    kernel(iter, min, max)
}

/// The three operators that give the largest or smallest element of a dimension and its place.
macro_rules! select_along_dim {
    ($($shape:ident, $module:ident, $name:literal;)*) => { $(
        pub fn $shape(
            outputs: &mut StructuredOutputs,
            self_: &Tensor,
            dim: i64,
            keepdim: bool,
        ) -> Result<ops::$module::Precomputed> {
            let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
            zero_numel_check_dims(self_, dim, $name)?;
            torch_check!(!self_.is_complex(), "{}: does not support complex input", $name);
            resize_reduction_with_indices(outputs, self_, &[dim], keepdim, self_.dtype())?;
            Ok(ops::$module::Precomputed { dim })
        }
    )* };
}

select_along_dim! {
    max_dim_shape, max_dim_max, "max()";
    min_dim_shape, min_dim_min, "min()";
}

/// `max.dim_max` or `min.dim_min` with the kernel of a backend. It gets the input, the dimension,
/// `keepdim`, the values and the indices, and always has elements to compare.
pub fn minmax_out(
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    values: &Tensor,
    indices: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, bool, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    if self_.numel() == 0 {
        return Ok(());
    }
    if self_.dim() == 0 {
        ops::copy_::call(values, self_, false)?;
        ops::zero_::call(indices)?;
        return Ok(());
    }
    // One loop writes both results there.
    torch_check!(
        !self_.device().is_cuda() || values.strides() == indices.strides(),
        "reduce_op(): expected both outputs to have same strides, but output1 has {:?} and output2 \
         has {:?}",
        values.strides(),
        indices.strides()
    );
    kernel(self_, dim, keepdim, values, indices)
}

/// NaN is the only value that differs from itself.
pub fn isnan(self_: &Tensor) -> Result<Tensor> {
    ops::ne::call(self_, self_)
}

pub fn isfinite(self_: &Tensor) -> Result<Tensor> {
    if self_.is_complex() {
        return ops::logical_and::call(
            &ops::real::call(self_)?.try_isfinite()?,
            &ops::imag::call(self_)?.try_isfinite()?,
        );
    }
    if self_.dtype().is_integral_type(true) {
        let dtype = Some(ScalarType::Bool);
        return ops::ones_like::call(self_, dtype, None, None, None, None);
    }
    let is_number = ops::eq::call(self_, self_)?;
    let is_bounded = ops::ne_scalar::call(&ops::abs::call(self_)?, Scalar::Double(f64::INFINITY))?;
    ops::mul::call(&is_number, &is_bounded)
}

pub fn isclose(
    self_: &Tensor,
    other: &Tensor,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<Tensor> {
    torch_check!(
        self_.dtype() == other.dtype(),
        "{} did not match {}",
        self_.dtype(),
        other.dtype()
    );
    torch_check!(rtol >= 0.0, "rtol must be greater than or equal to zero, but got {rtol}");
    torch_check!(atol >= 0.0, "atol must be greater than or equal to zero, but got {atol}");
    let close = ops::eq::call(self_, other)?;
    if equal_nan && (self_.is_floating_point() || self_.is_complex()) {
        let both = ops::logical_and::call(&ops::isnan::call(self_)?, &ops::isnan::call(other)?)?;
        ops::logical_or_::call(&close, &both)?;
    }
    if rtol == 0.0 && atol == 0.0 {
        return Ok(close);
    }
    let to_default =
        |tensor: &Tensor| ops::to_dtype::call(tensor, get_default_dtype(), false, false, None);
    let self_ =
        if self_.dtype() == ScalarType::Bool { to_default(self_)? } else { self_.shallow_clone() };
    let is_integral = self_.dtype().is_integral_type(true) || other.dtype().is_integral_type(true);
    let other = if is_integral { to_default(other)? } else { other.shallow_clone() };
    let scaled = ops::abs::call(&ops::mul_scalar::call(&other, Scalar::Double(rtol))?)?;
    let allowed = ops::add_scalar::call(&scaled, Scalar::Double(atol), Scalar::Long(1))?;
    let actual = ops::abs::call(&ops::sub::call(&self_, &other, Scalar::Long(1))?)?;
    let is_near =
        ops::logical_and::call(&ops::isfinite::call(&actual)?, &ops::le::call(&actual, &allowed)?)?;
    ops::logical_or_::call(&close, &is_near)
}

pub fn allclose(
    self_: &Tensor,
    other: &Tensor,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<bool> {
    let close = ops::isclose::call(self_, other, rtol, atol, equal_nan)?;
    ops::item::call(&ops::all::call(&close)?)?.to()
}

/// The first device among the tensors that is not the CPU.
fn out_device(tensors: [&Tensor; 3]) -> torch2rust_c10::Device {
    let devices = tensors.map(Tensor::device);
    devices.into_iter().find(|device| !device.is_cpu()).unwrap_or(DeviceType::CPU.into())
}

/// `where.self_out` with the kernel of a backend. The iterator has the condition, which is `bool`,
/// and the two tensors, which have the type of the output.
pub fn where_self_out(
    condition: &Tensor,
    self_: &Tensor,
    other: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let dtype = result_type([self_, other])?;
    torch_check!(out.dtype() == dtype, "Expected out type to be {dtype} but got {}", out.dtype());
    let device = out_device([condition, self_, other]);
    // Numbers may come from the CPU.
    let convert = |tensor: &Tensor, dtype| {
        let device = if tensor.dim() == 0 { device } else { tensor.device() };
        ops::to_device::call(tensor, device, dtype, false, false, None)
    };
    let (self_, other) = (convert(self_, dtype)?, convert(other, dtype)?);
    let is_byte = condition.dtype() == ScalarType::Byte;
    if is_byte {
        torch2rust_c10::torch_warn_once!(
            "where received a uint8 condition tensor. This behavior is deprecated and will be removed \
             in a future version of PyTorch. Use a boolean condition instead."
        );
    }
    let condition = convert(condition, if is_byte { ScalarType::Bool } else { condition.dtype() })?;
    torch_check!(
        condition.dtype() == ScalarType::Bool,
        "where expected condition to be a boolean tensor, but got a tensor with dtype {}",
        condition.dtype()
    );
    TensorIteratorConfig::new()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(&condition)
        .add_const_input(&self_)
        .add_const_input(&other)
        .build()?
        .run(kernel)?;
    Ok(out.shallow_clone())
}

/// `where.self` with the kernel of a backend. See [`where_self_out`].
pub fn where_self(
    condition: &Tensor,
    self_: &Tensor,
    other: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let options = TensorOptions {
        dtype_opt: Some(result_type([self_, other])?),
        device_opt: Some(out_device([condition, self_, other])),
        ..self_.options()
    };
    where_self_out(condition, self_, other, &empty_out(options)?, kernel)
}

/// A number as a tensor for `where`, on the device of a tensor.
fn where_number(value: Scalar, like: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::scalar_tensor::call(value, Some(dtype), None, Some(like.device()), None)
}

pub fn where_scalarself(condition: &Tensor, self_: Scalar, other: &Tensor) -> Result<Tensor> {
    let dtype = result_type([TypeSource::from(other), self_.into()])?;
    let other = ops::to_dtype::call(other, dtype, false, false, None)?;
    ops::where_self::call(condition, &where_number(self_, &other, dtype)?, &other)
}

pub fn where_scalarother(condition: &Tensor, self_: &Tensor, other: Scalar) -> Result<Tensor> {
    let dtype = result_type([TypeSource::from(self_), other.into()])?;
    let self_ = ops::to_dtype::call(self_, dtype, false, false, None)?;
    ops::where_self::call(condition, &self_, &where_number(other, &self_, dtype)?)
}

pub fn where_scalar(condition: &Tensor, self_: Scalar, other: Scalar) -> Result<Tensor> {
    let dtype = result_type([self_, other])?;
    let number = |value| where_number(value, condition, dtype);
    ops::where_self::call(condition, &number(self_)?, &number(other)?)
}

pub fn where_condition(condition: &Tensor) -> Result<Vec<Tensor>> {
    ops::nonzero_numpy::call(condition)
}

pub fn isinf(a: &Tensor) -> Result<Tensor> {
    if a.is_complex() {
        return ops::logical_or::call(
            &ops::isinf::call(&a.try_real()?)?,
            &ops::isinf::call(&a.try_imag()?)?,
        );
    }
    if a.dtype().is_integral_type(true) {
        return ops::zeros_like::call(a, Some(ScalarType::Bool), None, None, None, None);
    }
    ops::eq_scalar::call(&a.try_abs()?, Scalar::Double(f64::INFINITY))
}

pub fn boolean_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    name: &str,
) -> Result<TensorIterator> {
    if name == "signbit" {
        torch_check_not_implemented!(
            !a.is_complex(),
            "signbit is not implemented for complex tensors."
        );
    }
    torch_check!(!a.is_complex(), "{name} does not support complex inputs.");
    let out = outputs.maybe_get_output(0);
    torch_check!(
        out.is_none_or(|x| x.dtype() == ScalarType::Bool),
        "{name} does not support non-boolean outputs."
    );
    TensorIteratorConfig::unary_op(out, a)
        .check_all_same_dtype(false)
        .declare_static_dtype(ScalarType::Bool)
        .build_structured(outputs)
}

fn check_membership(dtype: ScalarType) -> Result<()> {
    torch_check!(
        !matches!(dtype, ScalarType::Bool | ScalarType::ComplexFloat | ScalarType::ComplexDouble),
        "Unsupported input type encountered for isin(): {dtype}"
    );
    Ok(())
}

pub fn isin_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    b: &Tensor,
    _unique: bool,
    _invert: bool,
) -> Result<()> {
    check_membership(a.dtype())?;
    check_membership(b.dtype())?;
    outputs.set_output_raw_strided(
        0,
        &a.sizes(),
        None,
        super::reduce_ops_utils::with_dtype(a, ScalarType::Bool),
    )
}
pub fn isin_ts_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    b: Scalar,
    _unique: bool,
    _invert: bool,
) -> Result<()> {
    check_membership(a.dtype())?;
    check_membership(b.scalar_type())?;
    outputs.set_output_raw_strided(
        0,
        &a.sizes(),
        None,
        super::reduce_ops_utils::with_dtype(a, ScalarType::Bool),
    )
}
pub fn isin_st_shape(
    outputs: &mut StructuredOutputs,
    a: Scalar,
    b: &Tensor,
    _unique: bool,
    _invert: bool,
) -> Result<()> {
    check_membership(a.scalar_type())?;
    check_membership(b.dtype())?;
    outputs.set_output_raw_strided(
        0,
        if b.is_meta() { &[0] } else { &[] },
        None,
        super::reduce_ops_utils::with_dtype(b, ScalarType::Bool),
    )
}

/// Tile the membership comparison so a large set does not allocate the full
/// Cartesian product. Delay the write to out until every input has been read.
pub fn isin(a: &Tensor, b: &Tensor, _unique: bool, invert: bool, out: &Tensor) -> Result<()> {
    let values = a.try_reshape([-1, 1])?;
    let tests = b.try_reshape([-1])?;
    let found =
        ops::zeros::call(&[a.numel()], Some(ScalarType::Bool), None, Some(a.device()), None)?;
    let mut start = 0;
    while start < a.numel() {
        let m = (a.numel() - start).min(4096);
        let chunk = values.try_narrow(0, start, m)?;
        let result = found.try_narrow(0, start, m)?;
        let mut test = 0;
        while test < b.numel() {
            let n = (b.numel() - test).min(1024);
            let matches = chunk.try_eq(&tests.try_narrow(0, test, n)?)?.try_any_dim(1)?;
            result.try_logical_or_(&matches)?;
            test += n;
        }
        start += m;
    }
    if invert {
        found.try_logical_not_()?;
    }
    ops::copy_::call(out, &found.try_reshape(&a.sizes()[..])?, false)?;
    Ok(())
}
pub fn isin_ts(a: &Tensor, b: Scalar, _unique: bool, invert: bool, out: &Tensor) -> Result<()> {
    if invert {
        ops::ne_scalar_out::call(a, b, out)?;
    } else {
        ops::eq_scalar_out::call(a, b, out)?;
    }
    Ok(())
}
pub fn isin_st(a: Scalar, b: &Tensor, _unique: bool, invert: bool, out: &Tensor) -> Result<()> {
    let values = if b.is_cpu() { b.try_view([-1])? } else { b.shallow_clone() };
    let found = values.try_eq_scalar(a)?.try_any()?;
    if invert {
        found.try_logical_not_()?;
    }
    ops::copy_::call(out, &found, false)?;
    Ok(())
}
