// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/ReduceOps.h
//   partial aten/src/ATen/native/ReduceOps.cpp (missing: operators outside selection.rs, std_var_all_cpu)
//   ported  aten/src/ATen/native/ReduceAllOps.h
//   partial aten/src/ATen/native/ReduceAllOps.cpp (missing: _aminmax_all)

//! Operators that combine the elements of one or more dimensions.

use crate::native::reduce_ops_utils::{
    get_dtype_from_self, make_reduction, make_reduction_resizing, resize_reduction, with_dtype,
    zero_numel_check_dim_list, zero_numel_check_dims,
};
use crate::native::resize::resize_output;
use crate::native::unary_ops::empty_out;
use crate::{StructuredOutputs, Tensor, TensorIterator, ops};
use torch2rust_c10::{
    DimVector, GradMode, MemoryFormat, Result, Scalar, ScalarType, can_cast, maybe_wrap_dim,
    torch_check, torch_check_index,
};

/// The type of the result: that of the output if there is one, unless the call names another.
fn infer_dtype(
    outputs: &StructuredOutputs,
    self_: &Tensor,
    dtype: Option<ScalarType>,
) -> ScalarType {
    match outputs.maybe_get_output(0) {
        Some(output) => dtype.unwrap_or(output.dtype()),
        None => get_dtype_from_self(self_, dtype),
    }
}

pub fn sum_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<()> {
    let dtype = infer_dtype(outputs, self_, dtype);
    resize_reduction(outputs, self_, dim, keepdim, dtype, false)
}

pub fn prod_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<()> {
    sum_shape(outputs, self_, Some(&[dim]), keepdim, dtype)
}

pub fn mean_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<()> {
    let in_dtype = get_dtype_from_self(self_, dtype);
    let what = if dtype.is_some() { "Optional" } else { "Input" };
    torch_check!(
        in_dtype.is_floating_type() || in_dtype.is_complex_type(),
        "mean(): could not infer output dtype. {what} dtype must be either a floating point or \
         complex dtype. Got: {}",
        dtype.unwrap_or(self_.dtype())
    );
    sum_shape(outputs, self_, dim, keepdim, dtype)
}

fn all_any_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
) -> Result<()> {
    let dtype = match outputs.maybe_get_output(0) {
        Some(output) => {
            let dtype = output.dtype();
            torch_check!(
                matches!(dtype, ScalarType::Bool | ScalarType::Byte),
                "all and any only support bool tensor for result, got: {dtype}"
            );
            dtype
        }
        // An old exception: the result for uint8 is uint8.
        None if self_.dtype() == ScalarType::Byte => ScalarType::Byte,
        None => ScalarType::Bool,
    };
    resize_reduction(outputs, self_, dim, keepdim, dtype, true)
}

/// The shape function of `all` and `any` over one dimension.
pub fn all_any_dim_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
) -> Result<()> {
    all_any_shape(outputs, self_, Some(&[dim]), keepdim)
}

pub fn all_any_dims_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
) -> Result<()> {
    all_any_shape(outputs, self_, dim, keepdim)
}

pub fn all_any_all_shape(outputs: &mut StructuredOutputs, self_: &Tensor) -> Result<()> {
    all_any_shape(outputs, self_, None, false)
}

/// The shape function of `argmax` and `argmin`.
pub fn argmax_argmin_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: Option<i64>,
    keepdim: bool,
) -> Result<()> {
    let name = "argmax() and argmin()";
    torch_check!(!self_.is_complex(), "{name}: does not support complex input");
    torch_check!(self_.dtype() != ScalarType::Bool, "{name}: does not support bool input");
    match dim {
        Some(dim) => {
            zero_numel_check_dims(self_, maybe_wrap_dim(dim, self_.dim(), true)?, name)?;
        }
        None => torch_check_index!(
            self_.numel() != 0,
            "{name}: Expected reduction dim to be specified for input.numel() == 0."
        ),
    }
    let dims = dim.map(|dim| [dim]);
    let dims = dims.as_ref().map_or(&[][..], |dim| dim);
    resize_reduction(outputs, self_, Some(dims), keepdim, ScalarType::Long, false)
}

/// The shape function of `cumsum` and `cumprod`.
pub fn cum_op_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    dtype: Option<ScalarType>,
) -> Result<()> {
    maybe_wrap_dim(dim, self_.dim(), true)?;
    let dtype = infer_dtype(outputs, self_, dtype);
    outputs.set_output_raw_strided(0, &self_.sizes(), None, with_dtype(self_, dtype))
}

/// The shape function of `amax` and `amin`.
pub fn amax_amin_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: &[i64],
    keepdim: bool,
) -> Result<()> {
    let dtype = self_.dtype();
    if let Some(output) = outputs.maybe_get_output(0) {
        torch_check!(
            output.dtype() == dtype,
            "Expected the dtype for input and out to match, but got {dtype} for input's dtype and \
             {} for out's dtype.",
            output.dtype()
        );
    }
    if self_.numel() == 0 {
        zero_numel_check_dim_list(self_, dim, "amax() and amin()")?;
    }
    resize_reduction(outputs, self_, Some(dim), keepdim, dtype, false)
}

fn norm_shape_with(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: &[i64],
    keepdim: bool,
    dtype: ScalarType,
) -> Result<()> {
    torch_check!(
        dtype.is_floating_type() || dtype.is_complex_type(),
        "norm(): the dtype should be either floating point or complex. Got {dtype} instead."
    );
    let dtype = outputs.maybe_get_output(0).map_or(dtype.to_real_value_type(), Tensor::dtype);
    resize_reduction(outputs, self_, Some(dim), keepdim, dtype, false)
}

pub fn norm_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _p: Option<Scalar>,
    dim: &[i64],
    keepdim: bool,
) -> Result<()> {
    norm_shape_with(outputs, self_, dim, keepdim, self_.dtype())
}

pub fn norm_dtype_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _p: Option<Scalar>,
    dim: &[i64],
    keepdim: bool,
    dtype: ScalarType,
) -> Result<()> {
    norm_shape_with(outputs, self_, dim, keepdim, dtype)
}

/// Runs the kernel of a reduction, or fills the result when there is nothing to reduce.
fn reduce_or_fill(
    mut iter: TensorIterator,
    out: &Tensor,
    empty: Scalar,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    if iter.numel() == 0 {
        ops::fill__scalar::call(out, empty)?;
        return Ok(());
    }
    iter.run(kernel)
}

/// `sum.IntList_out` with the kernel of a backend. Input and output have the type of the output.
pub fn sum_out(
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    let iter = make_reduction(self_, out, dim, keepdim, out.dtype())?;
    reduce_or_fill(iter, out, Scalar::Long(0), kernel)
}

/// `prod.int_out` with the kernel of a backend.
pub fn prod_out(
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    let iter = make_reduction(self_, out, Some(&[dim]), keepdim, out.dtype())?;
    reduce_or_fill(iter, out, Scalar::Long(1), kernel)
}

/// `prod` over all elements with the kernel of a backend.
pub fn prod(
    self_: &Tensor,
    dtype: Option<ScalarType>,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let dtype = get_dtype_from_self(self_, dtype);
    let out = ops::empty::call(&[], Some(dtype), None, Some(self_.device()), None, None)?;
    let iter = make_reduction(self_, &out, None, false, dtype)?;
    reduce_or_fill(iter, &out, Scalar::Long(1), kernel)?;
    Ok(out)
}

/// `mean.out` for a backend without a kernel of its own: a sum and a division.
pub fn mean_out(self_: &Tensor, dim: Option<&[i64]>, keepdim: bool, out: &Tensor) -> Result<()> {
    let count = match dim {
        Some(dims) if !dims.is_empty() && self_.dim() > 0 => {
            dims.iter().try_fold(1, |count, dim| self_.try_size(*dim).map(|size| count * size))?
        }
        _ => self_.numel(),
    };
    ops::sum_intlist_out::call(self_, dim, keepdim, Some(out.dtype()), out)?;
    ops::div__scalar::call(out, Scalar::Long(count))?;
    Ok(())
}

/// `mean.out` with a kernel that computes the mean itself.
pub fn mean_out_with(
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    let iter = make_reduction(self_, out, dim, keepdim, out.dtype())?;
    reduce_or_fill(iter, out, Scalar::Double(f64::NAN), kernel)
}

/// `all` or `any` in every form, with the kernel of a backend. Input and output have the type of
/// the output, which is `bool` or `uint8`. `empty` is the result for no elements: true for `all`.
pub fn all_any_out(
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
    out: &Tensor,
    empty: bool,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    // A number that becomes `uint8` could turn from true into 0.
    let input = ops::to_dtype::call(self_, ScalarType::Bool, false, false, None)?;
    if self_.numel() == 1 {
        let input = ops::view::call(&input, &out.sizes())?;
        ops::copy_::call(out, &input, false)?;
        return Ok(());
    }
    if dim.is_some_and(<[i64]>::is_empty) {
        ops::copy_::call(out, &input, false)?;
        return Ok(());
    }
    let iter = make_reduction(&input, out, dim, keepdim, out.dtype())?;
    reduce_or_fill(iter, out, Scalar::Bool(empty), kernel)
}

/// `amax.out` or `amin.out` with the kernel of a backend.
pub fn amax_amin_out(
    self_: &Tensor,
    dim: &[i64],
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    let mut iter = make_reduction(self_, out, Some(dim), keepdim, self_.dtype())?;
    if iter.numel() == 0 { Ok(()) } else { iter.run(kernel) }
}

/// `argmax.out` or `argmin.out` with the kernel of a backend. The output is `int64` and the input
/// keeps its type. A part of the iterator says with [`crate::LoopNest::view_offsets`] where it lies.
pub fn argmax_argmin_out(
    self_: &Tensor,
    dim: Option<i64>,
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    let mut iter = match dim {
        Some(dim) => {
            let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
            if self_.sizes().get(dim as usize).is_none_or(|size| *size == 1) {
                ops::zero_::call(out)?;
                return Ok(());
            }
            make_index_reduction(self_, out, &[dim], keepdim)?
        }
        None => make_index_reduction(&ops::reshape::call(self_, &[-1])?, out, &[], false)?,
    };
    if iter.numel() == 0 { Ok(()) } else { iter.run(kernel) }
}

fn make_index_reduction(
    self_: &Tensor,
    out: &Tensor,
    dims: &[i64],
    keepdim: bool,
) -> Result<TensorIterator> {
    use crate::native::reduce_ops_utils::{make_dim_mask, review_reduce_result};
    let mask = make_dim_mask(Some(dims), self_.dim(), false)?;
    let viewed = review_reduce_result(out, self_.dim(), mask, keepdim)?;
    crate::TensorIteratorConfig::reduce_op(&[&viewed], self_)
        .promote_inputs_to_common_dtype(false)
        .check_all_same_dtype(false)
        .build()
}

/// The number that is not larger (`lower_bound`) or not smaller than any other of the type.
fn bound(dtype: ScalarType, is_lower: bool) -> Scalar {
    let (low, high) = match dtype {
        ScalarType::Bool => (Scalar::Bool(false), Scalar::Bool(true)),
        ScalarType::Byte => (0u8.into(), u8::MAX.into()),
        ScalarType::Int => (i32::MIN.into(), i32::MAX.into()),
        ScalarType::Long => (i64::MIN.into(), i64::MAX.into()),
        _ => (f64::NEG_INFINITY.into(), f64::INFINITY.into()),
    };
    if is_lower { low } else { high }
}

/// `max.unary_out` and `max` over all elements, and the same for `min`, with the kernel of a
/// backend, which gets the contiguous input with at least one element and the output, of the same
/// type.
macro_rules! min_max_all {
    ($($name:ident, $unary_out:ident, $is_max:literal;)*) => { $(
        pub fn $unary_out(
            self_: &Tensor,
            out: &Tensor,
            kernel: impl FnOnce(&Tensor, &Tensor) -> Result<()>,
        ) -> Result<Tensor> {
            torch_check!(
                self_.device() == out.device(),
                "input and output must be on the same device"
            );
            if self_.device().is_cuda() {
                torch_check!(
                    self_.dtype() == out.dtype(),
                    "{}_all: provided dtype must match dtype of result. Got {} and {}.",
                    stringify!($name), out.dtype(), self_.dtype()
                );
            }
            torch_check!(
                can_cast(self_.dtype(), out.dtype()),
                "result type {} can't be cast to the desired output type {}",
                self_.dtype(),
                out.dtype()
            );
            resize_output(out, &[])?;
            if self_.numel() == 0 {
                // Unlike `max` without an output, the original accepts this.
                return ops::fill__scalar::call(out, bound(self_.dtype(), $is_max));
            }
            if out.dtype() == self_.dtype() {
                kernel(&ops::contiguous::call(self_, MemoryFormat::Contiguous)?, out)?;
                return Ok(out.shallow_clone());
            }
            ops::copy_::call(out, &$name(self_, kernel)?, false)
        }

        pub fn $name(
            self_: &Tensor,
            kernel: impl FnOnce(&Tensor, &Tensor) -> Result<()>,
        ) -> Result<Tensor> {
            torch_check!(
                self_.numel() > 0,
                "{}(): Expected reduction dim to be specified for input.numel() == 0. Specify the \
                 reduction dim with the 'dim' argument.",
                stringify!($name)
            );
            let (dtype, device) = (Some(self_.dtype()), Some(self_.device()));
            let out = ops::empty::call(&[], dtype, None, device, None, None)?;
            kernel(&ops::contiguous::call(self_, MemoryFormat::Contiguous)?, &out)?;
            Ok(out)
        }
    )* };
}

min_max_all! {
    max, max_unary_out, true;
    min, min_unary_out, false;
}

/// `cumsum.out` or `cumprod.out` with the kernel of a backend, which gets the input in the type of
/// the output, the dimension and the output.
pub fn cum_op_out(
    self_: &Tensor,
    dim: i64,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, &Tensor) -> Result<()>,
) -> Result<()> {
    if self_.dim() == 0 {
        ops::copy_::call(out, self_, false)?;
        return Ok(());
    }
    if self_.numel() == 0 {
        return Ok(());
    }
    let input = ops::to_dtype::call(self_, out.dtype(), false, false, None)?;
    // Check the original buffers before a scan can hide their overlap in a temporary.
    crate::memory_overlap::assert_no_internal_overlap(&out.meta())?;
    crate::memory_overlap::assert_no_partial_overlap(&out.meta(), &input.meta())?;
    kernel(&input, maybe_wrap_dim(dim, self_.dim(), true)?, out)
}

/// `norm.out` and `norm.dtype_out` for every backend: another name for a vector norm.
pub fn norm_out(
    self_: &Tensor,
    p: Option<Scalar>,
    dim: &[i64],
    keepdim: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<()> {
    let order = p.unwrap_or(Scalar::Double(2.0));
    ops::linalg_vector_norm_out::call(self_, order, Some(dim), keepdim, dtype, out)?;
    Ok(())
}

/// `std.correction_out` or `var.correction_out` with the kernel of a backend, which gets the
/// iterator and the correction. It computes the variance or its square root.
pub fn std_var_out(
    name: &str,
    self_: &Tensor,
    dim: Option<&[i64]>,
    correction: Option<Scalar>,
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, f64) -> Result<()>,
) -> Result<Tensor> {
    if self_.is_complex() {
        let variance = |x: &Tensor| ops::var_correction::call(x, dim, correction, keepdim);
        let re = variance(&ops::real::call(self_)?)?;
        let im = variance(&ops::imag::call(self_)?)?;
        let sum = re.try_add(&im)?;
        let result = if name == "std" { sum.try_sqrt()? } else { sum };
        resize_output(out, &result.sizes())?;
        return ops::copy_::call(out, &result, false);
    }
    torch_check!(
        self_.is_floating_point(),
        "std and var only support floating point and complex dtypes"
    );
    let correction: f64 = correction.unwrap_or(Scalar::Long(1)).to()?;
    let iter = make_reduction_resizing(self_, out, dim, keepdim, out.dtype())?;
    torch_check!(
        can_cast(self_.dtype(), out.dtype()),
        "result type {} can't be cast to the desired output type {}",
        self_.dtype(),
        out.dtype()
    );
    let count = self_.numel().checked_div(out.numel()).unwrap_or(0);
    if count as f64 <= correction {
        torch2rust_c10::torch_warn!(
            "{name}(): degrees of freedom is <= 0. Correction should be strictly less than the \
             reduction factor (input numel divided by output numel)."
        );
    }
    reduce_or_fill(iter, out, Scalar::Double(f64::NAN), |iter| kernel(iter, correction))?;
    Ok(out.shallow_clone())
}

/// `std.correction` or `var.correction` with the kernel of a backend. See [`std_var_out`].
pub fn std_var(
    name: &str,
    self_: &Tensor,
    dim: Option<&[i64]>,
    correction: Option<Scalar>,
    keepdim: bool,
    kernel: impl FnOnce(&mut TensorIterator, f64) -> Result<()>,
) -> Result<Tensor> {
    let out = empty_out(with_dtype(self_, self_.dtype().to_real_value_type()))?;
    std_var_out(name, self_, dim, correction, keepdim, &out, kernel)
}

pub fn sum(self_: &Tensor, dtype: Option<ScalarType>) -> Result<Tensor> {
    ops::sum_dim_intlist::call(self_, Some(&[]), false, dtype)
}

pub fn mean(self_: &Tensor, dtype: Option<ScalarType>) -> Result<Tensor> {
    ops::mean_dim::call(self_, Some(&[]), false, dtype)
}

pub fn mean_dtype_out(self_: &Tensor, dtype: Option<ScalarType>, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        can_cast(self_.dtype(), out.dtype()),
        "mean.dtype_out(): input types can't be cast to the desired output type {}",
        out.dtype()
    );
    ops::mean_out::call(self_, Some(&[]), false, dtype, out)
}

pub fn norm(self_: &Tensor, p: Scalar) -> Result<Tensor> {
    ops::norm_scalaropt_dim::call(self_, Some(p), &[], false)
}

pub fn norm_scalaropt_dtype(
    self_: &Tensor,
    p: Option<Scalar>,
    dtype: ScalarType,
) -> Result<Tensor> {
    ops::norm_scalaropt_dim_dtype::call(self_, p, &[], false, dtype)
}

/// `std` and `var` with a flag instead of a correction.
macro_rules! unbiased {
    ($($all:ident, $dim:ident, $out:ident => $correction:ident, $correction_out:ident;)*) => { $(
        pub fn $all(self_: &Tensor, unbiased: bool) -> Result<Tensor> {
            ops::$correction::call(self_, None, Some(Scalar::Long(unbiased.into())), false)
        }

        pub fn $dim(
            self_: &Tensor,
            dim: Option<&[i64]>,
            unbiased: bool,
            keepdim: bool,
        ) -> Result<Tensor> {
            ops::$correction::call(self_, dim, Some(Scalar::Long(unbiased.into())), keepdim)
        }

        pub fn $out(
            self_: &Tensor,
            dim: Option<&[i64]>,
            unbiased: bool,
            keepdim: bool,
            out: &Tensor,
        ) -> Result<Tensor> {
            let correction = Some(Scalar::Long(unbiased.into()));
            ops::$correction_out::call(self_, dim, correction, keepdim, out)
        }
    )* };
}

unbiased! {
    std, std_dim, std_out => std_correction, std_correction_out;
    var, var_dim, var_out => var_correction, var_correction_out;
}

/// `all` and `any` over several dimensions, one after the other.
macro_rules! all_any_dims {
    ($($name:ident, $out:ident => $all:ident, $one:ident;)*) => { $(
        pub fn $name(self_: &Tensor, dim: Option<&[i64]>, keepdim: bool) -> Result<Tensor> {
            let Some(dims) = dim else {
                let result = ops::$all::call(self_)?;
                let ones = DimVector::from_elem(1, self_.dim() as usize);
                return if keepdim { ops::expand::call(&result, &ones, false) } else { Ok(result) };
            };
            if dims.is_empty() {
                let dtype = match self_.dtype() {
                    ScalarType::Byte => ScalarType::Byte,
                    _ => ScalarType::Bool,
                };
                let result = ops::ne_scalar::call(self_, Scalar::Long(0))?;
                return ops::to_dtype::call(&result, dtype, false, false, None);
            }
            let mut result = self_.shallow_clone();
            for dim in dims {
                result = ops::$one::call(&result, *dim, true)?;
            }
            if keepdim { Ok(result) } else { ops::squeeze_dims::call(&result, dims) }
        }

        pub fn $out(
            self_: &Tensor,
            dim: Option<&[i64]>,
            keepdim: bool,
            out: &Tensor,
        ) -> Result<Tensor> {
            torch_check!(
                self_.device() == out.device(),
                "output must be on the same device as input"
            );
            let result = $name(self_, dim, keepdim)?;
            resize_output(out, &result.sizes())?;
            ops::copy_::call(out, &result, false)
        }
    )* };
}

all_any_dims! {
    all_dims, all_dims_out => all, all_dim;
    any_dims, any_dims_out => any, any_dim;
}

/// `equal` with the kernel of a backend, which gets an iterator over two tensors of the same shape
/// and type and says whether all elements are equal.
pub fn equal(
    self_: &Tensor,
    other: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<bool>,
) -> Result<bool> {
    torch_check!(
        self_.device() == other.device(),
        "Cannot compare two tensors on different devices. Got: {} and {}",
        self_.device(),
        other.device()
    );
    if !self_.is_same_size(other) {
        return Ok(false);
    }
    let mut iter = crate::TensorIteratorConfig::new()
        .promote_inputs_to_common_dtype(true)
        .add_const_input(self_)
        .add_const_input(other)
        .build()?;
    torch_check!(!iter.is_meta(), "equal needs the elements, which meta tensors do not have");
    if iter.numel() == 0 { Ok(true) } else { kernel(&mut iter) }
}

pub fn value_selecting_reduction_backward(
    grad: &Tensor,
    dim: i64,
    indices: &Tensor,
    sizes: &[i64],
    keepdim: bool,
) -> Result<Tensor> {
    let (dtype, device) = (Some(grad.dtype()), Some(grad.device()));
    let result = ops::zeros::call(sizes, dtype, None, device, None)?;
    if keepdim || sizes.is_empty() {
        return ops::scatter_::call(&result, dim, indices, grad);
    }
    let (grad, indices) = (ops::unsqueeze::call(grad, dim)?, ops::unsqueeze::call(indices, dim)?);
    ops::scatter_::call(&result, dim, &indices, &grad)
}

/// The gradient of `cumprod`.
///
/// Along the dimension, every output behind the first zero is zero. An element before it gets the sum
/// of `grad * output` from its place on, divided by itself. The zero gets the same sum with outputs
/// computed as if it were one, and the elements behind it get nothing. The original first looks
/// whether there is a zero at all.
pub fn cumprod_backward(
    grad: &Tensor,
    input: &Tensor,
    dim: i64,
    output: &Tensor,
) -> Result<Tensor> {
    if input.numel() <= 1 || input.try_size(maybe_wrap_dim(dim, input.dim(), true)?)? == 1 {
        return Ok(grad.shallow_clone());
    }
    let input = &ops::conj::call(input)?;
    let output = &ops::conj::call(output)?;
    let sum_from_here = |outputs: &Tensor| {
        let weighted = ops::flip::call(&ops::mul::call(outputs, grad)?, &[dim])?;
        ops::flip::call(&ops::cumsum::call(&weighted, dim, None)?, &[dim])
    };
    let is_zero = ops::eq_scalar::call(input, Scalar::Long(0))?;
    if GradMode::is_enabled() && ops::item::call(&ops::any::call(&is_zero)?)?.to()? {
        return differentiable_cumprod_backward(grad, input, dim);
    }
    let zeros_so_far = ops::cumsum::call(&is_zero, dim, None)?;
    let is_before = ops::eq_scalar::call(&zeros_so_far, Scalar::Long(0))?;
    let is_first =
        ops::logical_and::call(&is_zero, &ops::eq_scalar::call(&zeros_so_far, Scalar::Long(1))?)?;

    let divisor = ops::where_scalarother::call(&is_before, input, Scalar::Long(1))?;
    let before = ops::div::call(&sum_from_here(output)?, &divisor)?;
    let without_zero = ops::where_scalarself::call(&is_first, Scalar::Long(1), input)?;
    let first = sum_from_here(&ops::cumprod::call(&without_zero, dim, None)?)?;
    let rest = ops::where_scalarother::call(&is_first, &first, Scalar::Long(0))?;
    ops::where_self::call(&is_before, &before, &rest)
}

/// The same with a number of operations that grows with the square of the length. The function above
/// is right for elements that are zero, but its derivative is not.
fn differentiable_cumprod_backward(grad: &Tensor, input: &Tensor, dim: i64) -> Result<Tensor> {
    let length = input.try_size(dim)?;
    let slices: Vec<Tensor> = (0..length)
        .map(|k| {
            // The outputs from `k` on, computed without the element `k`.
            let grad = ops::narrow::call(grad, dim, k, length - k)?;
            let ones = ops::ones_like::call(
                &ops::narrow::call(input, dim, k, 1)?,
                None,
                None,
                None,
                None,
                None,
            )?;
            let rest = ops::narrow::call(input, dim, k + 1, length - k - 1)?;
            let mut omitted = ops::cumprod::call(&ops::cat::call(&[ones, rest], dim)?, dim, None)?;
            if k > 0 {
                let before = ops::narrow::call(input, dim, 0, k)?;
                let before = ops::prod_dim_int::call(&before, dim, true, None)?;
                omitted = ops::mul::call(&omitted, &before)?;
            }
            ops::sum_dim_intlist::call(&ops::mul::call(&grad, &omitted)?, Some(&[dim]), true, None)
        })
        .collect::<Result<_>>()?;
    ops::cat::call(&slices, dim)
}

/// Grid spacing in each requested direction of `gradient`.
pub enum Spacing {
    Uniform(f64),
    Coordinates(Tensor),
}

pub fn gradient(x: &Tensor, dims: &[i64], steps: &[Spacing], order: i64) -> Result<Vec<Tensor>> {
    torch_check!(x.dtype() != ScalarType::Byte, "torch.gradient does not support uint8 input.");
    torch_check!(
        steps.len() == dims.len(),
        "torch.gradient expected spacing and dim arguments to have the same length"
    );
    torch_check!(
        order == 1 || order == 2,
        "torch.gradient only supports edge_order=1 and edge_order=2."
    );
    crate::wrap_dim_utils::dim_list_to_bitset(dims, x.dim())?;
    dims.iter().zip(steps).map(|(&axis,spacing)|{
        let d=maybe_wrap_dim(axis,x.dim(),false)?;
        let n=x.try_size(d)?;
        torch_check!(n>order,"torch.gradient expected each dimension size to be at least edge_order+1");
        let slice=|i,l|x.try_narrow(d,i,l);
        let point=|i|slice(i,1);
        let (start,center,end)=match spacing{
            Spacing::Uniform(h)=>{
                let center=slice(2,n-2)?.try_sub(&slice(0,n-2)?)?.try_div_scalar(*h)?.try_div_scalar(2)?;
                let edge=|i,dir:i64|->Result<Tensor>{
                    let a=point(i)?;
                    let b=point(i+dir)?;
                    let delta=if order==1{b.try_sub(&a)?}else{
                        a.try_mul_scalar(-1.5)?.try_add(&b.try_mul_scalar(2)?)?.try_sub(&point(i+2*dir)?.try_mul_scalar(0.5)?)?
                    };
                    delta.try_div_scalar(*h*dir as f64)
                };
                (edge(0,1)?,center,edge(n-1,-1)?)
            }
            Spacing::Coordinates(grid)=>{
                torch_check!(grid.dim()==1 && grid.device()==x.device() && grid.numel()==n,"torch.gradient expected one coordinate for every element on the same device");
                let dx=grid.try_narrow(0,1,n-1)?.try_sub(&grid.try_narrow(0,0,n-1)?)?;
                let mut shape=vec![1;x.dim() as usize];
                shape[d as usize]=n-2;
                let a=dx.try_narrow(0,0,n-2)?.try_reshape(&shape[..])?;
                let b=dx.try_narrow(0,1,n-2)?.try_reshape(&shape[..])?;
                let total=a.try_add(&b)?;
                let left=b.try_neg()?.try_div(&a.try_mul(&total)?)?;
                let middle=b.try_sub(&a)?.try_div(&a.try_mul(&b)?)?;
                let right=a.try_div(&b.try_mul(&total)?)?;
                let center=left.try_mul(&slice(0,n-2)?)?.try_add(&middle.try_mul(&slice(1,n-2)?)?)?.try_add(&right.try_mul(&slice(2,n-2)?)?)?;
                let edge=|i,dir:i64,j|->Result<Tensor>{
                    let h=dx.try_select(0,j)?.try_mul_scalar(dir)?;
                    let u=point(i)?;
                    let v=point(i+dir)?;
                    if order==1{return v.try_sub(&u)?.try_div(&h)}
                    let k=dx.try_select(0,j+dir)?.try_mul_scalar(dir)?;
                    let sum=h.try_add(&k)?;
                    let a=h.try_mul_scalar(2)?.try_add(&k)?.try_neg()?.try_div(&h.try_mul(&sum)?)?;
                    let b=sum.try_div(&h.try_mul(&k)?)?;
                    let c=h.try_neg()?.try_div(&k.try_mul(&sum)?)?;
                    a.try_mul(&u)?.try_add(&b.try_mul(&v)?)?.try_add(&c.try_mul(&point(i+2*dir)?)?)
                };
                (edge(0,1,0)?,center,edge(n-1,-1,n-2)?)
            }
        };
        ops::cat::call(&[start,center,end],d)
    }).collect()
}

pub fn hash_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    dim: &[i64],
    keepdim: bool,
    _mode: i64,
) -> Result<()> {
    torch_check!(
        outputs.maybe_get_output(0).is_none_or(|o| o.dtype() == ScalarType::UInt64),
        "Expected result to be of dtype uint64"
    );
    if a.numel() == 0 {
        super::reduce_ops_utils::zero_numel_check_dim_list(a, dim, "hash_tensor")?;
    }
    super::reduce_ops_utils::resize_reduction(
        outputs,
        a,
        Some(dim),
        keepdim,
        ScalarType::UInt64,
        false,
    )
}

/// The XOR reduction uses the IEEE double representation for all floating
/// types and sign extends integers. Keep every intermediate on the device.
pub fn hash_out(a: &Tensor, dim: &[i64], _keepdim: bool, mode: i64, out: &Tensor) -> Result<()> {
    torch_check!(mode == 0, "Unknown hash_tensor mode: {mode}");
    if a.numel() == 0 {
        out.try_zero_()?;
        return Ok(());
    }
    torch2rust_c10::torch_check_not_implemented!(
        !a.is_complex() && !a.dtype().is_barebones_unsigned_type(),
        "xor_sum for {}",
        a.dtype()
    );
    let mask = super::reduce_ops_utils::make_dim_mask(Some(dim), a.dim(), false)?;
    let mut x = if a.is_floating_point() && a.device().is_mps() {
        // Metal lacks double. Form the same IEEE payload from float32's
        // sign, exponent and significand using 64-bit integer operations.
        let a = ops::to_dtype::call(&a.try_resolve_neg()?, ScalarType::Float, false, false, None)?;
        let (m, e) = ops::frexp::call(&a)?;
        let bits = ops::to_dtype::call(
            &m.try_view_dtype(ScalarType::Int)?,
            ScalarType::Long,
            false,
            false,
            None,
        )?;
        let sign = bits
            .try_bitwise_and_scalar(i64::from(i32::MIN))?
            .try_bitwise_left_shift_tensor_scalar(32)?;
        let fraction =
            bits.try_bitwise_and_scalar(0x7fffff)?.try_bitwise_left_shift_tensor_scalar(29)?;
        let biased =
            ops::to_dtype::call(&e, ScalarType::Long, false, false, None)?.try_add_scalar(1022)?;
        let exponent = ops::where_scalarother::call(&a.try_isfinite()?, &biased, 2047.into())?;
        let exponent = ops::where_scalarself::call(&a.try_eq_scalar(0.)?, 0.into(), &exponent)?;
        sign.try_bitwise_or(&fraction)?
            .try_bitwise_or(&exponent.try_bitwise_left_shift_tensor_scalar(52)?)?
    } else if a.is_floating_point() {
        ops::to_dtype::call(&a.try_resolve_neg()?, ScalarType::Double, false, false, None)?
            .try_view_dtype(ScalarType::Long)?
    } else {
        ops::to_dtype::call(&a.try_resolve_neg()?, ScalarType::Long, false, false, None)?
    };
    for axis in 0..a.dim() {
        if !mask.has(axis as usize) {
            continue;
        }
        while x.size(axis) > 1 {
            let n = x.size(axis);
            let h = n / 2;
            let pair = x.try_narrow(axis, 0, h)?.try_bitwise_xor(&x.try_narrow(axis, h, h)?)?;
            x = if n % 2 == 0 {
                pair
            } else {
                ops::cat::call(&[pair, x.try_narrow(axis, n - 1, 1)?], axis)?
            };
        }
    }
    let value = x.try_reshape(&out.sizes()[..])?.try_view_dtype(ScalarType::UInt64)?;
    ops::copy_::call(out, &value, false)?;
    Ok(())
}
pub fn sum_to_size(x: &Tensor, size: &[i64]) -> Result<Tensor> {
    torch_check!(
        crate::expand_utils::is_expandable_to(size, &x.sizes()),
        "size {size:?} is not expandable to size {:?}.",
        x.sizes()
    );
    if size.is_empty() { ops::sum::call(x, None) } else { crate::expand_utils::sum_to(x, size) }
}

pub fn is_true(x: &Tensor, all: bool) -> Result<Tensor> {
    torch_check!(x.dtype() == ScalarType::Bool, "expected a boolean tensor");
    if all { ops::all::call(x) } else { ops::any::call(x) }
}

pub fn is_nonzero(x: &Tensor) -> Result<bool> {
    torch_check!(x.numel() > 0, "Boolean value of Tensor with no values is ambiguous");
    torch_check!(x.numel() == 1, "Boolean value of Tensor with more than one value is ambiguous");
    Ok(match ops::item::call(x)? {
        Scalar::Bool(b) => b,
        Scalar::ComplexDouble(z) => z.re != 0.0 || z.im != 0.0,
        value => !value.equal(0i64),
    })
}

pub fn count_nonzero(x: &Tensor, dims: &[i64]) -> Result<Tensor> {
    let mask = if x.dtype() == ScalarType::Bool { x.shallow_clone() } else { x.try_ne_scalar(0)? };
    ops::sum_dim_intlist::call(&mask, Some(dims), false, None)
}

fn without_nan(x: &Tensor, dtype: Option<ScalarType>) -> Result<Tensor> {
    torch_check!(
        !x.device().is_cpu() || !x.is_complex(),
        "nansum on CPU does not support complex inputs"
    );
    // PyTorch zeroes empty reductions before dispatching the floating-point NaN kernel.
    if x.numel() == 0 || x.dtype().is_integral_type(true) {
        return Ok(x.shallow_clone());
    }
    let x = ops::to_dtype::call(x, dtype.unwrap_or(x.dtype()), false, false, None)?;
    torch2rust_c10::torch_check_not_implemented!(
        x.is_floating_point() || (x.is_complex() && !x.device().is_cpu()),
        "nansum not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    ops::masked_fill_scalar::call(&x, &ops::isnan::call(&x)?, 0.into())
}

pub fn nansum(
    x: &Tensor,
    dim: Option<&[i64]>,
    keep: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    ops::sum_dim_intlist::call(&without_nan(x, dtype)?, dim, keep, dtype)
}

pub fn nansum_out(
    x: &Tensor,
    dim: Option<&[i64]>,
    keep: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<Tensor> {
    ops::sum_intlist_out::call(&without_nan(x, dtype.or(Some(out.dtype())))?, dim, keep, dtype, out)
}

fn nanmean_factor(x: &Tensor, dim: Option<&[i64]>, keep: bool) -> Result<Tensor> {
    torch_check!(
        x.is_floating_point() || x.is_complex(),
        "nanmean(): expected input to have floating point or complex dtype but got {}",
        x.dtype()
    );
    let valid = ops::logical_not::call(&ops::isnan::call(x)?)?;
    ops::sum_dim_intlist::call(&valid, dim, keep, None)
}

pub fn nanmean(
    x: &Tensor,
    dim: Option<&[i64]>,
    keep: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    let count = nanmean_factor(x, dim, keep)?;
    ops::div::call(&ops::nansum::call(x, dim, keep, dtype)?, &count)
}

pub fn nanmean_out(
    x: &Tensor,
    dim: Option<&[i64]>,
    keep: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<Tensor> {
    let count = nanmean_factor(x, dim, keep)?;
    ops::nansum_out::call(x, dim, keep, dtype, out)?;
    ops::div_::call(out, &count)
}

fn logsumexp_dtype(x: &Tensor) -> ScalarType {
    if x.dtype().is_integral_type(true) { torch2rust_c10::get_default_dtype() } else { x.dtype() }
}

pub fn logsumexp(x: &Tensor, dims: &[i64], keep: bool) -> Result<Tensor> {
    let out = ops::empty::call(&[0], Some(logsumexp_dtype(x)), None, Some(x.device()), None, None)?;
    logsumexp_out(x, dims, keep, &out)
}

pub fn logsumexp_out(x: &Tensor, dims: &[i64], keep: bool, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        out.is_floating_point() || out.is_complex(),
        "logsumexp(): Expected floating point type for result tensor, but got: {}",
        out.dtype()
    );
    let x = ops::to_dtype::call(x, logsumexp_dtype(x), false, false, None)?;
    if x.numel() == 0 {
        ops::sum_intlist_out::call(&x.try_exp()?, Some(dims), keep, None, out)?;
        return ops::log_::call(out);
    }
    let max = ops::amax::call(&ops::real::call(&x)?, dims, true)?;
    let infinite = ops::abs::call(&max)?.try_eq_scalar(f64::INFINITY)?;
    let shift = ops::masked_fill_scalar::call(&max, &infinite, 0.into())?;
    let terms = x.try_sub(&shift)?.try_exp()?;
    ops::sum_intlist_out::call(&terms, Some(dims), keep, None, out)?;
    let shift = if keep { shift } else { ops::squeeze_dims::call(&shift, dims)? };
    ops::add_::call(&ops::log_::call(out)?, &shift, 1.into())
}

pub fn cumextreme(x: &Tensor, dim: i64, max: bool) -> Result<(Tensor, Tensor)> {
    let empty =
        |dtype| ops::empty::call(&x.sizes(), Some(dtype), None, Some(x.device()), None, None);
    cumextreme_out(x, dim, &empty(x.dtype())?, &empty(ScalarType::Long)?, max)
}

pub fn cumextreme_out(
    x: &Tensor,
    dim: i64,
    values: &Tensor,
    indices: &Tensor,
    max: bool,
) -> Result<(Tensor, Tensor)> {
    for (out, dtype) in [(values, x.dtype()), (indices, ScalarType::Long)] {
        torch_check!(
            out.dtype() == dtype && out.device() == x.device(),
            "Expected output of type {dtype} on {}",
            x.device()
        );
    }
    if x.dim() == 0 {
        zero_numel_check_dims(x, dim, if max { "cummax()" } else { "cummin()" })?;
    }
    resize_output(values, &x.sizes())?;
    resize_output(indices, &x.sizes())?;
    if x.dim() == 0 {
        ops::copy_::call(values, x, false)?;
        ops::zero_::call(indices)?;
    } else if x.numel() != 0 {
        let dim = maybe_wrap_dim(dim, x.dim(), false)?;
        let helper = if max { ops::_cummax_helper::call } else { ops::_cummin_helper::call };
        helper(x, values, indices, dim)?;
    }
    Ok((values.shallow_clone(), indices.shallow_clone()))
}

/// Parallel inclusive scan of (value, position) pairs. At distance d the
/// operands cover adjacent intervals of up to d elements. The later interval
/// wins ties, including two NaNs. A single NaN wins over every numeric value.
pub fn cumextreme_helper(
    x: &Tensor,
    values: &Tensor,
    indices: &Tensor,
    dim: i64,
    max: bool,
) -> Result<()> {
    let name = if max { "cummax" } else { "cummin" };
    torch2rust_c10::torch_check_not_implemented!(
        !x.is_complex() && !x.dtype().is_barebones_unsigned_type(),
        "{name} not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    let dim = maybe_wrap_dim(dim, x.dim(), false)?;
    let n = x.try_size(dim)?;
    let mut shape = DimVector::from_elem(1, x.dim() as usize);
    shape[dim as usize] = n;
    let positions =
        ops::arange::call(n.into(), Some(ScalarType::Long), None, Some(x.device()), None)?;
    let mut places = ops::expand::call(&ops::view::call(&positions, &shape)?, &x.sizes(), false)?;
    let mut current = x.shallow_clone();
    let mut d = 1;
    while d < n {
        let first = |a: &Tensor| ops::narrow::call(a, dim, 0, n - d);
        let last = |a: &Tensor| ops::narrow::call(a, dim, d, n - d);
        let (a, b) = (first(&current)?, last(&current)?);
        let later = if max { b.try_ge(&a)? } else { b.try_le(&a)? };
        let choose = if x.is_floating_point() {
            later.try_logical_or(&ops::isnan::call(&b)?)?
        } else {
            later
        };
        let update = |t: &Tensor| {
            let unchanged = ops::narrow::call(t, dim, 0, d)?;
            let selected = ops::where_self::call(&choose, &last(t)?, &first(t)?)?;
            ops::cat::call(&[unchanged, selected], dim)
        };
        current = update(&current)?;
        places = update(&places)?;
        d = d.saturating_mul(2);
    }
    ops::copy_::call(values, &current, false)?;
    ops::copy_::call(indices, &places, false)?;
    Ok(())
}

pub fn cummaxmin_backward(
    grad: &Tensor,
    input: &Tensor,
    indices: &Tensor,
    dim: i64,
) -> Result<Tensor> {
    if input.numel() == 0 {
        return Ok(input.shallow_clone());
    }
    let out =
        ops::zeros::call(&input.sizes(), Some(input.dtype()), None, Some(input.device()), None)?;
    ops::scatter_add_::call(&out, dim, indices, grad)
}

pub fn paired_stats(
    x: &Tensor,
    dims: Option<&[i64]>,
    correction: Option<Scalar>,
    keep: bool,
    std: bool,
) -> Result<(Tensor, Tensor)> {
    let dispersion = if std { ops::std_correction::call } else { ops::var_correction::call };
    Ok((dispersion(x, dims, correction, keep)?, ops::mean_dim::call(x, dims, keep, None)?))
}

pub fn aminmax_shape(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    dim: Option<i64>,
    keep: bool,
) -> Result<()> {
    if let Some(d) = dim {
        zero_numel_check_dims(x, d, "aminmax")?;
    } else {
        torch_check!(
            x.numel() > 0,
            "aminmax(): cannot compute aminmax over an empty dimension as the operation has no identity."
        );
    }
    let shape = super::reduce_ops_utils::get_reduction_shape(x, dim.as_slice(), keep, false)?;
    for i in 0..2 {
        outputs.set_output_raw_strided(i, &shape, None, x.options())?;
    }
    Ok(())
}

pub fn aminmax_out(
    x: &Tensor,
    dim: Option<i64>,
    keep: bool,
    min: &Tensor,
    max: &Tensor,
) -> Result<()> {
    // Compute both before writing either output, in case one aliases x.
    let lo = ops::amin::call(x, dim.as_slice(), keep)?;
    let hi = ops::amax::call(x, dim.as_slice(), keep)?;
    ops::copy_::call(min, &lo, false)?;
    ops::copy_::call(max, &hi, false)?;
    Ok(())
}

macro_rules! warn_aminmax {
    () => { torch2rust_c10::torch_warn_once!("_aminmax is deprecated as of PyTorch 1.11 and will be removed in a future release. Use aminmax instead. This warning will only appear once per process.") };
}

pub fn deprecated_aminmax(x: &Tensor) -> Result<(Tensor, Tensor)> {
    warn_aminmax!();
    ops::aminmax::call(x, None, false)
}

pub fn deprecated_aminmax_dim(x: &Tensor, dim: i64, keep: bool) -> Result<(Tensor, Tensor)> {
    warn_aminmax!();
    ops::aminmax::call(x, Some(dim), keep)
}

pub fn logcumsumexp(x: &Tensor, dim: i64) -> Result<Tensor> {
    let out = ops::empty::call(&x.sizes(), Some(x.dtype()), None, Some(x.device()), None, None)?;
    logcumsumexp_out(x, dim, &out)
}

pub fn logcumsumexp_out(x: &Tensor, dim: i64, out: &Tensor) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, x.dim(), true)?;
    torch_check!(
        x.dtype() == out.dtype() && x.device() == out.device(),
        "logcumsumexp: expected matching type and device"
    );
    torch2rust_c10::torch_check_not_implemented!(
        x.is_floating_point() || (x.is_complex() && x.dtype() != ScalarType::ComplexHalf),
        "logcumsumexp not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    resize_output(out, &x.sizes())?;
    if x.dim() == 0 || x.numel() == 0 {
        return ops::copy_::call(out, x, false);
    }
    // Check the supplied views before any type conversion or prefix temporary.
    crate::memory_overlap::assert_no_internal_overlap(&out.meta())?;
    crate::memory_overlap::assert_no_partial_overlap(&out.meta(), &x.meta())?;
    let n = x.try_size(dim)?;
    let mut y = if x.dtype().is_reduced_floating_type() {
        x.try_to(ScalarType::Float)?
    } else {
        x.shallow_clone()
    };
    // Each round doubles the prefix length. Subtract the larger real part
    // before exponentiating so neither operand overflows.
    let mut span = 1;
    while span < n {
        let a = ops::narrow::call(&y, dim, 0, n - span)?;
        let b = ops::narrow::call(&y, dim, span, n - span)?;
        let hi = ops::maximum::call(&ops::real::call(&a)?, &ops::real::call(&b)?)?;
        let merged = if x.is_complex() {
            let scale = ops::where_scalarother::call(&ops::isfinite::call(&hi)?, &hi, 0.into())?;
            let u = a.try_sub(&scale)?.try_exp()?;
            let v = b.try_sub(&scale)?.try_exp()?;
            u.try_add(&v)?.try_log()?.try_add(&scale)?
        } else {
            let lo = ops::minimum::call(&a, &b)?;
            let value = hi.try_add(&lo.try_sub(&hi)?.try_exp()?.try_log1p()?)?;
            ops::where_self::call(&ops::isfinite::call(&hi)?, &value, &hi)?
        };
        y = ops::cat::call(&[ops::narrow::call(&y, dim, 0, span)?, merged], dim)?;
        span = span.saturating_mul(2);
    }
    ops::copy_::call(out, &y, false)
}

/// The sum of the diagonal of a matrix. The kernel for the CPU of the original has fewer types.
pub fn trace(self_: &Tensor) -> Result<Tensor> {
    let dtype = self_.dtype();
    if self_.is_cpu()
        && matches!(
            dtype,
            ScalarType::Bool
                | ScalarType::Half
                | ScalarType::BFloat16
                | ScalarType::ComplexHalf
                | ScalarType::UInt16
                | ScalarType::UInt32
                | ScalarType::UInt64
        )
    {
        return Err(crate::dispatch_macros::dtype_not_implemented("trace", dtype));
    }
    torch_check!(
        self_.dim() == 2,
        "trace: expected a matrix, but got tensor with dim {}",
        self_.dim()
    );
    ops::sum::call(&ops::diagonal::call(self_, 0, 0, 1)?, None)
}
