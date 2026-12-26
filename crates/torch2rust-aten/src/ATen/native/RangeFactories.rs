// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/RangeFactories.h
//   ported  aten/src/ATen/native/RangeFactories.cpp
//   merged  aten/src/ATen/native/RangeUtils.h

//! Numbers at equal distances.

use crate::dispatch_macros::dtype_not_implemented;
use crate::{Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    Device, Layout, MemoryFormat, Result, Scalar, ScalarType, get_default_dtype, torch_check,
};

/// How many numbers `arange` gives.
pub fn compute_arange_size(
    start: Scalar,
    end: Scalar,
    step: Scalar,
    dtype: ScalarType,
) -> Result<i64> {
    if dtype == ScalarType::Bool {
        return Err(dtype_not_implemented("arange_cpu", dtype));
    }
    let [from, to, by] = [start.to::<f64>()?, end.to::<f64>()?, step.to::<f64>()?];
    torch_check!(by != 0.0 && !by.is_nan(), "step must be nonzero");
    torch_check!(from.is_finite() && to.is_finite(), "unsupported range: {from} -> {to}");
    torch_check!(
        (by > 0.0 && to >= from) || (by < 0.0 && to <= from),
        "upper bound and lower bound inconsistent with step sign"
    );
    let size = if dtype == ScalarType::Long {
        // Integers of 64 bits are more precise than `f64`.
        let [from, to, by] = [start.to::<i64>()?, end.to::<i64>()?, step.to::<i64>()?];
        torch_check!(by != 0, "step must be nonzero");
        let distance = i128::from(to) - i128::from(from) + i128::from(by) - i128::from(by.signum());
        (distance / i128::from(by)) as f64
    } else {
        ((to - from) / by).ceil()
    };
    torch_check!((0.0..=i64::MAX as f64).contains(&size), "invalid size, possible overflow?");
    Ok(size as i64)
}

/// Runs a kernel on the output, or on a contiguous copy of it. The iterator has no inputs and a
/// contiguous output.
fn run_contiguous(
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let contiguous = ops::contiguous::call(out, MemoryFormat::Contiguous)?;
    TensorIteratorConfig::nullary_op(&contiguous).build()?.run(kernel)?;
    if !contiguous.is_same(out) {
        ops::copy_::call(out, &contiguous, false)?;
    }
    Ok(out.shallow_clone())
}

/// `arange.start_out` with the kernel of a backend. Element `i` is `start + i * step`, computed in
/// the type of the output, or in `int64` or `f64` for a more exact start. See `arange_stub`.
pub fn arange_start_out(
    start: Scalar,
    end: Scalar,
    step: Scalar,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let size = compute_arange_size(start, end, step, out.dtype())?;
    if out.numel() != size {
        if out.numel() != 0 {
            torch2rust_c10::torch_warn!(
                "The number of elements in the out tensor of shape {:?} is {} which does not match \
                 the computed number of elements {size}. Note that this may occur as a result of \
                 rounding error. The out tensor will be resized to a tensor of shape ({size},).",
                out.sizes(),
                out.numel()
            );
        }
        ops::resize_::call(out, &[size], None)?;
    }
    run_contiguous(out, kernel)
}

pub fn arange_out(end: Scalar, out: &Tensor) -> Result<Tensor> {
    ops::arange_start_out::call(Scalar::Long(0), end, Scalar::Long(1), out)
}

pub fn arange_start_step(
    start: Scalar,
    end: Scalar,
    step: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let is_integral = [start, end, step].iter().all(|value| value.is_integral(true));
    let dtype = dtype.or(is_integral.then_some(ScalarType::Long));
    let result = ops::empty::call(&[0], dtype, layout, device, pin_memory, None)?;
    ops::arange_start_out::call(start, end, step, &result)
}

pub fn arange_start(
    start: Scalar,
    end: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    arange_start_step(start, end, Scalar::Long(1), dtype, layout, device, pin_memory)
}

pub fn arange(
    end: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    arange_start(Scalar::Long(0), end, dtype, layout, device, pin_memory)
}

/// `linspace.out` with the kernel of a backend, for at least two steps. The elements come from the
/// nearer end: `start + i * step` in the first half and `end - (steps - i - 1) * step` in the second.
pub fn linspace_out(
    start: Scalar,
    _end: Scalar,
    steps: i64,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(steps >= 0, "number of steps must be non-negative");
    if out.numel() != steps {
        ops::resize_::call(out, &[steps], None)?;
    }
    match steps {
        0 => Ok(out.shallow_clone()),
        1 => ops::fill__scalar::call(out, start),
        _ => run_contiguous(out, kernel),
    }
}

pub fn linspace(
    start: Scalar,
    end: Scalar,
    steps: i64,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    torch_check!(steps >= 0, "number of steps must be non-negative");
    let complex = start.is_complex() || end.is_complex();
    let dtype = dtype.unwrap_or_else(|| {
        if complex { torch2rust_c10::get_default_complex_dtype() } else { get_default_dtype() }
    });
    torch_check!(
        !complex || dtype.is_complex_type(),
        "torch.linspace(): inferred dtype is complex but requested dtype is not"
    );
    let dtype = Some(dtype);
    let result = ops::empty::call(&[steps], dtype, layout, device, pin_memory, None)?;
    ops::linspace_out::call(start, end, steps, &result)
}

/// An end of the range as a number.
trait End {
    fn number(&self) -> Result<Scalar>;
}

impl End for Scalar {
    fn number(&self) -> Result<Scalar> {
        Ok(*self)
    }
}

impl End for &Tensor {
    fn number(&self) -> Result<Scalar> {
        torch_check!(
            self.dim() == 0,
            "linspace only supports 0-dimensional start and end tensors, but got one with {} \
             dimension(s).",
            self.dim()
        );
        ops::item::call(self)
    }
}

macro_rules! linspace_of_tensors {
    ($($name:ident, $out:ident($start:ty, $end:ty);)*) => { $(
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            start: $start,
            end: $end,
            steps: i64,
            dtype: Option<ScalarType>,
            layout: Option<Layout>,
            device: Option<Device>,
            pin_memory: Option<bool>,
        ) -> Result<Tensor> {
            let (start, end) = (start.number()?, end.number()?);
            ops::linspace::call(start, end, steps, dtype, layout, device, pin_memory)
        }

        pub fn $out(start: $start, end: $end, steps: i64, out: &Tensor) -> Result<Tensor> {
            ops::linspace_out::call(start.number()?, end.number()?, steps, out)
        }
    )* };
}

linspace_of_tensors! {
    linspace_tensor_tensor, linspace_tensor_tensor_out(&Tensor, &Tensor);
    linspace_tensor_scalar, linspace_tensor_scalar_out(&Tensor, Scalar);
    linspace_scalar_tensor, linspace_scalar_tensor_out(Scalar, &Tensor);
}

pub fn range_step(
    start: Scalar,
    end: Scalar,
    step: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    let out = ops::empty::call(&[0], dtype, layout, device, pin, None)?;
    ops::range_out::call(start, end, step, &out)
}

pub fn range_out(
    start: Scalar,
    end: Scalar,
    step: Scalar,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let dtype = out.dtype();
    if dtype.is_complex_type() || dtype == ScalarType::Bool || dtype.is_barebones_unsigned_type() {
        return Err(dtype_not_implemented("range", dtype));
    }
    compute_arange_size(start, end, step, dtype)?;
    let count = if dtype.is_integral_type(false) {
        let [a, b, s] = [start.to::<i64>()?, end.to::<i64>()?, step.to::<i64>()?];
        torch_check!(s != 0, "step must be nonzero");
        ((i128::from(b) - i128::from(a)) / i128::from(s) + 1) as f64
    } else {
        ((end.to::<f64>()? - start.to::<f64>()?) / step.to::<f64>()? + 1.0).trunc()
    };
    torch_check!((0.0..i64::MAX as f64).contains(&count), "invalid size, possible overflow?");
    if out.numel() != count as i64 {
        ops::resize_::call(out, &[count as i64], None)?;
    }
    run_contiguous(out, kernel)
}

#[allow(clippy::too_many_arguments)]
pub fn logspace(
    start: Scalar,
    end: Scalar,
    steps: i64,
    base: f64,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    torch_check!(steps >= 0, "number of steps must be non-negative");
    let complex = start.is_complex() || end.is_complex();
    let dtype = dtype.unwrap_or_else(|| {
        if complex { torch2rust_c10::get_default_complex_dtype() } else { get_default_dtype() }
    });
    torch_check!(
        !complex || dtype.is_complex_type(),
        "torch.logspace(): inferred dtype is complex but requested dtype is not"
    );
    let out = ops::empty::call(&[steps], Some(dtype), layout, device, pin, None)?;
    ops::logspace_out::call(start, end, steps, base, &out)
}

pub fn logspace_out(
    start: Scalar,
    end: Scalar,
    steps: i64,
    base: f64,
    out: &Tensor,
) -> Result<Tensor> {
    torch_check!(steps >= 0, "number of steps must be non-negative");
    if out.numel() != steps {
        ops::resize_::call(out, &[steps], None)?;
    }
    if steps == 0 || out.is_meta() {
        return Ok(out.shallow_clone());
    }
    let dtype = out.dtype();
    if steps > 1
        && (dtype == ScalarType::Bool
            || dtype == ScalarType::ComplexHalf
            || dtype.is_barebones_unsigned_type())
    {
        return Err(dtype_not_implemented("logspace", dtype));
    }
    let compute = if dtype.is_complex_type() {
        dtype
    } else if out.is_cpu() || dtype == ScalarType::Double {
        ScalarType::Double
    } else {
        ScalarType::Float
    };
    let exponents =
        ops::linspace::call(start, end, steps, Some(compute), None, Some(out.device()), None)?;
    let values = ops::pow_scalar::call(Scalar::Double(base), &exponents)?;
    ops::copy_::call(out, &ops::reshape::call(&values, &out.sizes())?, false)
}

macro_rules! logspace_of_tensors {
    ($($name:ident,$out:ident($a:ty,$b:ty);)*)=>{$(
        #[allow(clippy::too_many_arguments)]
        pub fn $name(start:$a,end:$b,steps:i64,base:f64,dtype:Option<ScalarType>,layout:Option<Layout>,device:Option<Device>,pin:Option<bool>)->Result<Tensor>{
            logspace(start.number()?,end.number()?,steps,base,dtype,layout,device,pin)
        }
        pub fn $out(start:$a,end:$b,steps:i64,base:f64,out:&Tensor)->Result<Tensor>{
            ops::logspace_out::call(start.number()?,end.number()?,steps,base,out)
        }
    )*};
}
logspace_of_tensors! {
    logspace_tensor_tensor,logspace_tensor_tensor_out(&Tensor,&Tensor);
    logspace_tensor_scalar,logspace_tensor_scalar_out(&Tensor,Scalar);
    logspace_scalar_tensor,logspace_scalar_tensor_out(Scalar,&Tensor);
}
