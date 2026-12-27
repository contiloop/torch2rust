// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/TensorFactories.h (missing: get_tril_size, ZeroTensorAllocator)
//   partial aten/src/ATen/native/TensorFactories.cpp (missing: operators outside selection.rs, names, sparse layouts)

//! New tensors.

use crate::empty_tensor::{empty_strided_with_options, empty_with_options};
use crate::expand_utils::infer_dense_strides;
use crate::{Generator, Tensor, ops};
use torch2rust_c10::{
    Device, Layout, MemoryFormat, Result, Scalar, ScalarType, TensorOptions,
    get_default_complex_dtype, get_default_dtype, torch_check,
};

fn options(
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> TensorOptions {
    TensorOptions {
        dtype_opt: dtype,
        layout_opt: layout,
        device_opt: device,
        pinned_memory_opt: pin_memory,
        ..Default::default()
    }
}

/// The kernel of `empty.memory_format` for every device.
pub fn empty(
    size: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let options = options(dtype, layout, device, pin_memory);
    empty_with_options(size, TensorOptions { memory_format_opt: memory_format, ..options })
}

/// The kernel of `empty_strided` for every device.
pub fn empty_strided(
    size: &[i64],
    stride: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    empty_strided_with_options(size, stride, options(dtype, layout, device, pin_memory))
}

pub fn empty_like(
    self_: &Tensor,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let options = self_.options().merge_in(options(dtype, layout, device, pin_memory));
    let (dtype, layout, device) = (options.dtype_opt, options.layout_opt, options.device_opt);
    let meta = self_.meta();
    let format = memory_format.unwrap_or(MemoryFormat::Preserve);
    if format != MemoryFormat::Preserve {
        return ops::empty::call(meta.sizes(), dtype, layout, device, pin_memory, Some(format));
    }
    let dense;
    let strides = if meta.is_non_overlapping_and_dense() {
        meta.strides()
    } else {
        dense = infer_dense_strides(meta.sizes(), meta.strides());
        &dense
    };
    ops::empty_strided::call(meta.sizes(), strides, dtype, layout, device, pin_memory)
}

pub fn new_empty(
    self_: &Tensor,
    size: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let options = self_.options().merge_in(options(dtype, layout, device, pin_memory));
    let (dtype, layout, device) = (options.dtype_opt, options.layout_opt, options.device_opt);
    ops::empty::call(size, dtype, layout, device, pin_memory, None)
}

pub fn new_zeros(
    self_: &Tensor,
    size: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    ops::zero_::call(&new_empty(self_, size, dtype, layout, device, pin_memory)?)
}

pub fn empty_out(
    size: &[i64],
    memory_format: Option<MemoryFormat>,
    out: &Tensor,
) -> Result<Tensor> {
    torch_check!(
        memory_format.is_none(),
        "'memory_format' argument is incompatible with 'out' tensor argument"
    );
    ops::resize_::call(out, size, None)
}

/// The type of `full` without a type: that of the category of the number.
fn infer_dtype(value: Scalar, dtype: Option<ScalarType>) -> ScalarType {
    dtype.unwrap_or(match value {
        Scalar::Bool(_) => ScalarType::Bool,
        Scalar::Long(_) | Scalar::UInt64(_) => ScalarType::Long,
        Scalar::ComplexDouble(_) => get_default_complex_dtype(),
        Scalar::Double(_) => get_default_dtype(),
    })
}

pub fn full(
    size: &[i64],
    fill_value: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let dtype = Some(infer_dtype(fill_value, dtype));
    let result = ops::empty::call(size, dtype, layout, device, pin_memory, None)?;
    ops::fill__scalar::call(&result, fill_value)
}

pub fn full_out(size: &[i64], fill_value: Scalar, out: &Tensor) -> Result<Tensor> {
    ops::fill__scalar::call(&ops::resize_::call(out, size, None)?, fill_value)
}

pub fn scalar_tensor(
    s: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    if device.is_none_or(Device::is_cpu) {
        return crate::scalar_ops::scalar_tensor_static(s, dtype.unwrap_or_else(get_default_dtype));
    }
    let result = ops::empty::call(&[], dtype, layout, device, pin_memory, None)?;
    ops::fill__scalar::call(&result, s)
}

/// Defines `zeros`, `ones`, `rand` and `randn` with their variants `*_out` and `*_like`. `$fill` gets
/// the new tensor.
macro_rules! filled {
    ($($name:ident, $out:ident, $like:ident => $fill:expr;)*) => { $(
        pub fn $name(
            size: &[i64],
            dtype: Option<ScalarType>,
            layout: Option<Layout>,
            device: Option<Device>,
            pin_memory: Option<bool>,
        ) -> Result<Tensor> {
            $fill(&ops::empty::call(size, dtype, layout, device, pin_memory, None)?)
        }

        pub fn $out(size: &[i64], out: &Tensor) -> Result<Tensor> {
            $fill(&ops::resize_::call(out, size, None)?)
        }

        pub fn $like(
            self_: &Tensor,
            dtype: Option<ScalarType>,
            layout: Option<Layout>,
            device: Option<Device>,
            pin_memory: Option<bool>,
            memory_format: Option<MemoryFormat>,
        ) -> Result<Tensor> {
            let empty = ops::empty_like::call;
            $fill(&empty(self_, dtype, layout, device, pin_memory, memory_format)?)
        }
    )* };
}

filled! {
    zeros, zeros_out, zeros_like => ops::zero_::call;
    ones, ones_out, ones_like => |tensor: &Tensor| ops::fill__scalar::call(tensor, Scalar::Double(1.0));
    rand, rand_out, rand_like => |tensor: &Tensor| ops::uniform_::call(tensor, 0.0, 1.0, None);
    randn, randn_out, randn_like => |tensor: &Tensor| ops::normal_::call(tensor, 0.0, 1.0, None);
}

/// The variants of `rand` and `randn` with a generator.
macro_rules! with_generator {
    ($($name:ident, $out:ident, $like:ident => $fill:expr;)*) => { $(
        pub fn $name(
            size: &[i64],
            generator: Option<&Generator>,
            dtype: Option<ScalarType>,
            layout: Option<Layout>,
            device: Option<Device>,
            pin_memory: Option<bool>,
        ) -> Result<Tensor> {
            $fill(&ops::empty::call(size, dtype, layout, device, pin_memory, None)?, generator)
        }

        pub fn $out(
            size: &[i64],
            generator: Option<&Generator>,
            out: &Tensor,
        ) -> Result<Tensor> {
            $fill(&ops::resize_::call(out, size, None)?, generator)
        }

        pub fn $like(
            self_: &Tensor,
            generator: Option<&Generator>,
            dtype: Option<ScalarType>,
            layout: Option<Layout>,
            device: Option<Device>,
            pin_memory: Option<bool>,
            memory_format: Option<MemoryFormat>,
        ) -> Result<Tensor> {
            let empty = ops::empty_like::call;
            $fill(&empty(self_, dtype, layout, device, pin_memory, memory_format)?, generator)
        }
    )* };
}

with_generator! {
    rand_generator, rand_generator_out, rand_like_generator =>
        |tensor: &Tensor, generator: Option<&Generator>| ops::uniform_::call(tensor, 0.0, 1.0, generator);
    randn_generator, randn_generator_out, randn_like_generator =>
        |tensor: &Tensor, generator: Option<&Generator>| ops::normal_::call(tensor, 0.0, 1.0, generator);
}

pub fn full_like(
    self_: &Tensor,
    fill_value: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let empty = ops::empty_like::call;
    let result = empty(self_, dtype, layout, device, pin_memory, memory_format)?;
    ops::fill__scalar::call(&result, fill_value)
}

#[allow(clippy::too_many_arguments)]
pub fn randint_low_generator(
    low: i64,
    high: i64,
    size: &[i64],
    generator: Option<&Generator>,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let result = ops::empty::call(size, dtype, layout, device, pin_memory, None)?;
    ops::random__from::call(&result, low, Some(high), generator)
}

pub fn randint_low(
    low: i64,
    high: i64,
    size: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    randint_low_generator(low, high, size, None, dtype, layout, device, pin_memory)
}

pub fn randint_generator(
    high: i64,
    size: &[i64],
    generator: Option<&Generator>,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    randint_low_generator(0, high, size, generator, dtype, layout, device, pin_memory)
}

pub fn randint(
    high: i64,
    size: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    randint_low_generator(0, high, size, None, dtype, layout, device, pin_memory)
}

pub fn randint_low_generator_out(
    low: i64,
    high: i64,
    size: &[i64],
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    let result = ops::resize_::call(out, size, None)?;
    ops::random__from::call(&result, low, Some(high), generator)
}

pub fn randint_low_out(low: i64, high: i64, size: &[i64], out: &Tensor) -> Result<Tensor> {
    randint_low_generator_out(low, high, size, None, out)
}

pub fn randint_generator_out(
    high: i64,
    size: &[i64],
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    randint_low_generator_out(0, high, size, generator, out)
}

pub fn randint_out(high: i64, size: &[i64], out: &Tensor) -> Result<Tensor> {
    randint_low_generator_out(0, high, size, None, out)
}

pub fn randperm_generator(
    n: i64,
    generator: Option<&Generator>,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let dtype = dtype.or(Some(ScalarType::Long));
    let result = ops::empty::call(&[n], dtype, layout, device, pin_memory, None)?;
    ops::randperm_generator_out::call(n, generator, &result)
}

pub fn randperm(
    n: i64,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    randperm_generator(n, None, dtype, layout, device, pin_memory)
}

pub fn randperm_out(n: i64, out: &Tensor) -> Result<Tensor> {
    ops::randperm_generator_out::call(n, None, out)
}

/// `randperm.generator_out` with the kernel of a backend, which gets the output with `n` elements
/// and the generator. See [`crate::distributions_helper::randperm`].
pub fn randperm_generator_out(
    n: i64,
    generator: Option<&Generator>,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(n >= 0, "n must be non-negative, got {n}");
    if let Some(generator) = generator {
        let device = generator.lock().device();
        torch_check!(
            device == out.device(),
            "Expected a '{}' generator device but found '{device}'",
            out.device()
        );
    }
    let limit = match out.dtype() {
        ScalarType::Half => 1 << 11,
        ScalarType::BFloat16 => 1 << 8,
        ScalarType::Float => 1 << 24,
        ScalarType::Double => 1 << 53,
        ScalarType::Byte => i64::from(u8::MAX),
        ScalarType::Bool => 1,
        ScalarType::Int => i64::from(i32::MAX),
        _ => i64::MAX - 1,
    };
    torch_check!(
        n <= limit + 1,
        "n is too large for result tensor type: {} holds integers only up to {limit}",
        out.dtype()
    );
    ops::resize_::call(out, &[n], None)?;
    if n > 0 && !out.is_meta() {
        kernel(out, generator)?;
    }
    Ok(out.shallow_clone())
}

#[allow(clippy::too_many_arguments)]
pub fn normal_float_float(
    mean: f64,
    std: f64,
    size: &[i64],
    generator: Option<&Generator>,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let result = ops::empty::call(size, dtype, layout, device, pin_memory, None)?;
    ops::normal_::call(&result, mean, std, generator)
}

pub fn normal_float_float_out(
    mean: f64,
    std: f64,
    size: &[i64],
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    ops::normal_::call(&ops::resize_::call(out, size, None)?, mean, std, generator)
}

pub fn eye(
    n: i64,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    eye_m(n, n, dtype, layout, device, pin_memory)
}

pub fn eye_m(
    n: i64,
    m: i64,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let result = ops::empty::call(&[0], dtype, layout, device, pin_memory, None)?;
    ops::eye_m_out::call(n, m, &result)
}

/// The kernel of `eye.m_out` for every backend: zeros, and ones on the diagonal.
pub fn eye_m_out(n: i64, m: i64, out: &Tensor) -> Result<Tensor> {
    torch_check!(n >= 0, "n must be greater or equal to 0, got {n}");
    torch_check!(m >= 0, "m must be greater or equal to 0, got {m}");
    ops::resize_::call(out, &[n, m], None)?;
    ops::zero_::call(out)?;
    if out.is_cpu()
        && (out.dtype().is_barebones_unsigned_type() || out.dtype() == ScalarType::ComplexHalf)
    {
        return Err(crate::dispatch_macros::dtype_not_implemented("eye", out.dtype()));
    }
    ops::fill__scalar::call(&ops::diagonal::call(out, 0, 0, 1)?, Scalar::Long(1))?;
    Ok(out.shallow_clone())
}

pub fn eye_out(n: i64, out: &Tensor) -> Result<Tensor> {
    ops::eye_m_out::call(n, n, out)
}

pub fn clone(self_: &Tensor, memory_format: Option<MemoryFormat>) -> Result<Tensor> {
    let result = ops::empty_like::call(self_, None, None, None, None, memory_format)?;
    ops::copy_::call(&result, self_, false)
}

fn complex_dtype(a: &Tensor, b: &Tensor) -> Result<ScalarType> {
    torch_check!(
        matches!(a.dtype(), ScalarType::Half | ScalarType::Float | ScalarType::Double)
            && a.dtype() == b.dtype(),
        "Expected both inputs to be Half, Float or Double tensors of the same type"
    );
    a.dtype().to_complex_type()
}

pub fn complex(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out =
        ops::empty::call(&[0], Some(complex_dtype(a, b)?), None, Some(a.device()), None, None)?;
    ops::complex_out::call(a, b, &out)
}

pub fn polar(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out =
        ops::empty::call(&[0], Some(complex_dtype(a, b)?), None, Some(a.device()), None, None)?;
    ops::polar_out::call(a, b, &out)
}

pub fn complex_out(
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut crate::TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(
        out.dtype() == complex_dtype(a, b)?,
        "Expected complex output matching the input precision"
    );
    crate::TensorIteratorConfig::new()
        .add_output(out)
        .add_const_input(a)
        .add_const_input(b)
        .check_all_same_dtype(false)
        .build()?
        .run(kernel)?;
    Ok(out.shallow_clone())
}

pub fn empty_permuted(
    size: &[i64],
    layout_order: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    torch_check!(
        size.len() == layout_order.len(),
        "Number of dimensions in size does not match the length of the physical_layout"
    );
    let mut inverse = vec![-1; size.len()];
    let mut physical = Vec::with_capacity(size.len());
    for (position, &axis) in layout_order.iter().enumerate() {
        torch_check!(
            (0..size.len() as i64).contains(&axis),
            "Dimension out of range, got {axis} at index {position}"
        );
        let axis = axis as usize;
        torch_check!(inverse[axis] == -1, "Duplicate dim not allowed");
        inverse[axis] = position as i64;
        physical.push(size[axis]);
    }
    let storage = ops::empty::call(&physical, dtype, layout, device, pin, None)?;
    ops::permute::call(&storage, &inverse)
}

pub fn new_empty_strided(
    input: &Tensor,
    size: &[i64],
    stride: &[i64],
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    let opts = input.options().merge_in(options(dtype, layout, device, pin));
    ops::empty_strided::call(size, stride, opts.dtype_opt, opts.layout_opt, opts.device_opt, pin)
}

pub fn new_full(
    input: &Tensor,
    size: &[i64],
    value: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    let result = new_empty(input, size, dtype, layout, device, pin)?;
    ops::fill__scalar::call(&result, value)
}

/// Limit the comparison grid to rows and columns touched by the triangle.
/// Each nonempty grid contains at most twice as many positions as the output.
pub fn triangle_indices<const UPPER: bool>(
    row: i64,
    col: i64,
    offset: i64,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    torch_check!(row >= 0 && col >= 0, "row and col must be non-negative");
    let dtype = dtype.unwrap_or(ScalarType::Long);
    torch2rust_c10::torch_check_not_implemented!(
        matches!(dtype, ScalarType::Long | ScalarType::Int),
        "triangle indices not implemented for {dtype}"
    );
    let (r0, r1, c0, c1) = if UPPER {
        (0, col.saturating_sub(offset).clamp(0, row), offset.clamp(0, col), col)
    } else {
        (offset.saturating_neg().clamp(0, row), row, 0, row.saturating_add(offset).clamp(0, col))
    };
    let (rows, cols) = (r1 - r0, c1 - c0);
    if rows == 0 || cols == 0 {
        return ops::empty::call(&[2, 0], Some(dtype), layout, device, pin, None);
    }
    let diagonal = offset.saturating_add(r0).saturating_sub(c0);
    if device.is_some_and(Device::is_meta) {
        let lower = |k: i128| {
            let (m, n) = (i128::from(rows), i128::from(cols));
            let first = (-k).clamp(0, m);
            let full = (n - k - 1).clamp(first, m);
            let count = full - first;
            count * (2 * k + first + full + 1) / 2 + (m - full) * n
        };
        let size = if UPPER {
            i128::from(rows) * i128::from(cols) - lower(i128::from(diagonal) - 1)
        } else {
            lower(i128::from(diagonal))
        };
        torch_check!(size <= i128::from(i64::MAX), "triangle size overflow");
        return ops::empty::call(&[2, size as i64], Some(dtype), layout, device, pin, None);
    }
    let mask = ops::ones::call(&[rows, cols], Some(ScalarType::Bool), layout, device, pin)?;
    let mask =
        if UPPER { ops::triu::call(&mask, diagonal)? } else { ops::tril::call(&mask, diagonal)? };
    let indices = ops::t::call(&ops::nonzero::call(&mask)?)?;
    for (axis, start) in [(0, r0), (1, c0)] {
        if start != 0 {
            ops::add__scalar::call(&ops::select::call(&indices, 0, axis)?, start.into(), 1.into())?;
        }
    }
    indices.try_to(dtype)
}

pub enum Window {
    Bartlett,
    Blackman,
    Hamming(f64, f64),
    Kaiser(f64),
}

// I0(x) = sum (x^2/4)^k / (k!)^2. Horner evaluation avoids factorials.
// Stop beyond the peak when the next term is below double precision.
fn i0_squared(square: &Tensor, beta: f64) -> Result<Tensor> {
    let mut sum = ops::ones_like::call(square, None, None, None, None, None)?;
    let mut term = 1.0;
    let mut bound = 1.0;
    let mut terms = 0;
    while terms < 1024 {
        terms += 1;
        term *= (beta / (2.0 * terms as f64)).powi(2);
        if term <= f64::EPSILON * bound || !term.is_finite() {
            break;
        }
        bound += term;
    }
    for k in (1..=terms).rev() {
        sum = sum.try_mul(square)?.try_div_scalar(4.0 * (k as f64).powi(2))?.try_add_scalar(1.0)?;
    }
    Ok(sum)
}

pub fn window(
    length: i64,
    periodic: bool,
    kind: Window,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin: Option<bool>,
) -> Result<Tensor> {
    use std::f64::consts::PI;
    let dtype = dtype.unwrap_or_else(get_default_dtype);
    torch_check!(length >= 0, "window length must be non-negative, got {length}");
    torch_check!(
        dtype.is_floating_type() || dtype.is_complex_type(),
        "window functions expect floating point data types"
    );
    if length <= 1 {
        return ops::ones::call(&[length], Some(dtype), layout, device, pin);
    }
    let size = length
        .checked_add(i64::from(periodic))
        .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "window length overflow"))?;
    let width = (size - 1) as f64;
    let compute = if matches!(kind, Window::Kaiser(_)) && dtype.is_reduced_floating_type() {
        ScalarType::Float
    } else {
        dtype
    };
    let n = ops::arange::call(size.into(), Some(compute), layout, device, pin)?;
    let values = match kind {
        Window::Bartlett => {
            let window = n.try_mul_scalar(2.0 / width)?;
            let mid = (size - 1) / 2 + 1;
            let tail = ops::narrow::call(&window, 0, mid, size - mid)?;
            ops::copy_::call(&tail, &tail.try_neg()?.try_add_scalar(2.0)?, false)?;
            window
        }
        Window::Blackman => {
            let phase = n.try_mul_scalar(PI / width)?;
            let high = phase.try_mul_scalar(4.0)?.try_cos()?.try_mul_scalar(0.08)?;
            let low = phase.try_mul_scalar(2.0)?.try_cos()?.try_mul_scalar(0.5)?;
            high.try_sub(&low)?.try_add_scalar(0.42)?
        }
        Window::Hamming(alpha, beta) => n
            .try_mul_scalar(2.0 * PI / width)?
            .try_cos()?
            .try_mul_scalar(-beta)?
            .try_add_scalar(alpha)?,
        Window::Kaiser(beta) => {
            let t = n.try_mul_scalar(2.0 / width)?.try_sub_scalar(1.0)?;
            let radius = t.try_square()?.try_neg()?.try_add_scalar(1.0)?.try_clamp_min(0.0)?;
            let squared = radius.try_mul_scalar(beta * beta)?;
            let peak =
                ops::full::call(&[], (beta * beta).into(), Some(compute), layout, device, pin)?;
            i0_squared(&squared, beta)?.try_div(&i0_squared(&peak, beta)?)?.try_to(dtype)?
        }
    };
    if periodic { ops::narrow::call(&values, 0, 0, length) } else { Ok(values) }
}

pub fn vander(x: &Tensor, n: Option<i64>, increasing: bool) -> Result<Tensor> {
    torch_check!(x.dim() == 1, "x must be a one-dimensional tensor.");
    let count = n.unwrap_or(x.numel());
    torch_check!(count >= 0, "N must be non-negative.");
    let dtype = if x.dtype().is_integral_type(true) { ScalarType::Long } else { x.dtype() };
    let out =
        ops::empty::call(&[x.numel(), count], Some(dtype), None, Some(x.device()), None, None)?;
    if count > 0 {
        ops::fill__scalar::call(&ops::select::call(&out, 1, 0)?, 1.into())?;
    }
    if count > 1 {
        let columns = ops::narrow::call(&out, 1, 1, count - 1)?;
        ops::copy_::call(&columns, &ops::unsqueeze::call(x, 1)?, false)?;
        if x.is_cpu() {
            ops::copy_::call(&columns, &ops::cumprod::call(&columns, 1, None)?, false)?;
        } else {
            // Keep the first factors attached to the original view. As on
            // the CPU, overwriting the saved factors must invalidate backward.
            let mut product = columns.shallow_clone();
            let mut step = 1;
            while step < count - 1 {
                let head = ops::narrow::call(&product, 1, 0, step)?;
                let tail = ops::narrow::call(&product, 1, step, count - 1 - step)?;
                let prev = ops::narrow::call(&product, 1, 0, count - 1 - step)?;
                product = ops::cat::call(&[head, tail.try_mul(&prev)?], 1)?;
                step = step.saturating_mul(2);
            }
            ops::copy_::call(&columns, &product, false)?;
        }
    }
    if increasing { Ok(out) } else { ops::flip::call(&out, &[1]) }
}

#[allow(clippy::too_many_arguments)]
pub fn randint_like(
    self_: &Tensor,
    low: i64,
    high: i64,
    generator: Option<&Generator>,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let result = ops::empty_like::call(self_, dtype, layout, device, pin_memory, memory_format)?;
    ops::random__from::call(&result, low, Some(high), generator)
}

#[allow(clippy::too_many_arguments)]
pub fn randint_like_tensor_generator(
    self_: &Tensor,
    high: &Tensor,
    generator: Option<&Generator>,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    torch_check!(high.dim() == 0 && high.is_cpu(), "high must be a scalar tensor and on CPU");
    randint_like(
        self_,
        0,
        ops::item::call(high)?.to()?,
        generator,
        dtype,
        layout,
        device,
        pin_memory,
        memory_format,
    )
}
