// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/SpectralOps.cpp (missing: _cufft_*_plan_cache_*)
//   ported  aten/src/ATen/native/SpectralOpsUtils.h

//! Fourier transforms: shape validation, argument canonicalization, and normalization modes.

use super::fft_layout::{self, Kind};
use super::resize::resize_output;
use crate::{KernelOperands, Tensor, ops};
use smallvec::SmallVec;
use torch2rust_c10::{
    Access, Device, Result, Scalar, ScalarType, maybe_wrap_dim, torch_check, torch_check_type,
};

/// Normalization modes used by `_fft_r2c`, `_fft_c2r`, and `_fft_c2c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i64)]
pub enum FftNormMode {
    /// No normalization (scale = 1).
    None = 0,
    /// Divide by sqrt(signal_numel).
    ByRootN = 1,
    /// Divide by signal_numel.
    ByN = 2,
}

impl FftNormMode {
    pub fn from_int(normalization: i64) -> Result<Self> {
        match normalization {
            0 => Ok(Self::None),
            1 => Ok(Self::ByRootN),
            2 => Ok(Self::ByN),
            _ => Err(torch2rust_c10::torch_error!(
                Runtime,
                "Unsupported normalization type{normalization}"
            )),
        }
    }

    /// Returns the multiplicative scale factor in `f64` for a transform whose transformed
    /// dimensions have product `signal_numel`.
    pub fn scale(self, signal_numel: usize) -> f64 {
        match self {
            Self::None => 1.0,
            Self::ByRootN => 1.0 / (signal_numel as f64).sqrt(),
            Self::ByN => 1.0 / (signal_numel as f64),
        }
    }
}

fn check_fft_dtype_for_device(
    dtype: ScalarType,
    device: Device,
    expect_complex: bool,
) -> Result<()> {
    if expect_complex {
        torch_check!(dtype.is_complex_type(), "Only supports complex dtypes, but found: {dtype:?}");
    } else {
        torch_check!(
            dtype.is_floating_type(),
            "Only supports floating-point dtypes, but found: {dtype:?}"
        );
    }
    let real_type = dtype.to_real_value_type();
    if device.is_mps() {
        torch_check_type!(
            real_type != ScalarType::Double,
            "Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead."
        );
        torch_check!(
            matches!(real_type, ScalarType::Float | ScalarType::Half),
            "Unsupported dtype {dtype:?}"
        );
    } else if device.is_cuda() || device.is_meta() {
        torch_check!(
            matches!(real_type, ScalarType::Float | ScalarType::Double | ScalarType::Half),
            "Unsupported dtype {dtype:?}"
        );
    } else {
        // CPU
        torch_check!(
            matches!(real_type, ScalarType::Float | ScalarType::Double),
            "expected scalar type Double but found {dtype:?}"
        );
    }
    Ok(())
}

fn check_cuda_half_pow2(device: Device, dtype: ScalarType, signal_sizes: &[i64]) -> Result<()> {
    if device.is_cuda() && dtype.to_real_value_type() == ScalarType::Half {
        for &s in signal_sizes {
            let is_pow2 = s > 0 && (s & (s - 1)) == 0;
            torch_check!(
                is_pow2,
                "cuFFT only supports dimensions whose sizes are powers of two when computing in half precision, but got a signal size of {signal_sizes:?}"
            );
        }
    }
    Ok(())
}

fn wrap_fft_dims(dims: &[i64], rank: i64) -> Result<SmallVec<[usize; 4]>> {
    let mut out = SmallVec::with_capacity(dims.len());
    for &d in dims {
        out.push(maybe_wrap_dim(d, rank, false)? as usize);
    }
    Ok(out)
}

// PyTorch's x86 wheels use MKL. PocketFFT and Metal return contiguous
// storage. Keep the worker buffers contiguous and only reorder when needed.
fn batch_layout(input: &Tensor, result: Tensor, dims: &[usize], kind: Kind) -> Result<Tensor> {
    let x86 = cfg!(all(target_arch = "x86_64", not(target_vendor = "apple")));
    if result.numel() == 0 || !(input.is_cuda() || (x86 && (input.is_cpu() || input.is_meta()))) {
        return Ok(result);
    }
    let sizes = result.sizes();
    let strides = fft_layout::strides(
        &input.sizes(),
        &input.strides(),
        &sizes,
        dims,
        kind,
        input.is_cuda(),
        input.storage_offset() % 2 != 0,
    )
    .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "FFT stride overflow"))?;
    if strides.as_slice() == result.strides().as_slice() {
        return Ok(result);
    }
    let output = ops::empty_strided::call(
        &sizes,
        &strides,
        Some(result.dtype()),
        None,
        Some(result.device()),
        None,
    )?;
    ops::copy_::call(&output, &result, false)
}

// On CUDA normalization is a TensorIterator operation into out, so it
// also determines the strides of resized outputs and checks their dtype.
fn cuda_out(
    result: &Tensor,
    out: &Tensor,
    signal: &Tensor,
    dims: &[i64],
    normalization: i64,
) -> Result<Tensor> {
    let mut count = 1usize;
    for &axis in dims {
        count = count
            .checked_mul(signal.try_size(axis)? as usize)
            .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "FFT length overflow"))?;
    }
    let scale = FftNormMode::from_int(normalization)?.scale(count);
    let factor = crate::scalar_ops::wrapped_scalar_tensor(Scalar::Double(scale))?;
    ops::mul_out::call(result, &factor, out)
}

/// Shape validation and dispatch for `_fft_r2c`.
pub fn _fft_r2c(
    self_: &Tensor,
    dim: &[i64],
    normalization: i64,
    onesided: bool,
    kernel: impl FnOnce(&KernelOperands, &[usize], FftNormMode, bool) -> Result<()>,
) -> Result<Tensor> {
    check_fft_dtype_for_device(self_.dtype(), self_.device(), false)?;
    let norm = FftNormMode::from_int(normalization)?;
    torch_check!(!dim.is_empty(), "_fft_r2c requires at least one dimension");
    let wrapped = wrap_fft_dims(dim, self_.dim())?;

    let input_sizes = self_.sizes();
    let last_dim = *wrapped.last().unwrap();
    let signal_sizes: SmallVec<[i64; 4]> = wrapped.iter().map(|&d| input_sizes[d]).collect();
    if self_.numel() > 0 {
        check_cuda_half_pow2(self_.device(), self_.dtype(), &signal_sizes)?;
    }
    torch_check!(input_sizes[last_dim] > 0, "Invalid number of data points (0) specified");

    let mut out_sizes = input_sizes.clone();
    if onesided {
        out_sizes[last_dim] = input_sizes[last_dim] / 2 + 1;
    }

    let out_dtype = self_.dtype().to_complex_type()?;
    let out =
        ops::empty::call(&out_sizes, Some(out_dtype), None, Some(self_.device()), None, None)?;

    if out.numel() > 0 {
        let operands = KernelOperands::new([(&out, Access::Write), (self_, Access::Read)]);
        kernel(&operands, &wrapped, norm, onesided)?;
    }
    batch_layout(self_, out, &wrapped, Kind::RealInput(onesided))
}

/// Shape validation and dispatch for `_fft_r2c.out`.
pub fn _fft_r2c_out(
    self_: &Tensor,
    dim: &[i64],
    normalization: i64,
    onesided: bool,
    out: &Tensor,
    kernel: impl FnOnce(&KernelOperands, &[usize], FftNormMode, bool) -> Result<()>,
) -> Result<Tensor> {
    let scale = if self_.is_cuda() { 0 } else { normalization };
    let result = _fft_r2c(self_, dim, scale, onesided, kernel)?;
    if self_.is_cuda() {
        if !onesided {
            resize_output(out, &result.sizes())?;
        }
        return cuda_out(&result, out, self_, dim, normalization);
    }
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)?;
    Ok(out.shallow_clone())
}

/// Shape validation and dispatch for `_fft_c2r`.
pub fn _fft_c2r(
    self_: &Tensor,
    dim: &[i64],
    normalization: i64,
    last_dim_size: i64,
    kernel: impl FnOnce(&KernelOperands, &[usize], FftNormMode, usize) -> Result<()>,
) -> Result<Tensor> {
    check_fft_dtype_for_device(self_.dtype(), self_.device(), true)?;
    let norm = FftNormMode::from_int(normalization)?;
    torch_check!(!dim.is_empty(), "_fft_c2r requires at least one dimension");
    torch_check!(last_dim_size >= 0, "Invalid number of data points ({last_dim_size}) specified");
    let wrapped = wrap_fft_dims(dim, self_.dim())?;

    let in_sizes = self_.sizes();
    let last_dim = *wrapped.last().unwrap();
    if self_.numel() > 0 && last_dim_size > 0 {
        let in_last = in_sizes[last_dim];
        torch_check!(
            in_last == last_dim_size || in_last == last_dim_size / 2 + 1,
            "expected real signal size {last_dim_size} is incompatible with onesided complex frequency size {in_last}"
        );
    }
    let mut out_sizes = in_sizes.clone();
    out_sizes[last_dim] = last_dim_size;

    let signal_sizes: SmallVec<[i64; 4]> = wrapped.iter().map(|&d| out_sizes[d]).collect();
    if self_.numel() > 0 && last_dim_size > 0 {
        check_cuda_half_pow2(self_.device(), self_.dtype(), &signal_sizes)?;
    }

    let out_dtype = self_.dtype().to_real_value_type();
    let out =
        ops::empty::call(&out_sizes, Some(out_dtype), None, Some(self_.device()), None, None)?;

    if out.numel() > 0 && self_.numel() > 0 {
        let operands = KernelOperands::new([(&out, Access::Write), (self_, Access::Read)]);
        kernel(&operands, &wrapped, norm, last_dim_size as usize)?;
    }
    batch_layout(self_, out, &wrapped, Kind::RealOutput)
}

/// Shape validation and dispatch for `_fft_c2r.out`.
pub fn _fft_c2r_out(
    self_: &Tensor,
    dim: &[i64],
    normalization: i64,
    last_dim_size: i64,
    out: &Tensor,
    kernel: impl FnOnce(&KernelOperands, &[usize], FftNormMode, usize) -> Result<()>,
) -> Result<Tensor> {
    let scale = if self_.is_cuda() { 0 } else { normalization };
    let result = _fft_c2r(self_, dim, scale, last_dim_size, kernel)?;
    if self_.is_cuda() {
        return cuda_out(&result, out, &result, dim, normalization);
    }
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)?;
    Ok(out.shallow_clone())
}

/// Shape validation and dispatch for `_fft_c2c`.
pub fn _fft_c2c(
    self_: &Tensor,
    dim: &[i64],
    normalization: i64,
    forward: bool,
    kernel: impl FnOnce(&KernelOperands, &[usize], FftNormMode, bool) -> Result<()>,
) -> Result<Tensor> {
    check_fft_dtype_for_device(self_.dtype(), self_.device(), true)?;
    let norm = FftNormMode::from_int(normalization)?;
    if dim.is_empty() {
        return ops::clone::call(self_, None);
    }
    let wrapped = wrap_fft_dims(dim, self_.dim())?;
    let sizes = self_.sizes();
    let signal_sizes: SmallVec<[i64; 4]> = wrapped.iter().map(|&d| sizes[d]).collect();
    if self_.numel() > 0 {
        check_cuda_half_pow2(self_.device(), self_.dtype(), &signal_sizes)?;
    }

    let out =
        ops::empty::call(&sizes, Some(self_.dtype()), None, Some(self_.device()), None, None)?;

    if out.numel() > 0 {
        let operands = KernelOperands::new([(&out, Access::Write), (self_, Access::Read)]);
        kernel(&operands, &wrapped, norm, forward)?;
    }
    batch_layout(self_, out, &wrapped, Kind::Complex)
}

/// Shape validation and dispatch for `_fft_c2c.out`.
pub fn _fft_c2c_out(
    self_: &Tensor,
    dim: &[i64],
    normalization: i64,
    forward: bool,
    out: &Tensor,
    kernel: impl FnOnce(&KernelOperands, &[usize], FftNormMode, bool) -> Result<()>,
) -> Result<Tensor> {
    let scale = if self_.is_cuda() { 0 } else { normalization };
    let result = _fft_c2c(self_, dim, scale, forward, kernel)?;
    if self_.is_cuda() {
        return cuda_out(&result, out, self_, dim, normalization);
    }
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)?;
    Ok(out.shallow_clone())
}

#[derive(Clone, Copy)]
pub(crate) enum Transform {
    Fft,
    Ifft,
    Rfft,
    Irfft,
    Hfft,
    Ihfft,
}

fn resize_input(mut x: Tensor, dims: &[i64], sizes: &[i64]) -> Result<Tensor> {
    let mut pad = vec![0; 2 * x.dim() as usize];
    for (&dim, &size) in dims.iter().zip(sizes) {
        let current = x.size(dim);
        if current > size {
            x = ops::narrow::call(&x, dim, 0, size)?;
        } else if current < size {
            let index = pad.len() - 2 * dim as usize - 1;
            pad[index] = size - current;
        }
    }
    if pad.iter().any(|&n| n != 0) {
        x = ops::constant_pad_nd::call(&x, &pad, Scalar::Long(0))?;
    }
    Ok(x)
}

pub(crate) fn line(
    kind: Transform,
    x: &Tensor,
    n: Option<i64>,
    dim: i64,
    norm: Option<&str>,
    out: Option<&Tensor>,
) -> Result<Tensor> {
    if let Some(n) = n {
        torch_check!(n > 0, "Invalid number of data points ({n}) specified");
    }
    transform(kind, x, n.as_ref().map(std::slice::from_ref), Some(&[dim]), norm, out, true)
}

pub(crate) fn transform(
    kind: Transform,
    input: &Tensor,
    shape: Option<&[i64]>,
    dim: Option<&[i64]>,
    norm: Option<&str>,
    out: Option<&Tensor>,
    line: bool,
) -> Result<Tensor> {
    use Transform::*;
    let forward = matches!(kind, Fft | Rfft | Hfft);
    let real_output = matches!(kind, Irfft | Hfft);
    let onesided = matches!(kind, Rfft | Ihfft);
    let real_input = onesided || (line && !real_output && !input.dtype().is_complex_type());
    torch_check!(
        !real_input || !input.dtype().is_complex_type(),
        "Expected a real input tensor, but got {:?}",
        input.dtype()
    );
    if let Some(out) = out {
        if real_output {
            torch_check!(out.dtype().is_floating_type(), "Expected a floating point output tensor");
        } else {
            torch_check!(out.dtype().is_complex_type(), "Expected a complex output tensor");
        }
    }
    let rank = input.dim();
    let mut dims = Vec::new();
    if let Some(dim) = dim {
        for &axis in dim {
            let d = maybe_wrap_dim(axis, rank, false)?;
            torch_check!(!dims.contains(&d), "FFT dims must be unique");
            dims.push(d);
        }
    } else {
        let count = shape.map_or(rank, |s| s.len() as i64);
        torch_check!(
            count <= rank,
            "Got shape with {count} values but input tensor only has {rank} dimensions."
        );
        dims.extend(rank - count..rank);
    }
    torch_check!(
        shape.is_none_or(|s| s.len() == dims.len()),
        "When given, dim and shape arguments must have the same length"
    );
    torch_check!(
        !dims.is_empty() || !(real_output || onesided),
        "Must transform at least one axis"
    );
    let mut sizes = Vec::with_capacity(dims.len());
    let mut last_size = 0;
    for (i, &axis) in dims.iter().enumerate() {
        let requested = shape.map_or(-1, |s| s[i]);
        let mut n = if requested == -1 { input.size(axis) } else { requested };
        torch_check!(n > 0, "Invalid number of data points ({n}) specified");
        if real_output && i + 1 == dims.len() {
            if requested == -1 {
                n = (n - 1)
                    .checked_mul(2)
                    .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "FFT length overflow"))?;
            }
            torch_check!(n > 0, "Invalid number of data points ({n}) specified");
            last_size = n;
            n = n / 2 + 1;
        }
        sizes.push(n);
    }
    let mut dtype = input.dtype();
    if !dtype.is_complex_type() {
        if !dtype.is_floating_type() {
            dtype = torch2rust_c10::get_default_dtype();
        }
        torch_check!(
            matches!(dtype, ScalarType::Float | ScalarType::Double)
                || (dtype == ScalarType::Half
                    && (input.device().is_cuda() || input.device().is_meta())),
            "Unsupported dtype {dtype:?}"
        );
        if !real_input {
            dtype = dtype.to_complex_type()?;
        }
    }
    let x = resize_input(input.try_to(dtype)?, &dims, &sizes)?;
    let scale = match norm.unwrap_or("backward") {
        "backward" => {
            if forward {
                0
            } else {
                2
            }
        }
        "forward" => {
            if forward {
                2
            } else {
                0
            }
        }
        "ortho" => 1,
        mode => {
            return Err(torch2rust_c10::torch_error!(
                Runtime,
                "Invalid normalization mode: \"{mode}\""
            ));
        }
    };
    // Dispatch out variants directly so autograd sees the actual out argument.
    let c2c = |x: &Tensor, axes: &[i64]| match out {
        Some(out) => ops::_fft_c2c_out::call(x, axes, scale, forward, out),
        None => ops::_fft_c2c::call(x, axes, scale, forward),
    };
    let c2r = |x: &Tensor, axes: &[i64]| match out {
        Some(out) => ops::_fft_c2r_out::call(x, axes, scale, last_size, out),
        None => ops::_fft_c2r::call(x, axes, scale, last_size),
    };
    let conjugate = |x: &Tensor| match out {
        Some(out) => {
            torch_check!(
                out.dtype() == x.dtype(),
                "Found dtype {:?} but expected {:?}",
                out.dtype(),
                x.dtype()
            );
            // SpectralOps.cpp calls the native conjugate helper here. The
            // dispatcher wrapper would reject PyTorch's differentiable copy.
            if resize_output(out, &x.sizes())? {
                super::resize::as_strided_(out, &x.sizes(), &x.strides(), None)?;
            }
            super::unary_ops::conj_physical_out(x, out)
        }
        None => ops::conj::call(x),
    };
    match kind {
        Hfft => {
            let (&last, rest) = dims.split_last().unwrap();
            let tmp = if rest.is_empty() { x } else { ops::_fft_c2c::call(&x, rest, scale, true)? };
            c2r(&ops::conj::call(&tmp)?, &[last])
        }
        Irfft => c2r(&x, &dims),
        Ihfft => {
            let (&last, rest) = dims.split_last().unwrap();
            let tmp = ops::_fft_r2c::call(&x, &[last], scale, true)?;
            if rest.is_empty() {
                conjugate(&tmp)
            } else {
                c2c(&ops::conj_physical::call(&tmp)?, rest)
            }
        }
        _ if real_input && !forward => conjugate(&ops::_fft_r2c::call(&x, &dims, scale, false)?),
        _ if real_input => match out {
            Some(out) => ops::_fft_r2c_out::call(&x, &dims, scale, onesided, out),
            None => ops::_fft_r2c::call(&x, &dims, scale, onesided),
        },
        _ => c2c(&x, &dims),
    }
}

pub(crate) fn shift(x: &Tensor, dim: Option<&[i64]>, inverse: bool) -> Result<Tensor> {
    let dims = match dim {
        None => (0..x.dim()).collect::<Vec<_>>(),
        Some(ds) => {
            ds.iter().map(|&d| maybe_wrap_dim(d, x.dim(), false)).collect::<Result<Vec<_>>>()?
        }
    };
    let shifts: Vec<_> = dims
        .iter()
        .map(|&d| {
            let n = x.size(d);
            n / 2 + if inverse { n % 2 } else { 0 }
        })
        .collect();
    ops::roll::call(x, &shifts, &dims)
}

pub(crate) fn frequency(n: i64, d: f64, real: bool, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        out.dtype().is_floating_type() || out.dtype().is_complex_type(),
        "fftfreq requires a floating point or complex dtype"
    );
    ops::arange_out::call(Scalar::Long(if real { n / 2 + 1 } else { n }), out)?;
    if !real {
        let negative = ops::narrow::call(out, 0, n - n / 2, n / 2)?;
        ops::arange_start_out::call(
            Scalar::Long(-(n / 2)),
            Scalar::Long(0),
            Scalar::Long(1),
            &negative,
        )?;
    }
    ops::mul__scalar::call(out, Scalar::Double(1.0 / (n as f64 * d)))
}

fn spectral_window(
    x: &Tensor,
    n: i64,
    win: i64,
    window: Option<&Tensor>,
    inverse: bool,
) -> Result<Tensor> {
    torch_check!(win > 0 && win <= n, "expected 0 < win_length <= n_fft");
    let w = if let Some(w) = window {
        torch_check!(w.device() == x.device(), "input and window must be on the same device");
        torch_check!(
            w.dim() == 1 && w.size(0) == win,
            "expected a 1D window tensor of size equal to win_length={win}"
        );
        w.shallow_clone()
    } else {
        let dtype = if inverse { x.dtype().to_real_value_type() } else { x.dtype() };
        ops::ones::call(&[win], Some(dtype), None, Some(x.device()), None)?
    };
    if win == n {
        return Ok(w);
    }
    let left = (n - win) / 2;
    ops::constant_pad_nd::call(&w, &[left, n - win - left], Scalar::Long(0))
}

#[allow(clippy::too_many_arguments)] // ATen stft.center schema.
pub fn stft(
    x: &Tensor,
    n: i64,
    hop: Option<i64>,
    win: Option<i64>,
    window: Option<&Tensor>,
    center: bool,
    mode: &str,
    normalized: bool,
    onesided: Option<bool>,
    return_complex: Option<bool>,
    align: Option<bool>,
) -> Result<Tensor> {
    if window.is_none() {
        torch2rust_c10::torch_warn_once!(
            "A window was not provided. A rectangular window will be applied,which is known to cause spectral leakage. Other windows such as torch.hann_window or torch.hamming_window are recommended to reduce spectral leakage.To suppress this warning and use a rectangular window, explicitly set `window=torch.ones(n_fft, device=<device>)`."
        );
    }
    torch_check!(
        !center || align.is_none(),
        "stft align_to_window should only be set when center = false."
    );
    let complex =
        return_complex.unwrap_or_else(|| x.is_complex() || window.is_some_and(|w| w.is_complex()));
    if !complex {
        torch_check!(
            return_complex.is_some(),
            "stft requires the return_complex parameter be given for real inputs, and will further require that return_complex=True in a future PyTorch release."
        );
        torch2rust_c10::torch_warn_once!(
            "stft with return_complex=False is deprecated. In a future pytorch release, stft will return complex tensors for all inputs, and return_complex=False will raise an error.\nNote: you can still call torch.view_as_real on the complex output to recover the old return format."
        );
    }
    torch_check!(
        x.dtype().is_floating_type() || x.is_complex(),
        "stft expected a tensor of floating point or complex values"
    );
    torch_check!(matches!(x.dim(), 1 | 2), "stft expected a 1D or 2D tensor");
    let hop = hop.unwrap_or(n >> 2);
    let win = win.unwrap_or(n);
    torch_check!(n > 0 && hop > 0, "stft expected n_fft and hop_length > 0");
    let mut input = if x.dim() == 1 { ops::unsqueeze::call(x, 0)? } else { x.shallow_clone() };
    if center {
        input = ops::squeeze_dim::call(
            &ops::pad::call(&ops::unsqueeze::call(&input, 0)?, &[n / 2, n / 2], mode, None)?,
            0,
        )?;
    }
    let len = input.size(1);
    torch_check!(n <= len, "stft expected 0 < n_fft <= {len}");
    let w = if window.is_some() || win != n {
        Some(spectral_window(x, n, win, window, false)?)
    } else {
        None
    };
    let count = if align.unwrap_or(false) {
        let pad = (n - win) / 2;
        input = ops::pad::call(&input, &[pad, pad], mode, None)?;
        1 + (len - win) / hop
    } else {
        1 + (len - n) / hop
    };
    let step = hop
        .checked_mul(input.stride(1))
        .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "STFT stride overflow"))?;
    let mut frames = ops::as_strided::call(
        &input,
        &[input.size(0), count, n],
        &[input.stride(0), step, input.stride(1)],
        None,
    )?;
    if let Some(w) = w {
        frames = ops::mul::call(&frames, &w)?;
    }
    let half = onesided.unwrap_or(!frames.is_complex());
    let norm = i64::from(normalized);
    let spectrum = if frames.is_complex() {
        torch_check!(!half, "Cannot have onesided output if window or input is complex");
        ops::_fft_c2c::call(&frames, &[2], norm, true)?
    } else {
        ops::_fft_r2c::call(&frames, &[2], norm, half)?
    };
    let mut out = ops::transpose_::call(&spectrum, 1, 2)?;
    if x.dim() == 1 {
        out = ops::squeeze__dim::call(&out, 0)?;
    }
    if complex { Ok(out) } else { ops::view_as_real::call(&out) }
}

#[allow(clippy::too_many_arguments)] // ATen istft schema.
pub fn istft(
    x: &Tensor,
    n: i64,
    hop: Option<i64>,
    win: Option<i64>,
    window: Option<&Tensor>,
    center: bool,
    normalized: bool,
    onesided: Option<bool>,
    length: Option<i64>,
    complex: bool,
) -> Result<Tensor> {
    if window.is_none() {
        torch2rust_c10::torch_warn_once!(
            "A window was not provided. A rectangular window will be applied.Please provide the same window used by stft to make the inversion lossless.To suppress this warning and use a rectangular window, explicitly set `window=torch.ones(n_fft, device=<device>)`."
        );
    }
    torch_check!(
        x.is_complex(),
        "istft requires a complex-valued input tensor matching the output from stft with return_complex=True."
    );
    torch_check!(x.numel() > 0, "istft input tensor cannot be empty.");
    let freq = x.try_size(-2)?;
    torch_check!(matches!(x.dim(), 2 | 3), "istft expected a 2D or 3D complex tensor");
    let hop = hop.unwrap_or(n >> 2);
    let win = win.unwrap_or(n);
    let half = onesided.unwrap_or(freq != n);
    torch_check!(
        freq == if half { n / 2 + 1 } else { n },
        "istft expected the frequency dimension to match n_fft and onesided"
    );
    torch_check!(hop > 0 && hop <= win, "istft expected 0 < hop_length <= win_length");
    let w = spectral_window(x, n, win, window, true)?;
    let count = x.size(-1);
    let overflow = || torch2rust_c10::torch_error!(Runtime, "ISTFT length overflow");
    let total = hop.checked_mul(count - 1).and_then(|v| n.checked_add(v)).ok_or_else(overflow)?;
    let input = if x.dim() == 2 { ops::unsqueeze::call(x, 0)? } else { x.shallow_clone() };
    let mut input = ops::transpose::call(&input, 1, 2)?;
    let norm = if normalized { 1 } else { 2 };
    let frames = if complex {
        torch_check!(!half, "Cannot have onesided output if window or input is complex");
        ops::_fft_c2c::call(&input, &[2], norm, false)?
    } else {
        torch_check!(!w.is_complex(), "Complex windows are incompatible with return_complex=False");
        if !half {
            input = ops::narrow::call(&input, 2, 0, n / 2 + 1)?;
        }
        ops::_fft_c2r::call(&input, &[2], norm, n)?
    };
    let start = if center { n / 2 } else { 0 };
    let end = match length {
        Some(len) => start.checked_add(len).ok_or_else(overflow)?,
        None if center => -start,
        None => total,
    };
    let overlap = |t: &Tensor| {
        let y = ops::unfold_backward::call(t, &[t.size(0), total], 1, n, hop)?;
        ops::slice::call(&y, 1, Some(start), Some(end), 1)
    };
    let y = overlap(&ops::mul::call(&frames, &w)?)?;
    let envelope =
        overlap(&ops::expand::call(&ops::pow::call(&w, Scalar::Long(2))?, &[1, count, n], false)?)?;
    let minimum = ops::item::call(&ops::min::call(&ops::abs::call(&envelope)?)?)?.to::<f64>()?;
    torch_check!(minimum.is_nan() || minimum >= 1e-11, "istft window overlap add min: 1");
    let mut result = ops::div::call(&y, &envelope)?;
    if x.dim() == 2 {
        result = ops::squeeze_dim::call(&result, 0)?;
    }
    if end > total {
        torch2rust_c10::torch_warn_once!(
            "The length of signal is shorter than the length parameter. Result is being padded with zeros in the tail. Please check your center and hop_length settings."
        );
        result = ops::constant_pad_nd::call(&result, &[0, end - total], Scalar::Long(0))?;
    }
    Ok(result)
}
