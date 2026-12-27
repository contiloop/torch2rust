// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/SpectralOps.cpp (missing: fft_fft, fft_ifft, fft_rfft, fft_irfft, fft_hfft, fft_ihfft, fft_fft2, fft_ifft2, fft_rfft2, fft_irfft2, fft_hfft2, fft_ihfft2, fft_fftn, fft_ifftn, fft_rfftn, fft_irfftn, fft_hfftn, fft_ihfftn, fft_fftfreq, fft_rfftfreq, fft_fftshift, fft_ifftshift, stft, istft, _cufft_*_plan_cache_*)
//   ported  aten/src/ATen/native/SpectralOpsUtils.h

//! Fourier transforms: shape validation, argument canonicalization, and normalization modes.

use super::resize::resize_output;
use crate::{KernelOperands, Tensor, ops};
use smallvec::SmallVec;
use torch2rust_c10::{
    Access, Device, Result, ScalarType, maybe_wrap_dim, torch_check, torch_check_type,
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

fn check_fft_dtype_for_device(dtype: ScalarType, device: Device, expect_complex: bool) -> Result<()> {
    if expect_complex {
        torch_check!(
            dtype.is_complex_type(),
            "Only supports complex dtypes, but found: {dtype:?}"
        );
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
    let mut signal_sizes: SmallVec<[i64; 4]> =
        wrapped.iter().map(|&d| input_sizes[d]).collect();
    if self_.numel() > 0 {
        check_cuda_half_pow2(self_.device(), self_.dtype(), &signal_sizes)?;
    }
    let _ = &mut signal_sizes;

    let mut out_sizes = input_sizes.clone();
    if onesided {
        out_sizes[last_dim] = input_sizes[last_dim] / 2 + 1;
    }

    let out_dtype = self_.dtype().to_complex_type()?;
    let out = ops::empty::call(
        &out_sizes,
        Some(out_dtype),
        None,
        Some(self_.device()),
        None,
        None,
    )?;

    if out.numel() > 0 {
        let operands = KernelOperands::new([(&out, Access::Write), (self_, Access::Read)]);
        kernel(&operands, &wrapped, norm, onesided)?;
    }
    Ok(out)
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
    let result = _fft_r2c(self_, dim, normalization, onesided, kernel)?;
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
    let out = ops::empty::call(
        &out_sizes,
        Some(out_dtype),
        None,
        Some(self_.device()),
        None,
        None,
    )?;

    if out.numel() > 0 && self_.numel() > 0 {
        let operands = KernelOperands::new([(&out, Access::Write), (self_, Access::Read)]);
        kernel(&operands, &wrapped, norm, last_dim_size as usize)?;
    }
    Ok(out)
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
    let result = _fft_c2r(self_, dim, normalization, last_dim_size, kernel)?;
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

    let out = ops::empty::call(
        &sizes,
        Some(self_.dtype()),
        None,
        Some(self_.device()),
        None,
        None,
    )?;

    if out.numel() > 0 {
        let operands = KernelOperands::new([(&out, Access::Write), (self_, Access::Read)]);
        kernel(&operands, &wrapped, norm, forward)?;
    }
    Ok(out)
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
    let result = _fft_c2c(self_, dim, normalization, forward, kernel)?;
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)?;
    Ok(out.shallow_clone())
}
