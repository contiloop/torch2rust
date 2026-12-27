// SPDX-License-Identifier: BSD-3-Clause
// Replaced aten/src/ATen/native/mkl/SpectralOps.cpp (pure Rust CPU FFT kernels).

//! CPU kernels for `_fft_r2c`, `_fft_c2r`, and `_fft_c2c`.

use super::fft::{
    FftFloat, Plan, RealPlan, Scratch, get_plan_f32, get_plan_f64, get_real_plan_f32,
    get_real_plan_f64,
};
use crate::engine::parallel_for;
use std::sync::Arc;
use torch2rust_aten::KernelOperands;
use torch2rust_aten::native::spectral_ops::FftNormMode;
use torch2rust_c10::{Complex, Result, ScalarType, torch_error};

/// Grain size (in elements) above which batched lines are distributed across the thread pool.
const FFT_GRAIN: usize = 4096;

/// Wrapper to pass raw pointers safely into `parallel_for` when each worker operates on disjoint
/// lines of the output tensor.
#[derive(Clone, Copy)]
struct SendPtr<T>(*const T);
// SAFETY: Shared read-only access across disjoint or read-only slices while storages are locked.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: Same as above.
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn get(self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
// SAFETY: Each parallel task writes strictly disjoint lines of the output buffer.
unsafe impl<T> Send for SendMutPtr<T> {}
// SAFETY: Same as above.
unsafe impl<T> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

/// Maps a flat line index `line` (ranging over all dimensions except `axis`) to element offsets
/// in `in_strides` and `out_strides`.
#[inline]
fn line_offsets(
    mut line: usize,
    sizes: &[usize],
    axis: usize,
    in_strides: &[isize],
    out_strides: &[isize],
) -> (isize, isize) {
    let mut in_off = 0isize;
    let mut out_off = 0isize;
    for d in (0..sizes.len()).rev() {
        if d == axis {
            continue;
        }
        let s = sizes[d];
        let coord = line % s;
        line /= s;
        in_off += (coord as isize) * in_strides[d];
        out_off += (coord as isize) * out_strides[d];
    }
    (in_off, out_off)
}

#[allow(clippy::too_many_arguments)] // Each pass takes two strided buffers and the plan for one axis.
fn c2c_1d_pass<T: FftFloat>(
    in_ptr: *const Complex<T>,
    in_strides: &[isize],
    in_conj: bool,
    in_neg: bool,
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    sizes: &[usize],
    axis: usize,
    plan: &Arc<Plan<T>>,
    scale: T,
) {
    let n = sizes[axis];
    let total_numel: usize = sizes.iter().product();
    let num_lines = total_numel / n;
    let grain_lines = (FFT_GRAIN / n.max(1)).max(1);
    let in_step = in_strides[axis];
    let out_step = out_strides[axis];
    let in_p = SendPtr(in_ptr);
    let out_p = SendMutPtr(out_ptr);
    let im_flip = in_conj ^ in_neg;

    parallel_for(0..num_lines, grain_lines, |range| {
        let mut scratch = Scratch::<T>::default();
        scratch.re_a.resize(n, T::zero());
        scratch.im_a.resize(n, T::zero());
        for line in range {
            let (in_base, out_base) = line_offsets(line, sizes, axis, in_strides, out_strides);
            // SAFETY: offsets stay within locked tensor bounds; lines are disjoint in output.
            unsafe {
                let mut src = in_p.get().offset(in_base);
                for k in 0..n {
                    let v = *src;
                    scratch.re_a[k] = if in_neg { v.re.neg() } else { v.re };
                    scratch.im_a[k] = if im_flip { v.im.neg() } else { v.im };
                    src = src.wrapping_offset(in_step);
                }
            }
            let in_a = plan.execute(&mut scratch);
            let (res_re, res_im) = if in_a {
                (&scratch.re_a[..n], &scratch.im_a[..n])
            } else {
                (&scratch.re_b[..n], &scratch.im_b[..n])
            };
            // SAFETY: each line index writes to a disjoint slice of output.
            unsafe {
                let mut dst = out_p.get().offset(out_base);
                for k in 0..n {
                    *dst = Complex::new(res_re[k].mul(scale), res_im[k].mul(scale));
                    dst = dst.wrapping_offset(out_step);
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)] // Each pass takes two strided buffers and the plan for one axis.
fn r2c_1d_pass<T: FftFloat>(
    in_ptr: *const T,
    in_strides: &[isize],
    in_neg: bool,
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    in_sizes: &[usize],
    axis: usize,
    real_plan: Option<&Arc<RealPlan<T>>>,
    c2c_plan: Option<&Arc<Plan<T>>>,
    scale: T,
) {
    let n = in_sizes[axis];
    let half = n / 2 + 1;
    let total_numel: usize = in_sizes.iter().product();
    let num_lines = total_numel / n;
    let grain_lines = (FFT_GRAIN / n.max(1)).max(1);
    let in_step = in_strides[axis];
    let out_step = out_strides[axis];
    let in_p = SendPtr(in_ptr);
    let out_p = SendMutPtr(out_ptr);

    parallel_for(0..num_lines, grain_lines, |range| {
        let mut scratch = Scratch::<T>::default();
        if let Some(rp) = real_plan {
            let m = n / 2;
            scratch.re_a.resize(m, T::zero());
            scratch.im_a.resize(m, T::zero());
            for line in range {
                let (in_base, out_base) =
                    line_offsets(line, in_sizes, axis, in_strides, out_strides);
                // SAFETY: locked tensor bounds; disjoint output lines.
                unsafe {
                    let mut src = in_p.get().offset(in_base);
                    for k in 0..m {
                        let e = *src;
                        src = src.wrapping_offset(in_step);
                        let o = *src;
                        src = src.wrapping_offset(in_step);
                        scratch.re_a[k] = if in_neg { e.neg() } else { e };
                        scratch.im_a[k] = if in_neg { o.neg() } else { o };
                    }
                }
                let (res_re, res_im) = rp.execute_r2c(&mut scratch, scale);
                // SAFETY: disjoint output lines; half == m + 1.
                unsafe {
                    let mut dst = out_p.get().offset(out_base);
                    for k in 0..half {
                        *dst = Complex::new(res_re[k], res_im[k]);
                        dst = dst.wrapping_offset(out_step);
                    }
                }
            }
        } else {
            let plan = c2c_plan.unwrap();
            scratch.re_a.resize(n, T::zero());
            scratch.im_a.resize(n, T::zero());
            for line in range {
                let (in_base, out_base) =
                    line_offsets(line, in_sizes, axis, in_strides, out_strides);
                // SAFETY: locked tensor bounds; disjoint output lines.
                unsafe {
                    let mut src = in_p.get().offset(in_base);
                    for k in 0..n {
                        let v = *src;
                        scratch.re_a[k] = if in_neg { v.neg() } else { v };
                        scratch.im_a[k] = T::zero();
                        src = src.wrapping_offset(in_step);
                    }
                }
                let in_a = plan.execute(&mut scratch);
                let (res_re, res_im) = if in_a {
                    (&scratch.re_a[..half], &scratch.im_a[..half])
                } else {
                    (&scratch.re_b[..half], &scratch.im_b[..half])
                };
                // SAFETY: disjoint output lines.
                unsafe {
                    let mut dst = out_p.get().offset(out_base);
                    for k in 0..half {
                        *dst = Complex::new(res_re[k].mul(scale), res_im[k].mul(scale));
                        dst = dst.wrapping_offset(out_step);
                    }
                }
            }
        }
    });
}

// Split an eight-point Hermitian transform into its even and odd samples.
// Combine the diagonal frequencies before multiplying by sqrt(2). The x86
// float kernel rounds that product before adding the axial frequencies.
fn inverse_eight(scratch: &mut Scratch<f64>) -> (&[f64], &[f64]) {
    let re = &scratch.re_b;
    let im = &scratch.im_b;
    let dc = re[0] as f32;
    let nyquist = re[4] as f32;
    let even = dc + nyquist;
    let odd = dc - nyquist;
    let a = even + 2.0 * re[2] as f32;
    let b = even - 2.0 * re[2] as f32;
    let c = 2.0 * (re[1] as f32 + re[3] as f32);
    let d = 2.0 * (im[1] as f32 - im[3] as f32);
    let e = odd - 2.0 * im[2] as f32;
    let f = odd + 2.0 * im[2] as f32;
    let r = re[1] as f32 - re[3] as f32;
    let i = im[1] as f32 + im[3] as f32;
    let g = (r - i) * std::f32::consts::SQRT_2;
    let h = (r + i) * std::f32::consts::SQRT_2;
    scratch.re_a.clear();
    scratch.im_a.clear();
    scratch.re_a.extend([a + c, b - d, a - c, b + d].map(f64::from));
    scratch.im_a.extend([e + g, f - h, e - g, f + h].map(f64::from));
    (&scratch.re_a, &scratch.im_a)
}

#[allow(clippy::too_many_arguments)] // Each pass takes two strided buffers and the plan for one axis.
fn c2r_1d_pass<T: FftFloat>(
    in_ptr: *const Complex<T>,
    in_strides: &[isize],
    in_conj: bool,
    in_neg: bool,
    out_ptr: *mut T,
    out_strides: &[isize],
    out_sizes: &[usize],
    in_last_size: usize,
    axis: usize,
    real_plan: Option<&Arc<RealPlan<f64>>>,
    c2c_plan: Option<&Arc<Plan<T>>>,
    scale: T,
) {
    let n = out_sizes[axis];
    let half = n / 2 + 1;
    let copy_len = half.min(in_last_size);
    let total_numel: usize = out_sizes.iter().product();
    let num_lines = total_numel / n;
    let grain_lines = (FFT_GRAIN / n.max(1)).max(1);
    let in_step = in_strides[axis];
    let out_step = out_strides[axis];
    let in_p = SendPtr(in_ptr);
    let out_p = SendMutPtr(out_ptr);
    let im_flip = in_conj ^ in_neg;

    parallel_for(0..num_lines, grain_lines, |range| {
        if let Some(rp) = real_plan {
            // Packing adds and subtracts conjugate pairs before the inverse
            // transform. Round only after unpacking to retain small residuals.
            let mut scratch = Scratch::<f64>::default();
            let m = n / 2;
            scratch.re_b.resize(m + 1, 0.0);
            scratch.im_b.resize(m + 1, 0.0);
            for line in range {
                let (in_base, out_base) =
                    line_offsets(line, out_sizes, axis, in_strides, out_strides);
                // SAFETY: locked tensor bounds; copy_len <= in_last_size.
                unsafe {
                    let mut src = in_p.get().offset(in_base);
                    for k in 0..copy_len {
                        let v = *src;
                        scratch.re_b[k] = if in_neg { v.re.neg() } else { v.re }.to_f64();
                        scratch.im_b[k] = if im_flip { v.im.neg() } else { v.im }.to_f64();
                        src = src.wrapping_offset(in_step);
                    }
                }
                for k in copy_len..half {
                    scratch.re_b[k] = 0.0;
                    scratch.im_b[k] = 0.0;
                }
                let (even_re, odd_im) =
                    if cfg!(all(target_arch = "x86_64", not(target_vendor = "apple")))
                        && n == 8
                        && std::mem::size_of::<T>() == 4
                    {
                        inverse_eight(&mut scratch)
                    } else {
                        rp.execute_c2r(&mut scratch)
                    };
                // SAFETY: disjoint output lines; 2 * m == n.
                unsafe {
                    let mut dst = out_p.get().offset(out_base);
                    for k in 0..m {
                        *dst = T::from_f64(even_re[k] * scale.to_f64());
                        dst = dst.wrapping_offset(out_step);
                        *dst = T::from_f64(odd_im[k] * scale.to_f64());
                        dst = dst.wrapping_offset(out_step);
                    }
                }
            }
        } else {
            let mut scratch = Scratch::<T>::default();
            let plan = c2c_plan.unwrap();
            scratch.re_a.resize(n, T::zero());
            scratch.im_a.resize(n, T::zero());
            for line in range {
                let (in_base, out_base) =
                    line_offsets(line, out_sizes, axis, in_strides, out_strides);
                // SAFETY: locked tensor bounds; copy_len <= in_last_size.
                unsafe {
                    let mut src = in_p.get().offset(in_base);
                    for k in 0..copy_len {
                        let v = *src;
                        scratch.re_a[k] = if in_neg { v.re.neg() } else { v.re };
                        scratch.im_a[k] = if im_flip { v.im.neg() } else { v.im };
                        src = src.wrapping_offset(in_step);
                    }
                }
                for k in copy_len..half {
                    scratch.re_a[k] = T::zero();
                    scratch.im_a[k] = T::zero();
                }
                // DC is real.
                scratch.im_a[0] = T::zero();
                // Fill Hermitian conjugate mirror for k in 1..half (for odd n, half = (n+1)/2).
                for k in 1..half {
                    let mk = n - k;
                    if mk != k && mk < n {
                        scratch.re_a[mk] = scratch.re_a[k];
                        scratch.im_a[mk] = scratch.im_a[k].neg();
                    }
                }
                let in_a = plan.execute(&mut scratch);
                let res_re = if in_a { &scratch.re_a[..n] } else { &scratch.re_b[..n] };
                // SAFETY: disjoint output lines.
                unsafe {
                    let mut dst = out_p.get().offset(out_base);
                    for &v in res_re {
                        *dst = v.mul(scale);
                        dst = dst.wrapping_offset(out_step);
                    }
                }
            }
        }
    });
}

/// Fills the redundant half of a full (two-sided) real-to-complex FFT output using Hermitian
/// conjugate symmetry: `X[i_1, ..., i_K] = conj(X[(N_1 - i_1) % N_1, ..., (N_K - i_K) % N_K])`.
fn fill_conjugate_symmetry<T: FftFloat>(
    out_ptr: *mut Complex<T>,
    out_sizes: &[usize],
    out_strides: &[isize],
    dims: &[usize],
) {
    let last_dim = *dims.last().unwrap();
    let last_n = out_sizes[last_dim];
    if last_n <= 2 {
        return;
    }
    let mirror_len = (last_n - 1) / 2;
    let ndim = out_sizes.len();
    let mut is_mirrored = vec![false; ndim];
    for &d in &dims[..dims.len() - 1] {
        if out_sizes[d] > 2 {
            is_mirrored[d] = true;
        }
    }
    let mut half_sizes: Vec<usize> = out_sizes.to_vec();
    half_sizes[last_dim] = mirror_len;
    let total: usize = half_sizes.iter().product();
    let out_p = SendMutPtr(out_ptr);

    parallel_for(0..total, FFT_GRAIN, |range| {
        for idx in range {
            let mut rem = idx;
            let mut src_off = 0isize;
            let mut dst_off = 0isize;
            for d in (0..ndim).rev() {
                let s = half_sizes[d];
                let c = rem % s;
                rem /= s;
                if d == last_dim {
                    let src_c = c + 1;
                    let dst_c = last_n - 1 - c;
                    src_off += (src_c as isize) * out_strides[d];
                    dst_off += (dst_c as isize) * out_strides[d];
                } else if is_mirrored[d] {
                    let dst_c = if c == 0 { 0 } else { out_sizes[d] - c };
                    src_off += (c as isize) * out_strides[d];
                    dst_off += (dst_c as isize) * out_strides[d];
                } else {
                    src_off += (c as isize) * out_strides[d];
                    dst_off += (c as isize) * out_strides[d];
                }
            }
            // SAFETY: src_c in 1..=mirror_len, dst_c in (last_n - mirror_len)..last_n;
            // since mirror_len = (last_n - 1) / 2, src_c <= floor((last_n-1)/2) < last_n - mirror_len <= dst_c,
            // so source and destination indices are strictly disjoint.
            unsafe {
                let v = *out_p.get().offset(src_off);
                *out_p.get().offset(dst_off) = Complex::new(v.re, v.im.neg());
            }
        }
    });
}

fn dispatch_c2c<T: FftFloat>(
    operands: &KernelOperands,
    dims: &[usize],
    norm: FftNormMode,
    forward: bool,
    get_plan: fn(usize, bool) -> Arc<Plan<T>>,
) -> Result<()> {
    let locked = operands.lock()?;
    let out_meta = locked.meta(0);
    let in_meta = locked.meta(1);
    let sizes: Vec<usize> = out_meta.sizes().iter().map(|&s| s as usize).collect();
    let out_strides: Vec<isize> = out_meta.strides().iter().map(|&s| s as isize).collect();
    let in_strides: Vec<isize> = in_meta.strides().iter().map(|&s| s as isize).collect();
    let in_conj = in_meta.is_conj();
    let in_neg = in_meta.is_neg();

    let signal_numel: usize = dims.iter().map(|&d| sizes[d]).product();
    let scale = T::from_f64(norm.scale(signal_numel));
    let one = T::from_f64(1.0);

    let out_ptr = locked.ptr(0).get() as *mut Complex<T>;
    let in_ptr = locked.ptr(1).get() as *const Complex<T>;

    for (i, &axis) in dims.iter().enumerate() {
        let plan = get_plan(sizes[axis], forward);
        // The x86 backend scales the completed transform. PocketFFT scales
        // the first pass, which rounds differently before the remaining axes.
        let normalize = if cfg!(all(target_arch = "x86_64", not(target_vendor = "apple"))) {
            i + 1 == dims.len()
        } else {
            i == 0
        };
        let pass_scale = if normalize { scale } else { one };
        if i == 0 {
            c2c_1d_pass(
                in_ptr,
                &in_strides,
                in_conj,
                in_neg,
                out_ptr,
                &out_strides,
                &sizes,
                axis,
                &plan,
                pass_scale,
            );
        } else {
            c2c_1d_pass(
                out_ptr as *const Complex<T>,
                &out_strides,
                false,
                false,
                out_ptr,
                &out_strides,
                &sizes,
                axis,
                &plan,
                pass_scale,
            );
        }
    }
    Ok(())
}

fn dispatch_r2c<T: FftFloat>(
    operands: &KernelOperands,
    dims: &[usize],
    norm: FftNormMode,
    onesided: bool,
    get_plan: fn(usize, bool) -> Arc<Plan<T>>,
    get_real_plan: fn(usize, bool) -> Arc<RealPlan<T>>,
) -> Result<()> {
    let locked = operands.lock()?;
    let out_meta = locked.meta(0);
    let in_meta = locked.meta(1);
    let in_sizes: Vec<usize> = in_meta.sizes().iter().map(|&s| s as usize).collect();
    let out_sizes: Vec<usize> = out_meta.sizes().iter().map(|&s| s as usize).collect();
    let out_strides: Vec<isize> = out_meta.strides().iter().map(|&s| s as isize).collect();
    let in_strides: Vec<isize> = in_meta.strides().iter().map(|&s| s as isize).collect();
    let in_neg = in_meta.is_neg();

    let signal_numel: usize = dims.iter().map(|&d| in_sizes[d]).product();
    let scale = T::from_f64(norm.scale(signal_numel));
    let one = T::from_f64(1.0);

    let out_ptr = locked.ptr(0).get() as *mut Complex<T>;
    let in_ptr = locked.ptr(1).get() as *const T;

    let last_dim = *dims.last().unwrap();
    let last_n = in_sizes[last_dim];
    let only_one_dim = dims.len() == 1;
    let first_scale = if only_one_dim { scale } else { one };

    if last_n >= 2 && last_n.is_multiple_of(2) {
        let rp = get_real_plan(last_n, true);
        r2c_1d_pass(
            in_ptr,
            &in_strides,
            in_neg,
            out_ptr,
            &out_strides,
            &in_sizes,
            last_dim,
            Some(&rp),
            None,
            first_scale,
        );
    } else {
        let cp = get_plan(last_n, true);
        r2c_1d_pass(
            in_ptr,
            &in_strides,
            in_neg,
            out_ptr,
            &out_strides,
            &in_sizes,
            last_dim,
            None,
            Some(&cp),
            first_scale,
        );
    }

    // Remaining C2C passes on the onesided slice.
    let mut onesided_sizes = in_sizes.clone();
    onesided_sizes[last_dim] = last_n / 2 + 1;
    let other_dims = &dims[..dims.len() - 1];
    for (i, &axis) in other_dims.iter().enumerate() {
        let plan = get_plan(onesided_sizes[axis], true);
        let pass_scale = if i + 1 == other_dims.len() { scale } else { one };
        c2c_1d_pass(
            out_ptr as *const Complex<T>,
            &out_strides,
            false,
            false,
            out_ptr,
            &out_strides,
            &onesided_sizes,
            axis,
            &plan,
            pass_scale,
        );
    }

    if !onesided {
        fill_conjugate_symmetry(out_ptr, &out_sizes, &out_strides, dims);
    }
    Ok(())
}

fn dispatch_c2r<T: FftFloat>(
    operands: &KernelOperands,
    dims: &[usize],
    norm: FftNormMode,
    last_dim_size: usize,
    get_plan: fn(usize, bool) -> Arc<Plan<T>>,
) -> Result<()> {
    let locked = operands.lock()?;
    let out_meta = locked.meta(0);
    let in_meta = locked.meta(1);
    let in_sizes: Vec<usize> = in_meta.sizes().iter().map(|&s| s as usize).collect();
    let out_sizes: Vec<usize> = out_meta.sizes().iter().map(|&s| s as usize).collect();
    let out_strides: Vec<isize> = out_meta.strides().iter().map(|&s| s as isize).collect();
    let in_strides: Vec<isize> = in_meta.strides().iter().map(|&s| s as isize).collect();
    let in_conj = in_meta.is_conj();
    let in_neg = in_meta.is_neg();

    let signal_numel: usize = dims.iter().map(|&d| out_sizes[d]).product();
    let scale = T::from_f64(norm.scale(signal_numel));
    let one = T::from_f64(1.0);

    let out_ptr = locked.ptr(0).get() as *mut T;
    let in_ptr = locked.ptr(1).get() as *const Complex<T>;

    let last_dim = *dims.last().unwrap();
    let in_last_size = in_sizes[last_dim];

    if dims.len() == 1 {
        if last_dim_size >= 2 && last_dim_size.is_multiple_of(2) {
            let rp = get_real_plan_f64(last_dim_size, false);
            c2r_1d_pass(
                in_ptr,
                &in_strides,
                in_conj,
                in_neg,
                out_ptr,
                &out_strides,
                &out_sizes,
                in_last_size,
                last_dim,
                Some(&rp),
                None,
                scale,
            );
        } else {
            let cp = get_plan(last_dim_size, false);
            c2r_1d_pass(
                in_ptr,
                &in_strides,
                in_conj,
                in_neg,
                out_ptr,
                &out_strides,
                &out_sizes,
                in_last_size,
                last_dim,
                None,
                Some(&cp),
                scale,
            );
        }
        return Ok(());
    }

    // Multi-dimensional C2R: run inverse C2C along dims[..len-1] into a contiguous complex buffer,
    // then 1D C2R along last_dim into out.
    let in_numel: usize = in_sizes.iter().product();
    let mut temp = vec![Complex::new(T::zero(), T::zero()); in_numel];
    let mut temp_strides = vec![0isize; in_sizes.len()];
    let mut acc = 1isize;
    for d in (0..in_sizes.len()).rev() {
        temp_strides[d] = acc;
        acc *= in_sizes[d] as isize;
    }

    let other_dims = &dims[..dims.len() - 1];
    for (i, &axis) in other_dims.iter().enumerate() {
        let plan = get_plan(in_sizes[axis], false);
        if i == 0 {
            c2c_1d_pass(
                in_ptr,
                &in_strides,
                in_conj,
                in_neg,
                temp.as_mut_ptr(),
                &temp_strides,
                &in_sizes,
                axis,
                &plan,
                one,
            );
        } else {
            c2c_1d_pass(
                temp.as_ptr(),
                &temp_strides,
                false,
                false,
                temp.as_mut_ptr(),
                &temp_strides,
                &in_sizes,
                axis,
                &plan,
                one,
            );
        }
    }

    if last_dim_size >= 2 && last_dim_size.is_multiple_of(2) {
        let rp = get_real_plan_f64(last_dim_size, false);
        c2r_1d_pass(
            temp.as_ptr(),
            &temp_strides,
            false,
            false,
            out_ptr,
            &out_strides,
            &out_sizes,
            in_last_size,
            last_dim,
            Some(&rp),
            None,
            scale,
        );
    } else {
        let cp = get_plan(last_dim_size, false);
        c2r_1d_pass(
            temp.as_ptr(),
            &temp_strides,
            false,
            false,
            out_ptr,
            &out_strides,
            &out_sizes,
            in_last_size,
            last_dim,
            None,
            Some(&cp),
            scale,
        );
    }
    Ok(())
}

pub fn fft_c2c_kernel(
    operands: &KernelOperands,
    dims: &[usize],
    norm: FftNormMode,
    forward: bool,
) -> Result<()> {
    match operands.meta(1).dtype() {
        ScalarType::ComplexFloat => dispatch_c2c(operands, dims, norm, forward, get_plan_f32),
        ScalarType::ComplexDouble => dispatch_c2c(operands, dims, norm, forward, get_plan_f64),
        dtype => {
            Err(torch_error!(Runtime, "expected scalar type ComplexDouble but found {dtype:?}"))
        }
    }
}

pub fn fft_r2c_kernel(
    operands: &KernelOperands,
    dims: &[usize],
    norm: FftNormMode,
    onesided: bool,
) -> Result<()> {
    match operands.meta(1).dtype() {
        ScalarType::Float => {
            dispatch_r2c(operands, dims, norm, onesided, get_plan_f32, get_real_plan_f32)
        }
        ScalarType::Double => {
            dispatch_r2c(operands, dims, norm, onesided, get_plan_f64, get_real_plan_f64)
        }
        dtype => Err(torch_error!(Runtime, "expected scalar type Double but found {dtype:?}")),
    }
}

pub fn fft_c2r_kernel(
    operands: &KernelOperands,
    dims: &[usize],
    norm: FftNormMode,
    last_dim_size: usize,
) -> Result<()> {
    match operands.meta(1).dtype() {
        ScalarType::ComplexFloat => dispatch_c2r(operands, dims, norm, last_dim_size, get_plan_f32),
        ScalarType::ComplexDouble => {
            dispatch_c2r(operands, dims, norm, last_dim_size, get_plan_f64)
        }
        dtype => {
            Err(torch_error!(Runtime, "expected scalar type ComplexDouble but found {dtype:?}"))
        }
    }
}
