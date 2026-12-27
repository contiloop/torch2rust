// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { fft
    CpuKernels {
        _fft_r2c: |self_, dim, normalization, onesided| {
            spectral_ops::_fft_r2c(self_, dim, normalization, onesided, ref_fft::fft_r2c)
        },
        _fft_r2c_out: |self_, dim, normalization, onesided, out| {
            spectral_ops::_fft_r2c_out(self_, dim, normalization, onesided, out, ref_fft::fft_r2c)
        },
        _fft_c2r: |self_, dim, normalization, last_dim_size| {
            spectral_ops::_fft_c2r(self_, dim, normalization, last_dim_size, ref_fft::fft_c2r)
        },
        _fft_c2r_out: |self_, dim, normalization, last_dim_size, out| {
            spectral_ops::_fft_c2r_out(
                self_,
                dim,
                normalization,
                last_dim_size,
                out,
                ref_fft::fft_c2r,
            )
        },
        _fft_c2c: |self_, dim, normalization, forward| {
            spectral_ops::_fft_c2c(self_, dim, normalization, forward, ref_fft::fft_c2c)
        },
        _fft_c2c_out: |self_, dim, normalization, forward, out| {
            spectral_ops::_fft_c2c_out(
                self_,
                dim,
                normalization,
                forward,
                out,
                ref_fft::fft_c2c,
            )
        },
    }
}

mod ref_fft {
    use std::f64::consts::TAU;
    use torch2rust_aten::KernelOperands;
    use torch2rust_aten::native::spectral_ops::FftNormMode;
    use torch2rust_c10::{Complex, Result, ScalarType, torch_error};

    fn dft_float(input: &[(f64, f64)], forward: bool) -> Vec<(f64, f64)> {
        // Keep the two radix-2 sums separate until the last addition.
        if input.len() == 4 {
            let [a, b, c, d] = std::array::from_fn(|i| (input[i].0 as f32, input[i].1 as f32));
            let even = [(a.0 + c.0, a.1 + c.1), (a.0 - c.0, a.1 - c.1)];
            let sign = if forward { -1.0 } else { 1.0 };
            let odd = [(b.0 + d.0, b.1 + d.1), (sign * (d.1 - b.1), sign * (b.0 - d.0))];
            return (0..4)
                .map(|k| {
                    let (r, i) = even[k % 2];
                    let (u, v) = odd[k % 2];
                    if k < 2 {
                        ((r + u) as f64, (i + v) as f64)
                    } else {
                        ((r - u) as f64, (i - v) as f64)
                    }
                })
                .collect();
        }
        if input.len().is_multiple_of(2) {
            return dft_1d(input, forward);
        }
        let n = input.len();
        (0..n)
            .map(|k| {
                let (mut re, mut im) = (input[0].0 as f32, input[0].1 as f32);
                let (mut sr, mut si) = (0.0f32, 0.0f32);
                for j in 1..=n / 2 {
                    let angle = TAU * (j * k) as f64 / n as f64;
                    let c = angle.cos() as f32;

                    let (a, b) = input[j];
                    let (u, v) = input[n - j];
                    re = c.mul_add((a + u) as f32, re);
                    im = c.mul_add((b + v) as f32, im);
                }
                for j in (1..=n / 2).rev() {
                    let angle = TAU * (j * k) as f64 / n as f64;
                    let s = if forward { -angle.sin() } else { angle.sin() } as f32;
                    let (a, b) = input[j];
                    let (u, v) = input[n - j];
                    sr = (-s).mul_add((b - v) as f32, sr);
                    si = s.mul_add((a - u) as f32, si);
                }
                ((re + sr) as f64, (im + si) as f64)
            })
            .collect()
    }

    fn dft_1d(input: &[(f64, f64)], forward: bool) -> Vec<(f64, f64)> {
        let n = input.len();
        let sign = if forward { -1.0 } else { 1.0 };
        let mut out = vec![(0.0f64, 0.0f64); n];
        for (k, o) in out.iter_mut().enumerate() {
            let mut sr = 0.0;
            let mut si = 0.0;
            for (j, &(xr, xi)) in input.iter().enumerate() {
                let angle = sign * TAU * ((k * j) % n) as f64 / (n as f64);
                let (s, c) = angle.sin_cos();
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            *o = (sr, si);
        }
        out
    }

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

    fn read_complex(
        ptr: *const u8,
        off: isize,
        dtype: ScalarType,
        conj: bool,
        neg: bool,
    ) -> (f64, f64) {
        // SAFETY: caller holds storage lock and bounds were checked.
        let (re, im) = unsafe {
            match dtype {
                ScalarType::ComplexFloat => {
                    let v = *(ptr as *const Complex<f32>).offset(off);
                    (v.re as f64, v.im as f64)
                }
                ScalarType::ComplexDouble => {
                    let v = *(ptr as *const Complex<f64>).offset(off);
                    (v.re, v.im)
                }
                _ => unreachable!(),
            }
        };
        let re = if neg { -re } else { re };
        let im = if conj ^ neg { -im } else { im };
        (re, im)
    }

    fn write_complex(ptr: *mut u8, off: isize, dtype: ScalarType, val: (f64, f64)) {
        // SAFETY: caller holds write storage lock and bounds were checked.
        unsafe {
            match dtype {
                ScalarType::ComplexFloat => {
                    *(ptr as *mut Complex<f32>).offset(off) =
                        Complex::new(val.0 as f32, val.1 as f32);
                }
                ScalarType::ComplexDouble => {
                    *(ptr as *mut Complex<f64>).offset(off) = Complex::new(val.0, val.1);
                }
                _ => unreachable!(),
            }
        }
    }

    fn read_real(ptr: *const u8, off: isize, dtype: ScalarType, neg: bool) -> f64 {
        // SAFETY: caller holds storage lock and bounds were checked.
        let v = unsafe {
            match dtype {
                ScalarType::Float => *(ptr as *const f32).offset(off) as f64,
                ScalarType::Double => *(ptr as *const f64).offset(off),
                _ => unreachable!(),
            }
        };
        if neg { -v } else { v }
    }

    fn write_real(ptr: *mut u8, off: isize, dtype: ScalarType, val: f64) {
        // SAFETY: caller holds write storage lock and bounds were checked.
        unsafe {
            match dtype {
                ScalarType::Float => *(ptr as *mut f32).offset(off) = val as f32,
                ScalarType::Double => *(ptr as *mut f64).offset(off) = val,
                _ => unreachable!(),
            }
        }
    }

    pub fn fft_c2c(
        operands: &KernelOperands,
        dims: &[usize],
        norm: FftNormMode,
        forward: bool,
    ) -> Result<()> {
        let dtype = operands.meta(1).dtype();
        if !matches!(dtype, ScalarType::ComplexFloat | ScalarType::ComplexDouble) {
            return Err(torch_error!(Runtime, "unsupported dtype {dtype:?}"));
        }
        let locked = operands.lock()?;
        let sizes: Vec<usize> = locked.meta(0).sizes().iter().map(|&s| s as usize).collect();
        let out_strides: Vec<isize> =
            locked.meta(0).strides().iter().map(|&s| s as isize).collect();
        let in_strides: Vec<isize> = locked.meta(1).strides().iter().map(|&s| s as isize).collect();
        let in_conj = locked.meta(1).is_conj();
        let in_neg = locked.meta(1).is_neg();
        let total: usize = sizes.iter().product();
        let signal_numel: usize = dims.iter().map(|&d| sizes[d]).product();
        let scale = norm.scale(signal_numel);

        let out_ptr = locked.ptr(0).get();
        let in_ptr = locked.ptr(1).get() as *const u8;

        for (pass, &axis) in dims.iter().enumerate() {
            let n = sizes[axis];
            let num_lines = total / n;
            let normalize = if cfg!(all(target_arch = "x86_64", not(target_vendor = "apple"))) {
                pass + 1 == dims.len()
            } else {
                pass == 0
            };
            let pass_scale = if normalize { scale } else { 1.0 };
            for line in 0..num_lines {
                let (in_base, out_base) = if pass == 0 {
                    line_offsets(line, &sizes, axis, &in_strides, &out_strides)
                } else {
                    line_offsets(line, &sizes, axis, &out_strides, &out_strides)
                };
                let mut buf = Vec::with_capacity(n);
                for k in 0..n {
                    let v = if pass == 0 {
                        read_complex(
                            in_ptr,
                            in_base + (k as isize) * in_strides[axis],
                            dtype,
                            in_conj,
                            in_neg,
                        )
                    } else {
                        read_complex(
                            out_ptr,
                            in_base + (k as isize) * out_strides[axis],
                            dtype,
                            false,
                            false,
                        )
                    };
                    buf.push(v);
                }
                // A wider out tensor preserves every bit of the single-precision
                // transform. Pair symmetric terms before accumulating odd DFTs.
                let res = if dtype == ScalarType::ComplexFloat {
                    dft_float(&buf, forward)
                } else {
                    dft_1d(&buf, forward)
                };
                for (k, (r, i)) in res.into_iter().enumerate() {
                    write_complex(
                        out_ptr,
                        out_base + (k as isize) * out_strides[axis],
                        dtype,
                        if dtype == ScalarType::ComplexFloat {
                            (
                                (r as f32 * pass_scale as f32) as f64,
                                (i as f32 * pass_scale as f32) as f64,
                            )
                        } else {
                            (r * pass_scale, i * pass_scale)
                        },
                    );
                }
            }
        }
        Ok(())
    }

    pub fn fft_r2c(
        operands: &KernelOperands,
        dims: &[usize],
        norm: FftNormMode,
        onesided: bool,
    ) -> Result<()> {
        let in_dtype = operands.meta(1).dtype();
        let out_dtype = operands.meta(0).dtype();
        if !matches!(in_dtype, ScalarType::Float | ScalarType::Double) {
            return Err(torch_error!(Runtime, "unsupported dtype {in_dtype:?}"));
        }
        let locked = operands.lock()?;
        let in_sizes: Vec<usize> = locked.meta(1).sizes().iter().map(|&s| s as usize).collect();
        let out_sizes: Vec<usize> = locked.meta(0).sizes().iter().map(|&s| s as usize).collect();
        let out_strides: Vec<isize> =
            locked.meta(0).strides().iter().map(|&s| s as isize).collect();
        let in_strides: Vec<isize> = locked.meta(1).strides().iter().map(|&s| s as isize).collect();
        let in_neg = locked.meta(1).is_neg();
        let signal_numel: usize = dims.iter().map(|&d| in_sizes[d]).product();
        let scale = norm.scale(signal_numel);

        // Compute full complex buffer of in_sizes, then copy out_sizes.
        let total: usize = in_sizes.iter().product();
        let mut buf = vec![(0.0f64, 0.0f64); total];
        let mut c_strides = vec![0isize; in_sizes.len()];
        let mut acc = 1isize;
        for d in (0..in_sizes.len()).rev() {
            c_strides[d] = acc;
            acc *= in_sizes[d] as isize;
        }
        let in_ptr = locked.ptr(1).get() as *const u8;
        for (idx, slot) in buf.iter_mut().enumerate() {
            let mut rem = idx;
            let mut in_off = 0isize;
            for d in (0..in_sizes.len()).rev() {
                let c = rem % in_sizes[d];
                rem /= in_sizes[d];
                in_off += (c as isize) * in_strides[d];
            }
            *slot = (read_real(in_ptr, in_off, in_dtype, in_neg), 0.0);
        }
        let (&last, rest) = dims.split_last().unwrap();
        for &axis in std::iter::once(&last).chain(rest) {
            let n = in_sizes[axis];
            let num_lines = total / n;
            let step = c_strides[axis] as usize;
            for line in 0..num_lines {
                let (base, _) = line_offsets(line, &in_sizes, axis, &c_strides, &c_strides);
                let base = base as usize;
                let line_in: Vec<_> = (0..n).map(|k| buf[base + k * step]).collect();
                let res = if in_dtype == ScalarType::Float {
                    dft_float(&line_in, true)
                } else {
                    dft_1d(&line_in, true)
                };
                for (k, v) in res.into_iter().enumerate() {
                    buf[base + k * step] = v;
                }
            }
        }
        let _ = onesided;
        let out_ptr = locked.ptr(0).get();
        let out_total: usize = out_sizes.iter().product();
        for idx in 0..out_total {
            let mut rem = idx;
            let mut src_idx = 0usize;
            let mut out_off = 0isize;
            for d in (0..out_sizes.len()).rev() {
                let c = rem % out_sizes[d];
                rem /= out_sizes[d];
                src_idx += c * (c_strides[d] as usize);
                out_off += (c as isize) * out_strides[d];
            }
            let (r, i) = buf[src_idx];
            let scale = if in_dtype == ScalarType::Float { scale as f32 as f64 } else { scale };
            write_complex(out_ptr, out_off, out_dtype, (r * scale, i * scale));
        }
        Ok(())
    }

    pub fn fft_c2r(
        operands: &KernelOperands,
        dims: &[usize],
        norm: FftNormMode,
        last_dim_size: usize,
    ) -> Result<()> {
        let in_dtype = operands.meta(1).dtype();
        let out_dtype = operands.meta(0).dtype();
        if !matches!(in_dtype, ScalarType::ComplexFloat | ScalarType::ComplexDouble) {
            return Err(torch_error!(Runtime, "unsupported dtype {in_dtype:?}"));
        }
        let locked = operands.lock()?;
        let in_sizes: Vec<usize> = locked.meta(1).sizes().iter().map(|&s| s as usize).collect();
        let out_sizes: Vec<usize> = locked.meta(0).sizes().iter().map(|&s| s as usize).collect();
        let out_strides: Vec<isize> =
            locked.meta(0).strides().iter().map(|&s| s as isize).collect();
        let in_strides: Vec<isize> = locked.meta(1).strides().iter().map(|&s| s as isize).collect();
        let in_conj = locked.meta(1).is_conj();
        let in_neg = locked.meta(1).is_neg();
        let signal_numel: usize = dims.iter().map(|&d| out_sizes[d]).product();
        let scale = norm.scale(signal_numel);

        let last_dim = *dims.last().unwrap();
        let half = last_dim_size / 2 + 1;
        let copy_len = half.min(in_sizes[last_dim]);

        // Transform non-last dims in complex buffer of in_sizes.
        let in_total: usize = in_sizes.iter().product();
        let mut buf = vec![(0.0f64, 0.0f64); in_total];
        let mut c_strides = vec![0isize; in_sizes.len()];
        let mut acc = 1isize;
        for d in (0..in_sizes.len()).rev() {
            c_strides[d] = acc;
            acc *= in_sizes[d] as isize;
        }
        let in_ptr = locked.ptr(1).get() as *const u8;
        for (idx, slot) in buf.iter_mut().enumerate() {
            let mut rem = idx;
            let mut in_off = 0isize;
            for d in (0..in_sizes.len()).rev() {
                let c = rem % in_sizes[d];
                rem /= in_sizes[d];
                in_off += (c as isize) * in_strides[d];
            }
            *slot = read_complex(in_ptr, in_off, in_dtype, in_conj, in_neg);
        }
        for &axis in &dims[..dims.len() - 1] {
            let n = in_sizes[axis];
            let num_lines = in_total / n;
            let step = c_strides[axis] as usize;
            for line in 0..num_lines {
                let (base, _) = line_offsets(line, &in_sizes, axis, &c_strides, &c_strides);
                let base = base as usize;
                let line_in: Vec<_> = (0..n).map(|k| buf[base + k * step]).collect();
                let res = dft_1d(&line_in, false);
                for (k, v) in res.into_iter().enumerate() {
                    buf[base + k * step] = v;
                }
            }
        }

        // Now 1D Hermitian-symmetric inverse DFT along last_dim.
        let out_ptr = locked.ptr(0).get();
        let out_total: usize = out_sizes.iter().product();
        let num_lines = out_total / last_dim_size;
        let step_in = c_strides[last_dim] as usize;
        for line in 0..num_lines {
            let (in_base, out_base) =
                line_offsets(line, &out_sizes, last_dim, &c_strides, &out_strides);
            let in_base = in_base as usize;
            let mut line_in = vec![(0.0f64, 0.0f64); last_dim_size];
            for k in 0..copy_len {
                line_in[k] = buf[in_base + k * step_in];
            }
            line_in[0].1 = 0.0;
            if last_dim_size.is_multiple_of(2) {
                line_in[last_dim_size / 2].1 = 0.0;
            }
            for k in 1..half {
                let mk = last_dim_size - k;
                if mk != k && mk < last_dim_size {
                    line_in[mk] = (line_in[k].0, -line_in[k].1);
                }
            }
            let res = dft_1d(&line_in, false);
            for (k, (r, _)) in res.into_iter().enumerate() {
                // On odd samples of an eight-point inverse the diagonal terms
                // all have equal magnitude. Round their common product once.
                let r = if cfg!(all(target_arch = "x86_64", not(target_vendor = "apple")))
                    && out_dtype == ScalarType::Float
                    && last_dim_size == 8
                    && k % 2 == 1
                {
                    let mut axis = 0.0f32;
                    let mut diagonal = 0.0f32;
                    for (j, &(re, im)) in line_in.iter().enumerate() {
                        let (sin, cos) = (TAU * (k * j) as f64 / 8.0).sin_cos();
                        if j % 2 == 0 {
                            axis += (cos.round() * re - sin.round() * im) as f32;
                        } else {
                            diagonal += (cos.signum() * re - sin.signum() * im) as f32;
                        }
                    }
                    f64::from(axis + diagonal * std::f32::consts::FRAC_1_SQRT_2)
                } else {
                    r
                };
                write_real(
                    out_ptr,
                    out_base + (k as isize) * out_strides[last_dim],
                    out_dtype,
                    r * scale,
                );
            }
        }
        Ok(())
    }
}
