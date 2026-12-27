// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/FastFourierTransform.mm

//! Stockham radix-two passes and Bluestein convolution. Intermediate tensors
//! are dense complex values in the computation type. The axis stays in its
//! original position so that a batch can include both outer and inner axes.

use super::dims::offset_of;
use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, number, numbers};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::spectral_ops::FftNormMode;
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, Result, ScalarType, TensorMeta, torch_check};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Convert {
    src: Elem,
    dst: Elem,
    rank: usize,
    complex_in: bool,
    complex_out: bool,
    neg: bool,
    conj: bool,
    mirror: bool,
}

// Gather from strided storage, optionally extending a Hermitian half-spectrum.
// The last index of the even case and DC have no imaginary component.
#[cube(launch_unchecked)]
fn convert<E: Numeric, D: Numeric, F: Float>(
    input: &[E],
    out: &mut [D],
    count: u32,
    n: u32,
    inner: u32,
    sizes: Sequence<u32>,
    strides: Sequence<u32>,
    scale: InputScalar,
    #[comptime] complex_in: bool,
    #[comptime] complex_out: bool,
    #[comptime] neg: bool,
    #[comptime] conj: bool,
    #[comptime] mirror: bool,
    #[define(E)] _e: ElemType,
    #[define(D)] _d: ElemType,
    #[define(F)] _f: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let k = (i / inner) % n;
        let mut index = i;
        if mirror && k > n / 2 {
            index = i - (k - (n - k)) * inner;
        }
        let src = offset_of(index, &sizes, &strides) as usize;
        let mut re = F::cast_from(input[if complex_in { 2 * src } else { src }]);
        let mut im = F::from_int(0);
        if complex_in {
            im = F::cast_from(input[2 * src + 1]);
            if conj {
                im = -im;
            }
            if mirror {
                if k > n / 2 {
                    im = -im;
                }
                if k == 0 || k == n - k {
                    im = F::from_int(0);
                }
            }
        }
        if neg {
            re = -re;
            im = -im;
        }
        let factor = scale.get::<F>();
        let j = i as usize;
        if complex_out {
            out[2 * j] = D::cast_from(re * factor);
            out[2 * j + 1] = D::cast_from(im * factor);
        } else {
            out[j] = D::cast_from(re * factor);
        }
    }
}

impl Kernel for Convert {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let f = self.src.opmath().ty();
        Box::new(convert::Convert::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            (),
            (),
            (),
            numbers(self.rank),
            numbers(self.rank),
            number(f),
            self.complex_in,
            self.complex_out,
            self.neg,
            self.conj,
            self.mirror,
            self.src.ty(),
            self.dst.ty(),
            f,
        ))
    }
}

fn check_size(meta: &TensorMeta) -> Result<()> {
    torch_check!(
        meta.numel() > 0 && meta.numel() <= i64::from(i32::MAX),
        "FFT exceeds GPU indexing range"
    );
    Ok(())
}

fn convert_tensor(
    src: &TensorMeta,
    dst: &TensorMeta,
    mirror: Option<usize>,
    scale: f64,
) -> Result<()> {
    check_size(src)?;
    check_size(dst)?;
    let operands =
        KernelOperands::from_metas([(src.clone(), Access::Read), (dst.clone(), Access::Write)]);
    let locked = operands.lock()?;
    let kernel = Convert {
        src: Elem::stored(src.dtype().to_real_value_type(), "FFT")?,
        dst: Elem::stored(dst.dtype().to_real_value_type(), "FFT")?,
        rank: dst.sizes().len(),
        complex_in: src.dtype().is_complex_type(),
        complex_out: dst.dtype().is_complex_type(),
        neg: src.is_neg(),
        conj: src.is_conj(),
        mirror: mirror.is_some(),
    };
    let (n, inner) =
        mirror.map_or((1, 1), |d| (dst.sizes()[d], dst.sizes()[d + 1..].iter().product()));
    let count = dst.numel() as u32;
    let mut extent = 0i64;
    for (d, (&size, &stride)) in src.sizes().iter().zip(src.strides()).enumerate() {
        let required = if Some(d) == mirror { n / 2 + 1 } else { dst.sizes()[d] };
        torch_check!(size >= required && stride >= 0, "invalid GPU FFT layout");
        extent += (size - 1) * stride;
    }
    torch_check!(extent < i64::from(i32::MAX), "FFT stride exceeds GPU indexing range");
    let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(locked.guard().data_ptr(src.storage()?)?, locked.ptr(0).get().addr(), u32::MAX)
        .write(locked.guard().data_ptr(dst.storage()?)?, locked.ptr(1).get().addr(), u32::MAX)
        .u32(count)
        .u32(n as u32)
        .u32(inner as u32)
        .dims(&dst.sizes().iter().rev().copied().collect::<Vec<_>>())
        .dims(&src.strides().iter().rev().copied().collect::<Vec<_>>());
    queue(src.device())?.push(if kernel.src == Elem::F64 {
        cmd.f64(scale)
    } else {
        cmd.f32(scale as f32)
    })
}

// k^2 modulo 2n. Avoid both integer overflow and large floating-point angles.
#[cube]
fn square_mod(k: u32, modulus: u32) -> u32 {
    let mut a = k;
    let mut b = k;
    let mut r = 0u32;
    while b > 0 {
        if b % 2 == 1 {
            r = (r + a) % modulus;
        }
        a = (a + a) % modulus;
        b /= 2;
    }
    r
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Pass {
    Five,
    Butterfly,
    Pad,
    Chirp,
    Product,
    Crop,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Transform {
    elem: Elem,
    pass: Pass,
}

#[cube]
fn rotate<F: Float>(re: F, im: F, k: u32, n: u32, sign: F) -> (F, F) {
    // Reduce to the first quadrant before converting the phase to float.
    let quadrant = (k * 4) / n;
    let phase = (k * 4) % n;
    let t = F::cast_from(phase) * F::cast_from(core::f64::consts::FRAC_PI_2) / F::cast_from(n);
    let c = t.cos();
    let s = t.sin();
    let mut wr = c;
    let mut wi = s;
    if quadrant == 1 {
        wr = -s;
        wi = c;
    }
    if quadrant == 2 {
        wr = -c;
        wi = -s;
    }
    if quadrant == 3 {
        wr = s;
        wi = -c;
    }
    wi *= sign;
    (re * wr - im * wi, re * wi + im * wr)
}

// Symmetric five-point butterfly. The two sums share their cosine
// coefficients and the differences rotate by +/- i. Avoid the extra
// rounding of a padded sixteen-point convolution for this small radix.
#[cube]
fn five<F: Float>(input: &[F], i: u32, inner: u32, direction: F) -> (F, F) {
    let k = i / inner % 5;
    let a = (2 * (i - k * inner)) as usize;
    let step = (2 * inner) as usize;
    let b = a + step;
    let c = b + step;
    let d = c + step;
    let e = d + step;
    let br = input[b] + input[e];
    let bi = input[b + 1] + input[e + 1];
    let cr = input[c] + input[d];
    let ci = input[c + 1] + input[d + 1];
    let mut re = input[a] + br + cr;
    let mut im = input[a + 1] + bi + ci;
    if k != 0 {
        // cos and sin of 2 pi/5 and 4 pi/5.
        let c1 = F::cast_from(0.30901699437494745_f64);
        let c2 = F::cast_from(-0.8090169943749473_f64);
        let s1 = F::cast_from(0.9510565162951535_f64);
        let s2 = F::cast_from(0.5877852522924731_f64);
        let second = k == 2 || k == 3;
        let sign = select(k > 2, -direction, direction);
        let u = select(second, c2, c1);
        let v = select(second, c1, c2);
        let w = sign * select(second, s2, s1);
        let t = sign * select(second, -s1, s2);
        let real = fma(v, cr, fma(u, br, input[a]));
        let imag = fma(v, ci, fma(u, bi, input[a + 1]));
        re = real - fma(t, input[c + 1] - input[d + 1], w * (input[b + 1] - input[e + 1]));
        im = imag + fma(t, input[c] - input[d], w * (input[b] - input[e]));
    }
    (re, im)
}

#[cube(launch_unchecked)]
fn transform<F: Float>(
    input: &[F],
    other: &[F],
    out: &mut [F],
    count: u32,
    n: u32,
    inner: u32,
    m: u32,
    span: u32,
    sign: InputScalar,
    #[comptime] pass: Pass,
    #[define(F)] _f: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let j = i as usize;
        let direction = sign.get::<F>();
        let mut re = F::from_int(0);
        let mut im = F::from_int(0);
        if comptime![pass == Pass::Five] {
            let (r, s) = five::<F>(input, i, inner, direction);
            re = r;
            im = s;
        } else if comptime![pass == Pass::Butterfly] {
            let k = i / inner % n;
            let group = span + span;
            let a = (i - k * inner + (k / group * span + k % span) * inner) as usize;
            let b = a + (n / 2 * inner) as usize;
            let (r, s) = rotate::<F>(input[2 * b], input[2 * b + 1], k % group, group, direction);
            re = input[2 * a] + r;
            im = input[2 * a + 1] + s;
        } else if comptime![pass == Pass::Chirp] {
            let k = min(i, m - i);
            if k < n {
                let (r, s) = rotate::<F>(
                    F::from_int(1),
                    F::from_int(0),
                    square_mod(k, 2 * n),
                    2 * n,
                    -direction,
                );
                re = r;
                im = s;
            }
        } else if comptime![pass == Pass::Product] {
            let k = (i / inner % m) as usize;
            let a = input[2 * j];
            let b = input[2 * j + 1];
            let c = other[2 * k];
            let d = other[2 * k + 1];
            re = (a * c - b * d) / F::cast_from(m);
            im = (a * d + b * c) / F::cast_from(m);
        } else {
            let from = if comptime![pass == Pass::Pad] { n } else { m };
            let to = if comptime![pass == Pass::Pad] { m } else { n };
            let k = i / inner % to;
            if k < n {
                let src = ((i / inner / to * from + k) * inner + i % inner) as usize;
                let (r, s) = rotate::<F>(
                    input[2 * src],
                    input[2 * src + 1],
                    square_mod(k, 2 * n),
                    2 * n,
                    direction,
                );
                re = r;
                im = s;
            }
        }
        out[2 * j] = re;
        out[2 * j + 1] = im;
    }
}

impl Kernel for Transform {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(transform::Transform::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            (),
            number(self.elem.ty()),
            self.pass,
            self.elem.ty(),
        ))
    }
}

struct Axis {
    n: u32,
    inner: u32,
    m: u32,
}

impl Axis {
    fn run(
        &self,
        pass: Pass,
        x: &Tensor,
        y: Option<&Tensor>,
        out: &Tensor,
        span: u32,
        forward: bool,
    ) -> Result<()> {
        let args = KernelOperands::new([
            (x, Access::Read),
            (y.unwrap_or(x), Access::Read),
            (out, Access::Write),
        ]);
        let locked = args.lock()?;
        let elem = Elem::stored(x.dtype().to_real_value_type(), "FFT")?;
        let kernel = Transform { elem, pass };
        let count = out.numel() as u32;
        let mut cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1]);
        for i in 0..3 {
            let meta = args.meta(i);
            check_size(meta)?;
            let ptr = locked.guard().data_ptr(meta.storage()?)?;
            let len = 2 * meta.numel() as u32;
            cmd = if i == 2 { cmd.write(ptr, 0, len) } else { cmd.read(ptr, 0, len) };
        }
        let sign = if forward { -1.0 } else { 1.0 };
        cmd = cmd.u32(count).u32(self.n).u32(self.inner).u32(self.m).u32(span);
        queue(x.device())?.push(if elem == Elem::F64 {
            cmd.f64(sign)
        } else {
            cmd.f32(sign as f32)
        })
    }

    fn radix_two(&self, mut x: Tensor, forward: bool) -> Result<Tensor> {
        let mut span = 1;
        while span < self.n {
            let out = empty(&x.meta(), &x.sizes())?;
            self.run(Pass::Butterfly, &x, None, &out, span, forward)?;
            x = out;
            span *= 2;
        }
        Ok(x)
    }
}

fn empty(like: &TensorMeta, sizes: &[i64]) -> Result<Tensor> {
    let dtype = if like.dtype().to_real_value_type() == ScalarType::Double {
        ScalarType::ComplexDouble
    } else {
        ScalarType::ComplexFloat
    };
    torch_check!(
        sizes.iter().try_fold(1i32, |v, &s| v.checked_mul(i32::try_from(s).ok()?)).is_some(),
        "FFT workspace exceeds GPU indexing range"
    );
    ops::empty::call(sizes, Some(dtype), None, Some(like.device()), None, None)
}

fn axis_fft(x: Tensor, d: usize, forward: bool) -> Result<Tensor> {
    let mut sizes = x.sizes();
    let n = sizes[d] as u32;
    let inner = sizes[d + 1..].iter().product::<i64>() as u32;
    torch_check!(n <= 1 << 30, "FFT axis exceeds GPU indexing range");
    if n == 5 {
        let out = empty(&x.meta(), &sizes)?;
        Axis { n, inner, m: n }.run(Pass::Five, &x, None, &out, 1, forward)?;
        return Ok(out);
    }
    if n.is_power_of_two() {
        return Axis { n, inner, m: n }.radix_two(x, forward);
    }
    let m = (2 * n - 1).next_power_of_two();
    torch_check!(m <= 1 << 30, "FFT convolution exceeds GPU indexing range");
    let axis = Axis { n, inner, m };
    let convolution = Axis { n: m, inner, m };
    let chirp = empty(&x.meta(), &[i64::from(m)])?;
    axis.run(Pass::Chirp, &x, None, &chirp, 1, forward)?;
    let filter = Axis { n: m, inner: 1, m }.radix_two(chirp, true)?;
    sizes[d] = i64::from(m);
    let padded = empty(&x.meta(), &sizes)?;
    axis.run(Pass::Pad, &x, None, &padded, 1, forward)?;
    let spectrum = convolution.radix_two(padded, true)?;
    let product = empty(&x.meta(), &sizes)?;
    axis.run(Pass::Product, &spectrum, Some(&filter), &product, 1, forward)?;
    let convolved = convolution.radix_two(product, false)?;
    axis.run(Pass::Crop, &convolved, None, &x, 1, forward)?;
    Ok(x)
}

fn fft(args: &KernelOperands, dims: &[usize], norm: FftNormMode, forward: bool) -> Result<()> {
    let src = args.meta(1);
    let dst = args.meta(0);
    let real_out = !dst.dtype().is_complex_type();
    let sizes = if real_out { dst.sizes() } else { src.sizes() };
    let mut x = empty(src, src.sizes())?;
    convert_tensor(src, &x.meta(), None, 1.0)?;
    // For real input the last axis is the real transform. Complete it
    // before the complex passes, including for a two-sided spectrum.
    let mut axes = dims.to_vec();
    if !src.dtype().is_complex_type() && !axes.is_empty() {
        axes.rotate_right(1);
    }
    for (i, &d) in axes.iter().enumerate() {
        if real_out && i + 1 == dims.len() {
            let full = empty(src, sizes)?;
            convert_tensor(&x.meta(), &full.meta(), Some(d), 1.0)?;
            x = full;
        }
        x = axis_fft(x, d, forward)?;
    }
    let count = dims.iter().map(|&d| sizes[d] as usize).product();
    convert_tensor(&x.meta(), dst, None, norm.scale(count))
}

pub(super) fn fft_c2c_kernel(
    a: &KernelOperands,
    d: &[usize],
    norm: FftNormMode,
    forward: bool,
) -> Result<()> {
    fft(a, d, norm, forward)
}
pub(super) fn fft_r2c_kernel(
    a: &KernelOperands,
    d: &[usize],
    norm: FftNormMode,
    _onesided: bool,
) -> Result<()> {
    fft(a, d, norm, true)
}
pub(super) fn fft_c2r_kernel(
    a: &KernelOperands,
    d: &[usize],
    norm: FftNormMode,
    _last: usize,
) -> Result<()> {
    fft(a, d, norm, false)
}
