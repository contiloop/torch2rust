// SPDX-License-Identifier: BSD-3-Clause
// Replaced aten/src/ATen/native/mkl/SpectralOps.cpp (pure Rust FFT engine).

//! Fast Fourier Transform engine for the CPU.
//!
//! Pure-Rust implementation from published algorithms:
//! - Cooley, J. W. and Tukey, J. W. (1965), "An algorithm for the machine calculation of complex
//!   Fourier series", *Mathematics of Computation* 19(90): 297–301.
//! - Swarztrauber, P. N. (1982), "Vectorizing the FFTs", in *Parallel Computations*, ed.
//!   G. Rodrigue, Academic Press, pp. 51–83 (Stockham auto-sort formulation).
//! - Singleton, R. C. (1969), "An algorithm for computing the mixed radix fast Fourier transform",
//!   *IEEE Transactions on Audio and Electroacoustics* 17(2): 93–103 (symmetric prime-radix
//!   butterflies for radices 3, 5, 7, 11, 13).
//! - Bluestein, L. I. (1970), "A linear filtering approach to the computation of discrete Fourier
//!   transform", *IEEE Transactions on Audio and Electroacoustics* 18(4): 451–455.
//! - Schatzman, J. C. (1996), "Accuracy of the discrete Fourier transform and the fast Fourier
//!   transform", *SIAM Journal on Scientific Computing* 17(5): 1150–1166 (octant symmetry for
//!   trigonometric twiddle factors in `f64`).
//! - Sorensen, H. V., Jones, D. L., Heideman, M. T., and Burrus, C. S. (1987), "Real-valued fast
//!   Fourier transform algorithms", *IEEE Transactions on Acoustics, Speech, and Signal Processing*
//!   35(6): 849–863 (even-length real-to-complex and complex-to-real packing).

use crate::native::cpu::vec::{Isa, Kernel, Vectorized, with_isa};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::{Arc, LazyLock, Mutex};

pub(super) const X86_FFT: bool = cfg!(all(target_arch = "x86_64", not(target_vendor = "apple")));

/// Computes `(cos(theta), sin(theta))` in `f64` for `theta = sign * 2*pi*k / n`, where
/// `sign = -1` when `forward` is true and `+1` otherwise.
///
/// Reduces `k mod n` into the first octant `[0, pi/4]` using exact integer arithmetic so that
/// twiddle accuracy stays within 0.5 ULP and FFT rounding error grows only as `O(log n)`.
#[inline]
pub(crate) fn twiddle_octant(k: usize, n: usize, forward: bool) -> (f64, f64) {
    debug_assert!(n > 0);
    let k = k % n;
    let (cos, sin) = cos_sin_octant_pos(k as u128, n as u128);
    if forward { (cos, -sin) } else { (cos, sin) }
}

#[inline]
fn cos_sin_octant_pos(k: u128, n: u128) -> (f64, f64) {
    if k == 0 {
        return (1.0, 0.0);
    }
    let k2 = k * 2;
    if k2 == n {
        return (-1.0, 0.0);
    }
    let k4 = k * 4;
    if k4 == n {
        return (0.0, 1.0);
    }
    if k4 == 3 * n {
        return (0.0, -1.0);
    }
    // Fold into [0, pi] by mirroring across pi (sin flips sign).
    if k2 > n {
        let (c, s) = cos_sin_half(n - k, n);
        return (c, -s);
    }
    cos_sin_half(k, n)
}

#[inline]
fn cos_sin_half(k: u128, n: u128) -> (f64, f64) {
    // 0 < 2*k < n (so angle is strictly in (0, pi)).
    let k4 = k * 4;
    if k4 == n {
        return (0.0, 1.0);
    }
    if k4 > n {
        // Angle in (pi/2, pi): mirror across pi/2 (cos flips sign).
        let (c, s) = cos_sin_quadrant(n - k * 2, n * 2);
        return (-c, s);
    }
    cos_sin_quadrant(k, n)
}

#[inline]
fn cos_sin_quadrant(k: u128, n: u128) -> (f64, f64) {
    // 0 < 4*k < n (so angle is strictly in (0, pi/2)).
    let k8 = k * 8;
    if k8 <= n {
        let phi = TAU * (k as f64) / (n as f64);
        (phi.cos(), phi.sin())
    } else {
        // Angle in (pi/4, pi/2): phi = pi/2 - angle = 2*pi*(n - 4*k) / (4*n) in (0, pi/4).
        let phi = TAU * ((n - k * 4) as f64) / ((4 * n) as f64);
        (phi.sin(), phi.cos())
    }
}

/// Trait unifying `f32` and `f64` for the CPU FFT engine.
pub(crate) trait FftFloat: Copy + Default + Send + Sync + 'static {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn zero() -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn fused(self, x: Self, add: Self) -> Self;
    fn neg(self) -> Self;
    fn run_stage(
        stage: &Stage<Self>,
        forward: bool,
        src_re: &[Self],
        src_im: &[Self],
        dst_re: &mut [Self],
        dst_im: &mut [Self],
    );
}

impl FftFloat for f32 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn fused(self, x: Self, add: Self) -> Self {
        self.mul_add(x, add)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn run_stage(
        stage: &Stage<Self>,
        forward: bool,
        src_re: &[Self],
        src_im: &[Self],
        dst_re: &mut [Self],
        dst_im: &mut [Self],
    ) {
        with_isa(StageKernelF32 { stage, forward, src_re, src_im, dst_re, dst_im });
    }
}

impl FftFloat for f64 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn fused(self, x: Self, add: Self) -> Self {
        self.mul_add(x, add)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn run_stage(
        stage: &Stage<Self>,
        forward: bool,
        src_re: &[Self],
        src_im: &[Self],
        dst_re: &mut [Self],
        dst_im: &mut [Self],
    ) {
        with_isa(StageKernelF64 { stage, forward, src_re, src_im, dst_re, dst_im });
    }
}

/// One Stockham auto-sort stage for radix `r` in `{2, 3, 4, 5, 7, 11, 13}`.
pub(crate) struct Stage<T> {
    radix: usize,
    l1: usize,
    l2: usize,
    /// Precomputed twiddle factors laid out as `tw[p - 1][k]` for `p in 1..radix`, `k in 0..l1`.
    tw_re: Vec<T>,
    tw_im: Vec<T>,
}

/// Precomputed mixed-radix Stockham plan for a 13-smooth length `n`.
pub(crate) struct MixedRadixPlan<T> {
    n: usize,
    forward: bool,
    stages: Vec<Stage<T>>,
}

/// Precomputed Bluestein plan for an arbitrary length `n`.
/// Runs internal chirp and convolution in `f64` so that `f32` prime-length transforms maintain
/// near-ULP accuracy even for unnormalized large primes.
pub(crate) struct BluesteinPlan {
    n: usize,
    m: usize,
    chirp_re: Vec<f64>,
    chirp_im: Vec<f64>,
    b_fft_re: Vec<f64>,
    b_fft_im: Vec<f64>,
    fwd_m: MixedRadixPlan<f64>,
    inv_m: MixedRadixPlan<f64>,
}

/// A 1D complex-to-complex FFT plan for length `n` and direction `forward`.
pub(crate) enum Plan<T> {
    Trivial,
    MixedRadix(MixedRadixPlan<T>),
    Bluestein(BluesteinPlan),
}

/// Precomputed twiddle factors for even-length real-to-complex / complex-to-real unpacking.
pub(crate) struct RealPlan<T> {
    n: usize,
    half_plan: Arc<Plan<T>>,
    /// For `k in 0..n/2`: `exp(sign * i * 2*pi*k / n)` (`forward=true` for r2c, `false` for c2r).
    tw_re: Vec<T>,
    tw_im: Vec<T>,
}

/// Reusable thread-local scratch buffers for 1D FFT execution.
#[derive(Default)]
pub(crate) struct Scratch<T> {
    pub re_a: Vec<T>,
    pub im_a: Vec<T>,
    pub re_b: Vec<T>,
    pub im_b: Vec<T>,
    pub blue_re_a: Vec<f64>,
    pub blue_im_a: Vec<f64>,
    pub blue_re_b: Vec<f64>,
    pub blue_im_b: Vec<f64>,
}

impl<T: FftFloat> Scratch<T> {
    fn ensure_main(&mut self, n: usize) {
        if self.re_a.len() < n {
            self.re_a.resize(n, T::zero());
            self.im_a.resize(n, T::zero());
        }
        if self.re_b.len() < n {
            self.re_b.resize(n, T::zero());
            self.im_b.resize(n, T::zero());
        }
    }

    fn ensure_bluestein(&mut self, m: usize) {
        if self.blue_re_a.len() < m {
            self.blue_re_a.resize(m, 0.0);
            self.blue_im_a.resize(m, 0.0);
        }
        if self.blue_re_b.len() < m {
            self.blue_re_b.resize(m, 0.0);
            self.blue_im_b.resize(m, 0.0);
        }
    }
}

/// Factors `n` into radices from `{4, 2, 3, 5, 7, 11, 13}`. Returns `None` if `n` has a prime
/// factor larger than 13.
fn factor_13_smooth(mut n: usize) -> Option<Vec<usize>> {
    let mut factors = Vec::new();
    while n.is_multiple_of(4) {
        factors.push(4);
        n /= 4;
    }
    // On x86 finish a 3 x 2 transform by combining the even and odd
    // three-point spectra. This keeps the first stage free of twiddles.
    let radices = if X86_FFT { [3, 2, 5, 7, 11, 13] } else { [2, 3, 5, 7, 11, 13] };
    for r in radices {
        while n.is_multiple_of(r) {
            factors.push(r);
            n /= r;
        }
    }
    if n == 1 { Some(factors) } else { None }
}

impl<T: FftFloat> MixedRadixPlan<T> {
    fn new(n: usize, factors: &[usize], forward: bool) -> Self {
        let mut stages = Vec::with_capacity(factors.len());
        let mut l1 = 1usize;
        for &radix in factors {
            let l2 = n / (radix * l1);
            let mut tw_re = Vec::new();
            let mut tw_im = Vec::new();
            if l1 > 1 {
                let m = radix * l1;
                tw_re.reserve((radix - 1) * l1);
                tw_im.reserve((radix - 1) * l1);
                for p in 1..radix {
                    for k in 0..l1 {
                        let (c, s) = twiddle_octant(p * k, m, forward);
                        tw_re.push(T::from_f64(c));
                        tw_im.push(T::from_f64(s));
                    }
                }
            }
            stages.push(Stage { radix, l1, l2, tw_re, tw_im });
            l1 *= radix;
        }
        Self { n, forward, stages }
    }

    /// Executes the mixed-radix FFT on `re_a/im_a[..n]` using `re_b/im_b[..n]` as ping-pong buffer.
    /// Returns `true` if the final output resides in `(re_a, im_a)`, `false` if in `(re_b, im_b)`.
    fn execute(&self, re_a: &mut [T], im_a: &mut [T], re_b: &mut [T], im_b: &mut [T]) -> bool {
        let n = self.n;
        let mut in_a = true;
        for stage in &self.stages {
            if in_a {
                T::run_stage(
                    stage,
                    self.forward,
                    &re_a[..n],
                    &im_a[..n],
                    &mut re_b[..n],
                    &mut im_b[..n],
                );
            } else {
                T::run_stage(
                    stage,
                    self.forward,
                    &re_b[..n],
                    &im_b[..n],
                    &mut re_a[..n],
                    &mut im_a[..n],
                );
            }
            in_a = !in_a;
        }
        in_a
    }
}

impl BluesteinPlan {
    fn new(n: usize, forward: bool) -> Self {
        let m = (2 * n - 1).next_power_of_two();
        let factors_m = factor_13_smooth(m).expect("power of two is 13-smooth");
        let fwd_m = MixedRadixPlan::<f64>::new(m, &factors_m, true);
        let inv_m = MixedRadixPlan::<f64>::new(m, &factors_m, false);

        let mut chirp_re = Vec::with_capacity(n);
        let mut chirp_im = Vec::with_capacity(n);
        let two_n = 2 * n as u128;
        for k in 0..n {
            let rem = ((k as u128 * k as u128) % two_n) as usize;
            let (c, s) = twiddle_octant(rem, 2 * n, forward);
            chirp_re.push(c);
            chirp_im.push(s);
        }

        let mut b_re = vec![0.0f64; m];
        let mut b_im = vec![0.0f64; m];
        b_re[0] = chirp_re[0];
        b_im[0] = -chirp_im[0];
        for k in 1..n {
            let cr = chirp_re[k];
            let ci = -chirp_im[k];
            b_re[k] = cr;
            b_im[k] = ci;
            b_re[m - k] = cr;
            b_im[m - k] = ci;
        }

        let mut tmp_re = vec![0.0f64; m];
        let mut tmp_im = vec![0.0f64; m];
        let in_a = fwd_m.execute(&mut b_re, &mut b_im, &mut tmp_re, &mut tmp_im);
        let (bf_re, bf_im) = if in_a { (&b_re, &b_im) } else { (&tmp_re, &tmp_im) };

        let inv_m_scale = 1.0 / (m as f64);
        let b_fft_re = bf_re.iter().map(|&v| v * inv_m_scale).collect();
        let b_fft_im = bf_im.iter().map(|&v| v * inv_m_scale).collect();

        Self { n, m, chirp_re, chirp_im, b_fft_re, b_fft_im, fwd_m, inv_m }
    }

    fn execute<T: FftFloat>(&self, scratch: &mut Scratch<T>) {
        let n = self.n;
        let m = self.m;
        scratch.ensure_bluestein(m);

        for k in 0..n {
            let xr = scratch.re_a[k].to_f64();
            let xi = scratch.im_a[k].to_f64();
            let wr = self.chirp_re[k];
            let wi = self.chirp_im[k];
            scratch.blue_re_a[k] = xr * wr - xi * wi;
            scratch.blue_im_a[k] = xr * wi + xi * wr;
        }
        scratch.blue_re_a[n..m].fill(0.0);
        scratch.blue_im_a[n..m].fill(0.0);

        let in_a = self.fwd_m.execute(
            &mut scratch.blue_re_a,
            &mut scratch.blue_im_a,
            &mut scratch.blue_re_b,
            &mut scratch.blue_im_b,
        );
        if !in_a {
            scratch.blue_re_a[..m].copy_from_slice(&scratch.blue_re_b[..m]);
            scratch.blue_im_a[..m].copy_from_slice(&scratch.blue_im_b[..m]);
        }

        for k in 0..m {
            let ar = scratch.blue_re_a[k];
            let ai = scratch.blue_im_a[k];
            let br = self.b_fft_re[k];
            let bi = self.b_fft_im[k];
            scratch.blue_re_a[k] = ar * br - ai * bi;
            scratch.blue_im_a[k] = ar * bi + ai * br;
        }

        let in_a = self.inv_m.execute(
            &mut scratch.blue_re_a,
            &mut scratch.blue_im_a,
            &mut scratch.blue_re_b,
            &mut scratch.blue_im_b,
        );
        let (cr, ci) = if in_a {
            (&scratch.blue_re_a[..n], &scratch.blue_im_a[..n])
        } else {
            (&scratch.blue_re_b[..n], &scratch.blue_im_b[..n])
        };

        for k in 0..n {
            let vr = cr[k];
            let vi = ci[k];
            let wr = self.chirp_re[k];
            let wi = self.chirp_im[k];
            scratch.re_a[k] = T::from_f64(vr * wr - vi * wi);
            scratch.im_a[k] = T::from_f64(vr * wi + vi * wr);
        }
    }
}

// For real data a six-point DFT needs only two independent complex
// frequencies. Pair opposite samples first, then use the sums for even
// frequencies and the differences for odd ones. This avoids rotating
// intermediate complex spectra and makes conjugate pairs exact.
fn real_six<T: FftFloat>(scratch: &mut Scratch<T>, forward: bool) {
    let x = &scratch.re_a;
    let a = x[0].add(x[3]);
    let b = x[1].add(x[4]);
    let c = x[2].add(x[5]);
    let d = x[0].sub(x[3]);
    let e = x[1].sub(x[4]);
    let f = x[2].sub(x[5]);
    let half = T::from_f64(0.5);
    let sine = T::from_f64(if forward { -0.75_f64.sqrt() } else { 0.75_f64.sqrt() });
    let r1 = d.add(half.mul(e.sub(f)));
    let r2 = a.sub(half.mul(b.add(c)));
    let i1 = sine.mul(e.add(f));
    let i2 = sine.mul(b.sub(c));
    scratch.re_b[..6].copy_from_slice(&[a.add(b.add(c)), r1, r2, d.add(f.sub(e)), r2, r1]);
    scratch.im_b[..6].copy_from_slice(&[T::zero(), i1, i2, T::zero(), i2.neg(), i1.neg()]);
}

impl<T: FftFloat> Plan<T> {
    pub(crate) fn new(n: usize, forward: bool) -> Self {
        if n <= 1 {
            return Self::Trivial;
        }
        if let Some(factors) = factor_13_smooth(n) {
            Self::MixedRadix(MixedRadixPlan::new(n, &factors, forward))
        } else {
            Self::Bluestein(BluesteinPlan::new(n, forward))
        }
    }

    /// Runs the 1D complex FFT on `scratch.re_a[..n]` and `scratch.im_a[..n]`.
    /// Returns `true` if the result is in `(re_a, im_a)`, `false` if in `(re_b, im_b)`.
    pub(crate) fn execute(&self, scratch: &mut Scratch<T>) -> bool {
        match self {
            Self::Trivial => true,
            Self::MixedRadix(plan) => {
                scratch.ensure_main(plan.n);
                if X86_FFT && plan.n == 6 && scratch.im_a[..6].iter().all(|v| v.to_f64() == 0.0) {
                    real_six(scratch, plan.forward);
                    return false;
                }
                plan.execute(
                    &mut scratch.re_a,
                    &mut scratch.im_a,
                    &mut scratch.re_b,
                    &mut scratch.im_b,
                )
            }
            Self::Bluestein(plan) => {
                scratch.ensure_main(plan.n);
                plan.execute(scratch);
                true
            }
        }
    }
}

impl<T: FftFloat> RealPlan<T> {
    fn new(n: usize, forward: bool, half_plan: Arc<Plan<T>>) -> Self {
        debug_assert!(n >= 2 && n.is_multiple_of(2));
        let m = n / 2;
        let mut tw_re = Vec::with_capacity(m);
        let mut tw_im = Vec::with_capacity(m);
        for k in 0..m {
            let (c, s) = twiddle_octant(k, n, forward);
            tw_re.push(T::from_f64(c));
            tw_im.push(T::from_f64(s));
        }
        Self { n, half_plan, tw_re, tw_im }
    }

    /// Unpacks the `m`-point complex FFT output in `(re, im)` (from packed even/odd real input)
    /// into the onesided `m + 1` complex output in `(out_re, out_im)` multiplied by `scale`.
    pub(crate) fn execute_r2c<'a>(
        &self,
        scratch: &'a mut Scratch<T>,
        scale: T,
    ) -> (&'a [T], &'a [T]) {
        let m = self.n / 2;
        let in_a = self.half_plan.execute(scratch);
        // Ensure the M-point FFT result is in (re_a, im_a), then unpack into (re_b, im_b)[..=m].
        scratch.ensure_main(m + 1);
        if !in_a {
            scratch.re_a[..m].copy_from_slice(&scratch.re_b[..m]);
            scratch.im_a[..m].copy_from_slice(&scratch.im_b[..m]);
        }
        let half = T::from_f64(0.5);
        let z0r = scratch.re_a[0];
        let z0i = scratch.im_a[0];
        scratch.re_b[0] = z0r.add(z0i).mul(scale);
        scratch.im_b[0] = T::zero();
        scratch.re_b[m] = z0r.sub(z0i).mul(scale);
        scratch.im_b[m] = T::zero();

        for k in 1..=(m / 2) {
            let mk = m - k;
            let ar = scratch.re_a[k];
            let ai = scratch.im_a[k];
            let br = scratch.re_a[mk];
            let bi = scratch.im_a[mk].neg(); // conj(Z[m - k])

            // E = 0.5 * (A + B), O = -0.5i * (A - B) = (0.5*(ai - bi), 0.5*(br - ar))
            let er = ar.add(br).mul(half);
            let ei = ai.add(bi).mul(half);
            let or = ai.sub(bi).mul(half);
            let oi = br.sub(ar).mul(half);

            let wr = self.tw_re[k];
            let wi = self.tw_im[k];
            let tr = wr.mul(or).sub(wi.mul(oi));
            let ti = wr.mul(oi).add(wi.mul(or));

            scratch.re_b[k] = er.add(tr).mul(scale);
            scratch.im_b[k] = ei.add(ti).mul(scale);
            if mk != k {
                scratch.re_b[mk] = er.sub(tr).mul(scale);
                scratch.im_b[mk] = ti.sub(ei).mul(scale); // conj(E - T)
            }
        }
        (&scratch.re_b[..=m], &scratch.im_b[..=m])
    }

    /// Packs the onesided complex input `(re_b, im_b)[..=m]` into `m`-point complex `(re_a, im_a)`,
    /// runs the inverse `m`-point FFT, and returns slices `(even_re, odd_im)` of length `m`
    /// where `x[2*j] = even_re[j] * scale`, `x[2*j + 1] = odd_im[j] * scale`.
    pub(crate) fn execute_c2r<'a>(&self, scratch: &'a mut Scratch<T>) -> (&'a [T], &'a [T]) {
        let m = self.n / 2;
        scratch.ensure_main(m + 1);

        let x0 = scratch.re_b[0];
        let xm = scratch.re_b[m];
        scratch.re_a[0] = x0.add(xm);
        scratch.im_a[0] = x0.sub(xm);

        for k in 1..m {
            let mk = m - k;
            let ar = scratch.re_b[k];
            let ai = scratch.im_b[k];
            let br = scratch.re_b[mk];
            let bi = scratch.im_b[mk].neg(); // conj(X[m - k])

            // sum = X[k] + conj(X[m - k]), diff = X[k] - conj(X[m - k])
            let sr = ar.add(br);
            let si = ai.add(bi);
            let dr = ar.sub(br);
            let di = ai.sub(bi);

            // t = diff * exp(+i * 2*pi*k / n)
            let wr = self.tw_re[k];
            let wi = self.tw_im[k];
            let tr = dr.mul(wr).sub(di.mul(wi));
            let ti = dr.mul(wi).add(di.mul(wr));

            // Z[k] = sum + i * t = (sr - ti, si + tr)
            scratch.re_a[k] = sr.sub(ti);
            scratch.im_a[k] = si.add(tr);
        }

        let in_a = self.half_plan.execute(scratch);
        if in_a {
            (&scratch.re_a[..m], &scratch.im_a[..m])
        } else {
            (&scratch.re_b[..m], &scratch.im_b[..m])
        }
    }
}

// ---------------------------------------------------------------------------
// Thread-safe bounded plan caches
// ---------------------------------------------------------------------------

const MAX_CACHED_PLANS: usize = 256;

type PlanCache<P> = LazyLock<Mutex<HashMap<(usize, bool), Arc<P>>>>;

fn cached<P>(cache: &PlanCache<P>, n: usize, forward: bool, build: impl FnOnce() -> P) -> Arc<P> {
    let key = (n, forward);
    if let Some(plan) = cache.lock().unwrap().get(&key) {
        return Arc::clone(plan);
    }
    // Building real plans also looks up the complex plan for half the length.
    // Leave the cache unlocked throughout construction.
    let plan = Arc::new(build());
    let mut cache = cache.lock().unwrap();
    if cache.len() >= MAX_CACHED_PLANS {
        cache.clear();
    }
    Arc::clone(cache.entry(key).or_insert(plan))
}

pub(crate) fn get_plan_f32(n: usize, forward: bool) -> Arc<Plan<f32>> {
    static CACHE: PlanCache<Plan<f32>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    cached(&CACHE, n, forward, || Plan::new(n, forward))
}

pub(crate) fn get_real_plan_f32(n: usize, forward: bool) -> Arc<RealPlan<f32>> {
    static CACHE: PlanCache<RealPlan<f32>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    cached(&CACHE, n, forward, || RealPlan::new(n, forward, get_plan_f32(n / 2, forward)))
}

pub(crate) fn get_plan_f64(n: usize, forward: bool) -> Arc<Plan<f64>> {
    static CACHE: PlanCache<Plan<f64>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    cached(&CACHE, n, forward, || Plan::new(n, forward))
}

pub(crate) fn get_real_plan_f64(n: usize, forward: bool) -> Arc<RealPlan<f64>> {
    static CACHE: PlanCache<RealPlan<f64>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    cached(&CACHE, n, forward, || RealPlan::new(n, forward, get_plan_f64(n / 2, forward)))
}

// ---------------------------------------------------------------------------
// SIMD Stockham stage kernels (f32 and f64)
// ---------------------------------------------------------------------------

struct StageKernelF32<'a> {
    stage: &'a Stage<f32>,
    forward: bool,
    src_re: &'a [f32],
    src_im: &'a [f32],
    dst_re: &'a mut [f32],
    dst_im: &'a mut [f32],
}

impl Kernel for StageKernelF32<'_> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        run_stage_vec::<I::F32>(
            self.stage,
            self.forward,
            self.src_re,
            self.src_im,
            self.dst_re,
            self.dst_im,
        );
    }
}

struct StageKernelF64<'a> {
    stage: &'a Stage<f64>,
    forward: bool,
    src_re: &'a [f64],
    src_im: &'a [f64],
    dst_re: &'a mut [f64],
    dst_im: &'a mut [f64],
}

impl Kernel for StageKernelF64<'_> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        run_stage_vec::<I::F64>(
            self.stage,
            self.forward,
            self.src_re,
            self.src_im,
            self.dst_re,
            self.dst_im,
        );
    }
}

#[inline(always)]
fn cmul_vec<V: Vectorized>(ar: V, ai: V, br: V, bi: V) -> (V, V) {
    (ar.mul_add(br, -(ai * bi)), ar.mul_add(bi, ai * br))
}

#[inline(always)]
fn run_stage_vec<V: Vectorized>(
    stage: &Stage<V::Element>,
    forward: bool,
    src_re: &[V::Element],
    src_im: &[V::Element],
    dst_re: &mut [V::Element],
    dst_im: &mut [V::Element],
) where
    V::Element: FftFloat,
{
    match stage.radix {
        2 => stage_radix2::<V>(stage, src_re, src_im, dst_re, dst_im),
        4 => stage_radix4::<V>(stage, forward, src_re, src_im, dst_re, dst_im),
        3 => stage_radix3::<V>(stage, forward, src_re, src_im, dst_re, dst_im),
        5 => stage_radix_odd::<V, 5, 2>(stage, forward, src_re, src_im, dst_re, dst_im),
        7 => stage_radix_odd::<V, 7, 3>(stage, forward, src_re, src_im, dst_re, dst_im),
        11 => stage_radix_odd::<V, 11, 5>(stage, forward, src_re, src_im, dst_re, dst_im),
        13 => stage_radix_odd::<V, 13, 6>(stage, forward, src_re, src_im, dst_re, dst_im),
        _ => unreachable!("unsupported radix"),
    }
}

#[inline(always)]
fn stage_radix2<V: Vectorized>(
    stage: &Stage<V::Element>,
    src_re: &[V::Element],
    src_im: &[V::Element],
    dst_re: &mut [V::Element],
    dst_im: &mut [V::Element],
) where
    V::Element: FftFloat,
{
    let l1 = stage.l1;
    let l2 = stage.l2;
    let stride = l2 * l1;
    let vsize = V::SIZE;

    if l1 == 1 {
        for j in 0..l2 {
            let x0r = src_re[j];
            let x0i = src_im[j];
            let x1r = src_re[j + stride];
            let x1i = src_im[j + stride];
            let o = j * 2;
            dst_re[o] = x0r.add(x1r);
            dst_im[o] = x0i.add(x1i);
            dst_re[o + 1] = x0r.sub(x1r);
            dst_im[o + 1] = x0i.sub(x1i);
        }
        return;
    }

    let tw1r = &stage.tw_re[..l1];
    let tw1i = &stage.tw_im[..l1];
    for j in 0..l2 {
        let in0 = j * l1;
        let in1 = in0 + stride;
        let out0 = j * 2 * l1;
        let out1 = out0 + l1;
        let mut k = 0;
        while k + vsize <= l1 {
            // SAFETY: k + vsize <= l1 and slices have length n = 2 * l2 * l1.
            unsafe {
                let x0r = V::loadu(src_re.as_ptr().add(in0 + k));
                let x0i = V::loadu(src_im.as_ptr().add(in0 + k));
                let x1r = V::loadu(src_re.as_ptr().add(in1 + k));
                let x1i = V::loadu(src_im.as_ptr().add(in1 + k));
                let w1r = V::loadu(tw1r.as_ptr().add(k));
                let w1i = V::loadu(tw1i.as_ptr().add(k));
                let (u1r, u1i) = cmul_vec(x1r, x1i, w1r, w1i);
                (x0r + u1r).storeu(dst_re.as_mut_ptr().add(out0 + k));
                (x0i + u1i).storeu(dst_im.as_mut_ptr().add(out0 + k));
                (x0r - u1r).storeu(dst_re.as_mut_ptr().add(out1 + k));
                (x0i - u1i).storeu(dst_im.as_mut_ptr().add(out1 + k));
            }
            k += vsize;
        }
        while k < l1 {
            let x0r = src_re[in0 + k];
            let x0i = src_im[in0 + k];
            let x1r = src_re[in1 + k];
            let x1i = src_im[in1 + k];
            let w1r = tw1r[k];
            let w1i = tw1i[k];
            let (u1r, u1i) = if X86_FFT {
                (w1i.neg().fused(x1i, x1r.mul(w1r)), w1i.fused(x1r, x1i.mul(w1r)))
            } else {
                (x1r.mul(w1r).sub(x1i.mul(w1i)), x1r.mul(w1i).add(x1i.mul(w1r)))
            };
            dst_re[out0 + k] = x0r.add(u1r);
            dst_im[out0 + k] = x0i.add(u1i);
            dst_re[out1 + k] = x0r.sub(u1r);
            dst_im[out1 + k] = x0i.sub(u1i);
            k += 1;
        }
    }
}

#[inline(always)]
fn stage_radix4<V: Vectorized>(
    stage: &Stage<V::Element>,
    forward: bool,
    src_re: &[V::Element],
    src_im: &[V::Element],
    dst_re: &mut [V::Element],
    dst_im: &mut [V::Element],
) where
    V::Element: FftFloat,
{
    let l1 = stage.l1;
    let l2 = stage.l2;
    let stride = l2 * l1;
    let vsize = V::SIZE;

    if l1 == 1 {
        for j in 0..l2 {
            let u0r = src_re[j];
            let u0i = src_im[j];
            let u1r = src_re[j + stride];
            let u1i = src_im[j + stride];
            let u2r = src_re[j + 2 * stride];
            let u2i = src_im[j + 2 * stride];
            let u3r = src_re[j + 3 * stride];
            let u3i = src_im[j + 3 * stride];

            let t0r = u0r.add(u2r);
            let t0i = u0i.add(u2i);
            let t1r = u0r.sub(u2r);
            let t1i = u0i.sub(u2i);
            let t2r = u1r.add(u3r);
            let t2i = u1i.add(u3i);
            let t3r = u1r.sub(u3r);
            let t3i = u1i.sub(u3i);

            let o = j * 4;
            dst_re[o] = t0r.add(t2r);
            dst_im[o] = t0i.add(t2i);
            dst_re[o + 2] = t0r.sub(t2r);
            dst_im[o + 2] = t0i.sub(t2i);
            if forward {
                dst_re[o + 1] = t1r.add(t3i);
                dst_im[o + 1] = t1i.sub(t3r);
                dst_re[o + 3] = t1r.sub(t3i);
                dst_im[o + 3] = t1i.add(t3r);
            } else {
                dst_re[o + 1] = t1r.sub(t3i);
                dst_im[o + 1] = t1i.add(t3r);
                dst_re[o + 3] = t1r.add(t3i);
                dst_im[o + 3] = t1i.sub(t3r);
            }
        }
        return;
    }

    let tw1r = &stage.tw_re[..l1];
    let tw1i = &stage.tw_im[..l1];
    let tw2r = &stage.tw_re[l1..2 * l1];
    let tw2i = &stage.tw_im[l1..2 * l1];
    let tw3r = &stage.tw_re[2 * l1..3 * l1];
    let tw3i = &stage.tw_im[2 * l1..3 * l1];

    for j in 0..l2 {
        let in0 = j * l1;
        let in1 = in0 + stride;
        let in2 = in1 + stride;
        let in3 = in2 + stride;
        let out0 = j * 4 * l1;
        let out1 = out0 + l1;
        let out2 = out1 + l1;
        let out3 = out2 + l1;
        let mut k = 0;
        while k + vsize <= l1 {
            // SAFETY: k + vsize <= l1 and all indices lie within n = 4 * l2 * l1.
            unsafe {
                let u0r = V::loadu(src_re.as_ptr().add(in0 + k));
                let u0i = V::loadu(src_im.as_ptr().add(in0 + k));
                let (u1r, u1i) = cmul_vec(
                    V::loadu(src_re.as_ptr().add(in1 + k)),
                    V::loadu(src_im.as_ptr().add(in1 + k)),
                    V::loadu(tw1r.as_ptr().add(k)),
                    V::loadu(tw1i.as_ptr().add(k)),
                );
                let (u2r, u2i) = cmul_vec(
                    V::loadu(src_re.as_ptr().add(in2 + k)),
                    V::loadu(src_im.as_ptr().add(in2 + k)),
                    V::loadu(tw2r.as_ptr().add(k)),
                    V::loadu(tw2i.as_ptr().add(k)),
                );
                let (u3r, u3i) = cmul_vec(
                    V::loadu(src_re.as_ptr().add(in3 + k)),
                    V::loadu(src_im.as_ptr().add(in3 + k)),
                    V::loadu(tw3r.as_ptr().add(k)),
                    V::loadu(tw3i.as_ptr().add(k)),
                );

                let t0r = u0r + u2r;
                let t0i = u0i + u2i;
                let t1r = u0r - u2r;
                let t1i = u0i - u2i;
                let t2r = u1r + u3r;
                let t2i = u1i + u3i;
                let t3r = u1r - u3r;
                let t3i = u1i - u3i;

                (t0r + t2r).storeu(dst_re.as_mut_ptr().add(out0 + k));
                (t0i + t2i).storeu(dst_im.as_mut_ptr().add(out0 + k));
                (t0r - t2r).storeu(dst_re.as_mut_ptr().add(out2 + k));
                (t0i - t2i).storeu(dst_im.as_mut_ptr().add(out2 + k));
                if forward {
                    (t1r + t3i).storeu(dst_re.as_mut_ptr().add(out1 + k));
                    (t1i - t3r).storeu(dst_im.as_mut_ptr().add(out1 + k));
                    (t1r - t3i).storeu(dst_re.as_mut_ptr().add(out3 + k));
                    (t1i + t3r).storeu(dst_im.as_mut_ptr().add(out3 + k));
                } else {
                    (t1r - t3i).storeu(dst_re.as_mut_ptr().add(out1 + k));
                    (t1i + t3r).storeu(dst_im.as_mut_ptr().add(out1 + k));
                    (t1r + t3i).storeu(dst_re.as_mut_ptr().add(out3 + k));
                    (t1i - t3r).storeu(dst_im.as_mut_ptr().add(out3 + k));
                }
            }
            k += vsize;
        }
        while k < l1 {
            let u0r = src_re[in0 + k];
            let u0i = src_im[in0 + k];
            let x1r = src_re[in1 + k];
            let x1i = src_im[in1 + k];
            let u1r = x1r.mul(tw1r[k]).sub(x1i.mul(tw1i[k]));
            let u1i = x1r.mul(tw1i[k]).add(x1i.mul(tw1r[k]));
            let x2r = src_re[in2 + k];
            let x2i = src_im[in2 + k];
            let u2r = x2r.mul(tw2r[k]).sub(x2i.mul(tw2i[k]));
            let u2i = x2r.mul(tw2i[k]).add(x2i.mul(tw2r[k]));
            let x3r = src_re[in3 + k];
            let x3i = src_im[in3 + k];
            let u3r = x3r.mul(tw3r[k]).sub(x3i.mul(tw3i[k]));
            let u3i = x3r.mul(tw3i[k]).add(x3i.mul(tw3r[k]));

            let t0r = u0r.add(u2r);
            let t0i = u0i.add(u2i);
            let t1r = u0r.sub(u2r);
            let t1i = u0i.sub(u2i);
            let t2r = u1r.add(u3r);
            let t2i = u1i.add(u3i);
            let t3r = u1r.sub(u3r);
            let t3i = u1i.sub(u3i);

            dst_re[out0 + k] = t0r.add(t2r);
            dst_im[out0 + k] = t0i.add(t2i);
            dst_re[out2 + k] = t0r.sub(t2r);
            dst_im[out2 + k] = t0i.sub(t2i);
            if forward {
                dst_re[out1 + k] = t1r.add(t3i);
                dst_im[out1 + k] = t1i.sub(t3r);
                dst_re[out3 + k] = t1r.sub(t3i);
                dst_im[out3 + k] = t1i.add(t3r);
            } else {
                dst_re[out1 + k] = t1r.sub(t3i);
                dst_im[out1 + k] = t1i.add(t3r);
                dst_re[out3 + k] = t1r.add(t3i);
                dst_im[out3 + k] = t1i.sub(t3r);
            }
            k += 1;
        }
    }
}

#[inline(always)]
fn stage_radix3<V: Vectorized>(
    stage: &Stage<V::Element>,
    forward: bool,
    src_re: &[V::Element],
    src_im: &[V::Element],
    dst_re: &mut [V::Element],
    dst_im: &mut [V::Element],
) where
    V::Element: FftFloat,
{
    let l1 = stage.l1;
    let l2 = stage.l2;
    let stride = l2 * l1;
    let vsize = V::SIZE;
    let c1_s = V::Element::from_f64(-0.5);
    let s1_f64 = 0.866_025_403_784_438_6_f64; // sqrt(3)/2
    let s1_s = V::Element::from_f64(if forward { -s1_f64 } else { s1_f64 });
    let c1 = V::splat(c1_s);
    let s1 = V::splat(s1_s);

    if l1 == 1 {
        for j in 0..l2 {
            let u0r = src_re[j];
            let u0i = src_im[j];
            let u1r = src_re[j + stride];
            let u1i = src_im[j + stride];
            let u2r = src_re[j + 2 * stride];
            let u2i = src_im[j + 2 * stride];
            let ar = u1r.add(u2r);
            let ai = u1i.add(u2i);
            let br = u1r.sub(u2r);
            let bi = u1i.sub(u2i);
            let o = j * 3;
            dst_re[o] = u0r.add(ar);
            dst_im[o] = u0i.add(ai);
            if X86_FFT {
                // Apply the cosine weights before accumulation. The sum of
                // the unweighted pair may overflow even when its mean fits.
                let mr = u0r.add(c1_s.mul(u2r)).add(c1_s.mul(u1r));
                let mi = u0i.add(c1_s.mul(u2i)).add(c1_s.mul(u1i));
                dst_re[o + 1] = s1_s.neg().fused(bi, mr);
                dst_im[o + 1] = s1_s.fused(br, mi);
                dst_re[o + 2] = s1_s.fused(bi, mr);
                dst_im[o + 2] = s1_s.neg().fused(br, mi);
                continue;
            }
            let mr = u0r.add(c1_s.mul(ar));
            let mi = u0i.add(c1_s.mul(ai));
            let dr = s1_s.mul(bi).neg();
            let di = s1_s.mul(br);
            dst_re[o + 1] = mr.add(dr);
            dst_im[o + 1] = mi.add(di);
            dst_re[o + 2] = mr.sub(dr);
            dst_im[o + 2] = mi.sub(di);
        }
        return;
    }

    let tw1r = &stage.tw_re[..l1];
    let tw1i = &stage.tw_im[..l1];
    let tw2r = &stage.tw_re[l1..2 * l1];
    let tw2i = &stage.tw_im[l1..2 * l1];

    for j in 0..l2 {
        let in0 = j * l1;
        let in1 = in0 + stride;
        let in2 = in1 + stride;
        let out0 = j * 3 * l1;
        let out1 = out0 + l1;
        let out2 = out1 + l1;
        let mut k = 0;
        while k + vsize <= l1 {
            // SAFETY: k + vsize <= l1 and all indices lie within n = 3 * l2 * l1.
            unsafe {
                let u0r = V::loadu(src_re.as_ptr().add(in0 + k));
                let u0i = V::loadu(src_im.as_ptr().add(in0 + k));
                let (u1r, u1i) = cmul_vec(
                    V::loadu(src_re.as_ptr().add(in1 + k)),
                    V::loadu(src_im.as_ptr().add(in1 + k)),
                    V::loadu(tw1r.as_ptr().add(k)),
                    V::loadu(tw1i.as_ptr().add(k)),
                );
                let (u2r, u2i) = cmul_vec(
                    V::loadu(src_re.as_ptr().add(in2 + k)),
                    V::loadu(src_im.as_ptr().add(in2 + k)),
                    V::loadu(tw2r.as_ptr().add(k)),
                    V::loadu(tw2i.as_ptr().add(k)),
                );
                let ar = u1r + u2r;
                let ai = u1i + u2i;
                let br = u1r - u2r;
                let bi = u1i - u2i;
                let mr = c1.mul_add(ar, u0r);
                let mi = c1.mul_add(ai, u0i);
                let dr = -(s1 * bi);
                let di = s1 * br;
                (u0r + ar).storeu(dst_re.as_mut_ptr().add(out0 + k));
                (u0i + ai).storeu(dst_im.as_mut_ptr().add(out0 + k));
                (mr + dr).storeu(dst_re.as_mut_ptr().add(out1 + k));
                (mi + di).storeu(dst_im.as_mut_ptr().add(out1 + k));
                (mr - dr).storeu(dst_re.as_mut_ptr().add(out2 + k));
                (mi - di).storeu(dst_im.as_mut_ptr().add(out2 + k));
            }
            k += vsize;
        }
        while k < l1 {
            let u0r = src_re[in0 + k];
            let u0i = src_im[in0 + k];
            let x1r = src_re[in1 + k];
            let x1i = src_im[in1 + k];
            let u1r = x1r.mul(tw1r[k]).sub(x1i.mul(tw1i[k]));
            let u1i = x1r.mul(tw1i[k]).add(x1i.mul(tw1r[k]));
            let x2r = src_re[in2 + k];
            let x2i = src_im[in2 + k];
            let u2r = x2r.mul(tw2r[k]).sub(x2i.mul(tw2i[k]));
            let u2i = x2r.mul(tw2i[k]).add(x2i.mul(tw2r[k]));
            let ar = u1r.add(u2r);
            let ai = u1i.add(u2i);
            let br = u1r.sub(u2r);
            let bi = u1i.sub(u2i);
            let mr = u0r.add(c1_s.mul(ar));
            let mi = u0i.add(c1_s.mul(ai));
            let dr = s1_s.mul(bi).neg();
            let di = s1_s.mul(br);
            dst_re[out0 + k] = u0r.add(ar);
            dst_im[out0 + k] = u0i.add(ai);
            dst_re[out1 + k] = mr.add(dr);
            dst_im[out1 + k] = mi.add(di);
            dst_re[out2 + k] = mr.sub(dr);
            dst_im[out2 + k] = mi.sub(di);
            k += 1;
        }
    }
}

/// Vectorized conjugate-paired butterfly for odd prime radices `R = 2 * H + 1` (5, 7, 11, 13).
#[inline(always)]
fn stage_radix_odd<V: Vectorized, const R: usize, const H: usize>(
    stage: &Stage<V::Element>,
    forward: bool,
    src_re: &[V::Element],
    src_im: &[V::Element],
    dst_re: &mut [V::Element],
    dst_im: &mut [V::Element],
) where
    V::Element: FftFloat,
{
    let l1 = stage.l1;
    let l2 = stage.l2;
    let stride = l2 * l1;
    let vsize = V::SIZE;

    // Precompute the H x H cosine and sine tables in f64 via octant symmetry.
    let mut cos_s = [[V::Element::zero(); H]; H];
    let mut sin_s = [[V::Element::zero(); H]; H];
    for q in 0..H {
        for p in 0..H {
            let (c, s) = twiddle_octant((p + 1) * (q + 1), R, forward);
            cos_s[q][p] = V::Element::from_f64(c);
            sin_s[q][p] = V::Element::from_f64(s);
        }
    }

    if l1 == 1 {
        let mut ar = [V::Element::zero(); H];
        let mut ai = [V::Element::zero(); H];
        let mut br = [V::Element::zero(); H];
        let mut bi = [V::Element::zero(); H];
        for j in 0..l2 {
            let u0r = src_re[j];
            let u0i = src_im[j];
            let mut y0r = u0r;
            let mut y0i = u0i;
            for p in 0..H {
                let p1 = p + 1;
                let p2 = R - p1;
                let xr1 = src_re[j + p1 * stride];
                let xi1 = src_im[j + p1 * stride];
                let xr2 = src_re[j + p2 * stride];
                let xi2 = src_im[j + p2 * stride];
                ar[p] = xr1.add(xr2);
                ai[p] = xi1.add(xi2);
                br[p] = xr1.sub(xr2);
                bi[p] = xi1.sub(xi2);
                y0r = y0r.add(ar[p]);
                y0i = y0i.add(ai[p]);
            }
            let o = j * R;
            dst_re[o] = y0r;
            dst_im[o] = y0i;
            // The two nontrivial cosines of a fifth root of unity are
            // (-1 ± sqrt(5))/4. Share their mean across both frequencies
            // and fuse the signed difference with that common term.
            let five = X86_FFT && H == 2;
            let mut base_r = u0r;
            let mut base_i = u0i;
            if five {
                let quarter = V::Element::from_f64(0.25);
                // Scale each pair before accumulating it. The factor is a
                // power of two and the unscaled sum can overflow even when
                // the two nonzero frequency pairs are representable.
                base_r = u0r.sub(quarter.mul(ar[0]).add(quarter.mul(ar[1])));
                base_i = u0i.sub(quarter.mul(ai[0]).add(quarter.mul(ai[1])));
            }
            for q in 0..H {
                let (mr, mi, dr, di) = if five {
                    let factor = V::Element::from_f64(5.0_f64.sqrt() * 0.25);
                    let [s0, s1] = [sin_s[q][0], sin_s[q][1]];
                    (
                        factor.fused(ar[q].sub(ar[1 - q]), base_r),
                        factor.fused(ai[q].sub(ai[1 - q]), base_i),
                        s0.mul(bi[0]).add(s1.mul(bi[1])).neg(),
                        s0.mul(br[0]).add(s1.mul(br[1])),
                    )
                } else {
                    let mut mr = u0r;
                    let mut mi = u0i;
                    let mut dr = V::Element::zero();
                    let mut di = V::Element::zero();
                    for p in 0..H {
                        let c = cos_s[q][p];
                        // Accumulate the sine terms from the far pair inward.
                        let r = H - 1 - p;
                        let s = sin_s[q][r];
                        mr = c.fused(ar[p], mr);
                        mi = c.fused(ai[p], mi);
                        dr = s.neg().fused(bi[r], dr);
                        di = s.fused(br[r], di);
                    }
                    (mr, mi, dr, di)
                };
                let q1 = q + 1;
                let q2 = R - q1;
                dst_re[o + q1] = mr.add(dr);
                dst_im[o + q1] = mi.add(di);
                dst_re[o + q2] = mr.sub(dr);
                dst_im[o + q2] = mi.sub(di);
            }
        }
        return;
    }

    for j in 0..l2 {
        let in0 = j * l1;
        let out0 = j * R * l1;
        let mut k = 0;
        while k + vsize <= l1 {
            // SAFETY: k + vsize <= l1 and all indices lie within n = R * l2 * l1.
            unsafe {
                let u0r = V::loadu(src_re.as_ptr().add(in0 + k));
                let u0i = V::loadu(src_im.as_ptr().add(in0 + k));
                let mut y0r = u0r;
                let mut y0i = u0i;
                let mut ar = [V::zero(); H];
                let mut ai = [V::zero(); H];
                let mut br = [V::zero(); H];
                let mut bi = [V::zero(); H];
                for p in 0..H {
                    let p1 = p + 1;
                    let p2 = R - p1;
                    let (u1r, u1i) = cmul_vec(
                        V::loadu(src_re.as_ptr().add(in0 + p1 * stride + k)),
                        V::loadu(src_im.as_ptr().add(in0 + p1 * stride + k)),
                        V::loadu(stage.tw_re.as_ptr().add((p1 - 1) * l1 + k)),
                        V::loadu(stage.tw_im.as_ptr().add((p1 - 1) * l1 + k)),
                    );
                    let (u2r, u2i) = cmul_vec(
                        V::loadu(src_re.as_ptr().add(in0 + p2 * stride + k)),
                        V::loadu(src_im.as_ptr().add(in0 + p2 * stride + k)),
                        V::loadu(stage.tw_re.as_ptr().add((p2 - 1) * l1 + k)),
                        V::loadu(stage.tw_im.as_ptr().add((p2 - 1) * l1 + k)),
                    );
                    ar[p] = u1r + u2r;
                    ai[p] = u1i + u2i;
                    br[p] = u1r - u2r;
                    bi[p] = u1i - u2i;
                    y0r = y0r + ar[p];
                    y0i = y0i + ai[p];
                }
                y0r.storeu(dst_re.as_mut_ptr().add(out0 + k));
                y0i.storeu(dst_im.as_mut_ptr().add(out0 + k));
                for q in 0..H {
                    let mut mr = u0r;
                    let mut mi = u0i;
                    let mut dr = V::zero();
                    let mut di = V::zero();
                    for p in 0..H {
                        let c = V::splat(cos_s[q][p]);
                        let r = H - 1 - p;
                        let s = V::splat(sin_s[q][r]);
                        mr = c.mul_add(ar[p], mr);
                        mi = c.mul_add(ai[p], mi);
                        dr = s.neg_mul_add(bi[r], dr);
                        di = s.mul_add(br[r], di);
                    }
                    let q1 = q + 1;
                    let q2 = R - q1;
                    (mr + dr).storeu(dst_re.as_mut_ptr().add(out0 + q1 * l1 + k));
                    (mi + di).storeu(dst_im.as_mut_ptr().add(out0 + q1 * l1 + k));
                    (mr - dr).storeu(dst_re.as_mut_ptr().add(out0 + q2 * l1 + k));
                    (mi - di).storeu(dst_im.as_mut_ptr().add(out0 + q2 * l1 + k));
                }
            }
            k += vsize;
        }
        while k < l1 {
            let u0r = src_re[in0 + k];
            let u0i = src_im[in0 + k];
            let mut y0r = u0r;
            let mut y0i = u0i;
            let mut ar = [V::Element::zero(); H];
            let mut ai = [V::Element::zero(); H];
            let mut br = [V::Element::zero(); H];
            let mut bi = [V::Element::zero(); H];
            for p in 0..H {
                let p1 = p + 1;
                let p2 = R - p1;
                let x1r = src_re[in0 + p1 * stride + k];
                let x1i = src_im[in0 + p1 * stride + k];
                let w1r = stage.tw_re[(p1 - 1) * l1 + k];
                let w1i = stage.tw_im[(p1 - 1) * l1 + k];
                let u1r = x1r.mul(w1r).sub(x1i.mul(w1i));
                let u1i = x1r.mul(w1i).add(x1i.mul(w1r));

                let x2r = src_re[in0 + p2 * stride + k];
                let x2i = src_im[in0 + p2 * stride + k];
                let w2r = stage.tw_re[(p2 - 1) * l1 + k];
                let w2i = stage.tw_im[(p2 - 1) * l1 + k];
                let u2r = x2r.mul(w2r).sub(x2i.mul(w2i));
                let u2i = x2r.mul(w2i).add(x2i.mul(w2r));

                ar[p] = u1r.add(u2r);
                ai[p] = u1i.add(u2i);
                br[p] = u1r.sub(u2r);
                bi[p] = u1i.sub(u2i);
                y0r = y0r.add(ar[p]);
                y0i = y0i.add(ai[p]);
            }
            dst_re[out0 + k] = y0r;
            dst_im[out0 + k] = y0i;
            for q in 0..H {
                let mut mr = u0r;
                let mut mi = u0i;
                let mut dr = V::Element::zero();
                let mut di = V::Element::zero();
                for p in 0..H {
                    let c = cos_s[q][p];
                    // Accumulate the sine terms from the far pair inward.
                    let r = H - 1 - p;
                    let s = sin_s[q][r];
                    mr = c.fused(ar[p], mr);
                    mi = c.fused(ai[p], mi);
                    dr = s.neg().fused(bi[r], dr);
                    di = s.fused(br[r], di);
                }
                let q1 = q + 1;
                let q2 = R - q1;
                dst_re[out0 + q1 * l1 + k] = mr.add(dr);
                dst_im[out0 + q1 * l1 + k] = mi.add(di);
                dst_re[out0 + q2 * l1 + k] = mr.sub(dr);
                dst_im[out0 + q2 * l1 + k] = mi.sub(di);
            }
            k += 1;
        }
    }
}
