// SPDX-License-Identifier: BSD-3-Clause

//! Focused CPU FFT tests covering all lengths 1..=128, large primes, products of large primes,
//! powers of two up to 2^20, exact simple signals, round-trips, and thread-count invariance.

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Complex;
use torch2rust_cpu::engine::set_num_threads;

fn register() {
    torch2rust_cpu::register();
}

#[test]
fn lengths_1_to_128_roundtrip_and_exact_signals() {
    register();
    for n in 1..=128usize {
        // Real impulse at index 0 -> all ones in rfft.
        let mut impulse = vec![0.0f64; n];
        impulse[0] = 1.0;
        let x = Tensor::from_slice(&impulse, &[n as i64][..]);
        let y = ops::_fft_r2c::call(&x, &[0], 0, true).unwrap();
        let yv: Vec<Complex<f64>> = y.to_vec();
        assert_eq!(yv.len(), n / 2 + 1);
        for (k, c) in yv.iter().enumerate() {
            assert!((c.re - 1.0).abs() < 1e-12 && c.im.abs() < 1e-12, "n={n} k={k}: got {c:?}");
        }

        // Round-trip r2c -> c2r with normalization=2 (by_n).
        let sig: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();
        let t = Tensor::from_slice(&sig, &[n as i64][..]);
        let spec = ops::_fft_r2c::call(&t, &[0], 0, true).unwrap();
        let rec = ops::_fft_c2r::call(&spec, &[0], 2, n as i64).unwrap();
        let rv: Vec<f64> = rec.to_vec();
        for (i, (&a, &b)) in sig.iter().zip(rv.iter()).enumerate() {
            assert!((a - b).abs() < 1e-11, "r2c/c2r roundtrip n={n} i={i}: {a} vs {b}");
        }

        // Round-trip c2c forward -> backward with ortho (norm=1) in f32.
        let csig: Vec<Complex<f32>> = (0..n)
            .map(|i| Complex::new(((i as f32) * 0.23).cos(), ((i as f32) * 0.41).sin()))
            .collect();
        let ct = Tensor::from_slice(&csig, &[n as i64][..]);
        let fwd = ops::_fft_c2c::call(&ct, &[0], 1, true).unwrap();
        let inv = ops::_fft_c2c::call(&fwd, &[0], 1, false).unwrap();
        let iv: Vec<Complex<f32>> = inv.to_vec();
        for (i, (&a, &b)) in csig.iter().zip(iv.iter()).enumerate() {
            let err = ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt();
            assert!(err < 1e-5, "c2c roundtrip f32 n={n} i={i}: err={err}");
        }
    }
}

#[test]
fn large_primes_products_and_pow2_up_to_2_pow_20() {
    register();
    // Primes > 1000, products of primes (including 1009 * 1013 = 1_022_117), and powers of two up to 2^20.
    let lengths: &[usize] = &[1009, 1013, 2003, 17 * 1009, 1024, 65536, 1 << 20, 1009 * 1013];
    for &n in lengths {
        // Pure cosine wave at frequency k0 = 3: X[3] = N/2, X[N-3] = N/2, others 0.
        let k0 = 3usize;
        let data: Vec<f32> = (0..n)
            .map(|j| (std::f64::consts::TAU * ((k0 * j) % n) as f64 / (n as f64)).cos() as f32)
            .collect();
        let t = Tensor::from_slice(&data, &[n as i64][..]);
        // norm = 2 (divide by N) so peak is 0.5 regardless of N.
        let spec = ops::_fft_r2c::call(&t, &[0], 2, true).unwrap();
        let sv: Vec<Complex<f32>> = spec.to_vec();
        let max_err = sv
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let expected = if k == k0 { 0.5 } else { 0.0 };
                ((c.re - expected).powi(2) + c.im.powi(2)).sqrt()
            })
            .fold(0.0f32, f32::max);
        // Error must stay small (O(log N) * eps_f32 ~ few 1e-6 even at N = 2^20).
        assert!(max_err < 1e-5, "n={n}: max_err={max_err}");
    }
}

#[test]
fn thread_count_invariance() {
    register();
    let n = 64;
    let batch = 128;
    let data: Vec<Complex<f32>> = (0..batch * n)
        .map(|i| Complex::new(((i as f32) * 0.13).sin(), ((i as f32) * 0.29).cos()))
        .collect();
    let t = Tensor::from_slice(&data, &[batch as i64, n as i64][..]);

    set_num_threads(1);
    let ref_out: Vec<Complex<f32>> = ops::_fft_c2c::call(&t, &[1], 1, true).unwrap().to_vec();

    for threads in [2, 3, 8] {
        set_num_threads(threads);
        let out: Vec<Complex<f32>> = ops::_fft_c2c::call(&t, &[1], 1, true).unwrap().to_vec();
        assert_eq!(ref_out, out, "mismatch at {threads} threads");
    }
    set_num_threads(1);
}

#[test]
fn empty_batch_and_invalid_normalization() {
    register();
    let e_r =
        ops::empty::call(&[0, 4], Some(torch2rust_c10::ScalarType::Float), None, None, None, None)
            .unwrap();
    let r = ops::_fft_r2c::call(&e_r, &[1], 0, true).unwrap();
    assert_eq!(r.sizes().as_slice(), &[0, 3]);

    let e_c = ops::empty::call(
        &[0, 4],
        Some(torch2rust_c10::ScalarType::ComplexFloat),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let c = ops::_fft_c2c::call(&e_c, &[1], 0, true).unwrap();
    assert_eq!(c.sizes().as_slice(), &[0, 4]);
    let cr = ops::_fft_c2r::call(&e_c, &[1], 2, 6).unwrap();
    assert_eq!(cr.sizes().as_slice(), &[0, 6]);

    // Invalid normalization raises RuntimeError (matching PocketFFT; MKL silently treats 3 as by_n).
    let x = Tensor::from_slice(&[Complex::new(1.0f32, 0.0); 4], &[4][..]);
    assert!(ops::_fft_c2c::call(&x, &[0], 3, true).is_err());
}
