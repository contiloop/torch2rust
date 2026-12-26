// SPDX-License-Identifier: BSD-3-Clause

//! Infinities and the sign of a zero, which are easily lost: a compiler may take `x * 0` for `0`, and
//! CubeCL does so before Metal sees the kernel.

mod common;

use common::gpu;
use parking_lot::Mutex;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, Result, Scalar, ScalarType};

const INF: f32 = f32::INFINITY;

fn turn() -> Option<parking_lot::MutexGuard<'static, ()>> {
    static TURN: Mutex<()> = Mutex::new(());
    gpu().map(|_| TURN.lock())
}

/// The device, for a test that has its turn.
fn device() -> Device {
    gpu().expect("there is a GPU")
}

/// Numbers of elements around those at which a kernel changes its method: a thread corrects for
/// rounding above 8, groups share the work from 512 on, and above 32,768 in several rounds.
const LENGTHS: [usize; 12] = [2, 3, 7, 8, 9, 10, 33, 511, 512, 513, 32_768, 32_769];

/// Ones with other numbers in some places.
fn ones_with(length: usize, special: &[(usize, f32)]) -> Vec<f32> {
    let mut values = vec![1.0; length];
    special.iter().for_each(|(place, value)| values[*place] = *value);
    values
}

type Operator = fn(&Tensor) -> Result<Tensor>;

/// Operators that add up the elements of a matrix along its rows, with a name.
const SUMS: &[(&str, Operator)] = &[
    ("sum", |x| ops::sum_dim_intlist::call(x, Some(&[1]), false, None)),
    ("sum of all", |x| ops::sum::call(x, None)),
    ("mean", |x| ops::mean_dim::call(x, Some(&[1]), false, None)),
    ("mm", |x| ops::mm::call(x, &ops::ones_like::call(&x.t(), None, None, None, None, None)?)),
    ("mv", |x| {
        let ones = ops::select::call(x, 0, 0)?;
        ops::mv::call(x, &ops::ones_like::call(&ones, None, None, None, None, None)?)
    }),
    ("dot", |x| {
        let row = ops::select::call(x, 0, 0)?;
        ops::dot::call(&row, &ops::ones_like::call(&row, None, None, None, None, None)?)
    }),
];

/// Those that add up numbers without a sign, or their distances from the mean.
const NORMS: &[(&str, Operator)] =
    &[("norm 1", |x| norm(x, 1.0)), ("norm 2", |x| norm(x, 2.0)), ("norm 3", |x| norm(x, 3.0))];

const VARIANCES: &[(&str, Operator)] = &[
    ("var", |x| ops::var_correction::call(x, Some(&[1]), None, false)),
    ("std", |x| ops::std_correction::call(x, Some(&[1]), None, false)),
];

fn norm(x: &Tensor, p: f64) -> Result<Tensor> {
    ops::linalg_vector_norm::call(x, Scalar::Double(p), Some(&[1]), false, None)
}

/// The operator on a matrix whose rows are all the same, on the GPU.
fn on_gpu(operator: Operator, row: &[f32], rows: usize) -> Vec<f32> {
    let x = Tensor::from_slice(&row.repeat(rows), [rows as i64, row.len() as i64]).to(device());
    operator(&x).unwrap().to_vec()
}

fn check(operators: &[(&str, Operator)], special: &[(usize, f32)], length: usize, expected: f32) {
    let row = ones_with(length, special);
    for (name, operator) in operators {
        for rows in [1, 3] {
            let results = on_gpu(*operator, &row, rows);
            let is_right = |x: &f32| *x == expected || (x.is_nan() && expected.is_nan());
            assert!(
                results.iter().all(is_right),
                "{name} of {rows} rows with {length} elements and {special:?}: {results:?} \
                 instead of {expected}"
            );
        }
    }
}

#[test]
fn an_infinity_stays_infinite_in_a_sum() {
    let Some(_turn) = turn() else { return };
    for length in LENGTHS {
        for place in [0, length / 2, length - 1] {
            for infinity in [INF, -INF] {
                check(SUMS, &[(place, infinity)], length, infinity);
                check(NORMS, &[(place, infinity)], length, INF);
                check(VARIANCES, &[(place, infinity)], length, f32::NAN);
            }
            check(SUMS, &[(place, f32::NAN)], length, f32::NAN);
        }
        check(SUMS, &[(0, INF), (length - 1, INF)], length, INF);
        // Nothing says which of the two is larger.
        check(SUMS, &[(0, INF), (length - 1, -INF)], length, f32::NAN);
        check(SUMS, &[(0, -INF), (length / 2, INF)], length, f32::NAN);
    }
}

/// Many outputs with many elements each go to single threads, however long the rows are.
#[test]
fn an_infinity_stays_infinite_in_many_long_sums() {
    let Some(_turn) = turn() else { return };
    for (special, expected) in [(&[(300, INF)][..], INF), (&[(0, INF), (599, -INF)], f32::NAN)] {
        let results = on_gpu(SUMS[0].1, &ones_with(600, special), 5000);
        assert!(results.iter().all(|x| *x == expected || (x.is_nan() && expected.is_nan())));
    }
}

/// A sum can also become infinite, and stays it.
#[test]
fn a_sum_can_overflow() {
    let Some(_turn) = turn() else { return };
    for length in LENGTHS {
        let special = [(0, f32::MAX), (1, f32::MAX)];
        check(&SUMS[..2], &special, length, INF);
    }
}

/// The correction for rounding still works: the small numbers would vanish next to the large one.
#[test]
fn small_numbers_add_up_next_to_a_large_one() {
    let Some(_turn) = turn() else { return };
    let row = ones_with(500, &[(0, 16_777_216.0)]);
    assert_eq!(on_gpu(SUMS[0].1, &row, 2), [16_777_715.0; 2]);
}

#[test]
fn a_rounded_quotient_keeps_the_sign_of_a_zero() {
    let Some(_turn) = turn() else { return };
    let a = Tensor::from_slice(&[0.0f32, -0.0, 0.0, -0.0, 0.5, -0.5, 3.0], [7]);
    let b = Tensor::from_slice(&[2.0f32, 2.0, -2.0, -2.0, 2.0, -2.0, INF], [7]);
    let divide = |a: &Tensor, b: &Tensor| {
        let quotient = ops::div_tensor_mode::call(a, b, Some("floor")).unwrap();
        quotient.to_vec::<f32>().into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let expected = [0.0f32, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0].map(f32::to_bits);
    assert_eq!(divide(&a, &b), expected, "on the CPU");
    assert_eq!(divide(&a.to(device()), &b.to(device())), expected);
}

/// As on the CPU, the mean of a channel with an infinity is infinite, and its variance is NaN.
#[test]
fn an_infinity_stays_infinite_in_a_batch_norm() {
    let Some(_turn) = turn() else { return };
    for length in LENGTHS {
        for place in [0, length / 2, length - 1] {
            let mut values = ones_with(2 * length, &[]);
            values[length + place] = -INF;
            let x = Tensor::from_slice(&values, [1, 2, length as i64]).to(device());
            let running = || Tensor::from_slice(&[0f32; 2], [2]).to(device());
            let (mean, var) = (running(), running());
            let (mean_of, var_of) = (Some(&mean), Some(&var));
            let (out, ..) =
                ops::native_batch_norm::call(&x, None, None, mean_of, var_of, true, 1.0, 1e-5)
                    .unwrap();
            assert_eq!(mean.to_vec::<f32>(), [1.0, -INF], "{length} {place}");
            let var = var.to_vec::<f32>();
            assert!(var[0] == 0.0 && var[1].is_nan(), "{length} {place}: {var:?}");
            let out = out.to_vec::<f32>();
            assert!(out[..length].iter().all(|x| *x == 0.0), "{length} {place}");
            assert!(out[length..].iter().all(|x| x.is_nan()), "{length} {place}");
        }
    }
}

/// Small-k GPU topk handles equal values, NaNs, offset/neg views, and a million elements.
#[test]
fn topk_handles_ties_nans_views_and_a_million_elements() {
    let Some(_turn) = turn() else { return };
    let dev = device();
    let raw = [1.0f32, f32::NAN, 3.0, 3.0, -0.0, 0.0, f32::NAN, 2.0, 3.0, -1.0];
    let x = Tensor::from_slice(&raw, [10]).to(dev);
    let (v, i) = ops::topk::call(&x, 5, 0, true, true).unwrap();
    let vals = v.to_vec::<f32>();
    assert!(vals[0].is_nan() && vals[1].is_nan());
    assert_eq!(&vals[2..], &[3.0, 3.0, 3.0]);
    assert_eq!(i.to_vec::<i64>(), [1, 6, 2, 3, 8]);

    let (v, i) = ops::topk::call(&x, 5, 0, false, true).unwrap();
    assert_eq!(v.to_vec::<f32>(), [-1.0, -0.0, 0.0, 1.0, 2.0]);
    assert_eq!(i.to_vec::<i64>(), [9, 4, 5, 0, 7]);

    // Non-zero storage offset view and negative view.
    let slice = ops::narrow::call(&x, 0, 2, 6).unwrap();
    let (v, i) = ops::topk::call(&slice, 3, 0, true, true).unwrap();
    let vals = v.to_vec::<f32>();
    assert!(vals[0].is_nan());
    assert_eq!(&vals[1..], &[3.0, 3.0]);
    assert_eq!(i.to_vec::<i64>(), [4, 0, 1]);

    let neg =
        ops::neg::call(&Tensor::from_slice(&[5.0f32, 1.0, 4.0, 2.0, 3.0], [5]).to(dev)).unwrap();
    let (v, i) = ops::topk::call(&neg, 2, 0, true, true).unwrap();
    assert_eq!(v.to_vec::<f32>(), [-1.0, -2.0]);
    assert_eq!(i.to_vec::<i64>(), [1, 3]);

    // A million unique values across multiple reduction stages.
    let data: Vec<f32> = (0..1_000_000u64).map(|n| ((n * 999_983) % 1_000_000) as f32).collect();
    let big = Tensor::from_vec(data, [1_000_000]).to(dev);
    for k in [1i64, 10, 32] {
        let (v, i) = ops::topk::call(&big, k, 0, true, true).unwrap();
        let expected_v: Vec<f32> = (0..k).map(|j| (999_999 - j) as f32).collect();
        assert_eq!(v.to_vec::<f32>(), expected_v);
        let idxs = i.to_vec::<i64>();
        for (j, &idx) in idxs.iter().enumerate() {
            assert_eq!((idx as u64 * 999_983) % 1_000_000, (999_999 - j as u64));
        }
    }
}

/// PyTorch counts these weights in `float64` on the CPU and `cuda`. Its `mps` cuts them to whole numbers.
#[test]
fn bfloat16_weights_of_bins_keep_their_fractions() {
    let Some(_turn) = turn() else { return };
    let x = Tensor::from_slice(&[3i64, 2, 3, 0, 3], [5]);
    let weights = Tensor::from_slice(&[0.5f32, 1.5, 2.5, 3.5, 0.25], [5]);
    let count = |x: &Tensor| {
        let weights = weights.to(x.device()).to(ScalarType::BFloat16);
        ops::bincount::call(x, Some(&weights), 0).unwrap().to(ScalarType::Float).to_vec::<f32>()
    };
    assert_eq!(count(&x), [3.5, 0.0, 1.5, 3.25]);
    assert_eq!(count(&x.to(device())), count(&x));
}
