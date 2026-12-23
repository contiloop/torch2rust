// SPDX-License-Identifier: BSD-3-Clause

//! The matrix product against a triple loop, on every kernel level.

mod common;

use common::{Layout, Matrix, Random, TestFloat, Threads, capabilities, check_product};
use torch2rust_c10::ErrorKind;
use torch2rust_cpu::engine::CpuCapability;
use torch2rust_cpu::gemm::{MatMut, MatRef, gemm, gemm_with};

/// Small integers, whose products and sums are exact in every type. So the result must be exact
/// too, whatever the order of the additions.
fn small_integers(seed: u64) -> impl FnMut(usize, usize) -> f64 {
    let mut random = Random::new(seed);
    move |_, _| random.below(9) as f64 - 4.0
}

fn reals(seed: u64) -> impl FnMut(usize, usize) -> f64 {
    let mut random = Random::new(seed);
    move |_, _| random.real()
}

/// Checks one shape with exact numbers. The guards are NaN, so a value from outside of `A` or `B`
/// would show in the result.
fn check_exact<T: TestFloat>(
    capability: CpuCapability,
    (m, n, k): (usize, usize, usize),
    layouts: [Layout; 3],
    (alpha, beta): (f64, f64),
) {
    let a = Matrix::<T>::new(layouts[0], m, k, T::NAN, small_integers(1));
    let b = Matrix::<T>::new(layouts[1], k, n, T::NAN, small_integers(2));
    let c = Matrix::<T>::new(layouts[2], m, n, T::from_f64(-77.0), small_integers(3));
    let context = format!(
        "{} {} m={m} n={n} k={k} {layouts:?} alpha={alpha} beta={beta}",
        capability.name(),
        std::any::type_name::<T>(),
    );
    check_product(capability, alpha, &a, &b, beta, &c, true, &context);
}

fn check_both(
    capability: CpuCapability,
    shape: (usize, usize, usize),
    layouts: [Layout; 3],
    scales: (f64, f64),
) {
    check_exact::<f32>(capability, shape, layouts, scales);
    check_exact::<f64>(capability, shape, layouts, scales);
}

const ROWS: [Layout; 3] = [Layout::Rows; 3];

/// Every small size, so every way in which a tile can be cut.
#[test]
fn every_small_size() {
    let _threads = Threads::set(1);
    for capability in capabilities() {
        for m in 0..=20 {
            for n in 0..=27 {
                for k in [0, 1, 2, 3, 5, 8, 17] {
                    check_both(capability, (m, n, k), ROWS, (1.0, 0.0));
                    check_both(capability, (m, n, k), ROWS, (1.0, 1.0));
                }
            }
        }
    }
}

/// Sizes next to the widths of all tiles and panels: 4, 8, 12, 16, 32 and 64.
#[test]
fn around_the_tile_sizes() {
    let _threads = Threads::set(1);
    let sizes = [7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 127, 128, 129];
    for capability in capabilities() {
        for m in sizes {
            for n in sizes {
                let k = [16, 33, 70][(m + n) % 3];
                let beta = [0.0, 1.0][(m / 4 + n) % 2];
                check_both(capability, (m, n, k), ROWS, (1.0, beta));
            }
        }
    }
}

#[test]
fn every_layout() {
    let _threads = Threads::set(1);
    for capability in capabilities() {
        for a in Layout::ALL {
            for b in Layout::ALL {
                for c in Layout::ALL {
                    for (shape, scales) in [
                        ((5, 7, 3), (1.0, 0.0)),
                        ((19, 35, 21), (1.0, 1.0)),
                        ((66, 70, 67), (-2.0, 0.5)),
                    ] {
                        check_both(capability, shape, [a, b, c], scales);
                    }
                }
            }
        }
    }
}

#[test]
fn every_scale() {
    let _threads = Threads::set(1);
    for capability in capabilities() {
        for alpha in [0.0, 1.0, -1.0, 0.5, 3.0] {
            for beta in [0.0, 1.0, -1.0, 0.25, 2.0] {
                for shape in [(1, 1, 1), (3, 5, 2), (20, 18, 30), (70, 90, 40), (40, 1, 9)] {
                    for c in [Layout::Rows, Layout::Columns, Layout::Sparse] {
                        check_both(
                            capability,
                            shape,
                            [Layout::Rows, Layout::Columns, c],
                            (alpha, beta),
                        );
                    }
                }
            }
        }
    }
}

/// Vectors take their own path.
#[test]
fn vectors() {
    for threads in [1, 3] {
        let _threads = Threads::set(threads);
        for capability in capabilities() {
            for size in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 64, 100, 257, 1000] {
                for other in [1, 2, 5, 8, 9, 31, 300] {
                    for a in Layout::ALL {
                        for x in [Layout::Rows, Layout::Columns, Layout::Sparse, Layout::Reversed] {
                            let scales = [(1.0, 0.0), (1.0, 1.0), (2.0, -1.0)][(size + other) % 3];
                            check_both(capability, (size, 1, other), [a, x, x], scales);
                            check_both(capability, (1, size, other), [x, a, x], scales);
                        }
                    }
                }
            }
        }
    }
}

/// Sizes next to the largest block in one dimension at a time, with one and several threads. Far
/// apart rows make the kernels pack operands that they could read in place.
#[test]
fn around_the_block_sizes() {
    for threads in [1, 2, 8] {
        let _threads = Threads::set(threads);
        for capability in capabilities() {
            for size in [255, 256, 257, 511, 513, 1023, 1024, 1025, 2047, 2049] {
                for shape in [(size, 40, 35), (37, size, 34), (33, 70, size)] {
                    for layouts in [
                        ROWS,
                        [Layout::Columns, Layout::Rows, Layout::Rows],
                        [Layout::Rows, Layout::Columns, Layout::PaddedRows],
                        [Layout::Columns, Layout::Columns, Layout::Columns],
                    ] {
                        check_both(capability, shape, layouts, (1.0, 1.0));
                    }
                }
            }
        }
    }
}

/// Products that are divided among threads and packed in chunks.
#[test]
fn large_products_on_several_threads() {
    for threads in [2, 5, 8, 12] {
        let _threads = Threads::set(threads);
        for capability in capabilities() {
            for (shape, layouts) in [
                ((300, 310, 290), ROWS),
                ((513, 200, 1100), [Layout::Columns, Layout::Columns, Layout::Rows]),
                ((130, 2100, 260), [Layout::Rows, Layout::PaddedRows, Layout::PaddedColumns]),
            ] {
                check_exact::<f32>(capability, shape, layouts, (1.0, 0.0));
                check_exact::<f64>(capability, shape, layouts, (3.0, 1.0));
            }
        }
    }
}

#[test]
fn packs_operands_that_lie_far_apart() {
    let _threads = Threads::set(4);
    // One row in 8 MiB / 200 bytes, so that the distance over all rows is above the limit.
    let stride = 12_000;
    let (m, n, k) = (270, 300, 200);
    let mut a = vec![f32::NAN; stride * k];
    let mut b = vec![f32::NAN; stride * k];
    let mut random = Random::new(5);
    for l in 0..k {
        for i in 0..m {
            a[l * stride + i] = random.below(9) as f32 - 4.0;
        }
        for j in 0..n {
            b[l * stride + j] = random.below(9) as f32 - 4.0;
        }
    }
    for capability in capabilities() {
        let mut c = vec![0f32; m * n];
        gemm_with(
            capability,
            1.0,
            MatRef::new(&a, k, m, stride, 1).unwrap().t(),
            MatRef::new(&b, k, n, stride, 1).unwrap(),
            0.0,
            MatMut::new(&mut c, m, n, n, 1).unwrap(),
        )
        .unwrap();
        for i in 0..m {
            for j in 0..n {
                let sum: f32 = (0..k).map(|l| a[l * stride + i] * b[l * stride + j]).sum();
                assert_eq!(c[i * n + j], sum, "{} ({i}, {j})", capability.name());
            }
        }
    }
}

fn check_reals<T: TestFloat>(shape: (usize, usize, usize), scales: (f64, f64)) {
    let (m, n, k) = shape;
    let a = Matrix::<T>::new(Layout::Rows, m, k, T::NAN, reals(1));
    let b = Matrix::<T>::new(Layout::Rows, k, n, T::NAN, reals(2));
    let c = Matrix::<T>::new(Layout::Rows, m, n, T::ZERO, reals(3));
    for capability in capabilities() {
        let context = format!("{} {} {shape:?}", capability.name(), std::any::type_name::<T>());
        check_product(capability, scales.0, &a, &b, scales.1, &c, false, &context);
    }
}

#[test]
fn rounding_errors_stay_within_the_bound() {
    let _threads = Threads::set(4);
    for shape in [(1, 1, 5000), (3, 4, 5), (17, 90, 64), (100, 1, 300), (90, 80, 1500), (260, 250, 270)]
    {
        for scales in [(1.0, 0.0), (0.3, 1.7)] {
            check_reals::<f32>(shape, scales);
            check_reals::<f64>(shape, scales);
        }
    }
}

/// NaN and infinity reach exactly the elements that they reach on paper, and old contents of `C`
/// count only if `beta` is not zero.
#[test]
fn special_values() {
    fn check<T: TestFloat>(special: f64, (m, n, k): (usize, usize, usize)) {
        let mut random = Random::new(m as u64);
        for capability in capabilities() {
            for (in_a, in_b, in_c) in
                [(true, false, false), (false, true, false), (true, true, false), (false, false, true)]
            {
                for (alpha, beta) in [(1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (0.0, 1.0), (2.0, 3.0)] {
                    let place = [random.below(m), random.below(n), random.below(k)];
                    let mut values = small_integers(4);
                    // The special value at one element, given as pairs of a dimension and an index.
                    let mut with = |is_here: bool, i: (usize, usize), j: (usize, usize)| {
                        let value = values(0, 0);
                        let is_place = place[i.0] == i.1 && place[j.0] == j.1;
                        if is_here && is_place { special } else { value }
                    };
                    let a = Matrix::<T>::new(Layout::Rows, m, k, T::ZERO, |i, l| {
                        with(in_a, (0, i), (2, l))
                    });
                    let b = Matrix::<T>::new(Layout::Rows, k, n, T::ZERO, |l, j| {
                        with(in_b, (2, l), (1, j))
                    });
                    let c = Matrix::<T>::new(Layout::Rows, m, n, T::ZERO, |i, j| {
                        with(in_c, (0, i), (1, j))
                    });
                    let context = format!(
                        "{} {special} at {place:?} in {in_a} {in_b} {in_c}, {alpha} {beta}, {m} {n} {k}",
                        capability.name()
                    );
                    check_product(capability, alpha, &a, &b, beta, &c, true, &context);
                }
            }
        }
    }
    let _threads = Threads::set(1);
    for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for shape in [(1, 1, 1), (3, 5, 4), (9, 14, 7), (37, 70, 20), (64, 10, 33), (50, 1, 20)] {
            check::<f32>(special, shape);
            check::<f64>(special, shape);
        }
    }
}

/// A zero-size inner dimension gives `beta * C`, and empty results touch nothing.
#[test]
fn empty_products() {
    let _threads = Threads::set(1);
    for capability in capabilities() {
        for shape in [(0, 0, 0), (0, 5, 3), (5, 0, 3), (4, 6, 0), (1, 1, 0), (0, 0, 7), (0, 1, 1)] {
            for beta in [0.0, 1.0, 2.0] {
                check_both(capability, shape, ROWS, (1.0, beta));
            }
        }
    }
}

#[test]
fn rejects_shapes_that_do_not_match() {
    let data = [1f32; 12];
    let a = MatRef::new(&data, 3, 4, 4, 1).unwrap();
    let mut c = [0f32; 9];
    let error = gemm(1.0, a, a, 0.0, MatMut::new(&mut c, 3, 3, 3, 1).unwrap()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    assert_eq!(error.message(), "mat1 and mat2 shapes cannot be multiplied (3x4 and 3x4)");
    assert!(gemm(1.0, a, a.t(), 0.0, MatMut::new(&mut c, 2, 3, 3, 1).unwrap()).is_err());
    assert_eq!(c, [0.0; 9]);
}

#[test]
fn views_stay_inside_their_slice() {
    let mut data = [0f32; 12];
    assert!(MatRef::new(&data, 3, 4, 4, 1).is_ok());
    assert!(MatRef::new(&data, 3, 4, 5, 1).is_err());
    assert!(MatRef::new(&data, 4, 4, 4, 1).is_err());
    assert!(MatRef::new(&data, 2, 2, usize::MAX, 1).is_err());
    assert!(MatRef::new(&data, 3, usize::MAX, 4, usize::MAX).is_err());
    assert!(MatRef::new(&data, 0, 100, 1, 1).is_ok());
    // An expanded tensor can be read but not written.
    assert!(MatRef::new(&data, 100, 12, 0, 1).is_ok());
    assert!(MatMut::new(&mut data, 100, 12, 0, 1).is_err());
    assert!(MatMut::new(&mut data, 3, 4, 3, 1).is_err());
    assert!(MatMut::new(&mut data, 2, 3, 1, 2).is_ok());
    assert!(MatMut::new(&mut data, 3, 3, 1, 2).is_err());
    assert!(MatMut::new(&mut data, 1, 12, 0, 1).is_ok());
}

#[test]
fn expanded_operands() {
    let _threads = Threads::set(1);
    let (row, column) = ([1f32, 2.0, 3.0], [1f32, -1.0, 2.0]);
    for capability in capabilities() {
        // Every row of `a` is (1, 2, 3), every column of `b` is (1, -1, 2).
        let a = MatRef::new(&row, 40, 3, 0, 1).unwrap();
        let b = MatRef::new(&column, 3, 50, 1, 0).unwrap();
        let mut c = vec![0f32; 2000];
        gemm_with(capability, 1.0, a, b, 0.0, MatMut::new(&mut c, 40, 50, 50, 1).unwrap()).unwrap();
        assert!(c.iter().all(|c| *c == 5.0), "{}", capability.name());
    }
}

/// The variable is read once per process, so a child process runs a product with each value and
/// prints which level it used.
#[test]
fn environment_variable_selects_the_level() {
    const CHILD: &str = "TORCH2RUST_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let mut c = [0f32];
        let one = MatRef::new(&[3f32], 1, 1, 1, 1).unwrap();
        gemm(1.0, one, one, 0.0, MatMut::new(&mut c, 1, 1, 1, 1).unwrap()).unwrap();
        assert_eq!(c, [9.0]);
        println!("level={}", torch2rust_cpu::engine::get_cpu_capability().name());
        return;
    }
    let level_with = |value: Option<&str>| {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["environment_variable_selects_the_level", "--exact", "--nocapture"]);
        command.env(CHILD, "1").env_remove("TORCH2RUST_CPU_CAPABILITY");
        if let Some(value) = value {
            command.env("TORCH2RUST_CPU_CAPABILITY", value);
        }
        let output = command.output().unwrap();
        assert!(output.status.success());
        let (stdout, stderr) = (
            String::from_utf8(output.stdout).unwrap(),
            String::from_utf8(output.stderr).unwrap(),
        );
        let level = stdout.split("level=").nth(1).unwrap().split_whitespace().next().unwrap();
        (level.to_owned(), stderr.contains("ignoring TORCH2RUST_CPU_CAPABILITY"))
    };
    let (best, _) = level_with(None);
    assert_ne!(best, "default");
    for capability in CpuCapability::ALL {
        let expected = if capability.is_available() { capability.name() } else { best.as_str() };
        let (level, has_warned) = level_with(Some(capability.name()));
        assert_eq!(level, expected);
        assert_eq!(has_warned, !capability.is_available());
    }
    assert_eq!(level_with(Some("fast")), (best, true));
}
