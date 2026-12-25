// SPDX-License-Identifier: BSD-3-Clause

//! The matrix product against a triple loop, on every kernel level.

mod common;

use common::{Layout, Matrix, Random, TestFloat, Threads, capabilities, check_product};
use torch2rust_c10::ErrorKind;
use torch2rust_cpu::engine::CpuCapability;
use torch2rust_cpu::gemm::{
    BatchMut, BatchRef, MatMut, MatRef, Numeric, TransposeType, bmm, gemm, gemm_on_own_kernel,
    gemm_with,
};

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
    check_product(capability, [&a, &b, &c], (alpha, beta), true, &context);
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

/// Columns that are packed and divided among threads, down to a part of a panel for each.
#[test]
fn few_columns_on_several_threads() {
    for threads in [2, 3, 5] {
        let _threads = Threads::set(threads);
        for capability in capabilities() {
            for n in [33, 48, 64, 97, 128, 130] {
                for m in [33, 64] {
                    let layouts = [Layout::Rows, Layout::Columns, Layout::Rows];
                    check_both(capability, (m, n, 600), layouts, (1.0, 1.0));
                }
            }
        }
    }
}

/// Rows of 4 KiB, which evict each other from a cache.
#[test]
fn rows_that_are_a_power_of_two_apart() {
    for threads in [1, 3] {
        let _threads = Threads::set(threads);
        for capability in capabilities() {
            for layouts in [ROWS, [Layout::Rows, Layout::Columns, Layout::Rows]] {
                check_both(capability, (150, 100, 1024), layouts, (1.0, 0.0));
                check_both(capability, (150, 1024, 100), layouts, (1.0, 0.0));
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
        check_product(capability, [&a, &b, &c], scales, false, &context);
    }
}

#[test]
fn rounding_errors_stay_within_the_bound() {
    let _threads = Threads::set(4);
    for shape in
        [(1, 1, 5000), (3, 4, 5), (17, 90, 64), (100, 1, 300), (90, 80, 1500), (260, 250, 270)]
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
            for (in_a, in_b, in_c) in [
                (true, false, false),
                (false, true, false),
                (true, true, false),
                (false, false, true),
            ] {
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
                    check_product(capability, [&a, &b, &c], (alpha, beta), true, &context);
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
        let (stdout, stderr) =
            (String::from_utf8(output.stdout).unwrap(), String::from_utf8(output.stderr).unwrap());
        let level = stdout.split("level=").nth(1).unwrap().split_whitespace().next().unwrap();
        (level.to_owned(), stderr.contains("ignoring TORCH2RUST_CPU_CAPABILITY"))
    };
    let (best, _) = level_with(None);
    let expected = CpuCapability::ALL.into_iter().rfind(|capability| capability.is_available());
    assert_eq!(best, expected.unwrap().name());
    for capability in CpuCapability::ALL {
        let expected = if capability.is_available() { capability.name() } else { best.as_str() };
        let (level, has_warned) = level_with(Some(capability.name()));
        assert_eq!(level, expected);
        assert_eq!(has_warned, !capability.is_available());
    }
    assert_eq!(level_with(Some("fast")), (best, true));
}

/// Integers wrap, so numbers of any size have one right result.
#[test]
fn integers() {
    fn check<T: Numeric + std::fmt::Debug>(from: impl Fn(u64) -> T) {
        let mut random = Random::new(9);
        for (m, n, k) in [(1, 1, 1), (3, 5, 4), (17, 1, 9), (1, 33, 8), (40, 70, 130), (5, 6, 0)] {
            for is_transposed in [false, true] {
                for (alpha, beta) in [(1, 0), (1, 1), (0, 3), (5, 7)] {
                    let mut values =
                        |len: usize| (0..len).map(|_| from(random.next())).collect::<Vec<T>>();
                    let (a, b, old) = (values(m * k), values(k * n), values(m * n));
                    let (alpha, beta) = (from(alpha), from(beta));
                    // The same numbers, read by rows or by columns.
                    let view = |data, rows, columns| {
                        if is_transposed {
                            MatRef::new(data, rows, columns, 1, rows).unwrap()
                        } else {
                            MatRef::new(data, rows, columns, columns, 1).unwrap()
                        }
                    };
                    let mut c = old.clone();
                    let result = MatMut::new(&mut c, m, n, n, 1).unwrap();
                    gemm(alpha, view(&a, m, k), view(&b, k, n), beta, result).unwrap();
                    let at = |i: usize, j: usize, rows: usize, columns: usize| {
                        if is_transposed { i + j * rows } else { i * columns + j }
                    };
                    for i in 0..m {
                        for j in 0..n {
                            let mut sum = beta.times(old[i * n + j]);
                            for l in 0..k {
                                let product = a[at(i, l, m, k)].times(b[at(l, j, k, n)]);
                                sum = sum.plus(alpha.times(product));
                            }
                            assert_eq!(c[i * n + j], sum, "{m} {n} {k} {is_transposed} ({i}, {j})");
                        }
                    }
                }
            }
        }
    }
    for threads in [1, 4] {
        let _threads = Threads::set(threads);
        check(|x| x as i64);
        check(|x| x as i32);
        check(|x| x as i16);
        check(|x| x as i8);
        check(|x| x as u8);
    }
}

#[test]
fn batches() {
    fn check<T: TestFloat>(count: usize, (m, n, k): (usize, usize, usize), is_shared: bool) {
        let mut random = Random::new(count as u64);
        let mut values = |len| -> Vec<T> {
            (0..len).map(|_| T::from_f64(random.below(9) as f64 - 4.0)).collect()
        };
        // Gaps between the matrices, except for the shared case, which is computed as one product.
        let gap = if is_shared { 0 } else { 11 };
        let (step_a, step_c) = (m * k + gap, m * n + gap);
        let step_b = if is_shared { 0 } else { k * n + gap };
        let a = values(count * step_a);
        let b = values(count * step_b + k * n);
        let old = values(count * step_c);
        for (alpha, beta) in [(1.0, 0.0), (2.0, 1.0)] {
            let mut c = old.clone();
            bmm(
                T::from_f64(alpha),
                BatchRef::new(&a, (count, step_a), m, k, k, 1).unwrap(),
                // By columns.
                BatchRef::new(&b, (count, step_b), k, n, 1, k).unwrap(),
                T::from_f64(beta),
                BatchMut::new(&mut c, (count, step_c), m, n, n, 1).unwrap(),
            )
            .unwrap();
            for (index, (c, old)) in c.iter().zip(&old).enumerate() {
                let (batch, i, j) = (index / step_c, index % step_c / n, index % step_c % n);
                let expected = if index % step_c >= m * n {
                    old.to_f64()
                } else {
                    let sum: f64 = (0..k)
                        .map(|l| {
                            let a = a[batch * step_a + i * k + l].to_f64();
                            a * b[batch * step_b + j * k + l].to_f64()
                        })
                        .sum();
                    alpha * sum + beta * old.to_f64()
                };
                assert_eq!(c.to_f64(), expected, "{count} {m} {n} {k} {is_shared} {index}");
            }
        }
    }
    for threads in [1, 3, 8] {
        let _threads = Threads::set(threads);
        for count in [0, 1, 2, 7, 50] {
            for shape in [(1, 1, 1), (3, 4, 5), (16, 16, 16), (30, 20, 70), (70, 1, 40)] {
                for is_shared in [false, true] {
                    check::<f32>(count, shape, is_shared);
                    check::<f64>(count, shape, is_shared);
                }
            }
        }
        check::<f32>(3, (300, 400, 350), false);
    }
}

#[test]
fn batches_check_their_shapes() {
    let data = [1f32; 24];
    let mut result = [0f32; 24];
    let a = BatchRef::new(&data, (2, 12), 3, 4, 4, 1).unwrap();
    let b = BatchRef::new(&data, (2, 12), 4, 3, 3, 1).unwrap();
    let mut run = |a, b, count| {
        bmm(1.0, a, b, 0.0, BatchMut::new(&mut result, (count, 9), 3, 3, 3, 1).unwrap())
    };
    assert!(run(a, b, 2).is_ok());
    assert!(run(a, a, 2).is_err());
    assert!(run(a, b, 1).is_err());
    assert!(BatchRef::new(&data, (2, 13), 3, 4, 4, 1).is_err());
    assert!(BatchRef::new(&data, (3, 12), 3, 4, 4, 1).is_err());
    assert!(BatchRef::new(&data, (100, 0), 3, 4, 4, 1).is_ok());
    assert!(BatchRef::new(&data, (usize::MAX, 2), 1, 1, 1, 1).is_err());
    assert!(BatchMut::new(&mut result, (2, 8), 3, 3, 3, 1).is_err());
    assert!(BatchMut::new(&mut result, (2, 0), 3, 3, 3, 1).is_err());
    assert!(BatchMut::new(&mut result, (0, 0), 3, 3, 3, 1).is_ok());
}

/// The interface of BLAS stores matrices by columns.
#[test]
fn blas_interface() {
    use TransposeType::{ConjTranspose, NoTranspose, Transpose};
    use torch2rust_cpu::gemm::blas_kernel::{dot_impl, gemv};
    use torch2rust_cpu::gemm::cpu_blas::{self, axpy, copy, gemm_batched_with_stride};
    let _threads = Threads::set(1);
    // A = [1 2 3; 4 5 6] and B = [1 2; 3 4; 5 6], both by columns with an unused row.
    let (a, b) = ([1f64, 4.0, 0.0, 2.0, 5.0, 0.0, 3.0, 6.0], [1f64, 3.0, 5.0, 0.0, 2.0, 4.0, 6.0]);
    // A B = [22 28; 49 64], and B^T A^T is its transpose.
    let mut c = [1f64, 1.0, 9.0, 1.0, 1.0];
    // SAFETY: the sizes and strides describe the arrays above.
    unsafe {
        let (a, b, c) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
        cpu_blas::gemm(NoTranspose, NoTranspose, 2, 2, 3, 1.0, a, 3, b, 4, 1.0, c, 3).unwrap();
    }
    assert_eq!(c, [23.0, 50.0, 9.0, 29.0, 65.0]);
    let mut c = [0f64; 12];
    // SAFETY: as above, with three results that are four elements apart.
    unsafe {
        let (a, b, c) = (b.as_ptr(), a.as_ptr(), c.as_mut_ptr());
        let (ta, tb) = (Transpose, ConjTranspose);
        gemm_batched_with_stride(ta, tb, 3, 2, 2, 3, 1.0, a, 4, 0, b, 3, 0, 0.0, c, 2, 4).unwrap();
    }
    assert_eq!(c, [[22.0, 28.0, 49.0, 64.0]; 3].as_flattened());

    let x = [1f64, 7.0, 10.0, 7.0, 100.0];
    let mut y = [1f64, 0.0, 1.0];
    // SAFETY: `x` has three elements at a distance of two, and `y` two.
    unsafe {
        gemv('N', 2, 3, 1.0, a.as_ptr(), 3, x.as_ptr(), 2, 2.0, y.as_mut_ptr(), 2).unwrap();
        assert_eq!(y, [323.0, 0.0, 656.0]);
        let mut y = [f64::NAN; 3];
        gemv('T', 2, 3, 1.0, a.as_ptr(), 3, x.as_ptr(), 2, 0.0, y.as_mut_ptr(), 1).unwrap();
        assert_eq!(y, [41.0, 52.0, 63.0]);
        assert_eq!(dot_impl(3, x.as_ptr(), 2, x.as_ptr(), 1).unwrap(), 1.0 + 70.0 + 1000.0);
        assert_eq!(dot_impl(0, x.as_ptr(), 1, x.as_ptr(), 1).unwrap(), 0.0);
    }
    let mut y = [1i32, 2, 3, 4];
    // SAFETY: the vectors have as many elements.
    unsafe {
        axpy(2, 3, [10i32, 20].as_ptr(), 1, y.as_mut_ptr(), 2);
        assert_eq!(y, [31, 2, 63, 4]);
        axpy(4, i32::MAX, [2i32; 4].as_ptr(), 1, y.as_mut_ptr(), 1);
        assert_eq!(y, [29, 0, 61, 2]);
        copy(2, [5i32, 6, 7].as_ptr(), 2, y.as_mut_ptr(), 3);
        assert_eq!(y, [5, 0, 61, 7]);
        copy(3, [8i32, 9, 10].as_ptr(), 1, y.as_mut_ptr(), 1);
        assert_eq!(y, [8, 9, 10, 7]);
    }
}

/// Several user threads multiply at once, some within a parallel region of their own.
#[test]
fn several_threads_multiply_at_once() {
    let _threads = Threads::set(8);
    std::thread::scope(|scope| {
        for user in 0..6u64 {
            scope.spawn(move || {
                let shape = [(300, 280, 260), (50, 60, 70), (17, 900, 33)][user as usize % 3];
                let (m, n, k) = shape;
                let a = Matrix::<f32>::new(Layout::Rows, m, k, f32::NAN, small_integers(user));
                let b = Matrix::<f32>::new(Layout::Rows, k, n, f32::NAN, small_integers(user + 9));
                let c = Matrix::<f32>::new(Layout::Rows, m, n, f32::NAN, |_, _| 0.0);
                for capability in capabilities() {
                    let context = format!("{} {shape:?}", capability.name());
                    let check = || {
                        check_product(capability, [&a, &b, &c], (1.0, 0.0), true, &context);
                    };
                    check();
                    torch2rust_cpu::engine::parallel_for(0..3, 1, |_| check());
                }
            });
        }
    });
}

/// Matrices between two pages that cannot be read. An access outside of them ends the process.
#[cfg(unix)]
#[test]
fn accesses_nothing_outside_the_matrices() {
    /// `len` elements that end, or begin, at an unreadable page.
    struct Fenced<T> {
        pages: *mut libc::c_void,
        size: usize,
        data: *mut T,
        len: usize,
    }

    impl<T: TestFloat> Fenced<T> {
        fn new(len: usize, is_at_end: bool) -> Fenced<T> {
            // SAFETY: plain system calls on fresh pages. The elements lie in the pages that stay
            // readable, and zero bytes are valid numbers.
            unsafe {
                let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
                let inner = (len * size_of::<T>()).next_multiple_of(page).max(page);
                let size = inner + 2 * page;
                let (access, flags) = (libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANON);
                let pages = libc::mmap(std::ptr::null_mut(), size, access, flags, -1, 0);
                assert_ne!(pages, libc::MAP_FAILED);
                let first = pages.byte_add(page);
                let access = libc::PROT_READ | libc::PROT_WRITE;
                assert_eq!(libc::mprotect(first, inner, access), 0);
                let gap = if is_at_end { inner - len * size_of::<T>() } else { 0 };
                Fenced { pages, size, data: first.byte_add(gap).cast(), len }
            }
        }

        fn elements(&mut self) -> &mut [T] {
            // SAFETY: `new` made room for them, and they are borrowed from `self`.
            unsafe { std::slice::from_raw_parts_mut(self.data, self.len) }
        }
    }

    impl<T> Drop for Fenced<T> {
        fn drop(&mut self) {
            // SAFETY: the pages come from `mmap`, and nothing borrows them any more.
            unsafe { libc::munmap(self.pages, self.size) };
        }
    }

    fn check<T: TestFloat>((m, n, k): (usize, usize, usize)) {
        for is_at_end in [false, true] {
            let mut a = Fenced::<T>::new(m * k, is_at_end);
            let mut b = Fenced::<T>::new(k * n, is_at_end);
            let mut c = Fenced::<T>::new(m * n, is_at_end);
            a.elements().fill(T::ONE);
            b.elements().fill(T::ONE);
            for capability in capabilities() {
                for layout in 0..8 {
                    fn view<T>(
                        data: &[T],
                        rows: usize,
                        columns: usize,
                        by_rows: bool,
                    ) -> MatRef<'_, T> {
                        let (row, column) = if by_rows { (columns, 1) } else { (1, rows) };
                        MatRef::new(data, rows, columns, row, column).unwrap()
                    }
                    let (row, column) = if layout & 4 == 0 { (n, 1) } else { (1, m) };
                    if layout & 4 == 0 {
                        gemm_on_own_kernel(
                            capability,
                            view(a.elements(), m, k, layout & 1 == 0),
                            view(b.elements(), k, n, layout & 2 == 0),
                            false,
                            MatMut::new(c.elements(), m, n, n, 1).unwrap(),
                        )
                        .unwrap();
                    }
                    gemm_with(
                        capability,
                        T::ONE,
                        view(a.elements(), m, k, layout & 1 == 0),
                        view(b.elements(), k, n, layout & 2 == 0),
                        T::from_f64((layout % 2) as f64),
                        MatMut::new(c.elements(), m, n, row, column).unwrap(),
                    )
                    .unwrap();
                }
            }
        }
    }

    for threads in [1, 4] {
        let _threads = Threads::set(threads);
        for m in [1, 3, 8, 13, 16, 21, 40, 70] {
            for n in [1, 2, 7, 12, 17, 33, 50, 64, 67] {
                for k in [1, 5, 18, 66] {
                    check::<f32>((m, n, k));
                    check::<f64>((m, n, k));
                }
            }
        }
        for shape in [
            (270, 310, 290),
            // Large enough for the kernels of the matrix unit for vectors.
            (201, 1, 70),
            (131, 1, 77),
            (300, 2, 65),
            (3, 270, 90),
            (1, 1, 9001),
            (1, 1000, 9),
        ] {
            check::<f32>(shape);
            check::<f64>(shape);
        }
    }
}
