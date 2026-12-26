// SPDX-License-Identifier: BSD-3-Clause

//! Commands that become one kernel, and those that must not. Every program here runs with and without
//! joined kernels and has to give the same bits, because the steps of a joined kernel are the same
//! computations. `crates/torch2rust-autograd/tests/gpu_joining.rs` has the cases with gradients.

mod common;

use common::{MPS, has_gpu};
use parking_lot::{Mutex, MutexGuard};
use std::time::{Duration, Instant};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, ScalarType};
use torch2rust_gpu::commands::{CommandCounts, Joining, set_joining, try_counts};
use torch2rust_gpu::mps;

/// The tests take turns, because the switch and the counters belong to the whole process.
struct Turn(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Drop for Turn {
    fn drop(&mut self) {
        set_joining(Joining::On);
    }
}

fn turn() -> Option<Turn> {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock();
    has_gpu().then_some(Turn(turn))
}

fn counts() -> CommandCounts {
    try_counts(MPS).unwrap()
}

/// How many commands the function makes, and how many of them are joined into how many kernels.
fn count<R>(function: impl FnOnce() -> R) -> (R, [u64; 3]) {
    let before = counts();
    let result = function();
    let after = counts();
    let commands = after.commands - before.commands;
    let joined = after.joined - before.joined;
    let kernels = after.encoded - before.encoded - (commands - joined);
    (result, [commands, joined, kernels])
}

fn numbers(sizes: &[i64]) -> Tensor {
    let count = sizes.iter().product::<i64>();
    let values: Vec<f32> = (0..count).map(|i| ((i * 37 + 11) % 101 - 50) as f32 / 16.0).collect();
    Tensor::from_vec(values, sizes).to(MPS)
}

/// The type, the sizes and the elements of a tensor as numbers that can be compared. All NaN are equal.
fn bits(tensor: &Tensor) -> (ScalarType, Vec<i64>, Vec<u64>) {
    let elements = match tensor.dtype() {
        dtype if dtype.is_floating_type() => {
            let to_bits = |x: f32| if x.is_nan() { u64::MAX } else { x.to_bits().into() };
            tensor.to(ScalarType::Float).to_vec::<f32>().into_iter().map(to_bits).collect()
        }
        _ => tensor.to(ScalarType::Long).to_vec::<i64>().into_iter().map(|x| x as u64).collect(),
    };
    (tensor.dtype(), tensor.sizes().to_vec(), elements)
}

/// Runs a program with and without joined kernels, compares the bits, and returns the counts of
/// [`count`] for the joined run. They do not include reading the results.
fn compare(program: impl Fn() -> Result<Vec<Tensor>>) -> [u64; 3] {
    let run = |joining| {
        set_joining(joining);
        let (results, counts) = count(|| program().unwrap());
        (results.iter().map(bits).collect::<Vec<_>>(), counts)
    };
    let (separate, [commands, joined, _]) = run(Joining::Off);
    assert_eq!(joined, 0);
    let (at_once, counts) = run(Joining::AtOnce);
    assert_eq!(at_once, separate);
    assert_eq!(counts[0], commands, "joining changes how many commands there are");
    counts
}

const ONE: Scalar = Scalar::Long(1);

#[test]
fn a_chain_is_one_kernel() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[70, 50]);
    let chain = || {
        let y = ops::tanh::call(&ops::add_scalar::call(
            &ops::mul_scalar::call(&x, 2.into())?,
            ONE,
            ONE,
        )?)?;
        Ok(vec![y])
    };
    assert_eq!(compare(chain), [3, 3, 1]);
}

/// Both read what nobody else sees, and neither needs the other.
#[test]
fn a_value_can_have_several_readers() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[3000]);
    let program = || {
        let y = ops::exp::call(&x)?;
        Ok(vec![ops::sin::call(&y)?, ops::add::call(&y, &x, ONE)?])
    };
    assert_eq!(compare(program), [3, 3, 1]);
    // The first two have nothing to do with each other until the third reads both.
    let program = || {
        let (a, b) = (ops::exp::call(&x)?, ops::sin::call(&x)?);
        Ok(vec![ops::mul::call(&a, &b)?])
    };
    assert_eq!(compare(program), [3, 3, 1]);
}

/// Two chains whose commands take turns.
#[test]
fn chains_can_be_interleaved() {
    let Some(_turn) = turn() else { return };
    let (x, y) = (numbers(&[2000]), numbers(&[30, 40]));
    let program = || {
        let (mut a, mut b) = (ops::neg::call(&x)?, ops::neg::call(&y)?);
        for _ in 0..3 {
            a = ops::sin::call(&a)?;
            b = ops::cos::call(&b)?;
        }
        Ok(vec![a, b])
    };
    assert_eq!(compare(program), [8, 8, 2]);
}

// The cases in which nothing may be joined.

#[test]
fn a_living_tensor_is_not_an_intermediate_result() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[500]);
    let program = || {
        let y = ops::mul_scalar::call(&x, 2.into())?;
        let z = ops::add_scalar::call(&y, ONE, ONE)?;
        Ok(vec![y, z])
    };
    assert_eq!(compare(program), [2, 0, 0]);
}

#[test]
fn a_living_view_keeps_the_memory_visible() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[20, 30]);
    let program = || {
        let y = ops::mul_scalar::call(&x, 2.into())?;
        let row = ops::select::call(&y, 0, 3)?;
        let z = ops::add_scalar::call(&y, ONE, ONE)?;
        drop(y);
        Ok(vec![row, z])
    };
    assert_eq!(compare(program), [2, 0, 0]);
}

/// Whoever reads or waits sees everything that was computed until then.
#[test]
fn nothing_is_joined_across_a_read() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[500]);
    let program = || {
        let y = ops::mul_scalar::call(&x, 2.into())?;
        mps::synchronize();
        let z = ops::add_scalar::call(&y, ONE, ONE)?;
        drop(y);
        Ok(vec![z])
    };
    assert_eq!(compare(program), [2, 0, 0]);
    let program = || {
        let y = ops::mul_scalar::call(&x, 2.into())?;
        let first = ops::select::call(&y, 0, 0)?;
        let first = ops::item::call(&first)?;
        Ok(vec![ops::add_scalar::call(&y, first, ONE)?])
    };
    assert_eq!(compare(program), [2, 0, 0]);
}

/// A command that nobody reads runs anyway. Two that are independent stay apart.
#[test]
fn unrelated_commands_stay_apart() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[500]);
    let program = || {
        for _ in 0..3 {
            ops::exp::call(&x)?;
        }
        Ok(vec![ops::sin::call(&x)?, ops::cos::call(&x)?])
    };
    assert_eq!(compare(program), [5, 0, 0]);
}

/// The product and the sum come from other kinds of kernels, and random numbers too.
#[test]
fn other_kernels_end_a_chain() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[20, 20]);
    let program = || {
        mps::manual_seed(3);
        let y = ops::mm::call(&ops::neg::call(&x)?, &x)?;
        let z = ops::sum::call(&ops::exp::call(&ops::neg::call(&x)?)?, None)?;
        let noise = ops::uniform_::call(&ops::neg::call(&x)?, 0.0, 1.0, None)?;
        Ok(vec![ops::neg::call(&y)?, z, ops::add::call(&noise, &x, ONE)?])
    };
    // Only `exp(-x)` is a chain.
    let [_, joined, kernels] = compare(program);
    assert_eq!([joined, kernels], [2, 1]);
}

#[test]
fn different_numbers_of_elements_stay_apart() {
    let Some(_turn) = turn() else { return };
    let (x, row) = (numbers(&[40, 50]), numbers(&[50]));
    let program = || {
        // One thread computes an element of the row, and forty need it.
        let scaled = ops::mul_scalar::call(&row, 3.into())?;
        Ok(vec![ops::add::call(&x, &scaled, ONE)?])
    };
    assert_eq!(compare(program), [2, 0, 0]);
}

/// `cross_entropy_loss` is one operator in the original, so it is one command, although `log_softmax`
/// has a result of its own that autograd keeps. The two operators on their own are two commands.
#[test]
fn cross_entropy_is_one_command() {
    let Some(_turn) = turn() else { return };
    const MEAN: i64 = 1;
    let target = |classes: &[i64]| Tensor::from_slice(classes, [classes.len() as i64]).to(MPS);
    let weight = ops::exp::call(&numbers(&[7])).unwrap();
    for rows in [1i64, 9, 1024] {
        let x = numbers(&[rows, 7]);
        let classes: Vec<i64> = (0..rows).map(|i| if i % 5 == 3 { -100 } else { i % 7 }).collect();
        let classes = target(&classes);
        for (weight, reduction) in [(None, MEAN), (Some(&weight), MEAN), (Some(&weight), 2)] {
            let loss = || {
                ops::cross_entropy_loss::call(&x, &classes, weight, reduction, -100, 0.0)
                    .map(|loss| vec![loss])
            };
            assert_eq!(compare(loss), [2, 2, 1], "{rows} rows");
            let parts = || {
                let y = ops::log_softmax::call(&x, 1, None)?;
                let loss = ops::nll_loss::call(&y, &classes, weight, reduction, -100)?;
                Ok(vec![y, loss])
            };
            assert_eq!(compare(parts), [2, 0, 0]);
        }
    }
    // Gaps, more rows than a group has threads, and rows that threads share have other kernels.
    let x = numbers(&[1500, 8]);
    let classes = target(&vec![2; 1500]);
    let loss = |x: &Tensor, classes: &Tensor| {
        let loss = ops::cross_entropy_loss::call(x, classes, None, MEAN, -100, 0.0)?;
        Ok(vec![loss])
    };
    assert_eq!(compare(|| loss(&x, &classes))[1], 0);
    let x = ops::narrow::call(&x, 0, 0, 20).unwrap();
    let classes = ops::narrow::call(&classes, 0, 0, 20).unwrap();
    assert_eq!(compare(|| loss(&ops::narrow::call(&x, 1, 1, 6)?, &classes))[1], 2);
    assert_eq!(compare(|| loss(&numbers(&[20, 40]), &classes))[1], 0);
    // A class that does not exist is reported as before.
    let error = |joining| {
        set_joining(joining);
        loss(&x, &target(&[9; 20])).unwrap();
        let error = mps::try_synchronize().unwrap_err();
        (error.kind(), error.to_string())
    };
    assert_eq!(error(Joining::Off), error(Joining::AtOnce));
}

/// A product and what `relu` makes of it, as in every layer of a simple network. The product may have an
/// addend, any layout of its inputs and a batch.
#[test]
fn a_product_continues_with_relu() {
    let Some(_turn) = turn() else { return };
    let relu = |x: &Tensor| ops::relu::call(x);
    for [m, k, n] in [[64, 784, 128], [64, 128, 10], [9, 5, 17], [40, 64, 33], [100, 8, 100]] {
        let (a, b, bias) = (numbers(&[m, k]), numbers(&[k, n]), numbers(&[n]));
        let (a_t, b_t) = (numbers(&[k, m]), numbers(&[n, k]));
        let product = || Ok(vec![relu(&ops::mm::call(&a, &b)?)?]);
        assert_eq!(compare(product), [2, 2, 1], "{m} {k} {n}");
        let linear = || {
            let x = ops::addmm::call(&bias, &a, &ops::t::call(&b_t)?, 0.5.into(), 2.into())?;
            Ok(vec![ops::clamp_min::call(&x, 0.25.into())?])
        };
        assert_eq!(compare(linear), [2, 2, 1], "{m} {k} {n}");
        // The result is written the other way round then.
        let transposed = || {
            let x = ops::mm::call(&ops::t::call(&a_t)?, &ops::t::call(&b_t)?)?;
            Ok(vec![relu(&x)?])
        };
        assert_eq!(compare(transposed), [2, 2, 1], "{m} {k} {n}");
        // The gradient of `relu`, whose mask is its output.
        let mask = relu(&numbers(&[m, n])).unwrap();
        let backward = || {
            let grad = ops::mm::call(&a, &b)?;
            Ok(vec![ops::threshold_backward::call(&grad, &mask, 0.into())?])
        };
        assert_eq!(compare(backward), [2, 2, 1], "{m} {k} {n}");
        // Somebody sees the product, or needs it for something else.
        let kept = || {
            let x = ops::mm::call(&a, &b)?;
            Ok(vec![relu(&x)?, x])
        };
        assert_eq!(compare(kept), [2, 0, 0]);
        let read_twice = || {
            let x = ops::mm::call(&a, &b)?;
            Ok(vec![relu(&x)?, ops::sum::call(&x, None)?])
        };
        assert_eq!(compare(read_twice)[1], 0);
        // Only a part of the product, or in another order.
        let part = || Ok(vec![relu(&ops::narrow::call(&ops::mm::call(&a, &b)?, 0, 1, m - 1)?)?]);
        assert_eq!(compare(part), [2, 0, 0]);
    }
    let (a, b) = (numbers(&[5, 20, 30]), numbers(&[5, 30, 40]));
    let batch = || Ok(vec![relu(&ops::bmm::call(&a, &b)?)?]);
    assert_eq!(compare(batch), [2, 2, 1]);
    // `relu` in place is the same, because nobody sees the product before it.
    let in_place = || {
        let x = ops::bmm::call(&a, &b)?;
        Ok(vec![ops::relu_::call(&x)?])
    };
    assert_eq!(compare(in_place), [2, 2, 1]);
}

/// The queue does not end a group of commands between two that belong together.
#[test]
fn a_full_queue_makes_room_for_relu() {
    let Some(_turn) = turn() else { return };
    let (a, b, other) = (numbers(&[20, 30]), numbers(&[30, 40]), numbers(&[5]));
    for before in 0..40 {
        let program = || {
            let sums = (0..before).map(|_| ops::sum::call(&other, None));
            let mut results = sums.collect::<Result<Vec<_>>>()?;
            results.push(ops::relu::call(&ops::mm::call(&a, &b)?)?);
            Ok(results)
        };
        assert_eq!(compare(program), [before + 2, 2, 1]);
    }
}

/// The same with the gradient of `gelu`, which needs the input of `gelu`, and with a bias from which the sums
/// begin.
#[test]
fn a_product_continues_with_the_gradient_of_gelu() {
    let Some(_turn) = turn() else { return };
    for [m, k, n] in [[2048, 128, 512], [300, 16, 300], [64, 784, 128], [9, 5, 17]] {
        let (a, b, x) = (numbers(&[m, k]), numbers(&[k, n]), numbers(&[m, n]));
        let backward = |approximate: &'static str| {
            let (a, b, x) = (&a, &b, &x);
            move || Ok(vec![ops::gelu_backward::call(&ops::mm::call(a, b)?, x, approximate)?])
        };
        assert_eq!(compare(backward("none")), [2, 2, 1], "{m} {k} {n}");
        assert_eq!(compare(backward("tanh")), [2, 0, 0]);
        let bias = numbers(&[n]);
        let linear = || Ok(vec![ops::relu::call(&ops::addmm::call(&bias, &a, &b, ONE, ONE)?)?]);
        assert_eq!(compare(linear), [2, 2, 1], "{m} {k} {n}");
        // The product is not the gradient but the input of `gelu`.
        let other = || Ok(vec![ops::gelu_backward::call(&x, &ops::mm::call(&a, &b)?, "none")?]);
        assert_eq!(compare(other), [2, 0, 0]);
    }
    let (x, weight, bias) = (numbers(&[2, 40, 21, 18]), numbers(&[24, 40, 3, 3]), numbers(&[24]));
    let old = numbers(&[2, 24, 21, 18]);
    let convolution = || {
        let y = convolve(&x, &weight, &bias, 1, 1)?;
        Ok(vec![ops::gelu_backward::call(&y, &old, "none")?])
    };
    assert_eq!(compare(convolution)[1..], [2, 1]);
}

fn convolve(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    stride: i64,
    groups: i64,
) -> Result<Tensor> {
    ops::conv2d::call(x, weight, Some(bias), &[stride], &[1], &[1], groups)
}

/// The same for convolutions. Each size has another kernel.
#[test]
fn a_convolution_continues_with_relu() {
    let Some(_turn) = turn() else { return };
    // Channels before and after, the kernel, the stride and the groups.
    let sizes = [
        [16, 24, 3, 1, 1],
        [40, 24, 3, 1, 1],
        [40, 72, 3, 1, 1],
        [16, 24, 1, 1, 1],
        [16, 24, 5, 2, 1],
        [6, 6, 3, 1, 6],
        [6, 6, 3, 2, 6],
    ];
    for [c, o, kernel, stride, groups] in sizes {
        let (x, bias) = (numbers(&[2, c, 21, 18]), numbers(&[o]));
        let weight = numbers(&[o, c / groups, kernel, kernel]);
        let relu = || Ok(vec![ops::relu::call(&convolve(&x, &weight, &bias, stride, groups)?)?]);
        assert_eq!(compare(relu)[1..], [2, 1], "{c} {o} {kernel} {stride} {groups}");
        let in_place = || {
            let y = convolve(&x, &weight, &bias, stride, groups)?;
            Ok(vec![ops::clamp_min_::call(&y, 0.25.into())?])
        };
        assert_eq!(compare(in_place)[1..], [2, 1], "{c} {o} {kernel} {stride} {groups}");
        // The gradient of the input, and that of a `relu` before the convolution.
        let grad = convolve(&x, &weight, &bias, stride, groups).unwrap();
        let mask = ops::relu::call(&x).unwrap();
        let backward = || {
            let (ones, mask_only) = (&[1, 1], [true, false, false]);
            let grads = ops::convolution_backward::call(
                &grad,
                &x,
                &weight,
                None,
                &[stride, stride],
                ones,
                ones,
                false,
                &[0, 0],
                groups,
                mask_only,
            )?;
            let grad = grads.0.expect("it is wanted");
            Ok(vec![ops::threshold_backward::call(&grad, &mask, 0.into())?])
        };
        assert_eq!(compare(backward)[1..], [2, 1], "{c} {o} {kernel} {stride} {groups}");
        let kept = || {
            let y = convolve(&x, &weight, &bias, stride, groups)?;
            Ok(vec![ops::relu::call(&y)?, y])
        };
        assert_eq!(compare(kept)[1], 0);
    }
}

/// A large convolution has several commands, each for a part of the output. They stay one after the other in
/// the queue, however many commands are there already.
#[test]
fn all_parts_of_a_convolution_continue_with_relu() {
    let Some(_turn) = turn() else { return };
    let (x, weight, bias) = (numbers(&[1, 8, 700, 700]), numbers(&[16, 8, 3, 3]), numbers(&[16]));
    let other = numbers(&[5]);
    for before in [0, 9, 15] {
        let program = || {
            let mut results = Vec::new();
            for _ in 0..before {
                results.push(ops::sum::call(&other, None)?);
            }
            results.push(ops::relu::call(&convolve(&x, &weight, &bias, 1, 1)?)?);
            Ok(results)
        };
        let [commands, joined, kernels] = compare(program);
        // The weight, two commands for each part, and `relu`.
        assert!(commands > before + 1 + 2 * 3, "{commands} commands");
        assert_eq!([joined, kernels], [2, 1], "after {before} others");
    }
    // Two complete results in the same memory: `relu` sees only the second one.
    let out = ops::empty_like::call(&x, None, None, None, None, None).unwrap();
    let twice = || {
        let y = ops::relu::call(&ops::clone::call(&x, None)?)?;
        for _ in 0..2 {
            ops::mul_out::call(&y, &x, &out)?;
        }
        Ok(vec![ops::relu::call(&out)?])
    };
    compare(twice);
}

/// The gradient of `max_pool2d` is one command for indices that come from it, and that nobody has changed.
#[test]
fn the_gradient_of_max_pooling_continues_with_that_of_relu() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[2, 3, 25, 24]);
    let mask = ops::relu::call(&x).unwrap();
    let one = [1, 1];
    for (size, stride, padding, ceil) in [(2, 2, 0, false), (3, 2, 1, true), (2, 3, 0, true)] {
        let (size, stride, padding) = ([size; 2], [stride; 2], [padding; 2]);
        let pool = |x: &Tensor| {
            ops::max_pool2d_with_indices::call(x, &size, &stride, &padding, &one, ceil).unwrap()
        };
        let backward = |grad: &Tensor, indices: &Tensor, stride: [i64; 2]| {
            let backward = ops::max_pool2d_with_indices_backward::call;
            backward(grad, &x, &size, &stride, &padding, &one, ceil, indices)
        };
        let (out, indices) = pool(&x);
        let joined = || {
            let grad = backward(&out, &indices, stride)?;
            Ok(vec![ops::threshold_backward::call(&grad, &mask, 0.into())?])
        };
        assert_eq!(compare(joined), [2, 2, 1]);
        // A copy could come from anywhere. The result is the same.
        let copy = ops::clone::call(&indices, None).unwrap();
        let (known, others) = count(|| {
            (count(|| backward(&out, &indices, stride).unwrap()), backward(&out, &copy, stride))
        });
        let ((expected, [commands, ..]), copied) = known;
        assert_eq!(commands, 1);
        assert!(others[0] > 2, "{others:?}");
        assert_eq!(bits(&copied.unwrap()), bits(&expected));
        // All windows name the last pixel now, which most of them do not cover.
        ops::fill__scalar::call(&indices, (25 * 24 - 1).into()).unwrap();
        let changed = backward(&out, &indices, stride).unwrap();
        let sum = |x: &Tensor, dims: &[i64]| {
            ops::sum_dim_intlist::call(x, Some(dims), false, None).unwrap().to_vec::<f32>()
        };
        let last = ops::select::call(&ops::view::call(&changed, &[6, 600]).unwrap(), 1, 599);
        let pairs = last.unwrap().to_vec::<f32>().into_iter().zip(sum(&out, &[2, 3]));
        let pairs: Vec<_> = pairs.collect();
        assert!(pairs.iter().all(|(a, b)| (a - b).abs() < 1e-3), "{pairs:?}");
    }
}

// Memory that several commands use.

#[test]
fn updates_in_place_are_joined_when_they_replace_everything() {
    let Some(_turn) = turn() else { return };
    let program = || {
        let x = numbers(&[60, 30]);
        ops::add__scalar::call(&x, ONE, ONE)?;
        ops::mul__scalar::call(&x, 3.into())?;
        ops::tanh_::call(&x)?;
        Ok(vec![x])
    };
    assert_eq!(compare(program)[1..], [3, 1]);
    // The tensor before the second update was read by a command whose result lives.
    let program = || {
        let x = numbers(&[60, 30]);
        ops::add__scalar::call(&x, ONE, ONE)?;
        let y = ops::sin::call(&x)?;
        ops::mul__scalar::call(&x, 3.into())?;
        Ok(vec![x, y])
    };
    assert_eq!(compare(program)[1..], [3, 1]);
}

#[test]
fn updates_of_a_part_stay_apart() {
    let Some(_turn) = turn() else { return };
    let program = || {
        let x = numbers(&[100]);
        let part = ops::slice::call(&x, 0, Some(10), Some(60), 1)?;
        ops::add__scalar::call(&x, ONE, ONE)?;
        ops::mul__scalar::call(&part, 3.into())?;
        ops::neg_::call(&x)?;
        Ok(vec![x])
    };
    assert_eq!(compare(program)[1..], [0, 0]);
}

/// A step must not read what another thread has overwritten.
#[test]
fn shifted_and_transposed_views_stay_apart() {
    let Some(_turn) = turn() else { return };
    let program = || {
        let x = numbers(&[30, 30]);
        let turned = ops::t::call(&x)?;
        let y = ops::exp::call(&ops::contiguous::call(&turned, MemoryFormat::Contiguous)?)?;
        ops::copy_::call(&x, &y, false)?;
        let (upper, lower) = (ops::narrow::call(&x, 0, 0, 29)?, ops::narrow::call(&x, 0, 1, 29)?);
        let moved = ops::neg::call(&lower)?;
        ops::copy_::call(&upper, &moved, false)?;
        Ok(vec![x, y])
    };
    compare(program);
    let program = || {
        let x = numbers(&[1000]);
        let mut sum = ops::neg::call(&x)?;
        for i in 1..5 {
            let (from, to) =
                (ops::narrow::call(&sum, 0, i, 990)?, ops::narrow::call(&x, 0, 0, 990)?);
            let next = ops::add::call(&from, &to, ONE)?;
            ops::copy_::call(&to, &next, false)?;
            sum = ops::mul::call(&sum, &x)?;
        }
        Ok(vec![x, sum])
    };
    compare(program);
}

/// The memory of a dropped tensor goes to the next one while the commands of both wait.
#[test]
fn memory_can_have_a_new_owner_in_the_same_group() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[64, 16]);
    let program = || {
        let mut results = Vec::new();
        for i in 0..4 {
            let a = ops::add_scalar::call(&x, i.into(), ONE)?;
            let b = ops::t::call(&a)?;
            // The new tensor has the shape of the transposed one and the memory of an older one.
            let c = ops::mul_scalar::call(&b, 2.into())?;
            drop((a, b));
            let d = ops::add::call(&ops::t::call(&x)?, &c, ONE)?;
            drop(c);
            let e = ops::to_dtype::call(&d, ScalarType::Int, false, false, None)?;
            drop(d);
            results.push(ops::neg::call(&e)?);
        }
        Ok(results)
    };
    assert!(compare(program)[1] > 0);
    // The last owner lives, the ones before do not.
    let program = || {
        let y = numbers(&[64, 16]);
        let mut z = ops::add::call(&x, &y, ONE)?;
        for _ in 0..19 {
            z = ops::add::call(&z, &y, ONE)?;
        }
        Ok(vec![z])
    };
    let [commands, joined, kernels] = compare(program);
    assert_eq!([commands, joined, kernels], [20, 20, 2]);
}

/// The CPU writes to memory that a waiting command has read, or gets it for something else.
#[test]
fn the_cpu_does_not_overtake_waiting_commands() {
    let Some(_turn) = turn() else { return };
    let program = || {
        let x = numbers(&[600]);
        let mut results = Vec::new();
        for i in 0..5 {
            results.push(ops::neg::call(&x)?);
            ops::copy_::call(&x, &Tensor::from_vec(vec![i as f32; 600], [600]), false)?;
            let old = ops::exp::call(&x)?;
            let old = ops::sin::call(&old)?;
            drop(old);
            results.push(numbers(&[600]));
        }
        results.push(x);
        Ok(results)
    };
    compare(program);
}

// Types and shapes.

#[test]
fn numbers_are_converted_as_if_they_went_through_memory() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[33, 31]);
    let to = |x: &Tensor, dtype| ops::to_dtype::call(x, dtype, false, false, None);
    let types = [
        ScalarType::Half,
        ScalarType::BFloat16,
        ScalarType::Long,
        ScalarType::Int,
        ScalarType::Byte,
        ScalarType::Bool,
    ];
    for dtype in types {
        let program = || {
            let y = ops::mul_scalar::call(&x, 1.2345.into())?;
            Ok(vec![ops::mul_scalar::call(&to(&to(&y, dtype)?, ScalarType::Float)?, 3.0.into())?])
        };
        assert_eq!(compare(program), [4, 4, 1], "{dtype}");
    }
    let program = || {
        let is_small = ops::lt_scalar::call(&ops::abs::call(&x)?, 1.into())?;
        let is_positive = ops::gt_scalar::call(&x, 0.into())?;
        let both = ops::logical_and::call(&is_small, &is_positive)?;
        drop((is_small, is_positive));
        let count =
            ops::add::call(&to(&both, ScalarType::Long)?, &to(&both, ScalarType::Int)?, ONE)?;
        Ok(vec![
            ops::div_scalar::call(&count, 4.into())?,
            ops::where_self::call(&both, &x, &count)?,
        ])
    };
    assert!(compare(program)[1] >= 6);
}

/// The compiler must not simplify across the steps what it cannot simplify in separate kernels.
#[test]
fn steps_are_rounded_like_separate_kernels() {
    let Some(_turn) = turn() else { return };
    let x = ops::div_scalar::call(&numbers(&[101]), 3.7.into()).unwrap();
    let squares = ops::mul::call(&x, &x).unwrap();
    // Exactly 0, unless the product and the difference are computed without rounding in between. Then
    // some differences would be negative and have no square root.
    let program = || {
        let difference = ops::sub::call(&ops::mul::call(&x, &x)?, &squares, ONE)?;
        Ok(vec![ops::sqrt::call(&difference)?])
    };
    assert_eq!(compare(program), [3, 3, 1]);
    assert_eq!(program().unwrap()[0].to_vec::<f32>(), [0.0; 101]);
    // Infinity and NaN minus themselves are NaN.
    let program = || {
        let y = ops::log::call(&ops::mul_scalar::call(&x, 0.into())?)?;
        let y = ops::sub::call(&y, &y, ONE)?;
        Ok(vec![ops::div::call(&y, &y)?])
    };
    let result: Vec<f32> = program().unwrap()[0].to_vec();
    assert!(compare(program)[1] >= 3 && result.iter().all(|x| x.is_nan()));
}

#[test]
fn operands_can_have_strides_and_be_broadcast() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[12, 20, 6]);
    let (row, column, single) = (numbers(&[6]), numbers(&[12, 1, 1]), numbers(&[1]));
    let every_other = ops::slice::call(&numbers(&[12, 40, 6]), 1, None, None, 2).unwrap();
    let program = || {
        // A second variable of the same name would not drop the first.
        let mut y = ops::add::call(&x, &row, ONE)?;
        y = ops::mul::call(&y, &column)?;
        y = ops::sub::call(&every_other, &y, ONE)?;
        Ok(vec![ops::sigmoid::call(&ops::mul::call(&y, &single)?)?])
    };
    assert_eq!(compare(program), [5, 5, 1]);
    // The same places, but not one after the other.
    let program = || {
        let out = numbers(&[12, 40, 6]);
        let out = ops::slice::call(&out, 1, Some(1), None, 2)?;
        ops::mul__scalar::call(&out, 2.into())?;
        ops::add_::call(&out, &x, ONE)?;
        Ok(vec![out])
    };
    assert_eq!(compare(program)[1..], [2, 1]);
    // An empty tensor needs no command, and one number is no special case.
    let program = || {
        let empty = ops::exp::call(&ops::neg::call(&numbers(&[0, 3]))?)?;
        Ok(vec![empty, ops::exp::call(&ops::neg::call(&single)?)?])
    };
    assert_eq!(compare(program), [2, 2, 1]);
}

/// Some elements of a value are read at another place, for which they have to be in memory.
#[test]
fn a_dropped_view_still_needs_the_memory() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[400]);
    let program = || {
        let y = ops::exp::call(&x)?;
        let shifted = ops::neg::call(&ops::narrow::call(&y, 0, 1, 399)?)?;
        Ok(vec![shifted, ops::sin::call(&y)?])
    };
    assert_eq!(compare(program), [3, 2, 1]);
    let program = || {
        let y = ops::exp::call(&x)?;
        let z = ops::sin::call(&y)?;
        Ok(vec![z, ops::sum::call(&ops::narrow::call(&y, 0, 3, 5)?, None)?])
    };
    assert_eq!(compare(program), [3, 2, 1]);
}

/// A kernel has a limited number of buffers.
#[test]
fn a_long_chain_with_many_operands_is_divided() {
    let Some(_turn) = turn() else { return };
    let inputs: Vec<Tensor> =
        (1..=60).map(|i| ops::div_scalar::call(&numbers(&[50]), i.into()).unwrap()).collect();
    let program = || {
        let mut sum = ops::neg::call(&inputs[0])?;
        for pair in inputs.chunks(2) {
            sum = ops::addcmul::call(&sum, &pair[0], &pair[1], 0.5.into())?;
        }
        Ok(vec![sum])
    };
    // Two commands need four places and every other one up to three more. How many depends on which blocks
    // the results get.
    let [commands, joined, kernels] = compare(program);
    assert!(commands == 31 && joined >= 29 && (2..=4).contains(&kernels), "{joined} in {kernels}");
}

// What does not change: errors and version numbers.

#[test]
fn errors_come_from_the_same_operator() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[8]);
    let program = |joining| {
        set_joining(joining);
        let y = ops::mul_scalar::call(&x, 2.into()).unwrap();
        let errors = [
            ops::add::call(&y, &numbers(&[3]), ONE).unwrap_err(),
            ops::abs::call(&y.to(ScalarType::Bool)).unwrap_err(),
            ops::to_dtype::call(&y, ScalarType::Double, false, false, None).unwrap_err(),
        ];
        let z = ops::add_scalar::call(&y, ONE, ONE).unwrap();
        let y_for_exp = y.to(ScalarType::Half);
        drop(y);
        let index = Tensor::from_slice(&[2i64, 9], [2]).to(MPS);
        let picked = ops::index_select::call(&ops::neg::call(&z).unwrap(), 0, &index);
        ops::neg::call(&ops::neg::call(&picked.unwrap()).unwrap()).unwrap();
        let late = mps::try_synchronize().unwrap_err();
        mps::synchronize();
        let texts: Vec<_> =
            errors.iter().chain([&late]).map(|e| (e.kind(), e.to_string())).collect();
        let half = ops::exp::call(&y_for_exp).unwrap();
        (texts, bits(&z), bits(&half.to(ScalarType::Float)))
    };
    assert_eq!(program(Joining::Off), program(Joining::AtOnce));
}

#[test]
fn version_numbers_do_not_change() {
    let Some(_turn) = turn() else { return };
    let program = |joining| {
        set_joining(joining);
        let x = numbers(&[8]);
        let part = ops::narrow::call(&x, 0, 0, 4).unwrap();
        let mut versions = vec![];
        for _ in 0..3 {
            ops::add__scalar::call(&x, ONE, ONE).unwrap();
            ops::mul__scalar::call(&part, 2.into()).unwrap();
            versions.push((x.version(), part.version()));
        }
        (versions, bits(&x))
    };
    assert_eq!(program(Joining::Off), program(Joining::AtOnce));
}

// When kernels are compiled.

/// The combination runs as separate commands at first, then a thread compiles it, and after that
/// nothing is compiled any more.
#[test]
fn a_loop_reaches_a_state_without_compiling() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[77]);
    let step = || {
        let y =
            ops::add_scalar::call(&ops::mul_scalar::call(&x, 0.5.into()).unwrap(), 7.into(), ONE);
        let y = ops::log1p::call(&ops::abs::call(&y.unwrap()).unwrap()).unwrap();
        ops::to_dtype::call(&y, ScalarType::Int, false, false, None).unwrap()
    };
    set_joining(Joining::Off);
    let expected = bits(&step());
    set_joining(Joining::On);
    let (_, [commands, joined, _]) = count(step);
    assert_eq!([commands, joined], [5, 0]);
    let start = Instant::now();
    while count(step).1 != [5, 5, 1] {
        assert!(start.elapsed() < Duration::from_secs(60), "the kernel does not get ready");
        std::thread::sleep(Duration::from_millis(1));
    }
    let before = counts();
    for _ in 0..20 {
        assert_eq!(bits(&step()), expected);
    }
    assert_eq!(counts().combinations, before.combinations);
}

#[test]
fn threads_can_join_commands_at_the_same_time() {
    let Some(_turn) = turn() else { return };
    let program = |seed: i64| {
        let x = numbers(&[300 + seed, 5]);
        let mut y = ops::add_scalar::call(&x, seed.into(), ONE).unwrap();
        for i in 0..60 {
            y = ops::sin::call(&ops::mul_scalar::call(&y, (i % 7).into()).unwrap()).unwrap();
        }
        bits(&y)
    };
    set_joining(Joining::Off);
    let expected: Vec<_> = (0..6).map(program).collect();
    for joining in [Joining::AtOnce, Joining::On] {
        set_joining(joining);
        std::thread::scope(|scope| {
            for (seed, expected) in expected.iter().enumerate() {
                scope.spawn(move || {
                    for _ in 0..10 {
                        assert_eq!(program(seed as i64), *expected);
                    }
                });
            }
        });
    }
}

/// Programs from random operators, with tensors that come, go, share memory and change.
mod random {
    use super::*;

    /// Knuth's generator, which is random enough here.
    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % limit
        }

        fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
            &items[self.below(items.len())]
        }

        fn number(&mut self) -> Scalar {
            *self.pick(&[
                Scalar::Double(0.75),
                Scalar::Double(-1.5),
                Scalar::Long(2),
                Scalar::Long(1),
            ])
        }
    }

    /// Whether the call writes to memory that it reads in another order. The result would depend on
    /// which thread is faster, also in PyTorch.
    fn is_race(output: &Tensor, inputs: &[&Tensor]) -> bool {
        let storage = |x: &Tensor| x.as_impl().with_meta(|meta| meta.storage().unwrap().clone());
        inputs.iter().any(|input| {
            storage(output).is_alias_of(&storage(input))
                && (output.sizes(), output.strides(), output.storage_offset())
                    != (input.sizes(), input.strides(), input.storage_offset())
        })
    }

    /// Runs one operator. Returns a new tensor, or `None` if it changed an old one.
    fn call(random: &mut Random, tensors: &[Tensor]) -> Result<Option<Tensor>> {
        let (x, y, z) = (random.pick(tensors), random.pick(tensors), random.pick(tensors));
        let number = random.number();
        let new = match random.below(36) {
            0 => ops::add::call(x, y, ONE)?,
            1 => ops::sub::call(x, y, ONE)?,
            2 => ops::mul::call(x, y)?,
            3 => ops::add::call(x, y, Scalar::Long(3))?,
            4 => ops::maximum::call(x, y)?,
            5 => ops::lt::call(x, y)?,
            6 => ops::logical_or::call(x, y)?,
            7 => ops::div::call(x, y)?,
            8 => ops::mul_scalar::call(x, number)?,
            9 => ops::add_scalar::call(x, number, ONE)?,
            10 => ops::gt_scalar::call(x, number)?,
            11 => ops::sigmoid::call(x)?,
            12 => ops::sin::call(x)?,
            13 => ops::abs::call(x)?,
            14 => ops::neg::call(x)?,
            15 => ops::clamp::call(x, Some(Scalar::Long(-1)), Some(Scalar::Long(2)))?,
            16 => ops::where_self::call(&ops::gt_scalar::call(x, 0.into())?, y, z)?,
            17 => ops::addcmul::call(x, y, z, number)?,
            18 => ops::masked_fill_scalar::call(x, &ops::eq::call(y, z)?, number)?,
            19 | 20 => {
                let types = [
                    ScalarType::Float,
                    ScalarType::Float,
                    ScalarType::Half,
                    ScalarType::Long,
                    ScalarType::Int,
                    ScalarType::Byte,
                    ScalarType::Bool,
                ];
                ops::to_dtype::call(x, *random.pick(&types), false, false, None)?
            }
            // Views.
            21 if x.dim() == 2 => ops::t::call(x)?,
            22 if x.dim() > 0 && x.size(0) > 2 => ops::narrow::call(x, 0, 1, x.size(0) - 2)?,
            23 if x.dim() > 0 => ops::slice::call(x, 0, None, None, 2)?,
            24 if x.dim() > 1 => ops::select::call(x, 0, 0)?,
            25 => ops::clone::call(x, None)?,
            // Kernels of other kinds.
            26 => ops::sum::call(x, None)?,
            27 if x.dim() == 2 => ops::softmax::call(&x.to(ScalarType::Float), 1, None)?,
            34 if x.dim() == 2 => {
                let x = x.to(ScalarType::Float);
                ops::mm::call(&x, &ops::t::call(&x)?)?
            }
            35 => ops::relu::call(x)?,
            // Changes in place.
            kind => {
                let is_race = |inputs: &[&Tensor]| is_race(x, inputs);
                match kind {
                    28 if !is_race(&[y]) => ops::add_::call(x, y, ONE)?,
                    29 => ops::mul__scalar::call(x, number)?,
                    30 if !is_race(&[y]) => ops::copy_::call(x, y, false)?,
                    31 => ops::neg_::call(x)?,
                    32 if !is_race(&[y, z]) => ops::addcmul_::call(x, y, z, number)?,
                    33 => ops::fill__scalar::call(x, number)?,
                    _ => return Ok(None),
                };
                return Ok(None);
            }
        };
        Ok(Some(new))
    }

    /// The final tensors, the errors of the calls and what was read on the way.
    #[allow(clippy::type_complexity)]
    fn run(seed: u64, length: usize) -> (Vec<(ScalarType, Vec<i64>, Vec<u64>)>, Vec<String>) {
        let mut random = Random(seed);
        let mut tensors =
            vec![numbers(&[9, 12]), numbers(&[12]), numbers(&[9, 12]), numbers(&[9, 1])];
        let (mut results, mut errors) = (Vec::new(), Vec::new());
        for _ in 0..length {
            match call(&mut random, &tensors) {
                Ok(None) => {}
                Ok(Some(new)) if tensors.len() < 7 => tensors.push(new),
                Ok(Some(new)) => {
                    let place = random.below(tensors.len());
                    tensors[place] = new;
                }
                Err(error) => errors.push(error.to_string()),
            }
            match random.below(40) {
                0 => results.push(bits(random.pick(&tensors))),
                1..=9 if tensors.len() > 3 => {
                    tensors.swap_remove(random.below(tensors.len()));
                }
                _ => {}
            }
        }
        results.extend(tensors.iter().map(bits));
        (results, errors)
    }

    #[test]
    fn programs_give_the_same_bits() {
        let Some(_turn) = turn() else { return };
        let mut joined = 0;
        for seed in 0..200 {
            set_joining(Joining::Off);
            let expected = run(seed, 60);
            set_joining(Joining::AtOnce);
            let (actual, counts) = count(|| run(seed, 60));
            assert_eq!(actual.1, expected.1, "with the seed {seed}");
            for (i, (a, b)) in actual.0.iter().zip(&expected.0).enumerate() {
                assert_eq!((&a.0, &a.1), (&b.0, &b.1), "with the seed {seed}");
                let differ = a.2.iter().zip(&b.2).enumerate().filter(|(_, (a, b))| a != b);
                let differ: Vec<_> = differ.map(|(i, (a, b))| (i, *a as u32, *b as u32)).collect();
                let first = &differ[..differ.len().min(4)];
                assert!(
                    differ.is_empty(),
                    "seed {seed}, tensor {i}: {} differ: {first:x?}",
                    differ.len()
                );
            }
            joined += counts[1];
        }
        println!("{joined} commands were joined");
        assert!(joined > 1000);
    }
}

#[test]
fn complex_views_and_arithmetic_keep_both_components() {
    let Some(_turn) = turn() else { return };
    for dtype in [ScalarType::Half, ScalarType::Float] {
        let x = ops::view_as_complex::call(&numbers(&[33, 2]).to(dtype)).unwrap();
        let chain = || {
            let view = ops::_neg_view::call(&ops::conj::call(&x)?)?;
            let product = ops::mul::call(&view, &x)?;
            let result = ops::exp::call(&ops::add::call(&product, &x, ONE)?)?;
            Ok(vec![ops::view_as_real::call(&result)?])
        };
        assert_eq!(compare(chain)[1], 0);
    }
}
