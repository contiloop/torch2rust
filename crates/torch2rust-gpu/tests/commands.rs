// SPDX-License-Identifier: BSD-3-Clause

//! What holds for all operators of the GPU: the order of the commands, errors, memory, threads and
//! seeds. Whole programs run on the GPU and on the plain CPU backend, which the tests of
//! `torch2rust-aten` compare with PyTorch.

mod common;

#[cfg(not(feature = "cuda"))]
use common::MPS as GPU;
use parking_lot::{Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_aten::{Generator, GeneratorOpts, Tensor, ops};
use torch2rust_c10::{Device, DeviceType, ErrorKind, Result, Scalar, ScalarType};
use torch2rust_gpu::commands::{Joining, set_joining, try_counts};
#[cfg(feature = "cuda")]
use torch2rust_gpu::cuda::{
    self as backend, CUDA as GPU, memory_allocated as used_bytes, memory_reserved as reserved_bytes,
};
#[cfg(not(feature = "cuda"))]
use torch2rust_gpu::mps::{
    self as backend, current_allocated_memory as used_bytes,
    driver_allocated_memory as reserved_bytes,
};

const CPU: Device = Device::new(DeviceType::CPU, -1);

/// The tests take turns, because an index outside a tensor is reported to whoever waits next, and
/// because some look at how much memory is in use.
fn turn() -> Option<MutexGuard<'static, ()>> {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock();
    common::gpu().map(|_| turn)
}

fn numbers(sizes: &[i64], device: Device) -> Tensor {
    let count = sizes.iter().product::<i64>();
    let values: Vec<f32> = (0..count).map(|i| ((i * 37 + 11) % 101 - 50) as f32 / 16.0).collect();
    Tensor::from_vec(values, sizes).to(device)
}

fn assert_same(program: impl Fn(Device) -> Result<Vec<Tensor>>) {
    let (gpu, cpu) = (program(GPU).unwrap(), program(CPU).unwrap());
    assert_eq!(gpu.len(), cpu.len());
    for (i, (gpu, cpu)) in gpu.iter().zip(&cpu).enumerate() {
        assert_eq!((gpu.device(), gpu.sizes()), (GPU, cpu.sizes()));
        let [a, b] = [gpu, cpu].map(|x| x.to(ScalarType::Float).to_vec::<f32>());
        let is_close = |(a, b): (&f32, &f32)| a == b || (a - b).abs() <= 1e-4 + 1e-4 * b.abs();
        assert!(a.iter().zip(&b).all(is_close), "result {i} differs:\n{a:?}\n{b:?}");
    }
}

// PyTorch 2.12.1 on CPU, MPS and CUDA 12.6. The raw kernel at beta=0
// differs from the functional wrapper, which delegates to l1_loss.
#[test]
fn raw_smooth_l1_backward_at_zero_beta() {
    let Some(_turn) = turn() else { return };
    for device in [CPU, GPU] {
        let x = Tensor::from_slice(&[0f32; 3], [3]).to(device);
        let grad = Tensor::from_slice(&[1f32; 3], [3]).to(device);
        let dx = ops::smooth_l1_loss_backward::call(&grad, &x, &x, 0, 0.0).unwrap();
        let values = dx.to_vec::<f32>();
        if device.is_cpu() {
            assert_eq!(values, [-1.0; 3]);
        } else {
            assert_eq!(values.len(), 3);
            assert!(values.iter().all(|x| x.is_nan()), "{device:?}: {values:?}");
        }
    }
}

// PyTorch 2.12.1+cu126 on RTX 3080: the frequency path alone rejects
// these empty index tensors. Both public and dense backward use that path.
#[test]
fn cuda_empty_embedding_frequency_error() {
    let Some(_turn) = turn() else { return };
    if !GPU.is_cuda() {
        eprintln!("skipped: empty embedding launch requires CUDA");
        return;
    }
    for shape in [&[0i64][..], &[2, 0][..]] {
        let mut grad_shape = shape.to_vec();
        grad_shape.push(3);
        let grad = numbers(&grad_shape, GPU);
        for kind in [ScalarType::Int, ScalarType::Long] {
            let ids = Tensor::from_slice(&[] as &[i64], shape).to(kind).to(GPU);
            for scale in [false, true] {
                for result in [
                    ops::embedding_dense_backward::call(&grad, &ids, 4, -1, scale),
                    ops::embedding_backward::call(&grad, &ids, 4, -1, scale, false),
                ] {
                    if scale {
                        let error = result.unwrap_err();
                        assert_eq!(error.kind(), ErrorKind::Accelerator);
                        assert_eq!(error.message(), "CUDA error: invalid configuration argument");
                    } else {
                        assert_eq!(result.unwrap().sizes()[..], [4, 3]);
                    }
                }
            }
        }
    }
}

// PyTorch 2.12.1+cu126 on RTX 3080 returned an extra zero in bag_size
// and -1 in each max_indices column of an empty or entirely padded bag.
#[test]
fn cuda_embedding_bag_terminal_offset_and_empty_winners() {
    let Some(_turn) = turn() else { return };
    if !GPU.is_cuda() {
        eprintln!("skipped: embedding bag metadata requires CUDA");
        return;
    }
    let weight = Tensor::from_slice(&(0..12).map(f64::from).collect::<Vec<_>>(), [4, 3]).to(GPU);
    let ids = Tensor::from_slice(&[1i64, 1, 0, 2, 3, 2], [6]).to(GPU);
    let offsets = Tensor::from_slice(&[0i64, 2, 2, 3, 6], [5]).to(GPU);
    let starts = ops::narrow::call(&offsets, 0, 0, 4).unwrap();
    let grad = numbers(&[4, 3], GPU).to(ScalarType::Double);
    for mode in 0..3 {
        for pad in [-1, 0] {
            let run = |o: &Tensor, last: bool| {
                let (y, map, sizes, max) = ops::_embedding_bag::call(
                    &weight, &ids, o, false, mode, false, None, last, pad,
                )
                .unwrap();
                let dx = ops::_embedding_bag_backward::call(
                    &grad, &ids, o, &map, &sizes, &max, 4, false, mode, false, None, pad,
                )
                .unwrap();
                (y.to_vec::<f64>(), dx.to_vec::<f64>(), sizes.to_vec::<i64>(), max.to_vec::<i64>())
            };
            let (y, dx, mut sizes, max) = run(&offsets, true);
            assert_eq!(sizes.pop(), Some(0));
            if mode == 2 {
                assert_eq!(max[3..6], [-1; 3]);
                if pad == 0 {
                    assert_eq!(max[6..9], [-1; 3]);
                }
            }
            assert_eq!((y, dx, sizes, max), run(&starts, false));
        }
    }
}

#[test]
fn mixed_device_commands_fail_before_launch() {
    struct RestoreJoining;
    impl Drop for RestoreJoining {
        fn drop(&mut self) {
            set_joining(Joining::On);
        }
    }

    let Some(_turn) = turn() else { return };
    let _restore = RestoreJoining;
    let input = numbers(&[1, 2], GPU);
    let target = Tensor::from_slice(&[0i64], [1]);
    for mode in [Joining::Off, Joining::On] {
        set_joining(mode);
        let before = try_counts(GPU).unwrap();
        let error = ops::nll_loss_forward::call(&input, &target, None, 0, -100).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert!(error.message().contains("same device"), "{error}");
        assert_eq!(try_counts(GPU).unwrap(), before);
    }
    let local = target.to(GPU);
    ops::nll_loss_forward::call(&input, &local, None, 0, -100).unwrap();
    backend::try_synchronize().unwrap();
}

#[track_caller]
fn assert_device_error<T>(result: Result<T>) {
    let error = result.map(drop).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime, "{error}");
    assert!(error.message().contains("same device"), "{error}");
}

fn check_mixed_inputs(local: Device, other: Device) {
    for rows in [0, 1] {
        let x = numbers(&[rows, 2], local);
        let foreign = x.to(other);
        let values = numbers(&[rows, 2], local);
        let index = Tensor::from_vec(vec![0i64; rows as usize], [rows]).to(other);
        let here = index.to(local);
        let column = ops::view::call(&index, &[rows, 1]).unwrap();
        assert_device_error(ops::gather::call(&x, 1, &column, false));
        assert_device_error(ops::scatter::call(&x, 1, &column, &values));
        let local_column = column.to(local);
        assert_device_error(ops::scatter::call(&x, 1, &local_column, &foreign));
        assert_device_error(ops::index_add::call(&x, 0, &index, &values, 1.into()));
        assert_device_error(ops::index_add::call(&x, 0, &here, &foreign, 1.into()));
        assert_device_error(ops::index_reduce::call(&x, 0, &index, &values, "prod", true));
        assert_device_error(ops::index_reduce::call(&x, 0, &here, &foreign, "prod", true));
        assert_device_error(ops::embedding_dense_backward::call(&x, &index, 2, -1, false));
        assert_device_error(ops::nll_loss_forward::call(&x, &index, None, 0, -100));
        let total = numbers(&[], local);
        let grad = numbers(&[rows], local);
        let out = grad.to(other);
        assert_device_error(ops::nll_loss_forward_output::call(
            &x, &here, None, 0, -100, &out, &total,
        ));
        assert_device_error(ops::nll_loss_backward_grad_input::call(
            &grad, &x, &here, None, 0, -100, &total, &foreign,
        ));
        if local.is_cuda() && other.is_cuda() {
            assert_device_error(ops::_index_put_impl_::call(
                &x,
                &[Some(here.shallow_clone())],
                &numbers(&[], other),
                false,
                false,
            ));
        }
        for accumulate in [false, true] {
            assert_device_error(ops::_index_put_impl_::call(
                &x,
                &[Some(index.shallow_clone())],
                &values,
                accumulate,
                false,
            ));
            assert_device_error(ops::_index_put_impl_::call(
                &x,
                &[Some(here.shallow_clone())],
                &foreign,
                accumulate,
                false,
            ));
        }
    }
}

#[test]
fn cuda_arguments_are_checked_even_with_cpu_input() {
    let Some(_turn) = turn() else { return };
    if !torch2rust_gpu::cuda::is_available() {
        println!("skipped, requires a visible CUDA device");
        return;
    }
    check_mixed_inputs(CPU, torch2rust_gpu::cuda::CUDA);
}

#[test]
fn index_put_accepts_cpu_indices_and_a_cpu_scalar() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[1, 2], GPU);
    let scalar = numbers(&[], CPU);
    let index = Tensor::from_slice(&[0i64], [1]);
    ops::_index_put_impl_::call(&x, &[Some(index)], &scalar, false, false).unwrap();
    assert_eq!(x.to_vec::<f32>(), scalar.to_vec::<f32>().repeat(2));
}

#[test]
fn empty_mps_operations_follow_their_device_rules() {
    let Some(_turn) = turn() else { return };
    if !torch2rust_gpu::mps::is_available() {
        println!("skipped, requires MPS");
        return;
    }
    let x = numbers(&[0, 2], common::MPS);
    let source = numbers(&[0, 2], common::MPS);
    let index = Tensor::from_slice::<i64>(&[], [0]);
    let column = ops::view::call(&index, &[0, 1]).unwrap();
    ops::gather::call(&x, 1, &column, false).unwrap();
    ops::scatter::call(&x, 1, &column, &source).unwrap();
    ops::index_add::call(&x, 0, &index, &source, 1.into()).unwrap();
    for reduction in [0, 1, 2] {
        let (loss, total) = ops::nll_loss_forward::call(&x, &index, None, reduction, -100).unwrap();
        // PyTorch 2.12.1 on MPS returns an empty loss, NaN or zero, respectively.
        assert_eq!(loss.device(), common::MPS);
        match reduction {
            0 => assert_eq!(loss.numel(), 0),
            1 => assert!(loss.to_vec::<f32>()[0].is_nan()),
            _ => assert_eq!(loss.to_vec::<f32>(), [0.0]),
        }
        assert_eq!(total.to_vec::<f32>(), [0.0]);
    }
    assert_device_error(ops::index_reduce::call(&x, 0, &index, &source, "prod", true));
    assert_device_error(ops::embedding_dense_backward::call(&x, &index, 2, -1, false));
}

#[test]
fn two_cuda_devices_require_an_explicit_copy() {
    let Some(_turn) = turn() else { return };
    if torch2rust_gpu::cuda::device_count() < 2 {
        println!("skipped, requires two visible CUDA devices");
        return;
    }
    let first = torch2rust_gpu::cuda::CUDA;
    let second = Device::new(DeviceType::CUDA, 1);
    check_mixed_inputs(first, second);
    for rows in [0, 1] {
        let input = numbers(&[rows, 2], first);
        let target = Tensor::from_vec(vec![0i64; rows as usize], [rows]).to(second);
        assert_eq!(target.device(), second);
        let index = ops::view::call(&target, &[rows, 1]).unwrap();
        let copied = input.to(second);
        assert_eq!(copied.device(), second);
        assert_eq!(copied.to_vec::<f32>(), input.to_vec::<f32>());
        ops::gather::call(&copied, 1, &index, false).unwrap();
        ops::nll_loss_forward::call(&input, &target.to(first), None, 0, -100).unwrap();
    }
}

#[test]
fn updates_through_views_are_seen_in_order() {
    let Some(_turn) = turn() else { return };
    assert_same(|device| {
        let x = numbers(&[40, 50], device);
        let rows = ops::slice::call(&x, 0, Some(1), None, 2)?;
        let transposed = ops::t::call(&x)?;
        ops::add_::call(&rows, &numbers(&[50], device), Scalar::Long(2))?;
        ops::mul__scalar::call(&transposed, 1.5.into())?;
        let copy = x.clone();
        ops::copy_::call(&ops::select::call(&x, 0, 3)?, &ops::select::call(&x, 0, 4)?, false)?;
        // A row that depends on what the last three commands wrote.
        ops::add_::call(
            &ops::select::call(&transposed, 0, 7)?,
            &ops::select::call(&copy, 1, 8)?,
            Scalar::Long(1),
        )?;
        ops::zero_::call(&ops::slice::call(&transposed, 0, Some(45), None, 1)?)?;
        let product = ops::mm::call(&x, &transposed)?;
        ops::fill__scalar::call(&rows, 9.into())?;
        Ok(vec![x, copy, product])
    });
}

#[test]
fn a_long_chain_gives_the_same_result() {
    let Some(_turn) = turn() else { return };
    assert_same(|device| {
        let (mut x, y) = (numbers(&[300], device), numbers(&[300], device));
        for i in 0..200 {
            x = ops::add::call(&x, &y, (0.01 * f64::from(i)).into())?;
            ops::mul__scalar::call(&x, 0.9.into())?;
            if i % 50 == 0 {
                ops::item::call(&ops::sum::call(&x, None)?)?;
            }
        }
        Ok(vec![x])
    });
}

#[test]
fn writes_from_the_cpu_do_not_overtake_commands() {
    let Some(_turn) = turn() else { return };
    assert_same(|device| {
        let x = numbers(&[5000], device);
        let mut results = vec![];
        for i in 0..20 {
            results.push(ops::mul_scalar::call(&x, 2.into())?);
            // The commands above have not run yet, and must see the old elements.
            let new = Tensor::from_vec(vec![i as f32; 5000], [5000]);
            ops::copy_::call(&x, &new, false)?;
        }
        Ok(results)
    });
}

#[test]
fn memory_is_not_reused_too_early() {
    let Some(_turn) = turn() else { return };
    assert_same(|device| {
        let x = numbers(&[100, 100], device);
        let mut sum = ops::zeros_like::call(&x, None, None, None, None, None)?;
        for i in 0..100 {
            // Every step drops tensors whose commands are still on their way, and the next one gets
            // their memory.
            let a = ops::add_scalar::call(&x, i.into(), Scalar::Long(1))?;
            let b = ops::mul::call(&a, &x)?;
            drop(a);
            let c = ops::neg::call(&b)?;
            drop(b);
            sum = ops::add::call(&sum, &c, Scalar::Long(1))?;
        }
        Ok(vec![sum])
    });
}

#[test]
fn threads_can_share_the_gpu() {
    let Some(_turn) = turn() else { return };
    let program = |thread: i64, device: Device| -> Result<Tensor> {
        let x = numbers(&[30 + thread, 40], device);
        let mut y = ops::mm::call(&x, &ops::t::call(&x)?)?;
        for i in 0..40 {
            y = ops::tanh::call(&ops::add_scalar::call(&y, (i % 3).into(), Scalar::Long(1))?)?;
            if i % 10 == thread {
                ops::item::call(&ops::max::call(&y)?)?;
            }
        }
        Ok(y)
    };
    let shared = numbers(&[1000], GPU);
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let shared = &shared;
            scope.spawn(move || {
                for _ in 0..5 {
                    assert_same(|device| Ok(vec![program(thread, device)?]));
                    ops::add__scalar::call(shared, 1.into(), Scalar::Long(1)).unwrap();
                }
            });
        }
    });
    let expected: Vec<f32> =
        numbers(&[1000], CPU).to_vec().iter().map(|x: &f32| x + 40.0).collect();
    assert_eq!(shared.to_vec::<f32>(), expected);
}

#[test]
fn an_index_outside_a_tensor_is_an_error_and_touches_nothing() {
    let Some(_turn) = turn() else { return };
    let expected = if GPU.is_cuda() { ErrorKind::Accelerator } else { ErrorKind::Index };
    let index = |values: &[i64]| Tensor::from_slice(values, [values.len() as i64]).to(GPU);
    // The rows are parts of a larger tensor, so that wrong accesses would be visible.
    let all = ops::zeros::call(&[3, 4], Some(ScalarType::Float), None, Some(GPU), None).unwrap();
    let row = ops::select::call(&all, 0, 1).unwrap();
    let ones =
        ops::ones_like::call(&index(&[0; 3]).to(ScalarType::Float), None, None, None, None, None);
    let ones = ones.unwrap();
    type Call<'a> = Box<dyn Fn(&Tensor) -> Result<Tensor> + 'a>;
    // Three windows with two of the four elements, which stand for an image with a single row.
    let image = |tensor: &Tensor| ops::view::call(tensor, &[1, 1, tensor.numel()]);
    let max_pool2d_backward = |i: &Tensor| {
        let (row, size, no) = (image(&row)?, [1, 2], [0, 0]);
        let backward = ops::max_pool2d_with_indices_backward_grad_input::call;
        backward(&image(&ones)?, &row, &size, &[1, 1], &no, &[1, 1], false, &image(i)?, &row)
    };
    let calls: [(&str, Call); 6] = [
        ("gather", Box::new(|i| ops::gather::call(&row, 0, i, false))),
        ("index_select", Box::new(|i| ops::index_select::call(&row, 0, i))),
        ("scatter", Box::new(|i| ops::scatter_::call(&row, 0, i, &ones))),
        ("scatter_add", Box::new(|i| ops::scatter_add_::call(&row, 0, i, &ones))),
        (
            "index_put",
            Box::new(|i| ops::index_put_::call(&row, &[Some(i.shallow_clone())], &ones, true)),
        ),
        // The gradient of `max_pool2d`, which is a sum at the places of the largest elements.
        ("scatter_add", Box::new(max_pool2d_backward)),
    ];
    for (name, call) in &calls {
        for wrong in [4, 7, i64::MAX, -5, i64::MIN] {
            ops::zero_::call(&all).unwrap();
            // The call itself succeeds, because the GPU has not looked at the index yet.
            call(&index(&[2, wrong, 2])).unwrap();
            let error = backend::try_synchronize().unwrap_err();
            assert_eq!(error.kind(), expected, "{error}");
            assert!(error.message().contains(name), "{error}");
            // It is reported once.
            backend::synchronize();
            let elements = all.to_vec::<f32>();
            let is_zero = |(i, x): (usize, &f32)| i == 6 || *x == 0.0;
            assert!(elements.iter().enumerate().all(is_zero), "{name} {wrong}: {elements:?}");
        }
    }
    let input = numbers(&[3, 4], GPU);
    let nll = |target: &[i64]| {
        ops::nll_loss::call(&input, &index(target), None, 1, -100).unwrap();
        backend::try_synchronize()
    };
    nll(&[0, -100, 3]).unwrap();
    assert_eq!(nll(&[0, 4, 1]).unwrap_err().kind(), expected);
    // A number that the CPU needs reports the error as well.
    call_and_drop(ops::gather::call(&row, 0, &index(&[9]), false));
    assert_eq!(ops::item::call(&ops::sum::call(&all, None).unwrap()).unwrap_err().kind(), expected);
}

/// There is no memory to give to a kernel, so the call itself finds the error.
#[test]
fn an_index_into_nothing_is_an_error_at_once() {
    let Some(_turn) = turn() else { return };
    let index = Tensor::from_slice(&[0i64], [1]).to(GPU);
    let (nothing, one) = (numbers(&[0], GPU), numbers(&[1], GPU));
    let calls = [
        ("gather", ops::gather::call(&nothing, 0, &index, false)),
        ("scatter", ops::scatter::call(&nothing, 0, &index, &one)),
        ("scatter_add", ops::scatter_add::call(&nothing, 0, &index, &one)),
        ("index_add", ops::index_add::call(&nothing, 0, &index, &one, Scalar::Long(1))),
        ("index_select", ops::index_select::call(&nothing, 0, &index)),
    ];
    for (name, result) in calls {
        let error = result.unwrap_err();
        // PyTorch for CUDA views the tensor in the shape of the index for the first three, which needs
        // memory that it does not have.
        let (kind, text) = match (GPU.is_cuda(), name) {
            (true, "gather" | "scatter" | "scatter_add") => (ErrorKind::Runtime, "out of bounds"),
            (true, _) => (ErrorKind::Accelerator, "out of range"),
            (false, _) => (ErrorKind::Index, "out of range"),
        };
        assert_eq!(error.kind(), kind, "{name}: {error}");
        assert!(error.message().contains(text), "{name}: {error}");
    }
    backend::synchronize();
}

/// CUDA starts 65,535 groups in one direction at most, each for 32 rows. The numbers are small enough for the
/// type.
#[test]
fn a_product_can_have_more_rows_than_a_command_has_groups() {
    let Some(_turn) = turn() else { return };
    let rows = 65_535 * 32 + 100;
    let column: Vec<i32> = (0..rows).map(|i| i % 1000 - 500).collect();
    let a = Tensor::from_slice(&column, [rows.into(), 1]).to(GPU);
    let b = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6, 7, 8], [1, 8]).to(GPU);
    let product = if GPU.is_cuda() {
        assert_eq!(ops::mm::call(&a, &b).unwrap_err().kind(), ErrorKind::NotImplemented);
        ops::mm::call(&a.to(ScalarType::Float), &b.to(ScalarType::Float))
            .unwrap()
            .to(ScalarType::Int)
    } else {
        ops::mm::call(&a, &b).unwrap()
    };
    let product = product.to_vec::<i32>();
    let expected = column.iter().flat_map(|x| (1..=8).map(move |y| x * y));
    assert_eq!(product.len(), column.len() * 8);
    assert!(product.iter().zip(expected).all(|(a, b)| *a == b));
}

fn call_and_drop(result: Result<Tensor>) {
    drop(result.unwrap());
}

#[test]
fn what_the_gpu_cannot_do_is_an_error() {
    let Some(_turn) = turn() else { return };
    let x = numbers(&[4], GPU);
    let doubles = Tensor::from_slice(&[1f64], [1]);
    for result in [x.try_to(ScalarType::Double), doubles.try_to(GPU)] {
        if GPU.is_cuda() {
            assert_eq!(result.unwrap().dtype(), ScalarType::Double);
            continue;
        }
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Type);
        assert!(error.message().contains("float64"), "{error}");
    }
    let sums = ops::cumsum::call(&x, 0, None).unwrap();
    assert_eq!(sums.device(), GPU);
    let expected = ops::cumsum::call(&x.to(CPU), 0, None).unwrap();
    assert_eq!(sums.to_vec::<f32>(), expected.to_vec::<f32>());
    let weights = ops::ones_like::call(&x, None, None, None, None, None).unwrap();
    let sample = ops::multinomial::call(&weights, 1, false, Some(&generator(73))).unwrap();
    assert_eq!(sample.device(), GPU);
    assert_eq!(sample.sizes().as_slice(), &[1]);
    // A CPU-only kernel must not run implicitly on GPU inputs.
    let q = numbers(&[1, 1, 2, 4], GPU);
    let error =
        ops::_scaled_dot_product_flash_attention_for_cpu::call(&q, &q, &q, 0., false, None, None)
            .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    let message = error.message();
    assert!(
        message.contains("aten::_scaled_dot_product_flash_attention_for_cpu")
            && message.contains(if GPU.is_cuda() { "cuda" } else { "mps" }),
        "{message}"
    );
    // A half precision result keeps its storage type.
    for dtype in [ScalarType::Half, ScalarType::BFloat16] {
        let half = x.to(dtype);
        assert_eq!(half.to(ScalarType::Float).to_vec::<f32>(), x.to_vec::<f32>());
        assert_eq!(ops::exp::call(&half).unwrap().dtype(), dtype);
    }
    let mixed = ops::add::call(&x, &x.to(CPU), Scalar::Long(1)).unwrap_err();
    assert_eq!(mixed.kind(), ErrorKind::Runtime);
}

#[test]
fn memory_is_kept_until_the_cache_is_emptied() {
    let Some(_turn) = turn() else { return };
    backend::synchronize();
    backend::empty_cache();
    let (used, reserved) = (used_bytes(), reserved_bytes());
    let nbytes = 64 << 20;
    let empty = || {
        let sizes = [nbytes / 4];
        ops::empty::call(&sizes, Some(ScalarType::Float), None, Some(GPU), None, None).unwrap()
    };
    let x = empty();
    assert!(used_bytes() >= used + nbytes as usize);
    let with_x = reserved_bytes();
    // CubeCL can reuse a free region of a page retained by another allocation
    // even after memory_cleanup. Its reservation must cover all live tensors.
    if cfg!(any(feature = "metal-native", feature = "cuda")) {
        assert!(with_x >= used_bytes());
    } else {
        assert!(with_x >= reserved + nbytes as usize);
    }
    ops::fill__scalar::call(&x, 1.into()).unwrap();
    drop(x);
    assert_eq!(used_bytes(), used);
    assert_eq!(reserved_bytes(), with_x);
    let y = empty();
    let with_y = reserved_bytes();
    drop(y);
    backend::empty_cache();
    // The pools of CubeCL decide themselves what they reuse and how much they give back.
    if !cfg!(any(feature = "metal-native", feature = "cuda")) {
        assert_eq!((with_y, reserved_bytes()), (with_x, reserved));
    }
    #[cfg(not(feature = "cuda"))]
    assert!(torch2rust_gpu::mps::recommended_max_memory() > 1 << 30);

    let too_large = 1i64 << 42;
    let result =
        ops::empty::call(&[too_large], Some(ScalarType::Byte), None, Some(GPU), None, None);
    assert_eq!(result.unwrap_err().kind(), ErrorKind::OutOfMemory);
}

fn generator(seed: u64) -> Generator {
    Generator::new_opts(GeneratorOpts { device: GPU }).manual_seed(seed)
}

fn empty(count: i64, dtype: ScalarType) -> Tensor {
    ops::empty::call(&[count], Some(dtype), None, Some(GPU), None, None).unwrap()
}

#[test]
fn a_seed_gives_the_same_numbers_again() {
    let Some(_turn) = turn() else { return };
    let draw = || {
        let x = empty(1000, ScalarType::Float);
        ops::uniform_::call(&x, 0.0, 1.0, None).unwrap();
        x.to_vec::<f32>()
    };
    backend::manual_seed(5);
    let first = draw();
    let state = backend::get_rng_state();
    assert_eq!((state.device(), state.dtype()), (Device::from(DeviceType::CPU), ScalarType::Byte));
    let second = draw();
    assert_ne!(first, second);
    backend::set_rng_state(&state);
    assert_eq!(draw(), second);
    torch2rust_aten::manual_seed(5);
    assert_eq!(draw(), first);
    backend::manual_seed(6);
    assert_ne!(draw(), first);
    #[cfg(not(feature = "cuda"))]
    assert_ne!(backend::seed(), backend::seed());
    #[cfg(feature = "cuda")]
    {
        backend::seed();
        let seed = backend::initial_seed();
        backend::seed();
        assert_ne!(seed, backend::initial_seed());
    }

    let too_short = Tensor::from_slice(&[0u8; 5], [5]);
    assert!(backend::try_set_rng_state(&too_short).is_err());
    let x = empty(3, ScalarType::Float);
    let cpu = Generator::new();
    assert_eq!(
        ops::uniform_::call(&x, 0.0, 1.0, Some(&cpu)).unwrap_err().kind(),
        ErrorKind::Runtime
    );
}

/// The mean and the standard deviation.
fn moments(values: &[f32]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().map(|x| f64::from(*x)).sum::<f64>() / count;
    let square = values.iter().map(|x| (f64::from(*x) - mean).powi(2)).sum::<f64>() / count;
    (mean, square.sqrt())
}

#[test]
fn random_numbers_have_the_right_distribution() {
    let Some(_turn) = turn() else { return };
    const COUNT: i64 = 1 << 18;
    // A mean of so many numbers lies within five of these with near certainty.
    let error = 1.0 / (COUNT as f64).sqrt();
    let own = generator(3);
    let own = Some(&own);

    let x = empty(COUNT, ScalarType::Float);
    ops::uniform_::call(&x, -1.0, 3.0, own).unwrap();
    let values = x.to_vec::<f32>();
    assert!(values.iter().all(|x| (-1.0..3.0).contains(x)));
    let (mean, deviation) = moments(&values);
    let expected = 4.0 / 12f64.sqrt();
    assert!((mean - 1.0).abs() < 5.0 * expected * error && (deviation - expected).abs() < 0.01);
    // Every sixteenth of the range has its share, and neighbours do not depend on each other.
    let mut counts = [[0u32; 16]; 2];
    for pair in values.as_chunks::<2>().0 {
        for (counts, x) in counts.iter_mut().zip(pair) {
            counts[((x + 1.0) * 4.0) as usize] += 1;
        }
    }
    let share = COUNT as f64 / 32.0;
    assert!(counts.iter().flatten().all(|n| (f64::from(*n) - share).abs() < 5.0 * share.sqrt()));
    let products: Vec<f32> = values.windows(2).map(|x| (x[0] - 1.0) * (x[1] - 1.0)).collect();
    assert!(moments(&products).0.abs() < 5.0 * expected * expected * error);

    ops::normal_::call(&x, 2.0, 0.5, own).unwrap();
    let values = x.to_vec::<f32>();
    let (mean, deviation) = moments(&values);
    assert!((mean - 2.0).abs() < 2.5 * error && (deviation - 0.5).abs() < 0.01);
    let within = |width: f32| {
        let inside = values.iter().filter(|x| (**x - 2.0).abs() < 0.5 * width).count();
        inside as f64 / COUNT as f64
    };
    assert!((within(1.0) - 0.6827).abs() < 0.005 && (within(2.0) - 0.9545).abs() < 0.003);

    ops::bernoulli__float::call(&x, 0.3, own).unwrap();
    let values = x.to_vec::<f32>();
    assert!(values.iter().all(|x| *x == 0.0 || *x == 1.0));
    assert!((moments(&values).0 - 0.3).abs() < 2.5 * error);
    let p = ops::expand::call(
        &Tensor::from_slice(&[0.0f32, 0.8, 1.0], [3, 1]).to(GPU),
        &[3, 9999],
        false,
    );
    let drawn = ops::bernoulli::call(&p.unwrap(), own).unwrap().to_vec::<f32>();
    let means: Vec<f64> = drawn.chunks(9999).map(|row| moments(row).0).collect();
    assert!(means[0] == 0.0 && (means[1] - 0.8).abs() < 0.025 && means[2] == 1.0);

    // Bounded integer draws support every real storage type, even when
    // unbounded random_ has no distribution for that dtype.
    for dtype in [
        ScalarType::Half,
        ScalarType::BFloat16,
        ScalarType::Char,
        ScalarType::Short,
        ScalarType::UInt16,
        ScalarType::UInt32,
        ScalarType::UInt64,
    ] {
        let draw = || {
            let x = empty(1025, dtype);
            ops::random__from::call(&x, 3, Some(27), Some(&generator(17))).unwrap();
            x.to(ScalarType::Long).to_vec::<i64>()
        };
        let values = draw();
        assert_eq!(values, draw());
        assert!(values.iter().all(|x| (3..27).contains(x)));
        assert!(values.windows(2).any(|pair| pair[0] != pair[1]));
    }

    let x = empty(COUNT, ScalarType::Long);
    ops::random__from::call(&x, -3, Some(4), own).unwrap();
    let values = x.to_vec::<i64>();
    let share = COUNT as f64 / 7.0;
    for value in -3..4 {
        let count = values.iter().filter(|x| **x == value).count() as f64;
        assert!((count - share).abs() < 5.0 * share.sqrt(), "{value} came {count} times");
    }
    ops::random_::call(&x, own).unwrap();
    let values = x.to_vec::<i64>();
    assert!(values.iter().all(|x| *x >= 0) && values.iter().any(|x| *x > 1 << 62));
}

#[test]
fn permutations_have_every_number_once() {
    let Some(_turn) = turn() else { return };
    let own = generator(4);
    let options = |n: i64| {
        ops::randperm_generator::call(n, Some(&own), Some(ScalarType::Long), None, Some(GPU), None)
    };
    for n in [0, 1, 2, 3, 255, 256, 257, 1000, 60_000] {
        let values = options(n).unwrap().to_vec::<i64>();
        let mut sorted = values.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<i64>>());
        assert!(n < 100 || values != sorted);
    }
    // Every order of three numbers is equally likely.
    let mut counts = std::collections::BTreeMap::new();
    for _ in 0..3000 {
        *counts.entry(options(3).unwrap().to_vec::<i64>()).or_insert(0) += 1;
    }
    assert!(counts.len() == 6 && counts.values().all(|n| (400..600).contains(n)), "{counts:?}");
}

#[test]
fn waiting_ends_while_others_send_commands() {
    let Some(_turn) = turn() else { return };
    let is_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let x = numbers(&[100], GPU);
            while !is_done.load(Ordering::Relaxed) {
                ops::add__scalar::call(&x, 1.into(), Scalar::Long(1)).unwrap();
            }
        });
        for _ in 0..100 {
            backend::synchronize();
        }
        is_done.store(true, Ordering::Relaxed);
    });
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_devices_have_separate_storage_queues_and_seeds() {
    let Some(_turn) = turn() else { return };
    if backend::device_count() < 2 {
        println!("skipped, because fewer than two CUDA devices are visible");
        return;
    }
    let other = Device::new(DeviceType::CUDA, 1);
    let initial = backend::current_device();
    let states = backend::get_rng_state_all();
    backend::set_device(0);
    backend::manual_seed(73);
    let host = numbers(&[4, 5], CPU);
    let x = host.to(GPU);
    let used = used_bytes();
    backend::set_device(1);
    backend::manual_seed(89);
    let before = used_bytes();
    let y = x.to(other);
    assert_eq!(y.device(), other);
    assert!(used_bytes() > before);
    let z = y.try_add(&y).unwrap();
    assert_eq!(backend::initial_seed(), 89);
    assert_eq!(x.try_add(&y).unwrap_err().kind(), ErrorKind::Runtime);
    backend::set_device(0);
    assert_eq!(backend::initial_seed(), 73);
    assert_eq!(used_bytes(), used);
    let back = z.to(GPU);
    assert_eq!(back.device(), GPU);
    assert_eq!(back.to_vec::<f32>(), host.try_add(&host).unwrap().to_vec::<f32>());
    backend::set_rng_state_all(&states);
    backend::set_device(initial);
}

#[test]
fn transformed_draws_repeat_and_match_their_cdfs() {
    let Some(_turn) = turn() else { return };
    const N: i64 = 65537;
    // Dvoretzky-Kiefer-Wolfowitz and a union bound over four distributions.
    let limit = ((8.0e12_f64).ln() / (2.0 * N as f64)).sqrt();
    for kind in 0..4 {
        let sample = || {
            let g = generator(19);
            let x = empty(N, ScalarType::Float);
            match kind {
                0 => ops::exponential_::call(&x, 2., Some(&g)),
                1 => ops::cauchy_::call(&x, 1., 2., Some(&g)),
                2 => ops::geometric_::call(&x, 0.25, Some(&g)),
                _ => ops::log_normal_::call(&x, 1., 0.5, Some(&g)),
            }
            .unwrap()
            .to_vec::<f32>()
        };
        let values = sample();
        assert!(values == sample());
        let check = |x: f64, expected: f64| {
            let observed = values.iter().filter(|v| f64::from(**v) <= x).count() as f64 / N as f64;
            assert!(
                (observed - expected).abs() <= limit,
                "distribution {kind} at {x}: {observed} vs {expected}"
            );
        };
        for i in 1..20 {
            let p = f64::from(i) / 20.;
            match kind {
                0 => check(-(-p).ln_1p() / 2., p),
                1 => check(1. + 2. * (std::f64::consts::PI * (p - 0.5)).tan(), p),
                2 => check(f64::from(i), 1. - 0.75_f64.powi(i)),
                _ => {
                    // Integrate the standard normal density by its Taylor series on [-2,2].
                    let z = (p - 0.5) * 4.;
                    let mut term = z;
                    let mut integral = z;
                    for k in 1..24 {
                        term *= -z * z / (2. * f64::from(k));
                        integral += term / f64::from(2 * k + 1);
                    }
                    check((1. + 0.5 * z).exp(), 0.5 + integral / std::f64::consts::TAU.sqrt());
                }
            }
        }
    }
}

#[test]
fn multinomial_draws_with_and_without_replacement() {
    let Some(_turn) = turn() else { return };
    const ROWS: i64 = 32768;
    let weights = Tensor::from_slice(&[0f32, 1., 2., 3.], [1, 4]).to(GPU);
    let weights = ops::expand::call(&weights, &[ROWS, 4], false).unwrap();
    // Hoeffding for 32 joint frequencies with a family error probability of 1e-12.
    let limit = (64e12_f64.ln() / (2. * ROWS as f64)).sqrt();
    for replacement in [true, false] {
        let draw = || {
            ops::multinomial::call(&weights, 2, replacement, Some(&generator(73)))
                .unwrap()
                .to_vec::<i64>()
        };
        let values = draw();
        assert!(values == draw());
        let mut counts = [[0usize; 4]; 4];
        for &[a, b] in values.as_chunks::<2>().0 {
            assert!(a != 0 && b != 0 && (replacement || a != b));
            counts[a as usize][b as usize] += 1;
        }
        for (a, row) in counts.iter().enumerate() {
            for (b, count) in row.iter().enumerate() {
                let expected = if !replacement && a == b {
                    0.
                } else {
                    a as f64 / 6. * b as f64 / if replacement { 6. } else { 6. - a as f64 }
                };
                assert!((*count as f64 / ROWS as f64 - expected).abs() < limit);
            }
        }
    }
}

#[test]
fn poisson_binomial_gamma_dirichlet_on_gpu() {
    let Some(_turn) = turn() else { return };
    const N: i64 = 16384;
    // Chebyshev / CLT 6-sigma bound for sample mean of N independent draws.
    let bound = |var: f64| 6.0 * (var / N as f64).sqrt();

    // Poisson(lambda=4.0) and Poisson(lambda=25.0): mean = var = lambda.
    for lambda in [4.0_f32, 25.0] {
        let rates =
            ops::full::call(&[N], lambda.into(), Some(ScalarType::Float), None, Some(GPU), None)
                .unwrap();
        let draw = || ops::poisson::call(&rates, Some(&generator(41))).unwrap().to_vec::<f32>();
        let values = draw();
        assert_eq!(values, draw());
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        assert!(
            (mean - f64::from(lambda)).abs() < bound(f64::from(lambda)),
            "poisson({lambda}) mean={mean}"
        );
    }

    // Binomial(n, p): mean = n*p, var = n*p*(1-p).
    for (n, p) in [(8.0_f32, 0.3_f32), (50.0, 0.7)] {
        let count = ops::full::call(&[N], n.into(), Some(ScalarType::Float), None, Some(GPU), None)
            .unwrap();
        let prob = ops::full::call(&[N], p.into(), Some(ScalarType::Float), None, Some(GPU), None)
            .unwrap();
        let draw =
            || ops::binomial::call(&count, &prob, Some(&generator(43))).unwrap().to_vec::<f32>();
        let values = draw();
        assert_eq!(values, draw());
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        let expected = f64::from(n) * f64::from(p);
        let var = expected * (1.0 - f64::from(p));
        assert!((mean - expected).abs() < bound(var), "binomial({n}, {p}) mean={mean}");
    }

    // StandardGamma(alpha): mean = alpha, var = alpha.
    for alpha in [0.5_f32, 3.5] {
        let a = ops::full::call(&[N], alpha.into(), Some(ScalarType::Float), None, Some(GPU), None)
            .unwrap();
        let draw = || ops::_standard_gamma::call(&a, Some(&generator(47))).unwrap().to_vec::<f32>();
        let values = draw();
        assert_eq!(values, draw());
        assert!(values.iter().all(|&v| v > 0.0 && v.is_finite()));
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        assert!(
            (mean - f64::from(alpha)).abs() < bound(f64::from(alpha)),
            "gamma({alpha}) mean={mean}"
        );
    }

    // Dirichlet([1.0, 2.0, 5.0]): mean = [1/8, 2/8, 5/8], each row sums to 1.
    let alpha = ops::expand::call(
        &Tensor::from_slice(&[1.0_f32, 2.0, 5.0], [1, 3]).to(GPU),
        &[N, 3],
        false,
    )
    .unwrap();
    let draw =
        || ops::_sample_dirichlet::call(&alpha, Some(&generator(53))).unwrap().to_vec::<f32>();
    let values = draw();
    assert_eq!(values, draw());
    let mut means = [0.0_f64; 3];
    for row in values.as_chunks::<3>().0 {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "dirichlet row sum={sum}");
        for i in 0..3 {
            means[i] += f64::from(row[i]);
        }
    }
    for (i, &a) in [1.0_f64, 2.0, 5.0].iter().enumerate() {
        let expected = a / 8.0;
        let var = expected * (1.0 - expected) / 9.0;
        let actual = means[i] / N as f64;
        assert!((actual - expected).abs() < bound(var), "dirichlet[{i}] mean={actual}");
    }
}

// Check both sides of every step of the empirical CDF. The DKW bound gives a
// false rejection probability at most 1e-12 for each uniform sample.
fn check_uniform(values: &[f32], low: f64, high: f64) {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let n = sorted.len() as f64;
    let limit = (2e12_f64.ln() / (2. * n)).sqrt();
    for (i, value) in sorted.into_iter().enumerate() {
        let cdf = (f64::from(value) - low) / (high - low);
        assert!(
            (i as f64 / n - cdf).abs() <= limit && ((i + 1) as f64 / n - cdf).abs() <= limit,
            "uniform sample {i}: {value}, CDF {cdf}"
        );
    }
}

#[test]
fn empty_rrelu_training_checks_buffer_types_except_on_cuda() {
    let Some(_turn) = turn() else { return };
    let input = empty(0, ScalarType::Float);
    let noise = empty(0, ScalarType::Float);
    let out = empty(1, ScalarType::Int);
    let result =
        ops::rrelu_with_noise_out::call(&input, &noise, 0.1.into(), 0.3.into(), true, None, &out);
    if GPU.is_cuda() {
        assert_eq!(result.unwrap().sizes(), input.sizes());
        assert_eq!(out.sizes(), input.sizes());
    } else {
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Runtime);
    }
}

#[test]
fn rrelu_and_fused_dropout_on_gpu() {
    let Some(_turn) = turn() else { return };
    const N: i64 = 8192;
    let neg =
        ops::full::call(&[N], (-2.0_f32).into(), Some(ScalarType::Float), None, Some(GPU), None)
            .unwrap();
    let draw = || {
        ops::rrelu::call(&neg, 0.1.into(), 0.3.into(), true, Some(&generator(61)))
            .unwrap()
            .to_vec::<f32>()
    };
    let values = draw();
    assert_eq!(values, draw());
    assert!(values.iter().all(|&v| (-0.6..=-0.2).contains(&v)));
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
    assert!((mean - (-0.4)).abs() < 0.02, "rrelu mean={mean}");

    let ones = ops::ones::call(&[N], Some(ScalarType::Float), None, Some(GPU), None).unwrap();
    let (out, mask) = ops::_fused_dropout::call(&ones, 0.6, Some(&generator(67))).unwrap();
    let (out2, mask2) = ops::_fused_dropout::call(&ones, 0.6, Some(&generator(67))).unwrap();
    assert_eq!(out.to_vec::<f32>(), out2.to_vec::<f32>());
    assert_eq!(mask.to_vec::<u8>(), mask2.to_vec::<u8>());
    let kept = mask.to_vec::<u8>().iter().filter(|&&b| b != 0).count() as f64 / N as f64;
    assert!((kept - 0.6).abs() < 0.04, "fused_dropout kept={kept}");

    let m1 =
        ops::empty::call(&[1, 2, 64, 64], Some(ScalarType::Float), None, Some(GPU), None, None)
            .unwrap();
    let m2 =
        ops::empty::call(&[1, 2, 64, 64], Some(ScalarType::Float), None, Some(GPU), None, None)
            .unwrap();
    ops::_fill_mem_eff_dropout_mask_::call(&m1, 0.2, 123, 4).unwrap();
    ops::_fill_mem_eff_dropout_mask_::call(&m2, 0.2, 123, 4).unwrap();
    let v1 = m1.to_vec::<f32>();
    assert_eq!(v1, m2.to_vec::<f32>());
    assert!(v1.iter().all(|&v| v > 0.0 && v <= 1.0));
    check_uniform(&v1, 0., 1.);
}

#[test]
fn philox_stateless_ops_on_gpu() {
    let Some(_turn) = turn() else { return };
    let key = Tensor::from_slice(&[42_u64, 0_u64], [2]).to(GPU);
    let split = ops::_philox_key_split::call(&key, 3).unwrap();
    assert_eq!(split.sizes().as_slice(), &[3, 2]);
    let split2 = ops::_philox_key_split::call(&key, 3).unwrap();
    assert_eq!(split.to_vec::<u64>(), split2.to_vec::<u64>());
    // The counter 0 with the key 0 has numbers that the authors of Philox published.
    let zero = ops::_philox_key_split::call(&Tensor::from_slice(&[0_u64, 0], [2]).to(GPU), 1);
    let published = [0xe169_c58d_6627_e8d5_u64, 0x9b00_dbd8_bc57_ac4c];
    assert_eq!(zero.unwrap().to_vec::<u64>(), published);
    // Another number gives the key that a split has at that place.
    let second = ops::_philox_key_fold_in::call(&key, 1).unwrap().to_vec::<u64>();
    assert_eq!(second, split.to_vec::<u64>()[2..4]);
    let folded = ops::_philox_key_fold_in::call(&key, 7).unwrap();
    assert_eq!(folded.sizes().as_slice(), &[2]);
    assert_ne!(folded.to_vec::<u64>(), key.to_vec::<u64>());

    let u1 =
        ops::empty::call(&[1024], Some(ScalarType::Float), None, Some(GPU), None, None).unwrap();
    let u2 =
        ops::empty::call(&[1024], Some(ScalarType::Float), None, Some(GPU), None, None).unwrap();
    ops::_philox_uniform_::call(&u1, &key, -1.0, 3.0).unwrap();
    ops::_philox_uniform_::call(&u2, &key, -1.0, 3.0).unwrap();
    let vals = u1.to_vec::<f32>();
    assert_eq!(vals, u2.to_vec::<f32>());
    assert!(vals.iter().all(|&v| (-1.0..=3.0).contains(&v)));
    check_uniform(&vals, -1., 3.);

    let n =
        ops::empty::call(&[3, 256], Some(ScalarType::Float), None, Some(GPU), None, None).unwrap();
    let batch_key = ops::unsqueeze::call(&split, 1).unwrap();
    ops::_philox_normal_::call(&n, &batch_key, 2.0, 0.5).unwrap();
    let nvals = n.to_vec::<f32>();
    let mean = nvals.iter().map(|&v| f64::from(v)).sum::<f64>() / nvals.len() as f64;
    assert!((mean - 2.0).abs() < 0.15, "philox_normal mean={mean}");
}

#[test]
fn fused_optimizers_read_steps_and_rates_before_writes() {
    let Some(_turn) = turn() else { return };
    // Compare views into the outputs to independent snapshots, including a
    // step in a different list entry and a gradient modified by unscaling.
    for adam in [false, true] {
        let run = |snapshot: bool| {
            let vector = |x| Tensor::from_slice(&[x; 4096], [4096]).to(GPU);
            let params = [vector(0.25f32), vector(0.5)];
            let grads = [vector(2.0), vector(3.0)];
            let sums = [vector(4.0), vector(5.0)];
            let averages = [vector(0.0), vector(0.0)];
            let scalar = |x: &Tensor, i| {
                let view = x.narrow(0, i, 1);
                if snapshot { ops::clone::call(&view, None).unwrap() } else { view }
            };
            let steps = [scalar(&grads[0], 13), scalar(&sums[0], 19)];
            let rate = scalar(&params[0], 0);
            let scale = Tensor::from_slice(&[2f32], []).to(GPU);
            if adam {
                ops::_fused_adam__tensor_lr::call(
                    &params,
                    &grads,
                    &averages,
                    &sums,
                    &[],
                    &steps,
                    &rate,
                    0.9,
                    0.999,
                    0.0,
                    1e-8,
                    false,
                    false,
                    Some(&scale),
                    None,
                )
                .unwrap();
            } else {
                ops::_fused_adagrad__tensor_lr::call(
                    &params,
                    &grads,
                    &sums,
                    &steps,
                    &rate,
                    0.1,
                    0.0,
                    1e-8,
                    false,
                    Some(&scale),
                    None,
                )
                .unwrap();
            }
            [params, grads, sums, averages]
                .into_iter()
                .flatten()
                .map(|x| x.to_vec::<f32>())
                .collect::<Vec<_>>()
        };
        let expected = run(true);
        let actual = run(false);
        for (x, y) in actual.iter().zip(&expected) {
            assert_eq!(x, y);
        }
    }
}

#[test]
fn fused_optimizers_reject_foreign_device_scalars() {
    let Some(_turn) = turn() else { return };
    if torch2rust_gpu::cuda::device_count() < 2 {
        println!("skipped, requires two visible CUDA devices");
        return;
    }
    let other = Device::new(DeviceType::CUDA, 1);
    let x = || numbers(&[32], GPU);
    for (count, rate) in [(GPU, other), (other, GPU)] {
        let param = x();
        let before = param.to_vec::<f32>();
        assert_device_error(ops::_fused_adagrad__tensor_lr::call(
            std::slice::from_ref(&param),
            &[x()],
            &[x()],
            &[numbers(&[], count)],
            &numbers(&[], rate),
            0.1,
            0.0,
            1e-8,
            false,
            None,
            None,
        ));
        assert_eq!(param.to_vec::<f32>(), before);
    }
    let pair = || [x(), numbers(&[32], other)];
    assert_device_error(ops::_fused_adagrad__tensor_lr::call(
        &pair(),
        &pair(),
        &pair(),
        &[numbers(&[], GPU), numbers(&[], other)],
        &numbers(&[], GPU),
        0.1,
        0.0,
        1e-8,
        false,
        None,
        None,
    ));
}

#[test]
fn cuda_lanczos_dispatch_precedes_output_validation() {
    let Some(_turn) = turn() else { return };
    if !GPU.is_cuda() {
        eprintln!("skipped: Lanczos dispatch requires CUDA");
        return;
    }
    let input = numbers(&[2, 3, 4, 5], GPU);
    let grad = numbers(&[2, 3, 2, 3], GPU);
    for dtype in [ScalarType::Float, ScalarType::Int] {
        let out = numbers(&[0], GPU).to(dtype);
        let forward =
            ops::_upsample_lanczos2d_aa_out::call(&input, &[2, 3], false, None, None, &out);
        assert_eq!(forward.unwrap_err().kind(), ErrorKind::NotImplemented);
        assert_eq!(out.numel(), 0);
        let backward = ops::_upsample_lanczos2d_aa_backward_grad_input::call(
            &grad,
            &[2, 3],
            &input.sizes(),
            false,
            None,
            None,
            &out,
        );
        assert_eq!(backward.unwrap_err().kind(), ErrorKind::NotImplemented);
        assert_eq!(out.numel(), 0);
    }
}

#[test]
fn shared_storage_sort_and_copy() {
    let Some(_turn) = turn() else { return };
    struct RestoreJoining;
    impl Drop for RestoreJoining {
        fn drop(&mut self) {
            set_joining(Joining::On);
        }
    }
    let _restore = RestoreJoining;
    let mut types = vec![ScalarType::Float];
    if GPU.is_cuda() {
        types.push(ScalarType::Double);
    }
    for mode in [Joining::Off, Joining::On, Joining::AtOnce] {
        set_joining(mode);
        for &dtype in &types {
            let initial = numbers(&[60], GPU).to(dtype);
            let view = |t: &Tensor, stride: i64, offset| {
                ops::as_strided::call(t, &[3, 4], &[stride, 1], Some(offset)).unwrap()
            };
            let read = |t: &Tensor| t.to(ScalarType::Float).to_vec::<f32>();
            // The reported [1,1] strides and the [3,3] case have repeated
            // destinations. Compare with scattering a sort of a private input.
            for strides in [[1, 1], [3, 3], [6, 1]] {
                let backing = initial.clone();
                let input = view(&backing, 4, 1);
                let indices = Tensor::from_slice(&[0i64; 12], [3, 4]).to(GPU);
                let dest =
                    |t: &Tensor| ops::as_strided::call(t, &[3, 4], &strides, Some(0)).unwrap();
                let expected = initial.clone();
                let (values, order) =
                    ops::sort_stable::call(&input.clone(), Some(true), -1, false).unwrap();
                ops::copy_::call(&dest(&expected), &values, false).unwrap();
                ops::sort_values_stable::call(
                    &input,
                    Some(true),
                    -1,
                    false,
                    &dest(&backing),
                    &indices,
                )
                .unwrap();
                assert_eq!(read(&backing), read(&expected));
                assert_eq!(indices.to_vec::<i64>(), order.to_vec::<i64>());
            }
            // Opposite negative flags denote different logical keys even
            // when the two views have identical addresses.
            let values = view(&initial.clone(), 4, 0);
            let negative = ops::_neg_view::call(&values).unwrap();
            let (expected, expected_order) =
                ops::sort_stable::call(&negative.clone(), Some(true), -1, false).unwrap();
            let indices = Tensor::from_slice(&[0i64; 12], [3, 4]).to(GPU);
            ops::sort_values_stable::call(&negative, Some(true), -1, false, &values, &indices)
                .unwrap();
            assert_eq!(read(&values), read(&expected));
            assert_eq!(indices.to_vec::<i64>(), expected_order.to_vec::<i64>());

            // Skipping the preliminary copy must preserve its overlap errors.
            for stride in [0, 4] {
                let backing = initial.clone();
                let source = view(&backing, 4, 1);
                let destination = view(&backing, stride, 0);
                let result = ops::sort_values_stable::call(
                    &source,
                    Some(true),
                    -1,
                    false,
                    &destination,
                    &indices,
                );
                assert_eq!(result.unwrap_err().kind(), ErrorKind::Runtime);
                assert_eq!(read(&backing), read(&initial));
            }

            // A zero stride on a singleton axis is a valid layout. The
            // constant-key shortcut must still write its values.
            let backing = initial.clone();
            let singleton =
                |offset| ops::as_strided::call(&backing, &[2, 1], &[2, 0], Some(offset)).unwrap();
            let expected = read(&singleton(0));
            let indices = Tensor::from_slice(&[1i64; 2], [2, 1]).to(GPU);
            ops::sort_values_stable::call(
                &singleton(0),
                Some(true),
                -1,
                false,
                &singleton(1),
                &indices,
            )
            .unwrap();
            assert_eq!(read(&singleton(1)), expected);
            assert_eq!(indices.to_vec::<i64>(), [0, 0]);

            // The source is read and overwritten before the copy, then
            // overwritten again. Joining may not elide the snapshot.
            let mask = Tensor::from_slice(&[true, false, false, true], [1, 4]).to(GPU);
            let chain = |t: &Tensor, separate: bool| {
                let a = view(t, 6, 0);
                let b = view(t, 6, 1);
                ops::masked_fill__scalar::call(&a, &mask, 7.into()).unwrap();
                if separate {
                    let snapshot = a.clone();
                    backend::try_synchronize().unwrap();
                    ops::copy_::call(&b, &snapshot, false).unwrap();
                } else {
                    ops::copy_::call(&b, &a, false).unwrap();
                }
                ops::fill__scalar::call(&a, 0.into()).unwrap();
                read(t)
            };
            assert_eq!(chain(&initial.clone(), false), chain(&initial.clone(), true));

            for (source, target) in [(1, 0), (0, 1)] {
                let actual = initial.clone();
                let expected = initial.clone();
                ops::copy_::call(&view(&expected, 6, target), &view(&initial, 6, source), false)
                    .unwrap();
                ops::copy_::call(&view(&actual, 6, target), &view(&actual, 6, source), false)
                    .unwrap();
                assert_eq!(read(&actual), read(&expected));
            }
        }
    }
}
