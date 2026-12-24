// SPDX-License-Identifier: BSD-3-Clause

//! What an operator costs besides its computation. The kernels here do nothing. Run it on an idle
//! machine with `cargo bench -p torch2rust-aten`.

use std::hint::black_box;
use std::time::Instant;
use torch2rust_aten::Generator;
use torch2rust_aten::kernels::CpuKernels;
use torch2rust_aten::native::{tensor_factories, tensor_shape, unary_ops};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{
    Backend, Tensor, TensorIterator, TensorIteratorConfig, context, ops, register_backend,
};
use torch2rust_c10::{Device, DeviceType, Result, Scalar};

struct EmptyBackend;

impl Backend for EmptyBackend {
    fn device_type(&self) -> DeviceType {
        DeviceType::CPU
    }

    fn device_count(&self) -> usize {
        1
    }

    fn current_device(&self) -> Device {
        DeviceType::CPU.into()
    }

    fn copy(&self, _iterator: &mut TensorIterator, _non_blocking: bool) -> Result<()> {
        Ok(())
    }

    fn synchronize(&self, _device: Device) -> Result<()> {
        Ok(())
    }

    fn default_generator(&self, device: Device) -> Result<Generator> {
        context::default_generator(device)
    }

    fn new_generator(&self, device: Device) -> Result<Generator> {
        context::make_generator(device)
    }
}

fn kernels() -> CpuKernels {
    CpuKernels {
        abs_out: |self_, out| unary_ops::abs_out(self_, out, |_| Ok(())),
        add_out: |iterator, _, _, _, _| iterator.lock().map(drop),
        as_strided: tensor_shape::as_strided,
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        equal: |_, _| Ok(true),
        mm_out: |_, _, _| Ok(()),
        view: tensor_shape::view,
        ..CpuKernels::incomplete()
    }
}

/// Prints the median over several rounds of the time that one call takes.
fn measure(name: &str, mut body: impl FnMut()) {
    const CALLS: u32 = 100_000;
    let mut rounds: Vec<f64> = (0..15)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..CALLS {
                body();
            }
            start.elapsed().as_nanos() as f64 / f64::from(CALLS)
        })
        .collect();
    rounds.sort_by(f64::total_cmp);
    println!("{name:<58} {:>10.1} ns  (fastest {:.1})", rounds[rounds.len() / 2], rounds[0]);
}

fn main() {
    register_backend(&EmptyBackend, || kernels().register());
    let x = Tensor::from_slice(&[1f32; 16], [4, 4]);
    let y = Tensor::from_slice(&[1f32; 16], [4, 4]);
    let row = Tensor::from_slice(&[1f32; 4], [4]);
    let transposed = x.t();

    println!("dispatch");
    let direct: fn(&Tensor, &Tensor) -> Result<bool> = |_, _| Ok(true);
    measure("the kernel of `equal` without the dispatcher", || {
        black_box(black_box(direct)(black_box(&x), black_box(&y)).unwrap());
    });
    measure("`equal`, one kernel, two tensors", || {
        black_box(ops::equal::call(black_box(&x), black_box(&y)).unwrap());
    });

    println!("the parts of an operator");
    measure("Tensor::meta (a copy)", || {
        black_box(black_box(&x).meta());
    });
    measure("a new tensor of 64 bytes", || {
        black_box(ops::empty::call(&[4, 4], None, None, None, None, None).unwrap());
    });
    measure("a number as a tensor", || {
        black_box(wrapped_scalar_tensor(Scalar::Double(1.0)).unwrap());
    });
    measure("TensorIterator, given output, equal shapes", || {
        black_box(TensorIteratorConfig::binary_op(Some(&y), &x, &x).build().unwrap());
    });
    measure("TensorIterator, given output, broadcasting", || {
        black_box(TensorIteratorConfig::binary_op(Some(&y), &x, &row).build().unwrap());
    });
    measure("TensorIterator, given output, other order", || {
        black_box(TensorIteratorConfig::binary_op(Some(&y), &x, &transposed).build().unwrap());
    });
    let iterator = TensorIteratorConfig::binary_op(Some(&y), &x, &x).build().unwrap();
    measure("TensorIterator::lock", || {
        black_box(iterator.lock().unwrap());
    });

    println!("whole operators without their computation");
    measure("x.add_(y)", || {
        black_box(ops::add_::call(&x, &y, Scalar::Long(1)).unwrap());
    });
    measure("x + y", || {
        black_box(ops::add::call(&x, &row, Scalar::Long(1)).unwrap());
    });
    measure("x + 1.0", || {
        black_box(ops::add_scalar::call(&x, Scalar::Double(1.0), Scalar::Long(1)).unwrap());
    });
    measure("x.mm(y)", || {
        black_box(ops::mm::call(&x, &y).unwrap());
    });
    measure("x.view(..)", || {
        black_box(ops::view::call(&x, &[16]).unwrap());
    });
    measure("x.abs()", || {
        black_box(ops::abs::call(&x).unwrap());
    });
}
