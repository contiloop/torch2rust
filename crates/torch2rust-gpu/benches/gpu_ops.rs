// SPDX-License-Identifier: BSD-3-Clause

//! Operators on `mps`. `benches/reference/gpu_ops.py` has the same benchmarks for PyTorch.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{DeviceType, Result, Scalar, ScalarType};
use torch2rust_gpu::mps::{self, MPS};

fn random(sizes: &[i64]) -> Tensor {
    ops::rand::call(sizes, None, None, Some(MPS), None).expect("there is a GPU")
}

/// A call runs the operator `count` times and waits for the GPU. `prepare` makes the inputs.
fn repeat<F: Fn() -> Result<Tensor> + 'static>(
    name: impl Into<String>,
    count: usize,
    prepare: impl Fn() -> F + 'static,
) -> Benchmark {
    let name = name.into();
    let name = if count > 1 { format!("{name}_x{count}") } else { name };
    Benchmark::new(name, move || {
        let call = prepare();
        move || {
            for _ in 0..count {
                call().expect("the operator exists");
            }
            mps::synchronize();
        }
    })
}

fn main() {
    torch2rust_gpu::register();
    torch2rust_parity::reference::register();
    let mut benchmarks = vec![repeat("wait", 1, || {
        let x = random(&[1]);
        move || ops::neg::call(&x)
    })];
    for size in [1, 1000, 100_000, 1_000_000, 10_000_000] {
        benchmarks.push(repeat(
            format!("add_{size}"),
            if size > 1000 { 4 } else { 16 },
            move || {
                let (a, b) = (random(&[size]), random(&[size]));
                move || ops::add::call(&a, &b, Scalar::Long(1))
            },
        ));
    }
    benchmarks.extend([
        repeat("relu_1000000", 4, || {
            let x = random(&[1_000_000]);
            move || ops::relu::call(&x)
        }),
        repeat("gelu_1000000", 4, || {
            let x = random(&[1_000_000]);
            move || ops::gelu::call(&x, "none")
        }),
        repeat("sum_1000000", 4, || {
            let x = random(&[1_000_000]);
            move || ops::sum::call(&x, None)
        }),
        repeat("sum_rows_1000x1000", 4, || {
            let x = random(&[1000, 1000]);
            move || ops::sum_dim_intlist::call(&x, Some(&[1]), false, None)
        }),
        repeat("softmax_64x10", 16, || {
            let x = random(&[64, 10]);
            move || ops::softmax::call(&x, 1, None)
        }),
        repeat("softmax_1000x1000", 4, || {
            let x = random(&[1000, 1000]);
            move || ops::softmax::call(&x, 1, None)
        }),
        repeat("cross_entropy_64x10", 16, || {
            let x = random(&[64, 10]);
            let target = Tensor::from_vec((0..64).map(|i| i % 10).collect::<Vec<i64>>(), [64]);
            let target = target.to(MPS);
            move || ops::cross_entropy_loss::call(&x, &target, None, 1, -100, 0.0)
        }),
        // The step of SGD for the first layer of the MNIST example.
        repeat("sgd_784x128", 16, || {
            let (weight, grad) = (random(&[784, 128]), random(&[784, 128]));
            move || ops::add_::call(&weight, &grad, Scalar::Double(-1e-9))
        }),
        repeat("transposed_copy_1000x1000", 4, || {
            let x = random(&[1000, 1000]);
            move || {
                ops::contiguous::call(&ops::t::call(&x)?, torch2rust_c10::MemoryFormat::Contiguous)
            }
        }),
        repeat("convert_1000000", 4, || {
            let x = random(&[1_000_000]);
            move || x.try_to(ScalarType::Long)
        }),
        repeat("from_cpu_1000000", 1, || {
            let x = Tensor::from_vec(vec![1f32; 1_000_000], [1_000_000]);
            move || x.try_to(MPS)
        }),
        repeat("to_cpu_1000000", 1, || {
            let x = random(&[1_000_000]);
            move || x.try_to(DeviceType::CPU)
        }),
        // Every operator needs the result of the one before it.
        repeat("chain_of_20", 1, || {
            let (x, y) = (random(&[64, 128]), random(&[64, 128]));
            move || {
                let mut z = ops::add::call(&x, &y, Scalar::Long(1))?;
                for _ in 0..19 {
                    z = ops::add::call(&z, &y, Scalar::Long(1))?;
                }
                Ok(z)
            }
        }),
        // Four operators whose results in between nobody keeps.
        repeat("expression_1000000", 4, || {
            let (x, y) = (random(&[1_000_000]), random(&[1_000_000]));
            move || {
                let mut z = ops::sub::call(&x, &y, Scalar::Long(1))?;
                z = ops::mul::call(&z, &z)?;
                z = ops::mul_scalar::call(&z, 0.5.into())?;
                ops::add::call(&z, &x, Scalar::Long(1))
            }
        }),
        repeat("item", 1, || {
            let x = random(&[1]);
            move || {
                let y = ops::neg::call(&x)?;
                ops::item::call(&y)?;
                Ok(y)
            }
        }),
    ]);
    serve(&benchmarks);
}
