// SPDX-License-Identifier: BSD-3-Clause

//! Operators on `mps`. `benches/reference/gpu_ops.py` has the same benchmarks for PyTorch.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::{GradOpts, try_grad_opts};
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

type Call = fn(&[Tensor]) -> Result<Tensor>;

/// The call for tensors with these shapes, and the gradients of all.
fn with_gradients(call: Call, shapes: &[&[i64]]) -> impl Fn() -> Result<Tensor> + use<> {
    let inputs: Vec<Tensor> = shapes.iter().map(|shape| random(shape).requires_grad_()).collect();
    let output = call(&inputs).expect("the operator exists").detach();
    let grad = torch2rust_aten::functions::ones_like(&output);
    move || {
        let given = [Some(grad.shallow_clone())];
        let opts = GradOpts { grad_outputs: Some(&given), ..GradOpts::default() };
        let mut grads = try_grad_opts(&[call(&inputs)?], &inputs, opts)?;
        Ok(grads.swap_remove(0).expect("every input has a gradient"))
    }
}

fn attend(q: &Tensor, k: &Tensor, v: &Tensor, is_causal: bool) -> Result<Tensor> {
    ops::scaled_dot_product_attention::call(q, k, v, None, 0.0, is_causal, None, false)
}

fn main() {
    torch2rust_autograd::register();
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
        repeat("group_norm_32x64x32x32", 4, || {
            let (x, weight, bias) = (random(&[32, 64, 32, 32]), random(&[64]), random(&[64]));
            move || ops::group_norm::call(&x, 8, Some(&weight), Some(&bias), 1e-5, true)
        }),
        repeat("embedding_32x64x128", 16, || {
            let index = (0..32 * 64).map(|i| i * 7 % 65).collect::<Vec<i64>>();
            let index = Tensor::from_vec(index, [32, 64]).to(MPS);
            let weight = random(&[65, 128]);
            move || ops::embedding::call(&weight, &index, -1, false, false)
        }),
        repeat("layer_norm_with_gradients_32x64x128", 16, || {
            let norm = |x: &[Tensor]| {
                ops::layer_norm::call(&x[0], &[128], Some(&x[1]), Some(&x[2]), 1e-5, true)
            };
            with_gradients(norm, &[&[32, 64, 128], &[128], &[128]])
        }),
    ]);
    for (size, count, shape) in
        [("32x64x128", 16, [32, 64, 128]), ("64x512x1024", 1, [64, 512, 1024])]
    {
        benchmarks.push(repeat(format!("layer_norm_{size}"), count, move || {
            let (x, weight, bias) = (random(&shape), random(&shape[2..]), random(&shape[2..]));
            move || ops::layer_norm::call(&x, &shape[2..], Some(&weight), Some(&bias), 1e-5, true)
        }));
    }
    for (size, count, shape) in
        [("32x4x64x32", 16, [32, 4, 64, 32]), ("1x12x1024x64", 4, [1, 12, 1024, 64])]
    {
        for (kind, is_causal) in [("", false), ("causal_", true)] {
            benchmarks.push(repeat(format!("attention_{kind}{size}"), count, move || {
                let [q, k, v] = [0; 3].map(|_| random(&shape));
                move || attend(&q, &k, &v, is_causal)
            }));
        }
        let name = format!("attention_with_gradients_causal_{size}");
        benchmarks.push(repeat(name, count, move || {
            with_gradients(|x| attend(&x[0], &x[1], &x[2], true), &[&shape[..]; 3])
        }));
    }
    serve(&benchmarks);
}
