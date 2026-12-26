// SPDX-License-Identifier: BSD-3-Clause

//! Operators called as a user calls them. `benches/reference/ops.py` has the same benchmarks for
//! PyTorch, whose calls include Python.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use std::hint::black_box;
use torch2rust_aten::options::{AddInplaceOpts, AddcdivInplaceOpts, AddcmulInplaceOpts};
use torch2rust_aten::{Tensor, functions, ops};
use torch2rust_c10::{Scalar, ScalarType};

const SIZES: [i64; 4] = [1, 100, 10_000, 1_000_000];

fn rand(size: &[i64]) -> Tensor {
    ops::rand::call(size, None, None, None, None).expect("the size is valid")
}

struct Benchmarks(Vec<Benchmark>);

impl Benchmarks {
    fn add<R: 'static, F: FnMut() -> R + 'static>(
        &mut self,
        name: impl Into<String>,
        prepare: impl Fn() -> F + 'static,
    ) {
        self.0.push(Benchmark::new(name, move || {
            let mut call = prepare();
            move || {
                black_box(call());
            }
        }));
    }

    /// `call` gets two tensors with numbers from 0 to 1.
    fn elementwise(&mut self, name: &str, sizes: &[i64], call: fn(&Tensor, &Tensor) -> Tensor) {
        for size in sizes.iter().copied() {
            self.add(format!("{name}_{size}"), move || {
                let (x, y) = (rand(&[size]), rand(&[size]));
                move || call(&x, &y)
            });
        }
    }

    fn matrix<R: 'static>(&mut self, name: &str, shape: [i64; 2], call: fn(&Tensor) -> R) {
        self.add(format!("{name}_{}x{}", shape[0], shape[1]), move || {
            let x = rand(&shape);
            move || call(&x)
        });
    }

    /// A call with two tensors of the given shapes.
    fn pair<R: 'static>(
        &mut self,
        name: &str,
        shapes: [&'static [i64]; 2],
        call: fn(&Tensor, &Tensor) -> R,
    ) {
        self.add(name, move || {
            let (x, y) = (rand(shapes[0]), rand(shapes[1]));
            move || call(&x, &y)
        });
    }
}

/// Numbers that are spread over `0..modulus`.
fn places(count: i64, factor: i64, modulus: i64, shape: &[i64]) -> Tensor {
    let places: Vec<i64> = (0..count).map(|i| i * factor % modulus).collect();
    Tensor::from_slice(&places, shape)
}

fn main() {
    torch2rust_cpu::register();
    let mut b = Benchmarks(Vec::new());
    let larger = &SIZES[1..];
    b.elementwise("add", &SIZES, |x, y| x + y);
    b.elementwise("add_", &SIZES, |x, y| x.add_(y));
    b.elementwise("add_scalar", &SIZES, |x, _| x + 1.0);
    b.elementwise("mul", &SIZES, |x, y| x * y);
    b.elementwise("mul_scalar_", &SIZES, |x, _| x.mul__scalar(0.999));
    b.elementwise("div", larger, |x, y| x / y);
    b.elementwise("sqrt", larger, |x, _| x.sqrt());
    b.elementwise("lt", larger, |x, y| x.lt(y));
    b.elementwise("relu", &SIZES, |x, _| x.relu());
    b.elementwise("exp", &SIZES, |x, _| x.exp());
    b.elementwise("log", larger, |x, _| x.log());
    b.elementwise("tanh", larger, |x, _| x.tanh());
    b.elementwise("sigmoid", larger, |x, _| x.sigmoid());
    b.elementwise("gelu", larger, |x, _| ops::gelu::call(x, "none").unwrap());
    b.elementwise("gelu_tanh", larger, |x, _| ops::gelu::call(x, "tanh").unwrap());
    b.elementwise("silu", larger, |x, _| ops::silu::call(x).unwrap());
    b.elementwise("sin", larger, |x, _| x.sin());
    b.elementwise("pow_2", larger, |x, _| x.pow(2));
    b.elementwise("pow_1.7", larger, |x, _| x.pow(1.7));

    b.pair("add_row", [&[1000, 1000], &[1000]], |x, y| x + y);
    b.pair("add_column", [&[1000, 1000], &[1000, 1]], |x, y| x + y);
    b.pair("add_bias_64x10", [&[64, 10], &[10]], |x, y| x + y);
    b.add("add_transposed", || {
        let (x, y) = (rand(&[1000, 1000]), rand(&[1000, 1000]).t());
        move || &x + &y
    });

    for shape in [[64, 10], [1000, 1000]] {
        b.matrix("sum", shape, Tensor::sum);
        b.matrix("sum_rows", shape, |x| x.sum_dim_intlist(1));
        b.matrix("sum_columns", shape, |x| x.sum_dim_intlist(0));
        b.matrix("mean", shape, Tensor::mean);
        b.matrix("max", shape, Tensor::max);
        b.matrix("max_rows", shape, |x| x.max_dim(1));
        b.matrix("argmax_rows", shape, |x| ops::argmax::call(x, Some(1), false).unwrap());
        b.matrix("argmax_columns", shape, |x| ops::argmax::call(x, Some(0), false).unwrap());
        b.matrix("softmax", shape, |x| x.softmax(1));
        b.matrix("log_softmax", shape, |x| x.log_softmax(1));
    }
    b.matrix("softmax_columns", [1000, 1000], |x| x.softmax(0));
    b.matrix("var", [1000, 1000], Tensor::var);
    b.matrix("norm", [1000, 1000], Tensor::norm);
    b.matrix("cumsum", [1000, 1000], |x| x.cumsum(1));

    b.add("nll_loss_64x10", || {
        let (x, target) = (rand(&[64, 10]).log(), places(64, 1, 10, &[64]));
        move || ops::nll_loss_nd::call(&x, &target, None, 1, -100).unwrap()
    });
    b.add("cross_entropy_64x10", || {
        let (x, target) = (rand(&[64, 10]), places(64, 1, 10, &[64]));
        move || ops::cross_entropy_loss::call(&x, &target, None, 1, -100, 0.0).unwrap()
    });
    b.pair("mse_loss_64x10", [&[64, 10], &[64, 10]], |x, y| ops::mse_loss::call(x, y, 1).unwrap());

    for size in [100, 1_000_000] {
        b.elementwise("clone", &[size], |x, _| ops::clone::call(x, None).unwrap());
        b.elementwise("copy_", &[size], |x, y| x.copy_(y));
        b.add(format!("zeros_{size}"), move || move || functions::zeros([size]));
        b.elementwise("fill_", &[size], |x, _| x.fill__scalar(3.0));
    }
    b.pair("copy_transposed_1000x1000", [&[1000, 1000], &[1000, 1000]], |x, y| x.copy_(&y.t()));
    b.pair("copy_transposed_64x784", [&[64, 784], &[784, 64]], |x, y| x.copy_(&y.t()));
    b.add("uint8_to_float_64x784", || {
        let x = (&rand(&[64, 784]) * 256.0).to(ScalarType::Byte);
        move || x.to(ScalarType::Float)
    });
    b.matrix("float_to_double", [1000, 1000], |x| x.to(ScalarType::Double));

    for mode in ["constant", "reflect", "replicate", "circular"] {
        b.add(format!("pad_{mode}_8x32x64x64"), move || {
            let x = rand(&[8, 32, 64, 64]);
            move || ops::pad::call(&x, &[1, 1, 1, 1], mode, None).unwrap()
        });
    }
    b.add("index_select_rows", || {
        let (x, index) = (rand(&[10_000, 784]), places(64, 131, 10_000, &[64]));
        move || x.index_select(0, &index)
    });
    b.add("index_select_columns", || {
        let (x, index) = (rand(&[1000, 784]), places(64, 11, 784, &[64]));
        move || x.index_select(1, &index)
    });
    b.add("index_rows", || {
        let (x, index) = (rand(&[10_000, 784]), places(64, 131, 10_000, &[64]));
        move || ops::index::call(&x, &[Some(index.clone())]).unwrap()
    });
    b.add("gather_1000x100", || {
        let (x, index) = (rand(&[1000, 784]), places(100_000, 7, 784, &[1000, 100]));
        move || x.gather(1, &index)
    });
    b.add("scatter_add_1000x100", || {
        let (x, y) = (rand(&[1000, 784]), rand(&[1000, 100]));
        let index = places(100_000, 7, 784, &[1000, 100]);
        move || x.scatter_add_(1, &index, &y)
    });
    b.add("masked_fill_1000x1000", || {
        let x = rand(&[1000, 1000]);
        let mask = x.gt_scalar(0.5);
        move || x.masked_fill__scalar(&mask, 2.0)
    });
    b.add("where_1000x1000", || {
        let (x, y) = (rand(&[1000, 1000]), rand(&[1000, 1000]));
        let mask = x.gt_scalar(0.5);
        move || ops::where_self::call(&mask, &x, &y).unwrap()
    });

    b.pair("sgd_add_784x128", [&[784, 128], &[784, 128]], |x, y| {
        x.add__opts(y, AddInplaceOpts { alpha: Scalar::Double(-1e-3) })
    });
    b.pair("adam_lerp_784x128", [&[784, 128], &[784, 128]], |x, y| x.lerp__scalar(y, 0.1));
    b.pair("adam_addcmul_784x128", [&[784, 128], &[784, 128]], |x, y| {
        let value = Scalar::Double(1e-3);
        x.addcmul__opts(y, y, AddcmulInplaceOpts { value })
    });
    b.add("adam_addcdiv_784x128", || {
        let (x, y, z) = (rand(&[784, 128]), rand(&[784, 128]), &rand(&[784, 128]) + 1.0);
        let value = Scalar::Double(-1e-3);
        move || x.addcdiv__opts(&y, &z, AddcdivInplaceOpts { value })
    });

    b.add("cat_4x64x784", || {
        let parts: Vec<Tensor> = (0..4).map(|_| rand(&[64, 784])).collect();
        move || ops::cat::call(&parts, 0).unwrap()
    });
    b.add("cat_columns_4x1000x100", || {
        let parts: Vec<Tensor> = (0..4).map(|_| rand(&[1000, 100])).collect();
        move || ops::cat::call(&parts, 1).unwrap()
    });
    b.matrix("tril", [1000, 1000], |x| ops::tril::call(x, 0).unwrap());
    b.elementwise("sort", larger, |x, _| x.sort().0);
    b.add("topk_10_of_10000", || {
        let x = rand(&[10_000]);
        move || ops::topk::call(&x, 10, -1, true, true).unwrap()
    });

    b.matrix("rand", [64, 784], Tensor::uniform_);
    b.matrix("randn", [64, 784], Tensor::normal_);
    b.add("randperm_60000", || || functions::randperm(60_000));
    b.add("arange_1000", || || functions::arange(1000));
    b.add("view", || {
        let x = rand(&[64, 784]);
        move || x.view([-1])
    });
    b.add("item", || {
        let x = rand(&[1]);
        move || x.item()
    });
    b.pair("mm_1x1", [&[1, 1], &[1, 1]], Tensor::mm);
    b.add("mnist_linear_64x784x128", || {
        let (x, weight, bias) = (rand(&[64, 784]), rand(&[128, 784]), rand(&[128]));
        move || ops::linear::call(&x, &weight, Some(&bias)).unwrap()
    });

    for shape in [[32, 64, 128], [64, 512, 1024]] {
        let size = shape.map(|size| size.to_string()).join("x");
        let make = move || (rand(&shape), rand(&shape[2..]), rand(&shape[2..]));
        b.add(format!("layer_norm_{size}"), move || {
            let (x, weight, bias) = make();
            move || {
                let (weight, bias) = (Some(&weight), Some(&bias));
                ops::layer_norm::call(&x, &shape[2..], weight, bias, 1e-5, true).unwrap()
            }
        });
        b.add(format!("layer_norm_backward_{size}"), move || {
            let ((x, w, b), length) = (make(), &shape[2..]);
            let statistics = ops::native_layer_norm::call(&x, length, Some(&w), Some(&b), 1e-5);
            let (_, mean, rstd) = statistics.unwrap();
            move || {
                let (length, w, b) = (&shape[2..], Some(&w), Some(&b));
                let all = [true; 3];
                ops::native_layer_norm_backward::call(&x, &x, length, &mean, &rstd, w, b, all)
                    .unwrap()
            }
        });
    }
    b.add("group_norm_32x64x32x32", || {
        let (x, weight, bias) = (rand(&[32, 64, 32, 32]), rand(&[64]), rand(&[64]));
        move || ops::group_norm::call(&x, 8, Some(&weight), Some(&bias), 1e-5, true).unwrap()
    });
    b.add("embedding_32x64x128", || {
        let (weight, index) = (rand(&[65, 128]), places(32 * 64, 7, 65, &[32, 64]));
        move || ops::embedding::call(&weight, &index, -1, false, false).unwrap()
    });
    b.add("embedding_backward_32x64x128", || {
        let (grad, index) = (rand(&[32, 64, 128]), places(32 * 64, 7, 65, &[32, 64]));
        move || ops::embedding_dense_backward::call(&grad, &index, 65, -1, false).unwrap()
    });
    for (name, shape, is_causal) in [
        ("32x4x64x32", [32, 4, 64, 32], false),
        ("causal_32x4x64x32", [32, 4, 64, 32], true),
        ("1x12x1024x64", [1, 12, 1024, 64], false),
        ("causal_1x12x1024x64", [1, 12, 1024, 64], true),
    ] {
        b.add(format!("attention_{name}"), move || {
            let [q, k, v] = [0; 3].map(|_| rand(&shape));
            move || {
                ops::scaled_dot_product_attention::call(
                    &q, &k, &v, None, 0.0, is_causal, None, false,
                )
                .unwrap()
            }
        });
        b.add(format!("attention_backward_{name}"), move || {
            let [q, k, v] = [0; 3].map(|_| rand(&shape));
            let forward = ops::_scaled_dot_product_flash_attention_for_cpu::call;
            let (out, sums) = forward(&q, &k, &v, 0.0, is_causal, None, None).unwrap();
            move || {
                ops::_scaled_dot_product_flash_attention_for_cpu_backward::call(
                    &q, &q, &k, &v, &out, &sums, 0.0, is_causal, None, None,
                )
                .unwrap()
            }
        });
    }

    serve(&b.0);
}
