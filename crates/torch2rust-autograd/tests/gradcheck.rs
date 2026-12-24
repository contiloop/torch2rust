// SPDX-License-Identifier: BSD-3-Clause

//! Compares gradients, and gradients of gradients, with differences of function values. This is the
//! idea of `torch/autograd/gradcheck.py`, whose tolerances it takes.

mod common;

use common::{grad_fn, register};
use std::collections::BTreeSet;
use std::sync::Arc;
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::functions_manual::infinitely_differentiable_attention_backward;
use torch2rust_autograd::{GradOpts, Node, no_grad, try_grad_opts};
use torch2rust_c10::{Result, Scalar, ScalarType};
use torch2rust_codegen::rust::naming::takes_dimname;
use torch2rust_codegen::tools::autograd::gen_variable_type::Plan;
use torch2rust_codegen::torchgen::api::autograd::DEFAULT_KEY;
use torch2rust_codegen::{Codegen, Model, Selection};

const EPS: f64 = 1e-6;
const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-3;

type Function<'a> = dyn Fn(&[Tensor]) -> Result<Tensor> + 'a;

/// Different numbers from 0.2 to 1.9 that are not close to each other or to a whole number.
fn numbers(count: i64, seed: usize) -> Vec<f64> {
    (0..count as usize)
        .map(|i| 0.2 + ((i * 7 + seed * 5) % 17) as f64 / 10.0 + (i + 3 * seed) as f64 * 1e-3)
        .map(|x| if (x - x.round()).abs() < 0.03 { x + 0.05 } else { x })
        .collect()
}

fn leaf(values: &[f64], shape: &[i64]) -> Tensor {
    Tensor::from_slice(values, shape).requires_grad_()
}

fn dot(a: &Tensor, weights: &[f64]) -> f64 {
    a.reshape([-1]).to_vec::<f64>().iter().zip(weights).map(|(a, w)| a * w).sum()
}

/// Collects the names of the nodes behind a tensor.
fn collect_nodes(tensor: &Tensor, names: &mut BTreeSet<&'static str>) {
    let mut open: Vec<Arc<dyn Node>> = grad_fn(tensor).into_iter().collect();
    while let Some(node) = open.pop() {
        names.insert(node.name());
        open.extend(node.base().next_edges().iter().flatten().map(|edge| edge.function.clone()));
    }
}

/// Compares the gradient of `f` with differences. The function may have any number of inputs.
fn gradcheck(name: &str, f: &Function, inputs: &[(Vec<f64>, Vec<i64>)]) {
    let leaves: Vec<Tensor> = inputs.iter().map(|(values, shape)| leaf(values, shape)).collect();
    let output = f(&leaves).unwrap_or_else(|error| panic!("{name}: {error}"));
    if !output.requires_grad() {
        return;
    }
    let weights = numbers(output.numel(), 9);
    let given = [Some(Tensor::from_slice(&weights, &output.sizes()[..]))];
    let opts =
        GradOpts { grad_outputs: Some(&given), materialize_grads: true, ..GradOpts::default() };
    let grads = try_grad_opts(&[output], &leaves, opts);
    let grads = grads.unwrap_or_else(|error| panic!("{name}: {error}"));
    let _guard = no_grad();
    for (i, grad) in grads.into_iter().flatten().enumerate() {
        let (values, shape) = &inputs[i];
        for (j, actual) in grad.reshape([-1]).to_vec::<f64>().into_iter().enumerate() {
            let value_at = |step: f64| {
                let mut values = values.clone();
                values[j] += step;
                let mut inputs: Vec<Tensor> = leaves.iter().map(Tensor::detach).collect();
                inputs[i] = Tensor::from_slice(&values, &shape[..]);
                dot(&f(&inputs).unwrap(), &weights)
            };
            let expected = (value_at(EPS) - value_at(-EPS)) / (2.0 * EPS);
            assert!(
                (actual - expected).abs() <= ATOL + RTOL * expected.abs(),
                "{name}: the derivative with respect to element {j} of input {i} is {actual}, but \
                 the differences say {expected}"
            );
        }
    }
}

/// Checks `f`, and then the function that computes its gradients. Returns the nodes that both use.
fn check(
    name: &str,
    f: &Function,
    inputs: Vec<(Vec<f64>, Vec<i64>)>,
    names: &mut BTreeSet<&'static str>,
) {
    gradcheck(name, f, &inputs);
    let count = inputs.len();
    let output = f(&inputs.iter().map(|(v, s)| leaf(v, s)).collect::<Vec<_>>()).unwrap();
    collect_nodes(&output, names);
    // The gradient of the output is one more input.
    let mut inputs = inputs;
    inputs.push((numbers(output.numel(), 4), output.sizes().to_vec()));
    let gradient = |inputs: &[Tensor]| {
        // The differences come from calls without recording, which this needs all the same.
        let _guard = torch2rust_autograd::enable_grad();
        let leaves: Vec<Tensor> = inputs[..count]
            .iter()
            .map(
                |x| if x.requires_grad() { x.shallow_clone() } else { x.detach().requires_grad_() },
            )
            .collect();
        let given = [Some(inputs[count].shallow_clone())];
        let opts = GradOpts {
            grad_outputs: Some(&given),
            create_graph: true,
            materialize_grads: true,
            ..GradOpts::default()
        };
        let grads = try_grad_opts(&[f(&leaves)?], &leaves, opts)?;
        let flat: Vec<Tensor> = grads.iter().flatten().map(|grad| grad.reshape([-1])).collect();
        ops::cat::call(&flat, 0)
    };
    gradcheck(&format!("gradient of {name}"), &gradient, &inputs);
    let leaves: Vec<Tensor> = inputs.iter().map(|(v, s)| leaf(v, s)).collect();
    collect_nodes(&gradient(&leaves).unwrap(), names);
}

/// A function with the shapes of its inputs.
struct Case {
    name: &'static str,
    shapes: &'static [&'static [i64]],
    f: fn(&[Tensor]) -> Result<Tensor>,
}

macro_rules! cases {
    ($($name:literal $shapes:expr, |$x:ident| $body:expr;)*) => {
        &[$(Case { name: $name, shapes: &$shapes, f: |$x| $body }),*]
    };
}

fn scalar(value: f64) -> Scalar {
    Scalar::Double(value)
}

fn index(values: &[i64], shape: &[i64]) -> Tensor {
    Tensor::from_slice(values, shape)
}

/// `f(x.clone())`, because an operator must not change a leaf.
fn on_copy(x: &Tensor, f: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    f(&(x * 1.0))
}

const M: &[i64] = &[2, 3];

const ELEMENTWISE: &[Case] = cases! {
    "add" [M, &[3]], |x| x[0].try_add(&x[1]);
    "add_scalar" [M], |x| x[0].try_add_scalar(1.5);
    "sub" [M, &[2, 1]], |x| x[0].try_sub(&x[1]);
    "sub_scalar" [M], |x| x[0].try_sub_scalar(1.5);
    "mul" [M, &[3]], |x| x[0].try_mul(&x[1]);
    "mul with itself" [M], |x| x[0].try_mul(&x[0]);
    "mul_scalar" [M], |x| x[0].try_mul_scalar(1.5);
    "div" [M, &[1, 3]], |x| x[0].try_div(&x[1]);
    "div_scalar" [M], |x| x[0].try_div_scalar(1.5);
    "neg" [M], |x| x[0].try_neg();
    "abs" [M], |x| x[0].try_sub_scalar(1.013)?.try_abs();
    "sgn" [M], |x| ops::sgn::call(&x[0]);
    "sign" [M], |x| ops::sign::call(&x[0]);
    "square" [M], |x| ops::square::call(&x[0]);
    "sqrt" [M], |x| x[0].try_sqrt();
    "rsqrt" [M], |x| ops::rsqrt::call(&x[0]);
    "reciprocal" [M], |x| ops::reciprocal::call(&x[0]);
    "exp" [M], |x| x[0].try_exp();
    "log" [M], |x| x[0].try_log();
    "log1p" [M], |x| ops::log1p::call(&x[0]);
    "sin" [M], |x| x[0].try_sin();
    "cos" [M], |x| x[0].try_cos();
    "tanh" [M], |x| x[0].try_tanh();
    "sigmoid" [M], |x| x[0].try_sigmoid();
    "relu" [M], |x| x[0].try_sub_scalar(1.013)?.try_relu();
    "gelu" [M], |x| ops::gelu::call(&x[0], "none");
    "gelu tanh" [M], |x| ops::gelu::call(&x[0], "tanh");
    "silu" [M], |x| ops::silu::call(&x[0]);
    "leaky_relu" [M], |x| ops::leaky_relu::call(&x[0].try_sub_scalar(1.013)?, scalar(0.1));
    "leaky_relu_" [M], |x| {
        ops::leaky_relu_::call(&x[0].try_sub_scalar(1.013)?, scalar(0.1))
    };
    "log_sigmoid" [M], |x| ops::log_sigmoid::call(&x[0]);
    "pow_scalar" [M], |x| x[0].try_pow(2.5);
    "pow of a scalar" [M], |x| ops::pow_scalar::call(scalar(1.7), &x[0]);
    "pow of tensors" [M, &[3]], |x| ops::pow_tensor_tensor::call(&x[0], &x[1]);
    "floor" [M], |x| ops::floor::call(&x[0]);
    "ceil" [M], |x| ops::ceil::call(&x[0]);
    "round" [M], |x| ops::round::call(&x[0].try_add_scalar(0.21)?);
    "round to a decimal" [M], |x| ops::round_decimals::call(&x[0].try_add_scalar(0.021)?, 1);
    "div floor" [M, M], |x| ops::div_tensor_mode::call(&x[0], &x[1], Some("floor"));
    "div_scalar trunc" [M], |x| ops::div_scalar_mode::call(&x[0], scalar(0.31), Some("trunc"));
    "clamp" [M], |x| ops::clamp::call(&x[0], Some(scalar(0.55)), Some(scalar(1.33)));
    "clamp_min" [M], |x| ops::clamp_min::call(&x[0], scalar(1.013));
    "clamp_max" [M], |x| ops::clamp_max::call(&x[0], scalar(1.013));
    "clamp to tensors" [M, M, M], |x| ops::clamp_tensor::call(&x[0], Some(&x[1]), Some(&x[2]));
    "clamp_min to a tensor" [M, M], |x| ops::clamp_min_tensor::call(&x[0], &x[1]);
    "clamp_max to a tensor" [M, M], |x| ops::clamp_max_tensor::call(&x[0], &x[1]);
    "maximum" [M, M], |x| ops::maximum::call(&x[0], &x[1]);
    "minimum" [M, M], |x| ops::minimum::call(&x[0], &x[1]);
    "where" [M, M], |x| ops::where_self::call(&x[0].try_gt(&x[1])?, &x[0], &x[1]);
    "addcmul" [M, M, &[3]], |x| ops::addcmul::call(&x[0], &x[1], &x[2], scalar(0.5));
    "addcdiv" [M, M, &[3]], |x| ops::addcdiv::call(&x[0], &x[1], &x[2], scalar(0.5));
    "lerp_scalar" [M, M], |x| ops::lerp_scalar::call(&x[0], &x[1], scalar(0.3));
    "lerp" [M, M, M], |x| ops::lerp::call(&x[0], &x[1], &x[2]);
    "clone" [M], |x| ops::clone::call(&x[0], None);
    "to" [M], |x| x[0].try_to(ScalarType::Double)?.try_mul_scalar(2.0);
    "_to_copy" [M], |x| ops::_to_copy::call(&x[0], None, None, None, None, false, None);
    "masked_fill_scalar" [M], |x| {
        ops::masked_fill_scalar::call(&x[0], &x[0].try_gt_scalar(1.013)?, scalar(2.0))
    };
    "masked_fill" [M, &[]], |x| {
        ops::masked_fill::call(&x[0], &x[0].try_gt_scalar(1.013)?, &x[1])
    };
    "fill_" [M, &[]], |x| on_copy(&x[0], |y| ops::fill_::call(y, &x[1]));
    "fill__scalar" [M], |x| on_copy(&x[0], |y| ops::fill__scalar::call(y, scalar(2.0)));
    "zero_" [M], |x| on_copy(&x[0], ops::zero_::call);
    "copy_" [M, &[3]], |x| on_copy(&x[0], |y| ops::copy_::call(y, &x[1], false));
    "mul_" [M, M], |x| on_copy(&x[0], |y| y.try_mul_(&x[1]));
    "div_" [M, M], |x| on_copy(&x[0], |y| y.try_div_(&x[1]));
    "exp_" [M], |x| on_copy(&x[0], |y| y.try_exp_());
    "tanh_" [M], |x| on_copy(&x[0], |y| y.try_tanh_());
    "fill" [M, &[]], |x| ops::fill::call(&x[0], &x[1]);
    "fill_scalar" [M], |x| ops::fill_scalar::call(&x[0], scalar(2.0));
    "comparisons in place" [M, M], |x| on_copy(&x[0], |y| {
        for compare in [
            ops::lt_::call, ops::le_::call, ops::gt_::call, ops::ge_::call, ops::eq_::call,
            ops::ne_::call,
        ] {
            compare(y, &x[1])?;
        }
        Ok(y.shallow_clone())
    });
    "comparisons with a number in place" [M], |x| on_copy(&x[0], |y| {
        for compare in [
            ops::lt__scalar::call, ops::le__scalar::call, ops::gt__scalar::call,
            ops::ge__scalar::call, ops::eq__scalar::call, ops::ne__scalar::call,
        ] {
            compare(y, scalar(0.513))?;
        }
        Ok(y.shallow_clone())
    });
};

const PRODUCTS: &[Case] = cases! {
    "mm" [&[2, 3], &[3, 2]], |x| ops::mm::call(&x[0], &x[1]);
    "mm of transposed matrices" [&[3, 2], &[2, 3]], |x| ops::mm::call(&x[0].t(), &x[1].t());
    "bmm" [&[2, 2, 3], &[2, 3, 1]], |x| ops::bmm::call(&x[0], &x[1]);
    "matmul with broadcasting" [&[2, 1, 2, 3], &[3, 2]], |x| x[0].try_matmul(&x[1]);
    "mv" [&[2, 3], &[3]], |x| ops::mv::call(&x[0], &x[1]);
    "dot" [&[3], &[3]], |x| ops::dot::call(&x[0], &x[1]);
    "outer" [&[3], &[2]], |x| ops::outer::call(&x[0], &x[1]);
    "addmm" [&[2], &[2, 3], &[3, 2]], |x| {
        ops::addmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "addmv" [&[2], &[2, 3], &[3]], |x| {
        ops::addmv::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "baddbmm" [&[2, 2, 2], &[2, 2, 3], &[2, 3, 2]], |x| {
        ops::baddbmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "linear" [&[4, 3], &[2, 3], &[2]], |x| ops::linear::call(&x[0], &x[1], Some(&x[2]));
    "einsum" [&[2, 3], &[3, 2], &[2]], |x| ops::einsum::call("ij,jk,k->i", x, None);
};

const REDUCTIONS: &[Case] = cases! {
    "sum" [M], |x| x[0].try_sum();
    "sum over a dimension" [M], |x| ops::sum_dim_intlist::call(&x[0], Some(&[-1]), false, None);
    "mean" [M], |x| x[0].try_mean();
    "mean over a dimension" [M], |x| ops::mean_dim::call(&x[0], Some(&[0]), true, None);
    "var" [M], |x| x[0].try_var();
    "var over a dimension" [M], |x| {
        ops::var_correction::call(&x[0], Some(&[1]), Some(scalar(0.0)), false)
    };
    "std" [M], |x| ops::std_correction::call(&x[0], None, None, true);
    "max" [M], |x| x[0].try_max();
    "min" [M], |x| x[0].try_min();
    "max over a dimension" [M], |x| ops::max_dim::call(&x[0], 1, false).map(|x| x.0);
    "min over a dimension" [M], |x| ops::min_dim::call(&x[0], 0, true).map(|x| x.0);
    "amax" [M], |x| ops::amax::call(&x[0], &[1], false);
    "amin" [M], |x| ops::amin::call(&x[0], &[], false);
    "prod" [M], |x| ops::prod::call(&x[0], None);
    "prod with zeros" [M], |x| {
        let keep = x[0].try_gt_scalar(0.5)?.try_to(ScalarType::Double)?;
        ops::prod_dim_int::call(&x[0].try_mul(&keep)?, 1, false, None)
    };
    "prod over a dimension" [M], |x| ops::prod_dim_int::call(&x[0], 0, true, None);
    "cumsum" [M], |x| ops::cumsum::call(&x[0], 1, None);
    "cumprod" [M], |x| ops::cumprod::call(&x[0], 1, None);
    "norm" [M], |x| x[0].try_norm();
    "norm with p" [M], |x| {
        ops::norm_scalaropt_dim::call(&x[0], Some(scalar(3.0)), &[1], false)
    };
    "norm with a type" [M], |x| {
        ops::norm_scalaropt_dtype::call(&x[0], Some(scalar(2.0)), ScalarType::Double)
    };
    "norm with everything" [M], |x| {
        let p = Some(scalar(1.5));
        ops::norm_scalaropt_dim_dtype::call(&x[0], p, &[0], true, ScalarType::Double)
    };
    "largest norm" [M], |x| ops::norm_scalaropt_dim::call(
        &x[0], Some(scalar(f64::INFINITY)), &[1], false,
    );
    "linalg_vector_norm" [M], |x| {
        ops::linalg_vector_norm::call(&x[0], scalar(2.0), Some(&[1]), false, None)
    };
    "softmax" [M], |x| ops::softmax::call(&x[0], 1, None);
    "log_softmax" [M], |x| ops::log_softmax::call(&x[0], 0, None);
    "sort" [M], |x| ops::sort::call(&x[0], 1, true).map(|x| x.0);
    "sort_stable" [M], |x| ops::sort_stable::call(&x[0], Some(true), 1, false).map(|x| x.0);
    "topk" [M], |x| ops::topk::call(&x[0], 2, 1, true, true).map(|x| x.0);
};

const VIEWS: &[Case] = cases! {
    "view" [M], |x| ops::view::call(&x[0], &[3, 2]);
    "reshape of a transposed matrix" [M], |x| ops::reshape::call(&x[0].t(), &[-1]);
    "flatten" [&[2, 1, 3]], |x| ops::flatten::call(&x[0], 0, 1);
    "transpose" [&[2, 1, 3]], |x| ops::transpose::call(&x[0], 0, 2);
    "permute" [&[2, 1, 3]], |x| ops::permute::call(&x[0], &[2, 0, 1]);
    "movedim" [&[2, 1, 3]], |x| ops::movedim_int::call(&x[0], 0, 2);
    "t" [M], |x| ops::t::call(&x[0]);
    "squeeze" [&[1, 2, 1]], |x| ops::squeeze::call(&x[0]);
    "squeeze_dim" [&[1, 2, 1]], |x| ops::squeeze_dim::call(&x[0], 0);
    "squeeze_dims" [&[1, 2, 1]], |x| ops::squeeze_dims::call(&x[0], &[0, 2]);
    "unsqueeze" [M], |x| ops::unsqueeze::call(&x[0], 1);
    "expand" [&[2, 1]], |x| ops::expand::call(&x[0], &[2, 2, 3], false);
    "select" [M], |x| ops::select::call(&x[0], 1, -1);
    "slice" [M], |x| ops::slice::call(&x[0], 1, Some(0), None, 2);
    "narrow" [M], |x| ops::narrow::call(&x[0], 1, 1, 2);
    "split" [M], |x| ops::split::call(&x[0], 2, 1)?[0].try_mul(&x[0].select(1, 2).unsqueeze(1));
    "split_with_sizes" [M], |x| {
        let parts = ops::split_with_sizes::call(&x[0], &[1, 2], 1)?;
        parts[0].try_mul(&parts[1])
    };
    "chunk" [M], |x| ops::chunk::call(&x[0], 2, 0)?.remove(1).try_exp();
    "unbind" [M], |x| {
        let rows = ops::unbind::call(&x[0], 0)?;
        rows[0].try_mul(&rows[1])
    };
    "diagonal" [&[3, 3]], |x| ops::diagonal::call(&x[0], 1, 0, 1);
    "unfold" [&[2, 4]], |x| ops::unfold::call(&x[0], 1, 3, 1);
    "as_strided" [&[6]], |x| ops::as_strided::call(&x[0], &[2, 3], &[2, 1], Some(1));
    "alias" [M], |x| ops::alias::call(&x[0]);
    "in-place views" [&[1, 2, 3]], |x| on_copy(&x[0], |y| {
        ops::squeeze__dim::call(y, 0)?;
        ops::t_::call(y)?;
        ops::unsqueeze_::call(y, 0)?;
        ops::transpose_::call(y, 0, 1)?;
        ops::squeeze_::call(y)?;
        ops::unsqueeze_::call(y, 1)?;
        ops::squeeze__dims::call(y, &[1])?;
        ops::as_strided_::call(y, &[2, 2], &[1, 3], Some(1))
    });
    "a changed view" [M, &[3]], |x| on_copy(&x[0], |y| {
        ops::mul_::call(&y.select(0, 1), &x[1])?;
        ops::exp::call(y)
    });
    "a changed base" [M, &[3]], |x| on_copy(&x[0], |y| {
        let row = y.select(0, 1);
        ops::mul_::call(y, &x[1])?;
        ops::exp::call(&row)
    });
};

const PLACES: &[Case] = cases! {
    "cat" [M, &[2, 1]], |x| ops::cat::call(x, 1);
    "stack" [M, M], |x| ops::stack::call(x, 1);
    "repeat" [M], |x| ops::repeat::call(&x[0], &[2, 1, 2]);
    "flip" [M], |x| ops::flip::call(&x[0], &[0, 1]);
    "roll" [M], |x| ops::roll::call(&x[0], &[1], &[1]);
    "tril" [&[3, 3]], |x| ops::tril::call(&x[0], 0);
    "triu" [&[3, 3]], |x| ops::triu::call(&x[0], 1);
    "index" [M], |x| ops::index::call(&x[0], &[None, Some(index(&[2, 0, 2], &[3]))]);
    "index_put" [M, &[2, 2]], |x| {
        ops::index_put::call(&x[0], &[None, Some(index(&[2, 0], &[2]))], &x[1], false)
    };
    "index_put accumulating" [M, &[2, 2]], |x| {
        ops::index_put::call(&x[0], &[None, Some(index(&[2, 2], &[2]))], &x[1], true)
    };
    "index_select" [M], |x| ops::index_select::call(&x[0], 1, &index(&[2, 2], &[2]));
    "index_add" [M, &[2, 2]], |x| {
        ops::index_add::call(&x[0], 1, &index(&[2, 0], &[2]), &x[1], scalar(0.5))
    };
    "gather" [M], |x| ops::gather::call(&x[0], 1, &index(&[0, 0, 2, 1], &[2, 2]), false);
    "scatter" [M, &[2, 2]], |x| {
        ops::scatter::call(&x[0], 1, &index(&[0, 1, 2, 1], &[2, 2]), &x[1])
    };
    "scatter of a number" [M], |x| {
        ops::scatter_value::call(&x[0], 1, &index(&[0, 1, 2, 1], &[2, 2]), scalar(0.5))
    };
    "scatter_add" [M, &[2, 2]], |x| {
        ops::scatter_add::call(&x[0], 1, &index(&[0, 0, 2, 1], &[2, 2]), &x[1])
    };
};

const LOSSES: &[Case] = cases! {
    "mse_loss" [M, M], |x| ops::mse_loss::call(&x[0], &x[1], 1);
    "l1_loss" [M, M], |x| ops::l1_loss::call(&x[0], &x[1], 2);
    "cross_entropy_loss" [M], |x| {
        ops::cross_entropy_loss::call(&x[0], &index(&[2, 0], &[2]), None, 1, -100, 0.1)
    };
    "cross_entropy_loss of images" [&[2, 3, 1, 2]], |x| {
        let target = index(&[2, 0, 1, 1], &[2, 1, 2]);
        ops::cross_entropy_loss::call(&x[0], &target, None, 1, -100, 0.0)
    };
    // `pos_weight` has no formula, also in the original.
    "binary_cross_entropy_with_logits" [M, M], |x| {
        let pos_weight = Tensor::from_slice(&[0.5, 1.0, 2.0], [3]);
        ops::binary_cross_entropy_with_logits::call(&x[0], &x[1], None, Some(&pos_weight), 1)
    };
};

const IMAGE: &[i64] = &[2, 2, 4, 3];

/// Tensors with fixed numbers for the statistics of a batch norm.
fn statistics() -> [Tensor; 2] {
    [[0.9, 1.1], [0.5, 0.3]].map(|values| Tensor::from_slice(&values, [2]))
}

const IMAGES: &[Case] = cases! {
    "convolution" [IMAGE, &[4, 1, 2, 2], &[4]], |x| {
        let bias = Some(&x[2]);
        ops::convolution::call(
            &x[0], &x[1], bias, &[2, 1], &[1, 0], &[1, 2], false, &[0], 2,
        )
    };
    "_convolution over one dimension" [&[2, 2, 5], &[3, 2, 2]], |x| ops::_convolution::call(
        &x[0], &x[1], None, &[1], &[1], &[2], false, &[0], 1, false, false, true, true,
    );
    "convolution_overrideable" [&[1, 2, 3, 3], &[1, 2, 2, 2], &[1]], |x| {
        let bias = Some(&x[2]);
        ops::convolution_overrideable::call(
            &x[0], &x[1], bias, &[1, 1], &[0, 0], &[1, 1], false, &[0, 0], 1,
        )
    };
    "conv2d with the same size" [&[1, 1, 3, 4], &[1, 1, 2, 3]], |x| {
        ops::conv2d_padding::call(&x[0], &x[1], None, &[1], "same", &[1], 1)
    };
    "max_pool2d" [IMAGE], |x| ops::max_pool2d::call(&x[0], &[3, 2], &[1], &[1], &[1], false);
    "avg_pool2d" [IMAGE], |x| {
        ops::avg_pool2d::call(&x[0], &[2], &[1, 2], &[1, 0], true, false, None)
    };
    "adaptive_avg_pool2d" [IMAGE], |x| ops::adaptive_avg_pool2d::call(&x[0], &[3, 2]);
    "batch_norm in training" [IMAGE, &[2], &[2]], |x| {
        let (weight, bias) = (Some(&x[1]), Some(&x[2]));
        ops::batch_norm::call(&x[0], weight, bias, None, None, true, 0.1, 1e-3, true)
    };
    "batch_norm in training without a weight" [&[5, 2], &[2]], |x| {
        ops::batch_norm::call(&x[0], None, Some(&x[1]), None, None, true, 0.1, 1e-3, true)
    };
    "batch_norm in evaluation" [IMAGE, &[2], &[2]], |x| {
        let ([mean, var], weight, bias) = (statistics(), Some(&x[1]), Some(&x[2]));
        ops::batch_norm::call(&x[0], weight, bias, Some(&mean), Some(&var), false, 0.1, 0.1, true)
    };
};

const NORMALIZATIONS: &[Case] = cases! {
    "layer_norm" [&[2, 4], &[4], &[4]], |x| {
        ops::layer_norm::call(&x[0], &[4], Some(&x[1]), Some(&x[2]), 0.1, false)
    };
    // The second derivative of the original leaves the bias out.
    "layer_norm without a weight" [&[2, 3, 2], &[3, 2]], |x| {
        ops::layer_norm::call(&x[0], &[3, 2], None, Some(&x[1]), 0.1, false)
    };
    "group_norm" [&[2, 4, 3], &[4], &[4]], |x| {
        ops::group_norm::call(&x[0], 2, Some(&x[1]), Some(&x[2]), 0.1, false)
    };
    "the statistics of native_group_norm" [&[2, 4, 3], &[4]], |x| {
        let (y, mean, rstd) =
            ops::native_group_norm::call(&x[0], Some(&x[1]), None, 2, 4, 3, 2, 0.1)?;
        let flat = [y, mean, rstd].map(|x| x.reshape([-1]));
        ops::cat::call(&flat, 0)
    };
};

const TRANSFORMERS: &[Case] = cases! {
    "embedding" [&[4, 3]], |x| {
        ops::embedding::call(&x[0], &index(&[2, 0, 2, 1], &[2, 2]), -1, false, false)
    };
    "_safe_softmax" [M], |x| ops::_safe_softmax::call(&x[0], 1, None);
    "attention" [&[2, 2, 3, 2], &[2, 2, 4, 2], &[2, 2, 4, 2], &[3, 4]], |x| {
        ops::scaled_dot_product_attention::call(
            &x[0], &x[1], &x[2], Some(&x[3]), 0.0, false, Some(0.5), false,
        )
    };
};

/// The kernel for the CPU has no second derivative, and neither has that of the original.
#[test]
fn the_kernel_of_attention() {
    register();
    let shapes = [vec![2, 2, 3, 2], vec![2, 1, 4, 2], vec![2, 1, 4, 2]];
    let inputs: Vec<_> = shapes
        .into_iter()
        .enumerate()
        .map(|(seed, shape)| (numbers(shape.iter().product(), seed), shape))
        .collect();
    let mask = &index(&[1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1], &[3, 4]).ne_scalar(0);
    for (mask, is_causal) in [(None, false), (None, true), (Some(mask), false)] {
        let f = |x: &[Tensor]| {
            ops::scaled_dot_product_attention::call(
                &x[0], &x[1], &x[2], mask, 0.0, is_causal, None, true,
            )
        };
        gradcheck("attention", &f, &inputs);
        let mut names = BTreeSet::new();
        let leaves: Vec<Tensor> = inputs.iter().map(|(v, s)| leaf(v, s)).collect();
        collect_nodes(&f(&leaves).unwrap(), &mut names);
        assert!(names.contains("ScaledDotProductFlashAttentionForCpuBackward0"));
    }
}

/// The form of the first derivative that a GPU uses while it is recorded.
#[test]
fn the_gradient_of_attention_can_be_differentiated() {
    register();
    let mut names = BTreeSet::new();
    let shape = |len: i64| vec![1, 2, len, 2];
    let inputs = [shape(3), shape(3), shape(4), shape(4)].into_iter().enumerate();
    let inputs = inputs.map(|(seed, shape)| (numbers(shape.iter().product(), seed), shape));
    let inputs: Vec<_> = inputs.collect();
    for is_causal in [false, true] {
        let none = Tensor::from_slice::<f64>(&[], [0]);
        let backward = |x: &[Tensor]| {
            infinitely_differentiable_attention_backward(
                &x[0],
                &x[1],
                &x[2],
                &x[3],
                &none,
                [true, true, true, false],
                is_causal,
                None,
            )
        };
        let flat = |x: &[Tensor]| {
            let (query, key, value, _) = backward(x)?;
            let grads = [query, key, value].map(|grad| grad.unwrap().reshape([-1]));
            ops::cat::call(&grads, 0)
        };
        check("the gradient of attention", &flat, inputs.clone(), &mut names);
        // The same as from the kernel.
        let leaves: Vec<Tensor> = inputs[1..].iter().map(|(v, s)| leaf(v, s)).collect();
        let (q, k, v) = (&leaves[0], &leaves[1], &leaves[2]);
        let y = ops::scaled_dot_product_attention::call(q, k, v, None, 0.0, is_causal, None, false);
        let given = Tensor::from_slice(&inputs[0].0, &inputs[0].1[..]);
        let opts = GradOpts { grad_outputs: Some(&[Some(given.clone())]), ..GradOpts::default() };
        let expected = try_grad_opts(&[y.unwrap()], &leaves, opts).unwrap();
        let expected = expected.into_iter().flatten().map(|grad| grad.reshape([-1]));
        let expected = ops::cat::call(&expected.collect::<Vec<_>>(), 0).unwrap().to_vec::<f64>();
        let actual = flat(&[&[given], &leaves[..]].concat()).unwrap().to_vec::<f64>();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} and {expected}");
        }
    }
}

fn check_all(cases: &[Case]) -> BTreeSet<&'static str> {
    register();
    let mut names = BTreeSet::new();
    for case in cases {
        let inputs = case.shapes.iter().enumerate();
        let inputs =
            inputs.map(|(seed, shape)| (numbers(shape.iter().product(), seed), shape.to_vec()));
        check(case.name, &case.f, inputs.collect(), &mut names);
    }
    names
}

macro_rules! tests {
    ($($name:ident $cases:ident),*) => {
        $(#[test]
        fn $name() {
            check_all($cases);
        })*

        /// The names of all nodes that the cases use.
        fn checked() -> BTreeSet<&'static str> {
            [$(check_all($cases)),*].into_iter().flatten().collect()
        }
    };
}

tests! {
    elementwise ELEMENTWISE, products PRODUCTS, reductions REDUCTIONS, views VIEWS, places PLACES,
    losses LOSSES, images IMAGES, normalizations NORMALIZATIONS, transformers TRANSFORMERS
}

/// Nodes whose gradient is not the slope of a function of numbers.
const NOT_CHECKED: &[&str] = &[
    // The result is random or a number of its own, and the gradient is zero.
    "BernoulliBackward0",
    "BernoulliBackward1",
    "BernoulliBackward2",
    "NormalBackward0",
    "NormalBackward1",
    "NormalBackward2",
    "NormalBackward3",
    "RandomBackward0",
    "RandomBackward1",
    "RandomBackward2",
    "UniformBackward0",
    // For complex numbers only.
    "ConjBackward0",
    // Only the formula of another operator calls these, and `index_put` covers them.
    "IndexPutImplBackward0",
    // See `the_kernel_of_attention`.
    "ScaledDotProductFlashAttentionForCpuBackward0",
    // Only GPUs use it. `gpu.rs` compares its gradients with PyTorch.
    "ScaledDotProductEfficientAttentionBackward0",
];

/// Whether every node that a first derivative can meet has been compared with differences. Those that
/// only compute gradients of gradients are met on the way.
#[test]
fn every_node_is_checked() {
    let checked = checked();
    let model = Model::load().unwrap();
    let codegen = Codegen::new(&model, &Selection::stage1()).unwrap();
    let code = codegen.autograd().unwrap();
    let mut missing = BTreeSet::new();
    for operator in &codegen.operators {
        let func = &operator.f.func;
        if func.is_out_fn() || takes_dimname(func) {
            continue;
        }
        let plan = Plan::new(&codegen.differentiability[&func.name], DEFAULT_KEY).unwrap();
        let Some(node) = plan.node().filter(|_| plan.requires_derivative) else { continue };
        // Operators that consist of others have no node of their own.
        if !code.contains(&format!("pub struct {node} {{")) {
            continue;
        }
        if !checked.contains(node) && !NOT_CHECKED.contains(&node) {
            missing.insert(format!("{node} of {}", func.name));
        }
    }
    println!("{} nodes", checked.len());
    assert!(missing.is_empty(), "{missing:#?}");
}
