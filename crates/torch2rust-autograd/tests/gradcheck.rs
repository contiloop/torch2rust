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

const IMAGE: &[i64] = &[2, 2, 4, 3];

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

        pub(super) const GROUPS: &[&[super::Case]] = &[$($cases),*];
    };
}

macro_rules! families {
    ($($family:ident),*) => {
        $(mod $family;)*

        pub(super) fn checked() -> BTreeSet<&'static str> {
            [$($family::GROUPS),*].into_iter().flatten().flat_map(|cases| check_all(cases)).collect()
        }

        pub(super) fn not_checked(node: &str) -> bool {
            [$($family::NOT_CHECKED),*].iter().any(|names| names.contains(&node))
        }
    };
}

mod gradcheck {
    use super::*;

    pub(super) mod ctc;
    pub(super) mod embedding_bag;
    pub(super) mod margin;
    pub(super) fn check_cuda_convolutions(
        checked: &mut BTreeSet<&'static str>,
    ) -> BTreeSet<&'static str> {
        convolution::cuda_nodes(checked)
    }

    pub(super) fn check_backend_convolutions(
        checked: &mut BTreeSet<&'static str>,
    ) -> BTreeSet<&'static str> {
        convolution::backend_nodes(checked)
    }

    pub(super) fn checked_linalg() -> BTreeSet<&'static str> {
        linalg::checked_special_cases()
    }

    families!(
        pointwise,
        reductions,
        shapes,
        random,
        linalg,
        fft,
        convolution,
        layers,
        optim,
        sparse,
        amp,
        core
    );
}

/// Whether every node that a first derivative can meet has been compared with differences. Those that
/// only compute gradients of gradients are met on the way.
#[test]
fn every_node_is_checked() {
    let mut checked = gradcheck::checked();
    checked.extend(gradcheck::checked_linalg());
    checked.extend(gradcheck::embedding_bag::checked());
    checked.extend(gradcheck::ctc::checked());
    checked.extend(gradcheck::margin::checked());
    let unavailable = gradcheck::check_cuda_convolutions(&mut checked);
    let backend_errors = gradcheck::check_backend_convolutions(&mut checked);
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
        if unavailable.contains(func.name.to_string().as_str()) {
            assert_eq!(operator.kernels, [torch2rust_codegen::torchgen::model::DispatchKey::CUDA]);
            continue;
        }
        if backend_errors.contains(func.name.to_string().as_str()) {
            assert!(
                operator.kernels == [torch2rust_codegen::torchgen::model::DispatchKey::MPS]
                    || (cfg!(target_os = "macos") && func.name.to_string() == "mkldnn_convolution")
            );
            continue;
        }
        if !checked.contains(node) && !gradcheck::not_checked(node) {
            missing.insert(format!("{node} of {}", func.name));
        }
    }
    println!("{} nodes", checked.len());
    assert!(missing.is_empty(), "{missing:#?}");
}
