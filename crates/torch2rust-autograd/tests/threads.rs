// SPDX-License-Identifier: BSD-3-Clause

//! Several threads that use the same graph.

mod common;

use common::{grad_fn_name, leaf, register};
use std::sync::Barrier;
use torch2rust_aten::{BackwardOpts, Tensor};
use torch2rust_autograd::{grad, no_grad};
use torch2rust_c10::{ErrorKind, Result};

const THREADS: usize = 8;

/// Runs a function on several threads that start at the same moment.
fn at_once<R: Send>(run: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let barrier = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS)
            .map(|i| {
                let (run, barrier) = (&run, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    run(i)
                })
            })
            .collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    })
}

fn values(count: usize, seed: usize) -> Vec<f64> {
    (0..count).map(|i| ((i * 37 + seed * 11) % 23) as f64 / 23.0 + 0.1).collect()
}

fn assert_close(a: &Tensor, b: &Tensor) {
    for (a, b) in a.to_vec::<f64>().into_iter().zip(b.to_vec::<f64>()) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} instead of {b}");
    }
}

/// The part of the graph that all threads use.
fn shared(x: &Tensor, w: &Tensor) -> Tensor {
    (&x.sin() * w).sigmoid().exp()
}

fn own(y: &Tensor, i: usize) -> Tensor {
    (&(y * y) * (i as f64 + 1.0)).sum()
}

/// The gradients of all threads one after the other, on one thread.
fn expected(x: &Tensor, w: &Tensor) -> [Tensor; 2] {
    let (x, w) = (leaf(&x.to_vec::<f64>()), leaf(&w.to_vec::<f64>()));
    for i in 0..THREADS {
        own(&shared(&x, &w), i).backward();
    }
    [x.grad().unwrap(), w.grad().unwrap()]
}

#[test]
fn gradients_add_up_in_shared_leaves() {
    register();
    for round in 0..50 {
        let (x, w) = (leaf(&values(50, round)), leaf(&values(50, round + 1)));
        at_once(|i| own(&shared(&x, &w), i).backward());
        let [x_grad, w_grad] = expected(&x, &w);
        assert_close(&x.grad().unwrap(), &x_grad);
        assert_close(&w.grad().unwrap(), &w_grad);
    }
}

#[test]
fn a_shared_part_of_a_graph_can_be_used_at_once() {
    register();
    for round in 0..50 {
        let (x, w) = (leaf(&values(50, round)), leaf(&values(50, round + 1)));
        let y = shared(&x, &w);
        at_once(|i| {
            let opts = BackwardOpts { retain_graph: Some(true), ..BackwardOpts::default() };
            own(&y, i).backward_opts(opts);
        });
        let [x_grad, w_grad] = expected(&x, &w);
        assert_close(&x.grad().unwrap(), &x_grad);
        assert_close(&w.grad().unwrap(), &w_grad);
    }
}

/// Whoever comes first uses the saved values up. The others get the error of a second pass or, if they
/// took a value in time, the right result. Nothing hangs or panics.
#[test]
fn without_retain_graph_a_shared_part_works_or_says_why_not() {
    register();
    let mut num_errors = 0;
    for round in 0..200 {
        let (x, w) = (leaf(&values(5, round)), leaf(&values(5, round + 1)));
        let y = shared(&x, &w);
        let results: Vec<Result<Vec<Tensor>>> = at_once(|_| {
            torch2rust_autograd::try_grad(&[y.sum()], &[x.shallow_clone(), w.shallow_clone()])
        });
        assert!(results.iter().any(Result::is_ok));
        let (a, b) = (leaf(&x.to_vec::<f64>()), leaf(&w.to_vec::<f64>()));
        let right = grad(&[shared(&a, &b).sum()], &[a, b]);
        for result in results {
            match result {
                Ok(grads) => grads.iter().zip(&right).for_each(|(a, b)| assert_close(a, b)),
                Err(error) => {
                    assert_eq!(error.kind(), ErrorKind::Runtime);
                    assert!(error.message().contains("a second time"), "{error}");
                    num_errors += 1;
                }
            }
        }
    }
    println!("{num_errors} passes came too late");
}

/// A view gets a new node after its base has changed. Several threads can notice that at once.
#[test]
fn threads_agree_on_the_new_node_of_a_view() {
    register();
    for round in 0..200 {
        let x = leaf(&values(6, round));
        let base = &x * 2.0;
        let view = base.view([2, 3]);
        base.mul__scalar(3.0);
        let names = at_once(|_| {
            let name = grad_fn_name(&view);
            let gradient = grad(&[(&view * 1.0).sum()], &[x.shallow_clone()]).remove(0);
            (name, gradient.to_vec::<f64>())
        });
        for (name, gradient) in names {
            assert_eq!((name, gradient), (Some("AsStridedBackward0"), vec![6.0; 6]));
        }
    }
}

/// Hooks and gradients can change while a pass runs. Each thread sees only whole tensors.
#[test]
fn the_state_of_a_tensor_can_change_during_a_pass() {
    register();
    let x = leaf(&values(20, 1));
    let y = &x * 2.0;
    at_once(|i| {
        for _ in 0..100 {
            match i % 4 {
                0 => {
                    let id = y.register_hook(std::sync::Arc::new(|_| Ok(None)));
                    y.remove_hook(id);
                }
                1 => {
                    y.retain_grad();
                    x.set_grad(None);
                }
                2 => {
                    let _guard = no_grad();
                    x.add__scalar(1.0);
                }
                _ => {
                    let opts = BackwardOpts { retain_graph: Some(true), ..BackwardOpts::default() };
                    y.sum().backward_opts(opts);
                }
            }
            assert!(x.grad().is_none_or(|grad| grad.numel() == 20));
        }
    });
}
