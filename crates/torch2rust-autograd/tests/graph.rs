// SPDX-License-Identifier: BSD-3-Clause

//! What a comparison with PyTorch cannot show: when memory is given back, that nothing is copied
//! without need, that deep graphs need no deep stack, and that users can add nodes.

mod common;

use common::{grad_fn, leaf, register};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use torch2rust_aten::{BackwardOpts, Tensor, ops};
use torch2rust_autograd::{
    Edge, EdgeList, GradOpts, Node, NodeBase, VariableList, enable_grad, functions_manual, grad,
    gradient_edge, no_grad, set_history, try_grad_opts,
};
use torch2rust_c10::{ErrorKind, Result, TensorImpl};

fn weak(tensor: &Tensor) -> Weak<TensorImpl> {
    Arc::downgrade(tensor.as_impl())
}

fn retaining(retain_graph: bool) -> BackwardOpts<'static> {
    BackwardOpts { retain_graph: Some(retain_graph), ..BackwardOpts::default() }
}

#[test]
fn backward_gives_back_what_the_graph_saved() {
    register();
    let x = leaf(&[1.0, 2.0]);
    let a = x.exp();
    let (b, c) = (&a * &a, a.sin());
    let loss = (&b * &c).sum();
    // The nodes share the memory of the tensors that they save.
    let storages: Vec<_> = [&a, &b, &c].iter().map(|x| x.storage()).collect();
    drop((a, b, c));
    assert!(storages.iter().all(|storage| storage.use_count() > 1));
    loss.backward_opts(retaining(true));
    assert!(storages.iter().all(|storage| storage.use_count() > 1));
    loss.backward();
    assert!(storages.iter().all(|storage| storage.use_count() == 1), "while `loss` still exists");
}

#[test]
fn a_graph_disappears_with_its_last_tensor() {
    register();
    let x = leaf(&[1.0, 2.0]);
    let a = x.exp();
    let loss = (&a * &a.sigmoid()).sum();
    let node = Arc::downgrade(&grad_fn(&a).unwrap());
    let saved = weak(&a);
    drop(a);
    assert!(node.upgrade().is_some());
    drop(loss);
    assert!(saved.upgrade().is_none() && node.upgrade().is_none());
    // The leaf does not keep the node that accumulates its gradient.
    let accumulator = gradient_edge(&x).unwrap().unwrap().function;
    assert_eq!((accumulator.name(), Arc::strong_count(&accumulator)), ("AccumulateGrad", 1));
}

#[test]
fn an_error_leaves_nothing_behind() {
    register();
    let x = leaf(&[1.0, 2.0]);
    let a = x.exp();
    let b = a.sin();
    b.register_hook(Arc::new(|_| Err(torch2rust_c10::torch_error!(Value, "no"))));
    let loss = (&b * &a).sum();
    assert_eq!(loss.try_backward().unwrap_err().kind(), ErrorKind::Value);
    assert!(x.grad().is_none());
    let left = [weak(&a), weak(&b)];
    drop((a, b, loss));
    assert!(left.iter().all(|tensor| tensor.upgrade().is_none()));
}

/// The new value of `a` depends on a node that saved the old one, so the two would own each other if
/// the node had saved the tensor itself.
#[test]
fn a_tensor_can_depend_on_a_node_that_saved_it() {
    register();
    let x = leaf(&[1.0, 2.0]);
    let changes: [fn(&Tensor, &Tensor) -> Tensor; 6] = [
        |a, b| a.add_(b),
        |a, _| a.mul_(a),
        |a, _| a.mul_(&a.view([2])),
        |a, b| a.select(0, 0).mul_(&b.select(0, 0)),
        |a, b| a.copy_(b),
        |a, _| a.sigmoid_(),
    ];
    for change in changes {
        let a = &x * 2.0;
        let b = &a * &a;
        change(&a, &b);
        let left = [weak(&a), weak(&b)];
        drop((a, b));
        assert!(left.iter().all(|tensor| tensor.upgrade().is_none()));
    }
}

#[test]
fn a_leaf_takes_over_a_gradient_that_nobody_else_has() {
    register();
    let x = leaf(&[1.0, 2.0]);
    let y = x.exp();
    let seen = Arc::new(std::sync::Mutex::new(None));
    let slot = seen.clone();
    // The storage does not count as another user of the gradient.
    x.register_hook(Arc::new(move |grad: &Tensor| {
        *slot.lock().unwrap() = Some(grad.storage());
        Ok(None)
    }));
    y.sum().backward();
    let grad = x.grad().unwrap();
    assert!(grad.storage().is_alias_of(&seen.lock().unwrap().take().unwrap()));

    // Later gradients are added to the first one in place.
    let place = grad.storage();
    x.exp().sum().backward();
    assert!(x.grad().unwrap().is_same(&grad) && grad.storage().is_alias_of(&place));

    // A gradient that somebody has is copied, and so are the two of a sum.
    let (x, given) = (leaf(&[1.0, 2.0]), Tensor::from_slice(&[1.0f64, 1.0], [2]));
    let gradient = Some(&given);
    (&x + 1.0).backward_opts(BackwardOpts { gradient, ..BackwardOpts::default() });
    assert!(!x.grad().unwrap().is_alias_of(&given));
    let (a, b) = (leaf(&[1.0, 2.0]), leaf(&[3.0, 4.0]));
    (&a + &b).sum().backward();
    assert!(!a.grad().unwrap().is_alias_of(&b.grad().unwrap()));
}

/// Hands its gradient on and counts how often.
struct Pass {
    base: NodeBase,
    count: Arc<AtomicUsize>,
}

impl Node for Pass {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "Pass"
    }

    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList> {
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(grads)
    }
}

/// Makes a chain of nodes that ends in a tensor.
fn chain(x: &Tensor, length: usize, count: &Arc<AtomicUsize>) -> Tensor {
    let mut edge = gradient_edge(x).unwrap();
    let shape = {
        let _guard = no_grad();
        x.clone()
    };
    for i in 1..=length {
        let edges: EdgeList = [edge].into_iter().collect();
        let node: Arc<dyn Node> =
            Arc::new(Pass { base: NodeBase::new(edges), count: count.clone() });
        if i == length {
            set_history([Some(&shape)], &node).unwrap();
        } else {
            node.base().set_input_metadata([Some(&shape)]);
        }
        edge = Some(Edge::new(node, 0));
    }
    shape
}

/// Runs a test on a thread with a stack of 2 MB, which is what threads get by default.
fn on_a_small_stack(test: fn()) {
    std::thread::Builder::new().stack_size(2 << 20).spawn(test).unwrap().join().unwrap();
}

#[test]
fn a_million_nodes_need_no_deep_stack() {
    register();
    on_a_small_stack(|| {
        const LENGTH: usize = 1_000_000;
        let (x, count) = (leaf(&[1.0]), Arc::new(AtomicUsize::new(0)));
        let y = chain(&x, LENGTH, &count);
        y.backward();
        assert_eq!((count.load(Ordering::Relaxed), x.grad().unwrap().item()), (LENGTH, 1.0.into()));
        // To one input only, which looks through the graph in another way.
        let gradient = grad(&[y.shallow_clone()], &[x.shallow_clone()]);
        assert_eq!(gradient[0].to_vec::<f64>(), [1.0]);
        drop(y);
        assert_eq!(Arc::strong_count(&count), 1, "every node is gone");
    });
}

/// Nodes that save tensors hold on to each other through these as well.
#[test]
fn a_long_chain_of_operators_needs_no_deep_stack() {
    register();
    on_a_small_stack(|| {
        let x = leaf(&[0.5]);
        for uses_backward in [true, false] {
            let mut y = x.sin();
            for _ in 0..10_000 {
                // Saves an output, an input that is no leaf, and a view.
                y = &y.sigmoid() * &y.view([1]);
                y.unsqueeze_(0).squeeze_();
            }
            if uses_backward {
                y.sum().backward();
            }
        }
        assert!(x.grad().is_some());
    });
}

/// A hook calls `backward`, whose hook calls `backward`, and so on.
#[test]
fn passes_can_run_inside_each_other() {
    register();
    on_a_small_stack(|| {
        const DEPTH: usize = 200;
        let x = leaf(&[1.0]);
        let mut inner = &x * 1.0;
        for _ in 0..DEPTH {
            let outer = &x * 1.0;
            outer.register_hook(Arc::new(move |_| inner.try_backward().map(|()| None)));
            inner = outer;
        }
        inner.backward();
        assert_eq!(x.grad().unwrap().item(), ((DEPTH + 1) as f64).into());
    });
}

#[test]
fn a_panic_in_a_hook_leaves_the_thread_usable() {
    register();
    let x = leaf(&[1.0, 2.0]);
    let y = &x * &x;
    let hook = y.register_hook(Arc::new(|_| panic!("a mistake of the user")));
    let loss = y.sum();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loss.backward_opts(retaining(true));
    }));
    assert!(result.is_err());
    assert!(torch2rust_autograd::is_grad_enabled(), "the mode is what it was");
    y.remove_hook(hook);
    loss.backward();
    assert_eq!(x.grad().unwrap().to_vec::<f64>(), [2.0, 4.0]);
}

#[test]
fn a_hook_may_change_the_hooks() {
    register();
    let x = leaf(&[1.0]);
    let y = &x * 2.0;
    let (handle, id) = (y.shallow_clone(), Arc::new(AtomicUsize::new(0)));
    let own = id.clone();
    let hook = Arc::new(move |grad: &Tensor| {
        handle.remove_hook(own.load(Ordering::Relaxed));
        handle.register_hook(Arc::new(|grad: &Tensor| grad.try_mul_scalar(10.0).map(Some)));
        Ok(Some(grad * 3.0))
    });
    id.store(y.register_hook(hook), Ordering::Relaxed);
    y.backward_opts(retaining(true));
    assert_eq!(x.grad().unwrap().item(), 60.0.into());
}

#[test]
fn a_node_has_its_own_mistakes_reported() {
    struct Wrong(NodeBase, fn() -> VariableList);
    impl Node for Wrong {
        fn base(&self) -> &NodeBase {
            &self.0
        }
        fn name(&self) -> &'static str {
            "Wrong"
        }
        fn apply(self: Arc<Self>, _grads: VariableList) -> Result<VariableList> {
            Ok((self.1)())
        }
    }
    register();
    let x = leaf(&[1.0, 2.0]);
    type Case = (fn() -> VariableList, &'static str);
    let results: [Case; 3] = [
        (Vec::new, "invalid number of gradients - expected 1, but got 0"),
        (|| vec![Some(leaf(&[1.0, 2.0, 3.0]))], "invalid gradient at index 0 - got [3]"),
        (|| vec![None], ""),
    ];
    for (result, message) in results {
        let edges = [gradient_edge(&x).unwrap()].into_iter().collect();
        let node: Arc<dyn Node> = Arc::new(Wrong(NodeBase::new(edges), result));
        let y = Tensor::from_slice(&[1.0f64], []);
        set_history([Some(&y)], &node).unwrap();
        match y.try_backward() {
            Ok(()) => assert!(message.is_empty() && x.grad().is_none()),
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::Runtime);
                let expected = format!("Function Wrong returned an {message}");
                assert!(error.message().starts_with(&expected), "{error}");
            }
        }
    }
}

/// `NOT_IMPLEMENTED` is the one list of formulas that are missing. Each of them says so, and no other
/// does.
#[test]
fn the_list_of_missing_formulas_is_right() {
    let source = include_str!("../src/FunctionsManual.rs");
    let mut missing = Vec::new();
    let mut function = "";
    for line in source.lines() {
        if let Some(rest) = line.strip_prefix("pub fn ") {
            function = rest.split(['(', '<']).next().unwrap();
        }
        if line.trim_start().starts_with("no_second_derivative(") {
            missing.push(function);
        }
    }
    missing.sort_unstable();
    assert_eq!(missing, functions_manual::NOT_IMPLEMENTED);
    let x = leaf(&[1.0]);
    let error = functions_manual::layer_norm_double_backward(
        &x,
        None,
        None,
        None,
        None,
        &x,
        &x,
        &x,
        &[1],
        [true; 3],
    );
    let error = error.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    assert!(error.message().contains("native_layer_norm"));
}

/// An operator without a formula fails with the general error of the original. As a part of a first
/// derivative it is what the requirements call an operator that does not support `create_graph`.
#[test]
fn an_operator_without_a_formula_is_named() {
    register();
    let (x, y) = (leaf(&[1.0]), leaf(&[2.0]));
    let once = ops::silu_backward::call(&x, &y).unwrap();
    let error = once.sum().try_backward().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    assert!(error.message().contains("silu_backward"), "{error}");

    let z = x.exp();
    z.register_hook(Arc::new(move |grad| ops::silu_backward::call(grad, &y).map(Some)));
    let opts = GradOpts { create_graph: true, ..GradOpts::default() };
    let first = try_grad_opts(&[z.sum()], &[x], opts).unwrap().remove(0).unwrap();
    let _guard = enable_grad();
    let error = first.sum().try_backward().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    assert!(error.message().contains("silu_backward"), "{error}");
}
