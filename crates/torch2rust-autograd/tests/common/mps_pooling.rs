// SPDX-License-Identifier: BSD-3-Clause

//! PyTorch exposes this operator only on MPS. On the Mac run the entire
//! dispatcher. On other hosts replay the same composite and generated node
//! against the MPS recording, without registering a CPU kernel for the op.

use serde_json::Value;
use std::sync::Arc;
use torch2rust_aten::{Tensor, native::pooling, ops};
use torch2rust_autograd::{
    GradOpts, Node, NodeBase, forward_ad, functions::basic_ops::TypeAndSize,
    generated::functions::MaxPool2DBackwardBackward0, gradient_edge, no_grad, set_history,
    try_grad_opts,
};
use torch2rust_c10::{Device, DeviceType, ErrorKind};

fn composite(g: &Tensor, x: &Tensor) -> Tensor {
    let _guard = no_grad();
    pooling::max_pool2d_backward(g, x, &[2, 2], &[2, 2], &[0, 0], &[1, 1], false).unwrap()
}

fn apply(g: &Tensor, x: &Tensor) -> Tensor {
    if x.device().is_mps() {
        return ops::max_pool2d_backward::call(g, x, &[2, 2], &[2, 2], &[0, 0], &[1, 1], false)
            .unwrap();
    }
    let y = composite(g, x);
    let edges = [gradient_edge(g).unwrap(), gradient_edge(x).unwrap()];
    let node: Arc<dyn Node> = Arc::new(MaxPool2DBackwardBackward0 {
        base: NodeBase::new(edges.into_iter().collect()),
        self_info: TypeAndSize::new(x),
    });
    set_history([Some(&y)], &node).unwrap();
    y
}

pub(super) fn compare() {
    let record: Value = serde_json::from_str(include_str!(
        "../../../../tests/parity/suites/autograd/max_pool2d_backward_mps.json"
    ))
    .unwrap();
    assert_eq!(record["version"], "2.12.1");
    assert_eq!(record["device"], "mps");
    torch2rust_gpu::register();
    let device = if torch2rust_gpu::mps::is_available() {
        Device::new(DeviceType::MPS, 0)
    } else {
        println!(
            "skipped live MPS dispatch: no Metal device. Replaying recorded PyTorch MPS derivatives on CPU"
        );
        DeviceType::CPU.into()
    };
    let values = |key: &str| serde_json::from_value::<Vec<f32>>(record[key].clone()).unwrap();
    let image = |key: &str| Tensor::from_slice(&values(key), [1, 1, 4, 4]).to(device);
    let grad = |key: &str| Tensor::from_slice(&values(key), [1, 1, 2, 2]).to(device);
    let check = |actual: &Tensor, key: &str| {
        assert_eq!(actual.device(), device);
        assert_eq!(actual.sizes().as_slice(), &[1, 1, 4, 4]);
        assert_eq!(actual.to(DeviceType::CPU).to_vec::<f32>(), values(key));
    };
    let opts = GradOpts { create_graph: true, ..GradOpts::default() };
    let x = image("input").requires_grad_();
    let y = apply(&grad("grad_output"), &x);
    check(&y, "output");
    assert_eq!(super::common::grad_fn_name(&y).unwrap(), record["node"].as_str().unwrap());
    let grads = try_grad_opts(&[y.sum()], &[x], opts).unwrap();
    let dx = grads[0].as_ref().unwrap();
    check(dx, "self_gradient");
    // The zero derivative has no next node, so no second-pass root exists.
    assert_eq!(dx.requires_grad(), record["self_requires_grad"].as_bool().unwrap());

    let g = grad("grad_output").requires_grad_();
    let y = apply(&g, &image("input"));
    let err = try_grad_opts(&[y.sum()], &[g], GradOpts::default()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Runtime);
    assert_eq!(err.message(), record["grad_output_error"].as_str().unwrap());

    let dg = grad("grad_tangent");
    let dx = image("input_tangent");
    if device.is_mps() {
        let _level = forward_ad::dual_level();
        let y = apply(
            &forward_ad::make_dual(&grad("grad_output"), &dg),
            &forward_ad::make_dual(&image("input"), &dx),
        );
        let (primal, tangent) = forward_ad::unpack_dual(&y);
        check(&primal, "output");
        check(&tangent.unwrap(), "tangent");
    } else {
        // derivatives.yaml specifies auto_linear, evaluating the same
        // implementation on the two tangents. The inputs select different
        // maxima from the primal, so reusing its indices would fail.
        check(&composite(&dg, &dx), "tangent");
    }
}
