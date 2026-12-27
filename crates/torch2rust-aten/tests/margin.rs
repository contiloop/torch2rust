// SPDX-License-Identifier: BSD-3-Clause
//! Rust only. Both original CPU kernels read a scalar gradient without
//! checking numel. LossMultiMargin.cpp also trusts a per-sample gradient's length.
use torch2rust_aten::{Tensor, ops};

#[test]
fn invalid_gradients_are_rejected_before_output_is_modified() {
    torch2rust_parity::reference::register();
    let x = Tensor::from_slice(&[1f32; 6], [2, 3]);
    let y = Tensor::from_slice(&[0i64, 1], [2]);
    let labels = Tensor::from_slice(&[0i64, -1, -1, 1, -1, -1], [2, 3]);
    let mask = Tensor::from_slice(&[1f32, 0., 0., 0., 1., 0.], [2, 3]);
    let out = Tensor::from_slice(&[5f32; 6], [2, 3]);
    let before = out.to_vec::<f32>();
    for (g, r) in [
        (Tensor::from_slice(&[] as &[f32], [0]), 1),
        (Tensor::from_slice(&[1f32], [1]), 0),
        (Tensor::from_slice(&[1f64, 2.], [2]), 0),
        (Tensor::from_slice(&[1f32, 2.], [2]), 2),
    ] {
        assert!(
            ops::multi_margin_loss_backward_grad_input::call(
                &g,
                &x,
                &y,
                1.into(),
                1.into(),
                None,
                r,
                &out
            )
            .is_err()
        );
        assert!(
            ops::multilabel_margin_loss_backward_grad_input::call(&g, &x, &labels, r, &mask, &out)
                .is_err()
        );
        assert_eq!(out.to_vec::<f32>(), before);
    }
    let g = Tensor::from_slice(&[1f32], []);
    let bad = Tensor::from_slice(&[0i64, 3], [2]);
    assert!(
        ops::multi_margin_loss_backward::call(&g, &x, &bad, 1.into(), 1.into(), None, 1).is_err()
    );
    assert!(ops::multilabel_margin_loss_backward::call(&g, &x, &labels, 1, &g).is_err());
    let invalid = Tensor::from_slice(&[2f32; 6], [2, 3]);
    assert!(ops::multilabel_margin_loss_backward::call(&g, &x, &labels, 1, &invalid).is_err());
}
