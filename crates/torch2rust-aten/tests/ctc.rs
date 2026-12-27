// SPDX-License-Identifier: BSD-3-Clause
//! PyTorch's get_target_prime does not check classes. Only Rust sees invalid inputs.
use torch2rust_aten::{Tensor, ops};

#[test]
fn check_ctc_metadata_even_when_backward_is_called_directly() {
    torch2rust_parity::reference::register();
    let x = Tensor::from_slice(&[0f32; 6], [3, 1, 2]);
    let g = Tensor::from_slice(&[1f32], [1]);
    let alpha = Tensor::from_slice(&[0f32; 9], [1, 3, 3]);
    for label in [-1i64, 2, i64::MAX] {
        let target = Tensor::from_slice(&[label], [1]);
        assert!(ops::_ctc_loss::call(&x, &target, &[3], &[1], 0, false).is_err());
        assert!(
            ops::_ctc_loss_backward::call(&g, &x, &target, &[3], &[1], &g, &alpha, 0, false)
                .is_err()
        );
    }
    let target = Tensor::from_slice(&[1i64], [1]);
    let time = Tensor::from_slice(&[3i64], [1]);
    let bad = Tensor::from_slice(&[0f32; 6], [1, 3, 2]);
    assert!(
        ops::_ctc_loss_backward_tensor::call(&g, &x, &target, &time, &target, &g, &bad, 0, false)
            .is_err()
    );
    assert!(
        ops::_ctc_loss_backward::call(&g, &x, &target, &[4], &[1], &g, &alpha, 0, false).is_err()
    );
    assert!(
        ops::_ctc_loss_backward::call(&g, &x, &target, &[3], &[i64::MAX], &g, &alpha, 0, false)
            .is_err()
    );
}
