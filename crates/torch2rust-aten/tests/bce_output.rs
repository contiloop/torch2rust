// SPDX-License-Identifier: BSD-3-Clause
//! Rust alone receives short BCE buffers. PyTorch 2.12.1 resizes a squeezed
//! view, which can overwrite the rest of a larger backing tensor.

use torch2rust_aten::{Tensor, ops};

#[test]
fn bce_writes_only_the_callers_visible_elements() {
    torch2rust_parity::reference::register();
    let x = Tensor::from_slice(&[0.15f64, 0.35, 0.82, 0.57, 0.87, 0.11], [2, 3]);
    let y = Tensor::from_slice(&[0.21f64, 0.86, 0.37, 0.47, 0.37, 0.75], [2, 3]);
    let grad = Tensor::from_slice(&[1f64; 6], [2, 3]);
    for backward in [false, true] {
        let expected = if backward {
            ops::binary_cross_entropy_backward::call(&grad, &x, &y, None, 0)
        } else {
            ops::binary_cross_entropy::call(&x, &y, None, 0)
        }
        .unwrap()
        .to_vec::<f64>();
        for step in [1, 2, 4] {
            let backing = Tensor::from_slice(&[42f64; 12], [12]);
            let out = ops::as_strided::call(&backing, &[1, 3], &[step * 3, step], Some(1)).unwrap();
            let mut visible = backing.to_vec::<f64>();
            for i in (0..expected.len()).step_by(step as usize).take(3) {
                visible[1 + i] = expected[i];
            }
            let result = if backward {
                ops::binary_cross_entropy_backward_grad_input::call(&grad, &x, &y, None, 0, &out)
            } else {
                ops::binary_cross_entropy_out::call(&x, &y, None, 0, &out)
            }
            .unwrap();
            assert!(result.is_same(&out));
            assert_eq!(out.sizes()[..], [1, 3]);
            assert_eq!(out.stride(1), step);
            assert_eq!(backing.to_vec::<f64>(), visible);
        }
    }
}

#[test]
fn bce_reduces_the_original_empty_destination() {
    torch2rust_parity::reference::register();
    let x = Tensor::from_slice(&[0.15f64, 0.35, 0.82, 0.57, 0.87, 0.11], [2, 3]);
    let y = Tensor::from_slice(&[0.21f64, 0.86, 0.37, 0.47, 0.37, 0.75], [2, 3]);
    for reduction in [0, 1, 2] {
        let out = Tensor::from_slice(&[] as &[f64], [0]);
        let result = ops::binary_cross_entropy_out::call(&x, &y, None, reduction, &out).unwrap();
        assert!(result.is_same(&out));
        match reduction {
            0 => assert_eq!(out.sizes()[..], [0]),
            1 => assert!(out.try_item().unwrap().to::<f64>().unwrap().is_nan()),
            _ => assert_eq!(out.try_item().unwrap().to::<f64>().unwrap(), 0.),
        }
    }
}
