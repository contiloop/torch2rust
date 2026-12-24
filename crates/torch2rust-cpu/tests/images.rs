// SPDX-License-Identifier: BSD-3-Clause

//! Calls of the operators for images that PyTorch gets wrong or does not check, so that its results are no
//! reference.

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::ErrorKind;

/// PyTorch writes to such places without a check.
#[test]
fn an_index_outside_an_image_is_an_error() {
    torch2rust_cpu::register();
    let x = Tensor::from_slice(&[0f32; 32], [2, 4, 4]);
    let grad = Tensor::from_slice(&[1f32; 8], [2, 2, 2]);
    for wrong in [16, -1, i64::MAX, i64::MIN] {
        let mut indices = [0i64, 2, 8, 10, 0, 2, 8, 15];
        let backward = |indices: &[i64]| {
            let indices = Tensor::from_slice(indices, [2, 2, 2]);
            let (size, none, one) = ([2, 2], [0, 0], [1, 1]);
            ops::max_pool2d_with_indices_backward::call(
                &grad, &x, &size, &size, &none, &one, false, &indices,
            )
        };
        assert_eq!(backward(&indices).unwrap().to_vec::<f32>()[31], 1.0);
        indices[6] = wrong;
        let error = backward(&indices).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert!(error.message().contains("invalid max index"), "{error}");
    }
}

/// If the channels are the last dimension, as in a batch of rows, PyTorch reads the elements of the weight as
/// if they were neighbours in memory.
#[test]
fn a_weight_with_gaps_gives_the_same_gradients() {
    torch2rust_cpu::register();
    let numbers = |count: i64| (0..count).map(|i| ((i * 7) % 11) as f64 - 5.0).collect::<Vec<_>>();
    let with_gaps = ops::select::call(&Tensor::from_slice(&numbers(6), [3, 2]), 1, 1).unwrap();
    assert_eq!(*with_gaps.strides(), [2]);
    let sizes: [&[i64]; 2] = [&[4, 3, 2], &[8, 3]];
    for (size, training) in sizes.into_iter().flat_map(|size| [(size, true), (size, false)]) {
        let x = Tensor::from_slice(&numbers(24), size);
        let grad = Tensor::from_slice(&numbers(24), size).try_flip([0]).unwrap();
        let stats = ops::ones::call(&[3], Some(x.dtype()), None, None, None).unwrap();
        let backward = |weight: &Tensor| {
            let (_, mean, invstd) = ops::native_batch_norm::call(
                &x,
                Some(weight),
                None,
                Some(&stats),
                Some(&stats),
                training,
                0.0,
                1e-5,
            )
            .unwrap();
            let saved = (Some(&mean), Some(&invstd));
            let (grad_input, grad_weight, _) = ops::native_batch_norm_backward::call(
                &grad,
                &x,
                Some(weight),
                Some(&stats),
                Some(&stats),
                saved.0,
                saved.1,
                training,
                1e-5,
                [true; 3],
            )
            .unwrap();
            [grad_input, grad_weight].map(|grad| grad.unwrap().to_vec::<f64>())
        };
        assert_eq!(backward(&with_gaps), backward(&with_gaps.contiguous()));
    }
}
