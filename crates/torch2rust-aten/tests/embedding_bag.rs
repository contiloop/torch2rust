// SPDX-License-Identifier: BSD-3-Clause
//! Never send malformed metadata to PyTorch. EmbeddingBag.cpp uses raw
//! indices into counts, bag_size, grad and weight without range checks.

use torch2rust_aten::{Tensor, ops};
use torch2rust_parity::reference;

#[test]
fn reject_invalid_bag_metadata_before_indexing() {
    reference::register();
    let v = |x: &[i64]| Tensor::from_slice(x, [x.len() as i64]);
    let g = Tensor::from_slice(&[1f32; 4], [2, 2]);
    let ids = v(&[0, 1, 0]);
    let offsets = v(&[0, 1, 3]);
    let map = v(&[0, 1, 1]);
    let sizes = v(&[1, 2]);
    let dense = |i: &Tensor, m: &Tensor, b: &Tensor, a: &Tensor, mode| {
        ops::_embedding_bag_dense_backward::call(&g, i, m, b, a, 2, false, mode, None, -1)
    };
    let backward = |i: &Tensor, o: &Tensor, m: &Tensor| {
        ops::_embedding_bag_backward::call(
            &g, i, o, m, &sizes, &sizes, 2, false, 1, false, None, -1,
        )
    };
    let sample = |i: &Tensor, o: &Tensor, m: &Tensor| {
        ops::_embedding_bag_per_sample_weights_backward::call(&g, &g, i, o, m, 0, -1)
    };
    for bad in [v(&[-1, 1, 0]), v(&[0, 2, 0])] {
        assert!(dense(&bad, &map, &sizes, &sizes, 1).is_err());
        assert!(backward(&bad, &offsets, &map).is_err());
        assert!(sample(&bad, &offsets, &map).is_err());
    }
    for bad in [v(&[0, 2, 1]), v(&[0, -1, 1]), v(&[0, 1])] {
        assert!(dense(&ids, &bad, &sizes, &sizes, 1).is_err());
        assert!(backward(&ids, &offsets, &bad).is_err());
        assert!(sample(&ids, &offsets, &bad).is_err());
    }
    for bad in [v(&[1, 2]), v(&[0, 4]), v(&[0, -1]), v(&[0, 1, 2]), v(&[0, 2, 1])] {
        assert!(backward(&ids, &bad, &map).is_err());
        assert!(sample(&ids, &bad, &map).is_err());
    }
    for bad in [v(&[1]), v(&[2, 1]), v(&[-1, 4])] {
        assert!(dense(&ids, &map, &bad, &sizes, 1).is_err());
    }
    let max = Tensor::from_slice(&[0i64, 1, 2, 0], [2, 2]);
    assert!(dense(&ids, &map, &sizes, &max, 2).is_err());
    assert!(dense(&ids, &map, &sizes, &sizes, 2).is_err());
}

#[test]
fn bag_sizes_and_maximum_indices_have_separate_storage() {
    reference::register();
    let w = Tensor::from_slice(&[1f32; 4], [2, 2]);
    let ids = Tensor::from_slice(&[0i32, 1], [2]);
    let offsets = Tensor::from_slice(&[0i32, 1, 2], [3]);
    for mode in [0, 1] {
        let (_, _, sizes, max) =
            ops::_embedding_bag::call(&w, &ids, &offsets, false, mode, false, None, true, -1)
                .unwrap();
        assert!(!sizes.is_alias_of(&max));
    }
}
