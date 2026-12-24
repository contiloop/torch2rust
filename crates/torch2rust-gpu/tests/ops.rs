// SPDX-License-Identifier: BSD-3-Clause

//! Makes the calls of `aten_ops` and `gpu_ops` with tensors on the GPU and compares the results with
//! PyTorch. See `tests/parity/suites/gpu_aten_ops.py` for what counts as right.

#[path = "common/calls.rs"]
mod calls;
mod common;

use calls::families;
use torch2rust_parity::Suite;

families! {
    crate::common::gpu, gpu_aten_ops,
    binary unary clamps ternary reductions matrices einsums views concatenations indexing softmaxes
    losses sorting factories conversions backwards others
    overlaps normalizations embeddings attentions convolutions poolings batch_norms variants computed
}

families! {
    crate::common::gpu, gpu_ops,
    elementwise reductions softmaxes losses products indexing shapes copies
    normalizations embeddings attentions convolutions poolings batch_norms
}

#[test]
fn every_family_has_a_test() {
    for (suite, names) in [("gpu_aten_ops", gpu_aten_ops::NAMES), ("gpu_ops", gpu_ops::NAMES)] {
        assert!(Suite::load(suite).cases.iter().all(|case| names.contains(&case.name.as_str())));
    }
}
