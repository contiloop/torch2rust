// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of `torch2rust-aten` with PyTorch, with the kernels of this crate.

mod common;

use torch2rust_parity::{aten_ops_tests, calls::AtenOps};

aten_ops_tests!(torch2rust_cpu::register, AtenOps { has_all_types: false });

#[test]
fn the_other_tests_pass_on_every_level() {
    common::levels::run_on_every_level();
}

#[test]
fn attention_by_parts_accepts_unpromoted_values() {
    use torch2rust_aten::Tensor;
    use torch2rust_aten::native::transformers::attention::{AttentionInputs, attention_by_parts};
    use torch2rust_c10::ScalarType::{BFloat16, Double, Float, Half};

    torch2rust_cpu::register();
    for dtype in [Half, BFloat16, Float, Double] {
        let input = Tensor::from_slice(&[0f32, 1., 2., 3., 4., 5., 6., 7.], [1, 1, 2, 4]).to(dtype);
        let out = Tensor::from_slice(&[0f32; 8], [1, 1, 2, 4]).to(dtype);
        let inputs = AttentionInputs {
            query: &input,
            key: &input,
            value: &input,
            mask: None,
            is_causal: false,
            scale: 0.5,
        };
        // Call the decomposition directly, before the GPU wrapper can cast the inputs.
        attention_by_parts(&inputs, &out, None).unwrap();
        assert_eq!(out.dtype(), input.dtype());
    }
}
