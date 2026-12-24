// SPDX-License-Identifier: BSD-3-Clause

//! `#[derive(Module)]` in a program that names only the crate `torch2rust`.

use torch2rust::nn::{Dropout, Module, Training};

#[derive(Module)]
struct Block<M> {
    inner: M,
    dropout: Option<Dropout>,
    training: Training,
    width: usize,
}

#[derive(Module)]
#[module(version = 3)]
struct Net {
    blocks: Vec<Block<Dropout>>,
}

#[test]
fn a_program_needs_no_other_crate_for_the_macro() {
    let block = Block {
        inner: Dropout::new(0.1),
        dropout: Some(Dropout::new(0.2)),
        training: Training::default(),
        width: 3,
    };
    assert_eq!(block.width, 3);
    let net = Net { blocks: vec![block] };
    net.eval();
    assert!(net.modules().iter().all(|module| module.training() != Some(true)));
    let names: Vec<String> = net.named_modules().into_iter().map(|(name, _)| name).collect();
    assert_eq!(names, ["", "blocks", "blocks.0", "blocks.0.inner", "blocks.0.dropout"]);
    assert_eq!(net.version(), 3);
}
