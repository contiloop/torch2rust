// SPDX-License-Identifier: BSD-3-Clause

//! `#[derive(Module)]` in a program that names only the crate `torch2rust`.

use torch2rust::nn::{Dropout, Module, Parameter, Training};
use torch2rust::{Dict, Result, ones, zeros};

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

/// Version 1 had another name for the weight.
#[derive(Module)]
#[module(version = 2, upgrade_state)]
struct Renamed {
    weight: Parameter,
}

impl Renamed {
    fn upgrade_state(&self, state: &mut Dict, version: Option<i64>) -> Result<()> {
        if version.is_none_or(|version| version < 2)
            && let Some(weight) = state.remove("scale")
        {
            state.insert("weight", weight);
        }
        Ok(())
    }
}

#[test]
fn a_module_can_read_what_its_older_version_has_written() {
    #[derive(Module)]
    struct Pair(Renamed, Renamed);

    let new = || Renamed { weight: Parameter::new(zeros([2])) };
    let net = Pair(new(), new());
    let mut state = net.state_dict();
    state.remove("1.weight").unwrap();
    state.insert("1.scale", ones([2]));
    // The file says that it is from version 2.
    let error = net.try_load_state_dict(&state).unwrap_err();
    assert!(error.message().contains("Unexpected key(s) in state_dict: \"1.scale\""), "{error}");
    let mut metadata = state.metadata().unwrap().clone();
    metadata.insert("1", Dict::from([("version", 1i64)]));
    state.set_metadata(Some(metadata));
    net.load_state_dict(&state);
    assert_eq!(net.parameters()[1].to_vec::<f32>(), [1.0; 2]);
}
