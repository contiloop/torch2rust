// SPDX-License-Identifier: BSD-3-Clause

//! Generates the code for all selected operators, like the crates that will use it.

use std::error::Error;
use std::path::PathBuf;
use torch2rust_codegen::{Codegen, Model, Selection};

/// The functions of `functions_manual` that the tests run. The others only have to exist.
const WRITTEN: &[&str] = &[
    "clamp_backward_min_max",
    "clamp_backward_tensor",
    "handle_r_to_c",
    "maybe_multiply",
    "mul_tensor_backward",
];

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    let folder = PathBuf::from(std::env::var("OUT_DIR")?);
    let model = Model::load()?;
    let codegen = Codegen::new(&model, &Selection::stage1())?;
    std::fs::write(folder.join("aten.rs"), codegen.aten()?)?;
    std::fs::write(folder.join("autograd.rs"), codegen.autograd()?)?;
    std::fs::write(folder.join("functions_manual.rs"), codegen.manual_skeleton(WRITTEN)?)?;
    Ok(())
}
