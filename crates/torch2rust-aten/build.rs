// SPDX-License-Identifier: BSD-3-Clause

//! Generates the operators. `boxed.rs` is only for the tests, which include it.

use std::error::Error;
use std::path::PathBuf;
use torch2rust_codegen::{Codegen, Model, Selection};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    let folder = PathBuf::from(std::env::var("OUT_DIR")?);
    let model = Model::load()?;
    let codegen = Codegen::new(&model, &Selection::stage1())?;
    std::fs::write(folder.join("aten.rs"), codegen.aten()?)?;
    std::fs::write(folder.join("boxed.rs"), codegen.boxed()?)?;
    Ok(())
}
