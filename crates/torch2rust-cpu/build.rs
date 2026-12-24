// SPDX-License-Identifier: BSD-3-Clause

//! Generates `boxed.rs` for the tests, which call operators by name with it. They share the file that
//! uses it with `torch2rust-aten`, whose build script generates it as well.

use std::error::Error;
use std::path::PathBuf;
use torch2rust_codegen::{Codegen, Model, Selection};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    let folder = PathBuf::from(std::env::var("OUT_DIR")?);
    let model = Model::load()?;
    std::fs::write(folder.join("boxed.rs"), Codegen::new(&model, &Selection::stage1())?.boxed()?)?;
    Ok(())
}
