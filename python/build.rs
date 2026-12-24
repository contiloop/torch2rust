// SPDX-License-Identifier: BSD-3-Clause

//! Generates the functions that call operators.

use std::error::Error;
use std::path::PathBuf;
use torch2rust_codegen::{Codegen, Model, Selection};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    // The library finds the functions of Python in the program that loads it.
    pyo3_build_config::add_extension_module_link_args();
    let folder = PathBuf::from(std::env::var("OUT_DIR")?);
    let model = Model::load()?;
    let codegen = Codegen::new(&model, &Selection::stage1())?;
    std::fs::write(folder.join("python.rs"), codegen.python()?)?;
    Ok(())
}
