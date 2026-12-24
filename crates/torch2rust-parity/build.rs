// SPDX-License-Identifier: BSD-3-Clause

//! Generates the function that calls an operator by its name.

use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "operators")]
    {
        use torch2rust_codegen::{Codegen, Model, Selection};
        let folder = std::path::PathBuf::from(std::env::var("OUT_DIR")?);
        let model = Model::load()?;
        let codegen = Codegen::new(&model, &Selection::stage1())?;
        std::fs::write(folder.join("boxed.rs"), codegen.boxed()?)?;
    }
    Ok(())
}
