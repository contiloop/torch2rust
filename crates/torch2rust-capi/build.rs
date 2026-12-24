// SPDX-License-Identifier: BSD-3-Clause

//! Generates the operators and gives the dynamic library a name that does not depend on its folder.

use std::error::Error;
use std::path::PathBuf;
use torch2rust_codegen::{Codegen, Model, Selection, c};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src");
    let folder = PathBuf::from(std::env::var("OUT_DIR")?);
    let model = Model::load()?;
    let codegen = Codegen::new(&model, &Selection::stage1())?;
    std::fs::write(folder.join("operators.rs"), codegen.c_functions(false)?)?;
    std::fs::write(folder.join("operators_with_names.rs"), codegen.c_functions(true)?)?;
    // Only the tests include these.
    let (calls_in_c, calls_in_rust) = codegen.c_calls()?;
    std::fs::write(folder.join("calls.c"), calls_in_c)?;
    std::fs::write(folder.join("calls.rs"), calls_in_rust)?;
    let sources = c::interface("src".as_ref(), &codegen)?;
    std::fs::write(folder.join("layouts.rs"), c::calls::write_layouts(&sources))?;

    // Without these, a program would look for the library where it was compiled.
    match std::env::var("CARGO_CFG_TARGET_OS")?.as_str() {
        "macos" => {
            println!("cargo::rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libtorch2rust_c.dylib")
        }
        "linux" => {
            println!("cargo::rustc-cdylib-link-arg=-Wl,-soname,libtorch2rust_c.so");
            // The linker marks where the lists of the crate `linkme` begin and end, and would export the marks.
            println!("cargo::rustc-cdylib-link-arg=-Wl,-z,start-stop-visibility=hidden");
        }
        _ => {}
    }
    Ok(())
}
