// SPDX-License-Identifier: BSD-3-Clause

//! Builds the libraries of the C interface and puts them with the header into `target/capi`, a folder that
//! can be moved: `include/torch2rust.h`, and the dynamic and the static library in `lib/`.

use crate::util::{root, run as sh};
use std::path::Path;

const FOLDER: &str = "target/capi";
const HEADER: &str = "crates/torch2rust-capi/include/torch2rust.h";

/// `--cuda` compiles the experiment with GPUs of NVIDIA in, for which a dependency downloads LLVM.
pub fn run(arguments: &[&str]) -> Result<(), String> {
    if let Some(unknown) = arguments.iter().find(|argument| **argument != "--cuda") {
        return Err(format!("unknown option `{unknown}`; only `--cuda` exists"));
    }
    // Without the library for Rust, which the crate also has for its tests, the linker sees the whole program
    // at once. That makes the static library five times smaller.
    let mut build = vec!["rustc", "--release", "--package", "torch2rust-capi", "--lib"];
    build.extend(["--crate-type", "cdylib,staticlib"]);
    if arguments.contains(&"--cuda") {
        build.extend(["--features", "cuda"]);
    }
    sh("cargo", &build)?;

    let folder = root().join(FOLDER);
    let error = |error: std::io::Error| format!("{FOLDER}: {error}");
    if folder.exists() {
        std::fs::remove_dir_all(&folder).map_err(error)?;
    }
    for name in ["include", "lib"] {
        std::fs::create_dir_all(folder.join(name)).map_err(error)?;
    }
    let copy = |from: &Path, to: &str| {
        let to = folder.join(to);
        let size = std::fs::copy(from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
        println!("{} ({:.1} MB)", to.display(), size as f64 / 1e6);
        Ok::<_, String>(())
    };
    copy(&root().join(HEADER), "include/torch2rust.h")?;
    let release = root().join("target/release");
    for name in libraries() {
        copy(&release.join(&name), &format!("lib/{name}"))?;
    }
    println!("the first page of the header says how to compile a program with them");
    Ok(())
}

/// The dynamic and the static library.
fn libraries() -> [String; 2] {
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    [format!("{DLL_PREFIX}torch2rust_c{DLL_SUFFIX}"), "libtorch2rust_c.a".to_owned()]
}
