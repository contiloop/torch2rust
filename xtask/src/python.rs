// SPDX-License-Identifier: BSD-3-Clause

//! Builds the Python package into `target/python`, where `PYTHONPATH` finds it. Nothing is installed.

use crate::util::{files_under, root, run as sh};
use std::path::{Path, PathBuf};

/// The folder for `PYTHONPATH`.
pub fn folder() -> PathBuf {
    root().join("target/python")
}

/// Options: `--debug` builds with the profile of the tests, which takes less time but gives slow
/// operators, and `--cuda` adds the experiment for GPUs of NVIDIA.
pub fn run(options: &[&str]) -> Result<(), String> {
    let mut args = vec!["build", "-p", "torch2rust-python"];
    let is_debug = options.contains(&"--debug");
    if !is_debug {
        args.push("--release");
    }
    if options.contains(&"--cuda") {
        args.extend(["--features", "cuda"]);
    }
    if let Some(unknown) = options.iter().find(|option| !["--debug", "--cuda"].contains(option)) {
        return Err(format!("unknown option {unknown}"));
    }
    sh("cargo", &args)?;
    let extension = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let profile = if is_debug { "debug" } else { "release" };
    let library = root().join(format!("target/{profile}/lib_C.{extension}"));
    let package = folder().join("torch2rust");
    if package.exists() {
        std::fs::remove_dir_all(&package).map_err(|e| format!("{}: {e}", package.display()))?;
    }
    let source = root().join("python/torch2rust");
    for extension in ["py", "pyi", "typed"] {
        for file in files_under(&source, extension) {
            let relative = file.strip_prefix(&source).expect("the file is in the folder");
            copy(&file, &package.join(relative))?;
        }
    }
    copy(&library, &package.join("_C.abi3.so"))?;
    println!("the package is in {}", folder().display());
    Ok(())
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    let error = |e: std::io::Error| format!("cannot copy {}: {e}", from.display());
    std::fs::create_dir_all(to.parent().expect("it is in a folder")).map_err(error)?;
    std::fs::copy(from, to).map_err(error)?;
    Ok(())
}
