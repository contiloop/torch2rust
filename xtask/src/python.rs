// SPDX-License-Identifier: BSD-3-Clause

//! Builds the Python package into `target/python`, where `PYTHONPATH` finds it. Nothing is installed.

use crate::util::{files_under, root, run as sh};
use std::path::{Path, PathBuf};
use std::process::Command;

fn target() -> PathBuf {
    let dir = std::env::var_os("CARGO_TARGET_DIR").filter(|d| !d.is_empty());
    root().join(dir.unwrap_or_else(|| "target".into()))
}

/// The folder for `PYTHONPATH`. The package for the tests is slower, so it has a folder of its own.
pub fn folder(is_debug: bool) -> PathBuf {
    target().join(if is_debug { "python-debug" } else { "python" })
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
    let library = target().join(format!("{profile}/lib_C.{extension}"));
    let package = folder(is_debug).join("torch2rust");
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
    println!("the package is in {}", folder(is_debug).display());
    Ok(())
}

/// Runs a program with the Python of the development environment, which finds the package.
pub fn command(is_debug: bool, arguments: &[&str]) -> Command {
    let mut command = Command::new(root().join(".venv/bin/python"));
    command.args(arguments).current_dir(root());
    command.env("PYTHONPATH", folder(is_debug)).env("PYTHONDONTWRITEBYTECODE", "1");
    command
}

/// Runs a script of `python/tools` on the package for the tests.
pub fn tool(name: &str, option: &str) -> Result<(), String> {
    let status = command(true, &[&format!("python/tools/{name}"), option]).status();
    match status.map_err(|e| format!("cannot start Python: {e}"))? {
        status if status.success() => Ok(()),
        status => Err(format!("{name} failed ({status})")),
    }
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    let error = |e: std::io::Error| format!("cannot copy {}: {e}", from.display());
    std::fs::create_dir_all(to.parent().expect("it is in a folder")).map_err(error)?;
    std::fs::copy(from, to).map_err(error)?;
    Ok(())
}
