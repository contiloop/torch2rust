// SPDX-License-Identifier: BSD-3-Clause

//! Builds and runs `tests/linking`, which shows that no linker removes the registration of the
//! backends. It compiles everything again with other options, which takes a few minutes, so `verify`
//! leaves it to a job of its own.

use crate::util::root;
use std::path::Path;
use std::process::Command;

pub fn run() -> Result<(), String> {
    let folder = root().join("tests/linking");
    let target = root().join("target/linking");
    // The versions of the workspace, instead of the newest ones.
    let lock = folder.join("Cargo.lock");
    std::fs::copy(root().join("Cargo.lock"), &lock).map_err(|e| format!("Cargo.lock: {e}"))?;
    let result = build(&folder, &target).and_then(|()| execute(&target.join("release/program")));
    std::fs::remove_file(&lock).map_err(|e| format!("Cargo.lock: {e}"))?;
    if target.exists() {
        std::fs::remove_dir_all(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    }
    result
}

fn build(folder: &Path, target: &Path) -> Result<(), String> {
    let mut command = Command::new("cargo");
    command.args(["build", "--release"]).current_dir(folder).env("CARGO_TARGET_DIR", target);
    check(command, "the build")
}

fn execute(program: &Path) -> Result<(), String> {
    check(Command::new(program), "the program")
}

fn check(mut command: Command, name: &str) -> Result<(), String> {
    let status = command.status().map_err(|e| format!("cannot start {name}: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("{name} failed ({status})")) }
}
