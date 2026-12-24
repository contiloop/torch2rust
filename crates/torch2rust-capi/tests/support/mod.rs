// SPDX-License-Identifier: BSD-3-Clause

//! What the tests need to compile and run C.
#![allow(dead_code, reason = "not every test uses everything")]

pub mod program;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub const CRATE: &str = env!("CARGO_MANIFEST_DIR");

/// The options with which everything in C is compiled.
pub const WARNINGS: &[&str] = &["-Wall", "-Wextra", "-Wpedantic", "-Werror"];

/// A folder for the files of one test, which is deleted with this value.
pub struct Folder(PathBuf);

impl Folder {
    pub fn new(name: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("torch2rust-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn include() -> String {
    format!("-I{CRATE}/include")
}

/// Runs a command and returns what it printed. Panics if it fails.
#[track_caller]
pub fn run(command: &mut Command) -> Output {
    let output = command.output().unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(
        output.status.success(),
        "{command:?} failed ({}):\n{}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

/// The folder with the libraries that Cargo has built for this test.
pub fn libraries() -> PathBuf {
    let program = std::env::current_exe().unwrap();
    let folder = program.parent().unwrap().to_owned();
    let library = folder.join(dynamic_library());
    assert!(library.exists(), "there is no {}", library.display());
    folder
}

pub fn dynamic_library() -> String {
    format!("{}torch2rust_c{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX)
}

pub fn source(name: &str) -> PathBuf {
    Path::new(CRATE).join("tests/programs").join(name)
}
