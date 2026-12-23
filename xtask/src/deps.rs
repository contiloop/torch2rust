// SPDX-License-Identifier: BSD-3-Clause

//! Checks the direction of dependencies: the core crates know no outside tool.

use crate::util::{capture, files_under, read, root};

const CORE: &[&str] = &["c10", "aten", "autograd", "nn", "optim"];
/// Tools the core may use while compiling.
const BUILD: &[&str] = &["torch2rust-codegen", "torch2rust-macros"];
/// Small data-structure crates without access to files, devices or the operating system's services.
const ALLOWED: &[&str] = &["bitflags", "half", "parking_lot", "smallvec"];
const FORBIDDEN_PATHS: &[&str] = &["std::fs", "std::net", "std::process", "std::env"];

pub fn run() -> Result<(), String> {
    let metadata = capture("cargo", &["metadata", "--format-version", "1", "--no-deps"])?;
    let metadata: serde_json::Value =
        serde_json::from_str(&metadata).map_err(|e| format!("cargo metadata: {e}"))?;
    let mut problems = Vec::new();
    let mut seen = 0;
    for package in metadata["packages"].as_array().into_iter().flatten() {
        let name = package["name"].as_str().unwrap_or_default();
        if !is_core(name) {
            continue;
        }
        seen += 1;
        for dependency in package["dependencies"].as_array().into_iter().flatten() {
            if dependency["kind"].as_str() == Some("dev") {
                continue;
            }
            let target = dependency["name"].as_str().unwrap_or_default();
            if !(is_core(target) || BUILD.contains(&target) || ALLOWED.contains(&target)) {
                problems.push(format!("{name} depends on {target}"));
            }
        }
        let source = root().join("crates").join(name).join("src");
        for file in files_under(&source, "rs") {
            let text = read(&file)?;
            for path in FORBIDDEN_PATHS.iter().filter(|path| text.contains(*path)) {
                problems.push(format!("{} uses {path}", file.display()));
            }
        }
    }
    if seen != CORE.len() {
        problems.push(format!("found {seen} core crates instead of {}", CORE.len()));
    }
    if problems.is_empty() {
        println!("core crates depend on no outside tool");
        Ok(())
    } else {
        Err(problems.join("\n       "))
    }
}

fn is_core(name: &str) -> bool {
    name.strip_prefix("torch2rust-").is_some_and(|short| CORE.contains(&short))
}
