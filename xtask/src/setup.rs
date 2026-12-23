// SPDX-License-Identifier: BSD-3-Clause

//! Installs everything the project needs inside the project folder.

use crate::util::{capture, read, root, run as sh};
use crate::{portmap, upstream};
use std::time::Duration;

const CARGO_DENY: &str = "0.22.3";

pub fn run() -> Result<(), String> {
    check_rust()?;
    sh("uv", &["sync", "--locked"])?;
    fetch_source()?;
    portmap::check_list()?;
    let tools = root().join(".cache/tools");
    if !tools.join("bin/cargo-deny").exists() {
        let tools = tools.to_string_lossy();
        sh(
            "cargo",
            &["install", "--locked", "--root", &tools, "cargo-deny", "--version", CARGO_DENY],
        )?;
    }
    println!("setup is complete");
    Ok(())
}

fn check_rust() -> Result<(), String> {
    let text = read(&root().join("rust-toolchain.toml"))?;
    let pinned = text
        .lines()
        .find_map(|line| line.strip_prefix("channel = "))
        .map(|value| value.trim_matches('"'))
        .ok_or("rust-toolchain.toml names no channel")?;
    let installed = capture("rustc", &["--version"])?;
    if installed.split_whitespace().nth(1) == Some(pinned) {
        return Ok(());
    }
    Err(format!(
        "torch2rust is built with Rust {pinned}, but this machine has {}. \
         With rustup, run `rustup toolchain install {pinned}`; otherwise install that version yourself.",
        installed.trim()
    ))
}

fn fetch_source() -> Result<(), String> {
    let dir = upstream::source_dir();
    let path = dir.to_string_lossy().into_owned();
    if !dir.exists() {
        let args = ["clone", "--quiet", "--depth", "1", "--branch", upstream::TAG];
        let filter = ["--filter=blob:none", "--sparse", "-c", "advice.detachedHead=false"];
        retry(|| {
            let result = sh("git", &[&args[..], &filter[..], &[upstream::URL, &path]].concat());
            if result.is_err() && dir.exists() {
                // Half a clone would be taken for a whole one the next time.
                std::fs::remove_dir_all(&dir).map_err(|e| format!("cannot remove {path}: {e}"))?;
            }
            result
        })?;
    }
    let commit = capture("git", &["-C", &path, "rev-parse", "HEAD"])?;
    if commit.trim() != upstream::COMMIT {
        return Err(format!("{path} is at {} instead of {}", commit.trim(), upstream::COMMIT));
    }
    // This downloads the files, because the clone has left them out.
    retry(|| sh("git", &[&["-C", &path, "sparse-checkout", "set"], upstream::CHECKOUT].concat()))
}

/// Repeats a download, because GitHub turns some requests away when it is busy (HTTP 429).
fn retry(mut download: impl FnMut() -> Result<(), String>) -> Result<(), String> {
    for seconds in [10, 30, 90] {
        match download() {
            Ok(()) => return Ok(()),
            Err(error) => eprintln!("{error}; trying again in {seconds} s"),
        }
        std::thread::sleep(Duration::from_secs(seconds));
    }
    download()
}
