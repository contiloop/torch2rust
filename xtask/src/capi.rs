// SPDX-License-Identifier: BSD-3-Clause

//! Builds the libraries of the C interface into `target/capi`, a folder that can be moved: the header in
//! `include`, the dynamic and the static library in `lib`, an example, the licences and a README. An archive
//! of it is what programs in C get from a release.

use crate::util::{read, root, run as sh};
use crate::version;
use std::path::Path;

const FOLDER: &str = "target/capi";
const DIST: &str = "target/dist";

/// Everything but the libraries, and where it goes.
const FILES: [(&str, &str); 6] = [
    ("crates/torch2rust-capi/include/torch2rust.h", "include/torch2rust.h"),
    ("crates/torch2rust-capi/README.md", "README.md"),
    ("examples/c/mnist_mlp.c", "example/mnist_mlp.c"),
    ("LICENSE", "LICENSE"),
    ("NOTICE", "NOTICE"),
    ("THIRD_PARTY_LICENSES", "THIRD_PARTY_LICENSES"),
];

/// `--cuda` compiles the experiment with GPUs of NVIDIA in, for which a dependency downloads LLVM.
/// `--archive` also makes the file for a release.
pub fn run(arguments: &[&str]) -> Result<(), String> {
    if let Some(unknown) = arguments.iter().find(|name| !["--cuda", "--archive"].contains(name)) {
        return Err(format!("unknown option `{unknown}`"));
    }
    // Without the library for Rust, which the crate also has for its tests, the linker sees the whole program
    // at once. That makes the static library five times smaller.
    let mut build = vec!["rustc", "--release", "--package", "torch2rust-capi", "--lib"];
    build.extend(["--crate-type", "cdylib,staticlib"]);
    // The names of functions inside of the dynamic library are a quarter of it.
    build.extend(["--config", "profile.release.strip = \"symbols\""]);
    if arguments.contains(&"--cuda") {
        build.extend(["--features", "cuda"]);
    }
    sh("cargo", &build)?;

    let folder = root().join(FOLDER);
    if folder.exists() {
        std::fs::remove_dir_all(&folder).map_err(|error| format!("{FOLDER}: {error}"))?;
    }
    let files = FILES.map(|(from, to)| (from.to_owned(), to.to_owned()));
    let libraries =
        libraries().map(|name| (format!("target/release/{name}"), format!("lib/{name}")));
    for (from, to) in files.iter().chain(&libraries) {
        copy(&root().join(from), &folder.join(to))?;
    }
    println!("{FOLDER}/README.md says how to compile a program with it");
    if arguments.contains(&"--archive") { archive(&folder) } else { Ok(()) }
}

/// The dynamic and the static library.
fn libraries() -> [String; 2] {
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    [format!("{DLL_PREFIX}torch2rust_c{DLL_SUFFIX}"), "libtorch2rust_c.a".to_owned()]
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    let error = |error: std::io::Error| format!("{}: {error}", from.display());
    std::fs::create_dir_all(to.parent().expect("it is in a folder")).map_err(error)?;
    let size = std::fs::copy(from, to).map_err(error)?;
    println!("{} ({:.1} MB)", to.display(), size as f64 / 1e6);
    Ok(())
}

/// Writes `torch2rust-c-<version>-<system>.tar.gz` with one folder of the same name.
fn archive(folder: &Path) -> Result<(), String> {
    let version = version::defined(&read(&root().join("Cargo.toml"))?)?.to_owned();
    let (system, processor) = (std::env::consts::OS, std::env::consts::ARCH);
    let name = format!("torch2rust-c-{version}-{system}-{processor}");
    let dist = root().join(DIST);
    std::fs::create_dir_all(&dist).map_err(|error| format!("{DIST}: {error}"))?;
    // The folder gets the name of the archive for a moment.
    let named = folder.with_file_name(&name);
    std::fs::rename(folder, &named).map_err(|error| format!("{FOLDER}: {error}"))?;
    let file = dist.join(format!("{name}.tar.gz"));
    let parent = named.parent().expect("it is in a folder");
    // Without the name of the user who builds it, and what macOS remembers about files.
    let owner = if cfg!(target_os = "macos") {
        ["--uid=0", "--gid=0", "--uname=", "--gname=", "--no-mac-metadata"].as_slice()
    } else {
        ["--owner=0", "--group=0", "--numeric-owner"].as_slice()
    };
    let (file, parent) = (file.to_string_lossy(), parent.to_string_lossy());
    let result = sh("tar", &[&["-czf", &file, "-C", &parent], owner, &[&name]].concat());
    std::fs::rename(&named, folder).map_err(|error| format!("{FOLDER}: {error}"))?;
    result?;
    println!("{file}");
    Ok(())
}
