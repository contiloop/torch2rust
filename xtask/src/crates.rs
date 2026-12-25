// SPDX-License-Identifier: BSD-3-Clause

//! Makes the packages for crates.io, puts them into `target/dist` and tries them as somebody else would use them: the
//! example `mnist_mlp` is compiled and trained in a folder outside of the repository, with the packages
//! instead of the crates here. Nothing is uploaded.

use crate::util::{DIST, capture, root, run as sh, write};
use std::path::{Path, PathBuf};
use std::process::Command;

/// What crates.io accepts, in bytes.
const LARGEST: u64 = 10 * 1024 * 1024;

/// An epoch of the example reaches about 92 %, and guessing 10 %.
const ACCURACY: f64 = 90.0;

pub fn run() -> Result<(), String> {
    let folder = root().join("target/package");
    if folder.exists() {
        std::fs::remove_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    }
    let packages = published()?;
    forget_old_copies(&packages)?;
    let mut package = vec!["package", "--locked"];
    for (name, _) in &packages {
        package.extend(["--package", name]);
    }
    // This compiles each package as well.
    let result = sh("cargo", &package);
    forget_old_copies(&packages)?;
    result?;
    for package in &packages {
        check(&folder, package)?;
    }
    let dist = root().join(DIST);
    std::fs::create_dir_all(&dist).map_err(|e| format!("{DIST}: {e}"))?;
    for (name, version) in &packages {
        let file = format!("{name}-{version}.crate");
        std::fs::copy(folder.join(&file), dist.join(&file)).map_err(|e| format!("{file}: {e}"))?;
    }
    let trial = std::env::temp_dir().join(format!("torch2rust-crates-{}", std::process::id()));
    let result = train(&trial, &folder, &packages);
    let _ = std::fs::remove_dir_all(&trial);
    result
}

/// The crates for crates.io, with their versions.
fn published() -> Result<Vec<(String, String)>, String> {
    let metadata = capture("cargo", &["metadata", "--format-version", "1", "--no-deps"])?;
    let metadata: serde_json::Value =
        serde_json::from_str(&metadata).map_err(|e| format!("cargo metadata: {e}"))?;
    let packages = metadata["packages"].as_array().into_iter().flatten();
    // `publish = false` is an empty list there.
    let packages = packages.filter(|package| package["publish"].is_null());
    let text = |value: &serde_json::Value| value.as_str().unwrap_or_default().to_owned();
    Ok(packages.map(|package| (text(&package["name"]), text(&package["version"]))).collect())
}

/// While cargo compiles a package, it takes the others from a registry in `target/package`. It keeps what it has
/// unpacked from there next to the crates of crates.io, and would take that again after a change, because the
/// version is the same.
fn forget_old_copies(packages: &[(String, String)]) -> Result<(), String> {
    let home = std::env::var_os("CARGO_HOME").map(PathBuf::from);
    let home =
        home.or_else(|| Some(std::env::home_dir()?.join(".cargo"))).ok_or("no home folder")?;
    let Ok(registries) = std::fs::read_dir(home.join("registry/src")) else { return Ok(()) };
    for registry in registries.flatten().filter(|entry| {
        // A registry in a folder has no address, and so its name begins with the hash.
        entry.file_name().to_string_lossy().starts_with('-')
    }) {
        for (name, version) in packages {
            let copy = registry.path().join(format!("{name}-{version}"));
            if copy.exists() {
                std::fs::remove_dir_all(&copy).map_err(|e| format!("{}: {e}", copy.display()))?;
            }
        }
        // Fails if something else is there, which stays.
        let _ = std::fs::remove_dir(registry.path());
    }
    Ok(())
}

fn check(folder: &Path, (name, version): &(String, String)) -> Result<(), String> {
    let name = format!("{name}-{version}");
    let package = folder.join(format!("{name}.crate"));
    let path = package.to_string_lossy();
    let size = std::fs::metadata(&package).map_err(|e| format!("{path}: {e}"))?.len();
    let files = capture("tar", &["-tzf", &path])?;
    let files: Vec<&str> =
        files.lines().filter_map(|file| file.strip_prefix(&format!("{name}/"))).collect();
    println!("{name}: {} files, {:.0} kB", files.len(), size as f64 / 1e3);
    if size > LARGEST {
        return Err(format!("{name} is too large for crates.io"));
    }
    for needed in ["LICENSE", "NOTICE", "README.md", "src/lib.rs"] {
        if !files.contains(&needed) {
            return Err(format!("{name} has no {needed}"));
        }
    }
    match files.iter().find(|file| file.starts_with("tests/") || file.starts_with("benches/")) {
        Some(file) => Err(format!("{name} has {file}, which works only in the repository")),
        None => Ok(()),
    }
}

/// Compiles and runs the example in the folder, which does not exist yet.
fn train(trial: &Path, folder: &Path, packages: &[(String, String)]) -> Result<(), String> {
    let error = |e: std::io::Error| format!("{}: {e}", trial.display());
    std::fs::create_dir_all(trial.join("src")).map_err(error)?;
    let example = root().join("examples/rust/mnist_mlp/src");
    for entry in std::fs::read_dir(&example).map_err(error)?.flatten() {
        std::fs::copy(entry.path(), trial.join("src").join(entry.file_name())).map_err(error)?;
    }
    let mut manifest =
        "[package]\nname = \"trial\"\nedition = \"2024\"\n\n[dependencies]\n".to_owned();
    let mut patches = "\n[patch.crates-io]\n".to_owned();
    for (name, version) in packages {
        let package = folder.join(format!("{name}-{version}.crate"));
        sh("tar", &["-xzf", &package.to_string_lossy(), "-C", &trial.to_string_lossy()])?;
        if name == "torch2rust" {
            manifest += &format!("torch2rust = \"{version}\"\n");
        }
        patches += &format!("{name} = {{ path = \"{name}-{version}\" }}\n");
    }
    write(&trial.join("Cargo.toml"), &(manifest + &patches))?;

    let data: PathBuf = root().join("data/mnist");
    let output = Command::new("cargo")
        .args(["run", "--release", "--", "--epochs", "1", "--data"])
        .arg(data)
        .current_dir(trial)
        .env_remove("CARGO_TARGET_DIR")
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("cannot start `cargo`: {e}"))?;
    let text = String::from_utf8_lossy(&output.stdout);
    print!("{text}");
    match accuracy(&text) {
        Some(accuracy) if output.status.success() && accuracy > ACCURACY => Ok(()),
        _ => Err(format!("the example did not learn with the packages ({})", output.status)),
    }
}

/// The last accuracy that the example has printed, in percent.
fn accuracy(output: &str) -> Option<f64> {
    output.lines().last()?.split_once("accuracy ")?.1.trim_end_matches(" %").parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_accuracy_is_read_from_the_last_line() {
        let output = "epoch 1: loss 0.35, accuracy 91.20 %\nepoch 2: loss 0.18, accuracy 95.37 %\n";
        assert_eq!(accuracy(output), Some(95.37));
        assert_eq!(accuracy(""), None);
    }
}
