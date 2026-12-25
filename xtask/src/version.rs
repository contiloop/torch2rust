// SPDX-License-Identifier: BSD-3-Clause

//! The version of everything that is released. `[workspace.package]` in `Cargo.toml` defines it. For
//! crates.io, `[workspace.dependencies]` has to repeat it, so this command writes both, and a check compares
//! them.

use crate::util::{read, root, run as sh, write};

const CHANGES: &str = "CHANGELOG.md";

/// Prints the version, or changes it everywhere.
pub fn run(arguments: &[&str]) -> Result<(), String> {
    let path = root().join("Cargo.toml");
    let manifest = read(&path)?;
    match arguments {
        [] => println!("{}", defined(&manifest)?),
        [new] if is_version(new) => {
            write(&path, &replace(&manifest, new)?)?;
            // Writes the versions of the members into Cargo.lock and leaves the others alone.
            sh("cargo", &["update", "--workspace"])?;
            println!("the version is {new}; describe it in {CHANGES}");
        }
        _ => return Err("expected nothing or a version such as 0.2.0".to_owned()),
    }
    Ok(())
}

/// Fails when a crate would ask for another version of its siblings, or when the changes are not described.
pub fn check() -> Result<(), String> {
    let manifest = read(&root().join("Cargo.toml"))?;
    let version = defined(&manifest)?;
    if replace(&manifest, version)? != manifest {
        return Err(format!(
            "[workspace.dependencies] has another version; run `cargo xtask version {version}`"
        ));
    }
    let title = format!("## {version}");
    let is_title =
        |line: &str| line.strip_prefix(&title).is_some_and(|rest| !rest.starts_with('.'));
    if !read(&root().join(CHANGES))?.lines().any(is_title) {
        return Err(format!("{CHANGES} has no section `{title}`"));
    }
    println!("the version is {version} everywhere");
    Ok(())
}

/// The version in the text of `Cargo.toml`.
pub fn defined(manifest: &str) -> Result<&str, String> {
    let package = manifest.split_once("[workspace.package]").map(|(_, rest)| rest);
    let line =
        package.and_then(|rest| rest.lines().find_map(|line| line.strip_prefix("version = ")));
    line.map(|value| value.trim_matches('"')).ok_or("Cargo.toml defines no version".to_owned())
}

/// Puts the version into the definition and into the dependencies on crates of this repository.
fn replace(manifest: &str, new: &str) -> Result<String, String> {
    let definition = format!("version = \"{}\"", defined(manifest)?);
    let mut lines = Vec::new();
    for line in manifest.lines() {
        let is_sibling = line.starts_with("torch2rust") && line.contains("path = \"crates/");
        lines.push(match line.split_once("version = \"") {
            _ if line == definition => format!("version = \"{new}\""),
            Some((start, rest)) if is_sibling => {
                let (_, end) =
                    rest.split_once('"').ok_or_else(|| format!("cannot read `{line}`"))?;
                format!("{start}version = \"{new}\"{end}")
            }
            _ => line.to_owned(),
        });
    }
    Ok(lines.join("\n") + "\n")
}

/// Three numbers, and maybe something like `-rc.1`.
fn is_version(text: &str) -> bool {
    let numbers: Vec<&str> = text.split('-').next().unwrap_or_default().split('.').collect();
    numbers.len() == 3 && numbers.iter().all(|number| number.parse::<u32>().is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = "\
[workspace.package]
version = \"0.1.0\"
edition = \"2024\"

[workspace.dependencies]
torch2rust-c10 = { path = \"crates/torch2rust-c10\", version = \"0.1.0\" }
torch2rust-parity = { path = \"crates/torch2rust-parity\" }
half = \"0.1.0\"
other = { version = \"0.1.0\", features = [\"a\"] }
";

    #[test]
    fn a_new_version_reaches_the_crates_of_the_repository_only() {
        let new = replace(MANIFEST, "0.2.0-rc.1").unwrap();
        assert_eq!(defined(&new), Ok("0.2.0-rc.1"));
        assert_eq!(new.matches("0.2.0-rc.1").count(), 2);
        assert!(new.contains("half = \"0.1.0\"\nother = { version = \"0.1.0\""));
        assert_eq!(replace(&new, "0.1.0").unwrap(), MANIFEST);
    }

    #[test]
    fn a_version_has_three_numbers() {
        assert!(is_version("0.1.0") && is_version("1.20.3-rc.1"));
        assert!(!is_version("0.1") && !is_version("v0.1.0") && !is_version("--check"));
    }
}
