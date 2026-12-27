// SPDX-License-Identifier: BSD-3-Clause

//! Runs every check and reports each result. A check that cannot run here is reported as skipped.

use crate::util::{root, run as sh};
use crate::{deps, header, licences, names, notices, portmap, python, speed, test, version};

type Check<'a> = Box<dyn FnOnce() -> Result<(), String> + 'a>;

pub fn run(args: &[&str]) -> Result<(), String> {
    let part = match args {
        [] => None,
        [part @ ("checks" | "rust" | "python")] => Some(*part),
        _ => return Err("expected verify [checks|rust|python]".to_owned()),
    };
    let mut checks: Vec<(&str, Check)> = Vec::new();
    if part.is_none() || part == Some("checks") {
        checks.push(("format", Box::new(|| sh("cargo", &["fmt", "--all", "--check"]))));
        checks.push((
            "lints",
            Box::new(|| {
                sh("cargo", &["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"])
            }),
        ));
    }
    if part != Some("checks") {
        checks.push(("tests against PyTorch", Box::new(move || test::run(part))));
    }
    if part.is_none() || part == Some("python") {
        checks.push(("name coverage", Box::new(|| names::run(&["--check"]))));
        checks.push(("type hints of Python", Box::new(|| python::tool("stubs.py", "--check"))));
    }
    if part.is_none() || part == Some("checks") {
        let other: Vec<(&str, Check)> = vec![
            ("public names", Box::new(|| sh(".venv/bin/python", &["tests/public_names.py"]))),
            ("inventory", Box::new(|| names::inventory(&["--check"]))),
            (
                "coverage tests",
                Box::new(|| sh(".venv/bin/python", &["-m", "pytest", "-q", "port/test_names.py"])),
            ),
            (
                "PyTorch reference and runner tests",
                Box::new(|| {
                    sh(
                        ".venv/bin/python",
                        &[
                            "-m",
                            "pytest",
                            "-q",
                            "-rs",
                            "tests/parity",
                            "tests/nvidia",
                            "xtask/test_parallel.py",
                        ],
                    )
                }),
            ),
            ("port map", Box::new(|| portmap::run(true))),
            ("header for C", Box::new(|| header::run(true))),
            ("dependency direction", Box::new(deps::run)),
            ("version", Box::new(version::check)),
            ("speed in the README", Box::new(|| speed::run(true))),
            ("licence files", Box::new(licence_files)),
            ("notices of others", Box::new(notices::check)),
            ("licences of the dependencies", Box::new(|| licences::run(true))),
            (
                "dependency licences and advisories",
                Box::new(|| sh(".cache/tools/bin/cargo-deny", &["check"])),
            ),
        ];
        checks.extend(other);
    }
    let mut failed = Vec::new();
    for (name, check) in checks {
        println!("\n== {name}");
        if let Err(message) = check() {
            eprintln!("error: {message}");
            failed.push(name);
        }
    }
    if failed.is_empty() {
        println!("\nevery check passed");
        Ok(())
    } else {
        Err(format!("failed: {}", failed.join(", ")))
    }
}

/// Every crate and the wheel carry the licence and the notices of PyTorch, because each is packaged on its
/// own. They are links to the files at the top, which a system without links would turn into something else.
fn licence_files() -> Result<(), String> {
    let crates = std::fs::read_dir(root().join("crates")).map_err(|e| e.to_string())?;
    let dirs = crates.flatten().map(|entry| entry.path()).filter(|path| path.is_dir());
    let dirs: Vec<_> = dirs.chain([root().join("python")]).collect();
    for name in ["LICENSE", "NOTICE"] {
        let original = std::fs::read(root().join(name)).map_err(|e| format!("{name}: {e}"))?;
        for copy in dirs.iter().map(|dir| dir.join(name)) {
            if std::fs::read(&copy).ok().as_deref() != Some(&original) {
                return Err(format!("{} differs from {name}", copy.display()));
            }
        }
    }
    Ok(())
}
