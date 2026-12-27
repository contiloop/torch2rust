// SPDX-License-Identifier: BSD-3-Clause

//! Runs all tests, several programs at a time.
//!
//! `cargo test` runs one program after the other. The longest of them wait for the GPU or use few
//! threads, so on a machine with many cores others can run meanwhile.

use crate::python;
use crate::util::root;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::Instant;

/// These take longest, so they start first.
const LONGEST: &[&str] = &["torch2rust-gpu", "torch2rust-cpu"];

/// The tests of the Python package, in parts that take about as long as each other. A part with no name of a
/// file has all files that the others leave.
const PYTHON: &[(&str, &[&str])] = &[
    ("python operators", &["test_operators"]),
    ("python gradients", &["test_gradients"]),
    ("python workers", &["test_workers"]),
    ("python training", &["test_examples", "test_nn", "test_nn_module", "test_optim", "test_data"]),
    ("python others", &[]),
];

/// The arguments of pytest for the files of a part.
fn python_files(names: &[&str]) -> Vec<String> {
    let path = |name: &&str| format!("python/tests/{name}.py");
    if !names.is_empty() {
        return names.iter().map(path).collect();
    }
    let others = PYTHON.iter().flat_map(|(_, names)| *names);
    let ignored = others.map(|name| format!("--ignore={}", path(name)));
    std::iter::once("python/tests".to_owned()).chain(ignored).collect()
}

/// How many cores a program needs to be worth running next to others.
const CORES_PER_PROGRAM: usize = 4;

struct Program {
    /// Such as `torch2rust-cpu ops`, or `documentation`.
    name: String,
    command: Command,
}

pub fn run(part: Option<&str>) -> Result<(), String> {
    let mut programs = Vec::new();
    if part != Some("python") {
        programs = build()?;
        programs.sort_by_key(|program| {
            LONGEST.iter().position(|name| program.name.starts_with(name)).unwrap_or(LONGEST.len())
        });
        // The examples in the documentation are compiled one by one, which takes long as well.
        let mut examples = Command::new("cargo");
        examples.args(["test", "--no-fail-fast", "--workspace", "--doc"]).current_dir(root());
        // Documentation is one of several concurrent test programs.
        if std::env::var_os("TORCH2RUST_TEST_JOBS").is_some()
            && let Ok(jobs) = std::env::var("CARGO_BUILD_JOBS")
            && let Ok(count) = jobs.parse::<usize>()
        {
            examples.env("CARGO_BUILD_JOBS", count.clamp(1, CORES_PER_PROGRAM).to_string());
        }
        programs.insert(0, Program { name: "documentation".to_owned(), command: examples });
    }
    if part != Some("rust") {
        python::run(&["--debug"])?;
        for (name, files) in PYTHON {
            let pytest = ["-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider"];
            let files = python_files(files);
            let files: Vec<&str> = files.iter().map(String::as_str).collect();
            let command = python::command(true, &[&pytest[..], &files].concat());
            programs.insert(0, Program { name: (*name).to_owned(), command });
        }
    }
    let failed = run_all(programs);
    if failed.is_empty() { Ok(()) } else { Err(format!("tests failed in {}", failed.join(", "))) }
}

fn parallelism(cores: usize, limit: Option<&str>) -> usize {
    let slots = (cores / CORES_PER_PROGRAM).max(1);
    let requested = limit.and_then(|value| value.parse::<usize>().ok()).unwrap_or(slots);
    requested.clamp(1, slots)
}

/// Runs the programs and returns the names of those that fail.
fn run_all(programs: Vec<Program>) -> Vec<String> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let limit = std::env::var("TORCH2RUST_TEST_JOBS").ok();
    let waiting = Mutex::new(VecDeque::from(programs));
    let failed = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..parallelism(cores, limit.as_deref()) {
            scope.spawn(|| {
                loop {
                    let next = waiting.lock().unwrap().pop_front();
                    let Some(program) = next else { return };
                    let name = program.name.clone();
                    if !passes(program) {
                        failed.lock().unwrap().push(name);
                    }
                }
            });
        }
    });
    let mut failed = failed.into_inner().unwrap();
    failed.sort();
    failed
}

/// Runs a program and prints its output in one piece.
fn passes(mut program: Program) -> bool {
    let start = Instant::now();
    let output = program.command.stdin(Stdio::null()).output();
    let seconds = start.elapsed().as_secs_f64();
    let (text, passes) = match output {
        Ok(output) => {
            let text = [&output.stdout[..], &output.stderr[..]].concat();
            (String::from_utf8_lossy(&text).into_owned(), output.status.success())
        }
        Err(error) => (format!("cannot start: {error}\n"), false),
    };
    let result = if passes { "ok" } else { "FAILED" };
    println!("\n-- {} ({result}, {seconds:.1} s)\n{text}", program.name);
    passes
}

/// Compiles the tests and finds their programs.
fn build() -> Result<Vec<Program>, String> {
    let output = Command::new("cargo")
        .args(["test", "--workspace", "--no-run", "--message-format=json-render-diagnostics"])
        .current_dir(root())
        .stderr(Stdio::inherit())
        .output()
        .map_err(|error| format!("cannot start `cargo`: {error}"))?;
    if !output.status.success() {
        return Err("the tests do not compile".to_owned());
    }
    let mut programs = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let message: serde_json::Value =
            serde_json::from_str(line).map_err(|error| format!("cargo wrote {line}: {error}"))?;
        let is_test = message["profile"]["test"].as_bool() == Some(true);
        let (Some(program), true) = (message["executable"].as_str(), is_test) else { continue };
        let manifest = PathBuf::from(message["manifest_path"].as_str().unwrap_or_default());
        // Cargo starts every test in the folder of its package.
        let folder = manifest.parent().unwrap_or(Path::new("."));
        let package = folder.file_name().unwrap_or_default().to_string_lossy();
        let target = message["target"]["name"].as_str().unwrap_or_default();
        let mut command = Command::new(program);
        command.current_dir(folder).env("CARGO_MANIFEST_DIR", folder);
        programs.push(Program { name: format!("{package} {target}"), command });
    }
    if programs.is_empty() {
        return Err("cargo named no program with tests".to_owned());
    }
    Ok(programs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_processes_respect_the_assigned_share_of_a_host() {
        assert_eq!(parallelism(56, Some("4")), 4);
        assert_eq!(parallelism(12, Some("999")), 3);
        assert_eq!(parallelism(12, None), 3);
        assert_eq!(parallelism(12, Some("0")), 1);
        assert_eq!(parallelism(1, None), 1);
    }

    #[test]
    fn every_program_that_fails_is_named() {
        let program =
            |name: &str, command| Program { name: name.to_owned(), command: Command::new(command) };
        let programs = [("a", "true"), ("b", "false"), ("c", "true"), ("d", "/no/such/program")];
        let programs = programs.map(|(name, command)| program(name, command));
        assert_eq!(run_all(programs.into()), ["b", "d"]);
    }
}
