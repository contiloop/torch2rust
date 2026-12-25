// SPDX-License-Identifier: BSD-3-Clause

//! Speed measurements next to the reference PyTorch.
//!
//! `cargo xtask bench` runs every benchmark, `cargo xtask bench mnist f64_512` those whose name
//! contains one of the words. With `--save` the table replaces the last one of the suite in
//! `benches/RESULTS.md`, which has tables for a Mac and for x86-64 Linux, and the rows that the README shows
//! change there as well.
//!
//! A suite is a pair of programs with the same benchmarks: `benches/reference/<suite>.py` for
//! PyTorch and `benches/<suite>.rs` in one of the crates. The suite `python` measures the Python package, so
//! there the same program runs with either module. Both stay open and are asked for one
//! measurement at a time. A round measures every benchmark on one side and then on the other, and
//! the sides take turns in going first, so slow changes of the machine affect both. The first round
//! warms up and is thrown away. The table compares medians.

use crate::util::{capture, read, root, write};
use crate::{python, speed};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write as _};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

/// Measurements of each benchmark on each side.
const ROUNDS: usize = 9;

/// The pause before the other side runs. The threads of OpenMP keep a core busy for 200 ms after
/// their last work, which would slow our side down.
const PAUSE: Duration = Duration::from_millis(300);

pub const RESULTS: &str = "benches/RESULTS.md";
const REFERENCE: &str = "benches/reference";
/// The module that the reference programs share.
const HARNESS: &str = "harness";
/// The suite whose program is in Python on both sides.
const PYTHON: &str = "python";

pub fn run(arguments: &[&str]) -> Result<(), String> {
    let (options, words): (Vec<&str>, Vec<&str>) =
        arguments.iter().partition(|argument| argument.starts_with("--"));
    if let Some(unknown) = options.iter().find(|option| **option != "--save") {
        return Err(format!("unknown option `{unknown}`; only `--save` exists"));
    }
    let mut num_measured = 0;
    for suite in Suite::find_all()? {
        let names = suite.select(&words)?;
        if names.is_empty() {
            continue;
        }
        let rows = suite.compare(&names)?;
        num_measured += rows.len();
        let table = render(&rows);
        println!("\n{}\n\n{table}", suite.name);
        if !options.is_empty() {
            save(&suite.name, &table)?;
        }
    }
    if !options.is_empty() {
        speed::run(false)?;
    }
    if num_measured == 0 {
        return Err(format!("no benchmark matches {words:?}"));
    }
    Ok(())
}

/// Two programs with the same benchmarks.
struct Suite {
    name: String,
    /// `None` when our side is the program of the other one with the Python package.
    ours: Option<PathBuf>,
    reference: PathBuf,
}

impl Suite {
    /// Every suite for which both programs exist. Builds ours.
    fn find_all() -> Result<Vec<Suite>, String> {
        let root = root();
        let python = crate::util::files_under(&root.join(REFERENCE), "py");
        let mut suites = Vec::new();
        for reference in python {
            let name = stem(&reference);
            // The suites of the GPU compare with `mps`.
            if name == HARNESS || (name.starts_with("gpu_") && !cfg!(target_os = "macos")) {
                continue;
            }
            let ours = if name == PYTHON {
                python::run(&[])?;
                None
            } else {
                Some(build(&name, &crate_with_bench(&root, &name)?)?)
            };
            suites.push(Suite { name, ours, reference });
        }
        Ok(suites)
    }

    fn command(&self, side: Side, mode: &str) -> Command {
        let root = root();
        let mut command = match (side, &self.ours) {
            (Side::Ours, Some(ours)) => Command::new(ours),
            (Side::Ours, None) => {
                let mut command = python::command(false, &[]);
                command.arg(&self.reference).env("BENCH_MODULE", "torch2rust");
                command
            }
            (Side::Reference, _) => {
                let mut command = Command::new(root.join(".venv/bin/python"));
                command.arg(&self.reference).env("PYTHONDONTWRITEBYTECODE", "1");
                command
            }
        };
        command.arg(mode).current_dir(root);
        command
    }

    fn list(&self, side: Side) -> Result<Vec<String>, String> {
        let output = self
            .command(side, "list")
            .stderr(Stdio::inherit())
            .output()
            .map_err(|e| format!("cannot start the {side:?} side of {}: {e}", self.name))?;
        if !output.status.success() {
            return Err(format!("the {side:?} side of {} failed ({})", self.name, output.status));
        }
        let names = String::from_utf8(output.stdout).map_err(|e| e.to_string())?;
        Ok(names.lines().map(str::to_owned).collect())
    }

    /// The benchmarks that a word selects. Fails when the two sides do not have the same ones.
    fn select(&self, words: &[&str]) -> Result<Vec<String>, String> {
        let (ours, reference) = (self.list(Side::Ours)?, self.list(Side::Reference)?);
        if ours != reference {
            return Err(format!(
                "the two sides of {} have different benchmarks: {ours:?} and {reference:?}",
                self.name
            ));
        }
        Ok(ours.into_iter().filter(|name| is_selected(&self.name, name, words)).collect())
    }

    fn compare(&self, names: &[String]) -> Result<Vec<Row>, String> {
        let mut ours = Program::start(self, Side::Ours)?;
        let mut reference = Program::start(self, Side::Reference)?;
        let mut times = [vec![Vec::new(); names.len()], vec![Vec::new(); names.len()]];
        for round in 0..=ROUNDS {
            for turn in 0..2 {
                let side = (round + turn) % 2;
                std::thread::sleep(PAUSE);
                for (index, name) in names.iter().enumerate() {
                    let program = if side == 0 { &mut ours } else { &mut reference };
                    let seconds = program.measure(name)?;
                    if round > 0 {
                        times[side][index].push(seconds);
                    }
                }
            }
            eprint!("\r{}: round {round} of {ROUNDS}", self.name);
        }
        eprintln!();
        ours.finish()?;
        reference.finish()?;
        let [ours, reference] = times;
        Ok(names
            .iter()
            .zip(ours.into_iter().zip(reference))
            .map(|(name, (ours, reference))| Row {
                name: name.clone(),
                ours: median(ours),
                reference: median(reference),
            })
            .collect())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Ours,
    Reference,
}

/// A benchmark program that waits for names.
struct Program {
    name: String,
    child: Child,
    questions: ChildStdin,
    answers: BufReader<ChildStdout>,
}

impl Program {
    fn start(suite: &Suite, side: Side) -> Result<Program, String> {
        let name = format!("the {side:?} side of {}", suite.name);
        let mut child = suite
            .command(side, "serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {name}: {e}"))?;
        let questions = child.stdin.take().expect("the input is a pipe");
        let answers = BufReader::new(child.stdout.take().expect("the output is a pipe"));
        Ok(Program { name, child, questions, answers })
    }

    /// The seconds that one call takes.
    fn measure(&mut self, benchmark: &str) -> Result<f64, String> {
        let failed = |why: String| format!("{} failed at {benchmark}: {why}", self.name);
        writeln!(self.questions, "{benchmark}").map_err(|e| failed(e.to_string()))?;
        let mut answer = String::new();
        self.answers.read_line(&mut answer).map_err(|e| failed(e.to_string()))?;
        let seconds: f64 =
            answer.trim().parse().map_err(|_| failed(format!("it answered `{answer}`")))?;
        if seconds > 0.0 { Ok(seconds) } else { Err(failed(format!("it took {seconds} s"))) }
    }

    /// Ends the program by closing its input.
    fn finish(self) -> Result<(), String> {
        let Program { name, mut child, questions, .. } = self;
        drop(questions);
        let status = child.wait().map_err(|e| e.to_string())?;
        if status.success() { Ok(()) } else { Err(format!("{name} failed ({status})")) }
    }
}

struct Row {
    name: String,
    ours: f64,
    reference: f64,
}

fn stem(path: &Path) -> String {
    path.file_stem().expect("a file has a name").to_string_lossy().into_owned()
}

/// The crate that has `benches/<suite>.rs`.
fn crate_with_bench(root: &Path, suite: &str) -> Result<String, String> {
    let crates = std::fs::read_dir(root.join("crates")).map_err(|e| e.to_string())?;
    let mut found: Vec<PathBuf> = crates
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.join(format!("benches/{suite}.rs")).exists())
        .collect();
    match (found.pop(), found.is_empty()) {
        (Some(path), true) => Ok(stem(&path)),
        (None, _) => Err(format!("no crate has `benches/{suite}.rs`, but {REFERENCE} does")),
        _ => Err(format!("several crates have `benches/{suite}.rs`")),
    }
}

/// Builds the program and returns its path.
fn build(suite: &str, package: &str) -> Result<PathBuf, String> {
    let messages = capture(
        "cargo",
        &["bench", "--package", package, "--bench", suite, "--no-run", "--message-format=json"],
    )?;
    messages
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| message["target"]["name"] == suite)
        .find_map(|message| message["executable"].as_str().map(PathBuf::from))
        .ok_or_else(|| format!("cargo built no program for the suite {suite}"))
}

/// Whether one of the words occurs in `suite/name`. Without words, everything is selected.
fn is_selected(suite: &str, name: &str, words: &[&str]) -> bool {
    let name = format!("{suite}/{name}");
    words.is_empty() || words.iter().any(|word| name.contains(word))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 { values[middle] } else { (values[middle - 1] + values[middle]) / 2.0 }
}

/// A duration with three digits.
fn format_seconds(seconds: f64) -> String {
    let (value, unit) = match seconds {
        s if s < 1e-6 => (s * 1e9, "ns"),
        s if s < 1e-3 => (s * 1e6, "µs"),
        s if s < 1.0 => (s * 1e3, "ms"),
        s => (s, "s"),
    };
    let digits = if value < 10.0 {
        2
    } else if value < 100.0 {
        1
    } else {
        0
    };
    format!("{value:.digits$} {unit}")
}

/// The results as a table that reads well as text and as Markdown.
fn render(rows: &[Row]) -> String {
    let mut lines =
        vec![["benchmark", "torch2rust", "PyTorch", "PyTorch / torch2rust"].map(String::from)];
    lines.extend(rows.iter().map(|row| {
        let ratio = format!("{:.2}", row.reference / row.ours);
        [row.name.clone(), format_seconds(row.ours), format_seconds(row.reference), ratio]
    }));
    let widths: [usize; 4] = std::array::from_fn(|column| {
        lines.iter().map(|line| line[column].chars().count()).max().unwrap_or(0)
    });
    let mut table = String::new();
    for (index, line) in lines.iter().enumerate() {
        let [name, ours, reference, ratio] = line;
        let [w0, w1, w2, w3] = widths;
        let _ = writeln!(table, "| {name:<w0$} | {ours:>w1$} | {reference:>w2$} | {ratio:>w3$} |");
        if index == 0 {
            let dashes = |width: usize| "-".repeat(width - 1);
            let _ = writeln!(
                table,
                "| {}- | {}: | {}: | {}: |",
                dashes(w0),
                dashes(w1),
                dashes(w2),
                dashes(w3)
            );
        }
    }
    table
}

/// Replaces the part of the results file that belongs to the suite.
fn save(suite: &str, table: &str) -> Result<(), String> {
    let path = root().join(RESULTS);
    let section =
        if cfg!(target_os = "macos") { suite.to_owned() } else { format!("{suite} x86-64") };
    let text =
        replace_section(&read(&path)?, &section, &format!("{}\n\n{table}", describe_machine()?))?;
    write(&path, &text)?;
    println!("saved to {RESULTS}");
    Ok(())
}

/// Puts `content` between the two comments that mark the section. What stands around them is written
/// by hand.
fn replace_section(text: &str, name: &str, content: &str) -> Result<String, String> {
    let place = place_of_section(text, name)?;
    let (before, after) = (&text[..place.start], &text[place.end..]);
    Ok(format!("{before}\n{}\n{after}", content.trim_end()))
}

/// What stands between the two comments that mark a section of the results.
pub fn section<'a>(text: &'a str, name: &str) -> Result<&'a str, String> {
    place_of_section(text, name).map(|place| &text[place])
}

fn place_of_section(text: &str, name: &str) -> Result<Range<usize>, String> {
    let find = |line: String| text.find(&line).map(|at| at..at + line.len()).ok_or(line);
    match (find(format!("<!-- begin {name} -->")), find(format!("<!-- end {name} -->"))) {
        (Ok(begin), Ok(end)) if begin.end <= end.start => Ok(begin.end..end.start),
        (Err(line), _) | (_, Err(line)) => Err(format!("{RESULTS} has no line `{line}`")),
        _ => Err(format!("in {RESULTS}, the section {name} ends before it begins")),
    }
}

/// The machine, the versions and the date of a measurement.
fn describe_machine() -> Result<String, String> {
    let (processor, system) = if cfg!(target_os = "macos") {
        let version = capture("sw_vers", &["-productVersion"])?;
        (
            capture("sysctl", &["-n", "machdep.cpu.brand_string"])?,
            format!("macOS {}", version.trim()),
        )
    } else {
        let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let model = info.lines().find_map(|line| line.strip_prefix("model name")?.split_once(": "));
        (
            model.map_or("unknown processor", |(_, name)| name).to_owned(),
            format!("Linux {}", capture("uname", &["-r"])?.trim()),
        )
    };
    let version = "import torch; print(torch.__version__, torch.get_num_threads(), \
                   torch.backends.cpu.get_cpu_capability())";
    let torch = capture(".venv/bin/python", &["-c", version])?;
    let mut torch = torch.trim().splitn(3, ' ');
    let [torch, threads, capability] = [0; 3].map(|_| torch.next().unwrap_or("?"));
    // PyTorch names no instructions of ARM.
    let capability =
        if cfg!(target_arch = "x86_64") { format!(" with {capability}") } else { String::new() };
    let rustc = capture("rustc", &["--version"])?;
    let rustc = rustc.split_whitespace().nth(1).unwrap_or("?");
    let load = capture("uptime", &[])?;
    let load = load.rsplit(": ").next().unwrap_or("?").trim();
    let date = capture("date", &["+%Y-%m-%d"])?;
    Ok(format!(
        "{}, {system}, {threads} threads, Rust {rustc}, PyTorch {torch}{capability}, {}. Median of {ROUNDS} \
         rounds. Load averages afterwards: {load}.",
        processor.trim(),
        date.trim()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_odd_and_even_counts() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
    }

    #[test]
    fn durations_have_three_digits() {
        for (seconds, text) in [
            (2.5e-8, "25.0 ns"),
            (1.234e-6, "1.23 µs"),
            (3.12e-4, "312 µs"),
            (0.0056, "5.60 ms"),
            (12.0, "12.0 s"),
        ] {
            assert_eq!(format_seconds(seconds), text);
        }
    }

    #[test]
    fn words_select_by_suite_and_name() {
        assert!(is_selected("matmul", "f32_64", &[]));
        assert!(is_selected("matmul", "f32_64", &["f64", "f32"]));
        assert!(is_selected("matmul", "f32_64", &["matmul/f32"]));
        assert!(!is_selected("matmul", "f32_64", &["mnist"]));
    }

    #[test]
    fn the_table_is_aligned_markdown() {
        let rows = [
            Row { name: "small".into(), ours: 1e-6, reference: 2e-6 },
            Row { name: "a_longer_name".into(), ours: 2e-3, reference: 1e-3 },
        ];
        let table = render(&rows);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines.iter().all(|line| line.chars().count() == lines[0].chars().count()));
        assert_eq!(lines[1], "| ------------- | ---------: | ------: | -------------------: |");
        assert_eq!(lines[2], "| small         |    1.00 µs | 2.00 µs |                 2.00 |");
        assert!(lines[3].ends_with("0.50 |"));
    }

    #[test]
    fn saving_replaces_one_section() {
        let text =
            "Intro\n<!-- begin a -->\nold\n<!-- end a -->\n<!-- begin b -->\nb\n<!-- end b -->\n";
        let saved = replace_section(text, "a", "new\n").unwrap();
        assert_eq!(saved, text.replace("old", "new"));
        assert_eq!(replace_section(&saved, "a", "new").unwrap(), saved);
        assert!(replace_section(text, "c", "new").unwrap_err().contains("begin c"));
    }

    #[test]
    fn every_reference_has_a_program() {
        let root = root();
        let suites: Vec<String> =
            crate::util::files_under(&root.join(REFERENCE), "py").iter().map(|p| stem(p)).collect();
        assert!(suites.contains(&HARNESS.to_owned()) && suites.len() > 1);
        for suite in suites.iter().filter(|suite| *suite != HARNESS) {
            assert!(suite == PYTHON || crate_with_bench(&root, suite).is_ok(), "{suite}");
            let results = read(&root.join(RESULTS)).unwrap();
            assert!(results.contains(&format!("<!-- begin {suite} -->")));
            // The suites of the GPU run only on a Mac.
            let is_on_linux = results.contains(&format!("<!-- begin {suite} x86-64 -->"));
            assert_eq!(is_on_linux, !suite.starts_with("gpu_"));
        }
    }
}
