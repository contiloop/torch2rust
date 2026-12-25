// SPDX-License-Identifier: BSD-3-Clause

//! The table of the README about speed. It has some rows of `benches/RESULTS.md`, so that nobody copies
//! numbers by hand: `cargo xtask bench --save` changes both files, and a check compares them.

use crate::bench::{RESULTS, section};
use crate::util::{read, root, write};
use std::fmt::Write as _;

const README: &str = "README.md";
const BEGIN: &str = "<!-- begin speed -->";
const END: &str = "<!-- end speed -->";

/// The section of a Linux table has this after the name of the suite.
const LINUX: &str = " x86-64";

/// What a row measures, where, and its suite and name in the results.
const ROWS: [(&str, &str, &str, &str); 14] = [
    ("A training step of `mnist_mlp`", "Mac, CPU", "mnist_mlp", "step"),
    ("", "Mac, GPU", "mnist_mlp", "gpu_step"),
    ("", "Linux, CPU", "mnist_mlp x86-64", "step"),
    ("A training step of `mnist_cnn`", "Mac, CPU", "mnist_cnn", "step"),
    ("", "Mac, GPU, 4 steps", "mnist_cnn", "step_mps_x4"),
    ("", "Linux, CPU", "mnist_cnn x86-64", "step"),
    ("A training step of `char_gpt`", "Mac, CPU", "char_gpt", "step"),
    ("", "Mac, GPU, 8 steps", "char_gpt", "mps_step_x8"),
    ("", "Linux, CPU", "char_gpt x86-64", "step"),
    ("A product of two 2048x2048 matrices", "Mac, CPU", "matmul", "f32_2048"),
    ("", "Mac, GPU", "gpu_matmul", "f32_2048"),
    ("", "Linux, CPU", "matmul x86-64", "f32_2048"),
    ("`gelu` of a million numbers", "Mac, CPU", "ops", "gelu_1000000"),
    ("", "Linux, CPU", "ops x86-64", "gelu_1000000"),
];

/// The same programs from Python. Their rows appear as soon as somebody has measured them.
const PYTHON_ROWS: [(&str, &str, &str, &str); 6] = [
    ("`mnist_mlp` from Python", "Mac, CPU", "python", "step_mnist_mlp"),
    ("", "Mac, GPU, 8 steps", "python", "gpu_step_mnist_mlp_x8"),
    ("`mnist_cnn` from Python", "Mac, CPU", "python", "step_mnist_cnn"),
    ("", "Mac, GPU, 8 steps", "python", "gpu_step_mnist_cnn_x8"),
    ("`char_gpt` from Python", "Mac, CPU", "python", "step_char_gpt"),
    ("", "Mac, GPU, 8 steps", "python", "gpu_step_char_gpt_x8"),
];

/// Writes the table, or checks that it is current.
pub fn run(only_checks: bool) -> Result<(), String> {
    let path = root().join(README);
    let readme = read(&path)?;
    let table = table(&read(&root().join(RESULTS))?)?;
    let new = replace(&readme, &table)?;
    if !only_checks {
        return write(&path, &new);
    }
    if new != readme {
        return Err(format!("{README} has other numbers than {RESULTS}; run `cargo xtask speed`"));
    }
    println!("{README} has the numbers of {RESULTS}");
    Ok(())
}

fn table(results: &str) -> Result<String, String> {
    let is_measured = |suite: &str| section(results, suite).is_ok_and(|text| text.contains("\n| "));
    let mut rows = ROWS.to_vec();
    if is_measured("python") {
        rows.extend(PYTHON_ROWS);
    }
    let mut table = "| | processor | torch2rust | PyTorch | PyTorch / torch2rust |\n".to_owned();
    table += "| --- | --- | ---: | ---: | ---: |\n";
    for (what, processor, suite, name) in rows {
        let cells = cells(section(results, suite)?, name)
            .ok_or_else(|| format!("{RESULTS} has no row {name} for {suite}"))?;
        // A row without its own name belongs to the one above.
        let what = if what.is_empty() { String::new() } else { format!(" {what}") };
        let _ = writeln!(table, "|{what} | {processor} | {cells} |");
    }
    let machine = |suite: &str| -> Result<String, String> {
        let text = section(results, suite)?.trim_start();
        // It ends with the number of rounds and the load averages.
        let machine = text.split_once(". Median").map_or(text, |(machine, _)| machine);
        Ok(machine.to_owned())
    };
    let (mac, linux) = (machine("mnist_mlp")?, machine(&format!("mnist_mlp{LINUX}"))?);
    Ok(format!("{table}\nMac: {mac}.\nLinux: {linux}.\n"))
}

/// The two times and their ratio.
fn cells(section: &str, name: &str) -> Option<String> {
    let row = section.lines().find(|line| {
        line.strip_prefix("| ").and_then(|row| row.split_once(" |")).map(|(n, _)| n.trim())
            == Some(name)
    })?;
    let cells: Vec<&str> = row.trim_matches('|').split('|').skip(1).map(str::trim).collect();
    (cells.len() == 3).then(|| cells.join(" | "))
}

fn replace(readme: &str, table: &str) -> Result<String, String> {
    let parts = readme.split_once(BEGIN).and_then(|(before, rest)| {
        let (_, after) = rest.split_once(END)?;
        Some(format!("{before}{BEGIN}\n{table}{END}{after}"))
    });
    parts.ok_or_else(|| format!("{README} has no lines `{BEGIN}` and `{END}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_has_the_numbers_of_the_results() {
        let results = "\nA Mac. Median of 9.\n\n| benchmark | torch2rust | PyTorch | PyTorch / torch2rust |\n\
                       | --- | --: | --: | --: |\n| step_x4 | 5 µs | 6 µs | 1.20 |\n\
                       | step    |    1.00 ms | 2.00 ms |                 2.00 |\n";
        assert_eq!(cells(results, "step").as_deref(), Some("1.00 ms | 2.00 ms | 2.00"));
        assert_eq!(cells(results, "other"), None);
    }

    #[test]
    fn only_the_table_changes() {
        let readme = format!("a\n{BEGIN}\nold\n{END}\nb\n");
        assert_eq!(replace(&readme, "new\n").unwrap(), format!("a\n{BEGIN}\nnew\n{END}\nb\n"));
        assert!(replace("a", "new\n").is_err());
    }

    /// The names exist in the results, also those from Python once they are measured.
    #[test]
    fn every_row_is_in_the_results() {
        table(&read(&root().join(RESULTS)).unwrap()).unwrap();
    }
}
