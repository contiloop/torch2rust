// SPDX-License-Identifier: BSD-3-Clause

//! Generates the function that calls an operator by its name.

use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "operators")]
    {
        use torch2rust_codegen::{Codegen, Model, Selection};
        let folder = std::path::PathBuf::from(std::env::var("OUT_DIR")?);
        write_cases(&folder)?;
        let model = Model::load()?;
        let codegen = Codegen::new(&model, &Selection::stage1())?;
        std::fs::write(folder.join("boxed.rs"), codegen.boxed()?)?;
    }
    Ok(())
}

/// Rust and Python use the same names for the cases of each suite. The numbers give Python
/// the order in which to draw random inputs. Rust runs a separate test for each name.
#[cfg(feature = "operators")]
fn write_cases(folder: &std::path::Path) -> Result<(), Box<dyn Error>> {
    use std::fmt::Write;
    let directory = "../../tests/parity/suites/families";
    println!("cargo::rerun-if-changed={directory}");
    let mut cases = Vec::new();
    for file in std::fs::read_dir(directory)? {
        let path = file?.path();
        if path.extension().is_none_or(|ext| ext != "txt") {
            continue;
        }
        let text = std::fs::read_to_string(&path)?;
        for line in text.lines().filter(|line| !line.is_empty() && !line.starts_with('#')) {
            let parts: Vec<_> = line.split_whitespace().collect();
            let [group, order, name] = parts[..] else {
                return Err(format!("invalid case in {}: {line}", path.display()).into());
            };
            cases.push((order.parse::<usize>()?, group.to_owned(), name.to_owned()));
        }
    }
    cases.sort();
    let mut code = String::from("#[macro_export] macro_rules! suite_cases {\n");
    for (suite, groups) in [
        ("aten", &["aten", "metadata", "late"][..]),
        ("autograd", &["aten", "late"]),
        ("cpu", &["cpu"]),
        ("gpu", &["gpu"]),
    ] {
        let names = cases
            .iter()
            .filter(|(_, group, _)| groups.contains(&group.as_str()))
            .map(|(_, _, name)| name.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        writeln!(
            code,
            "({suite}, $tests:path, $($args:tt)*) => {{ $tests! {{ $($args)* {names} }} }};"
        )?;
    }
    code.push_str("}\n");
    std::fs::write(folder.join("suite_cases.rs"), code)?;
    Ok(())
}
