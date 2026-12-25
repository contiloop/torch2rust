// SPDX-License-Identifier: BSD-3-Clause

//! Writes `THIRD_PARTY_LICENSES`: the licences of everything that is compiled into the wheels and the
//! libraries for C, which have to come along with them. A check says when the dependencies have changed.

use crate::util::{capture, read, root, write};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const FILE: &str = "THIRD_PARTY_LICENSES";

/// The systems for which there are binaries, and what is compiled in there.
const SYSTEMS: [(&str, &str, &[&str]); 2] = [
    ("macOS", "aarch64-apple-darwin", &[]),
    ("Linux", "x86_64-unknown-linux-gnu", &["--features", "cuda"]),
];
const BINARIES: [&str; 4] = ["-p", "torch2rust-python", "-p", "torch2rust-capi"];

const APACHE: &str = include_str!("../licences/Apache-2.0.txt");
const MPL: &str = include_str!("../licences/MPL-2.0.txt");
/// The crates of this repository bring no text.
const OBJC2: (&str, &str) =
    ("https://github.com/madsmtm/objc2", include_str!("../licences/objc2-MIT.txt"));

const HEAD: &str = "\
Licenses of the software in the binaries of torch2rust

The Python wheels and the libraries for C contain compiled code of the projects in this list. Their licenses
follow below, each once. The licenses of torch2rust and of PyTorch are in the files LICENSE and NOTICE.
`cargo xtask licences` writes this file from the dependencies.

";

/// Something that is compiled in.
struct Part {
    name: String,
    licence: String,
    source: String,
    texts: Vec<String>,
    systems: BTreeSet<&'static str>,
}

pub fn run(only_checks: bool) -> Result<(), String> {
    let (path, text) = (root().join(FILE), render(&parts()?));
    if !only_checks {
        return write(&path, &text);
    }
    if read(&path).ok().as_deref() != Some(&text) {
        return Err(format!("{FILE} is not current; run `cargo xtask licences`"));
    }
    println!("{FILE} is current");
    Ok(())
}

fn parts() -> Result<Vec<Part>, String> {
    let metadata = capture("cargo", &["metadata", "--locked", "--format-version", "1"])?;
    let metadata: serde_json::Value =
        serde_json::from_str(&metadata).map_err(|e| format!("cargo metadata: {e}"))?;
    let mut packages = BTreeMap::new();
    for package in metadata["packages"].as_array().into_iter().flatten() {
        let field = |name: &str| package[name].as_str().unwrap_or_default().to_owned();
        packages.insert(format!("{} v{}", field("name"), field("version")), package);
    }

    let mut systems: BTreeMap<String, BTreeSet<&'static str>> = BTreeMap::new();
    for (system, target, features) in SYSTEMS {
        // Macros and what build scripts use are not in the binaries.
        let options = ["tree", "--locked", "--target", target, "--edges", "normal,no-proc-macro"];
        let format = ["--prefix", "none", "--format", "{p}"];
        let tree = capture("cargo", &[&options[..], &format, &BINARIES, features].concat())?;
        for line in tree.lines().filter(|line| !line.is_empty()) {
            let words: Vec<&str> = line.split(' ').take(2).collect();
            systems.entry(words.join(" ")).or_default().insert(system);
        }
    }

    let mut parts = vec![
        Part {
            name: "Rust standard library".to_owned(),
            licence: "MIT OR Apache-2.0".to_owned(),
            source: "https://github.com/rust-lang/rust".to_owned(),
            texts: vec![include_str!("../licences/rust-MIT.txt").to_owned()],
            systems: SYSTEMS.map(|(system, ..)| system).into(),
        },
        Part {
            name: "LLVM".to_owned(),
            licence: "Apache-2.0 WITH LLVM-exception".to_owned(),
            source: "https://github.com/llvm/llvm-project".to_owned(),
            texts: vec![include_str!("../licences/LLVM.txt").to_owned()],
            systems: ["Linux"].into(),
        },
    ];
    for (name, systems) in systems {
        if name.starts_with("torch2rust") {
            continue;
        }
        let package = packages.get(&name).ok_or_else(|| format!("cargo does not know {name}"))?;
        let field = |name: &str| package[name].as_str().unwrap_or_default().to_owned();
        let licence = field("license");
        let folder = PathBuf::from(field("manifest_path"));
        let texts = texts(folder.parent().unwrap_or(Path::new(".")), &licence)?;
        let texts = match (texts.is_empty(), field("repository")) {
            (false, _) => texts,
            (true, _) if licence.contains("Apache-2.0") => vec![APACHE.to_owned()],
            (true, _) if licence == "MPL-2.0" => vec![MPL.to_owned()],
            (true, repository) if repository == OBJC2.0 => vec![OBJC2.1.to_owned()],
            _ => return Err(format!("{name} ({licence}) has no text of its licence")),
        };
        let source = format!("https://crates.io/crates/{}", field("name"));
        parts.push(Part { name, licence, source, texts, systems });
    }
    Ok(parts)
}

/// The files of a crate with its licence. If it offers MIT, which is short and names the authors, that is
/// enough.
fn texts(folder: &Path, licence: &str) -> Result<Vec<String>, String> {
    let entries = std::fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut files: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    files.retain(|path| {
        let name = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        let names = ["license", "licence", "copying", "copyright", "notice", "unlicense"];
        path.is_file() && names.iter().any(|start| name.starts_with(start))
    });
    files.sort();
    let mut texts = files.iter().map(|path| read(path)).collect::<Result<Vec<_>, _>>()?;
    // Some crates were published from a system without links, so that their files only have a path.
    texts.retain(|text| !text.starts_with("../"));
    let is_mit = |text: &&String| text.contains("Permission is hereby granted, free of charge");
    let offers_mit = licence.split([' ', '/']).any(|word| word == "MIT");
    match texts.iter().find(is_mit) {
        Some(mit) if offers_mit && !licence.contains(" AND ") => Ok(vec![mit.clone()]),
        _ => Ok(texts),
    }
}

fn render(parts: &[Part]) -> String {
    let mut text = HEAD.to_owned();
    // The names of the parts by their text. Spaces and line breaks make no difference.
    let mut users: Vec<(String, &str, Vec<&str>)> = Vec::new();
    for part in parts {
        let system = match (part.systems.len(), part.systems.first()) {
            (1, Some(system)) => format!(", only on {system}"),
            _ => String::new(),
        };
        let _ = writeln!(text, "- {} ({}{system}): {}", part.name, part.licence, part.source);
        for licence in &part.texts {
            let words = licence.split_whitespace().collect::<Vec<_>>().join(" ");
            match users.iter_mut().find(|(known, ..)| *known == words) {
                Some((.., names)) => names.push(&part.name),
                None => users.push((words, licence, vec![&part.name])),
            }
        }
    }
    let line = "=".repeat(100);
    for (_, licence, names) in users {
        let _ = write!(text, "\n{line}\n{}\n{line}\n\n", list(&names, line.len()));
        for line in licence.trim_matches(['\n', '\r', '\u{c}']).lines() {
            let _ = writeln!(text, "{}", line.trim_end());
        }
    }
    text
}

/// The names with commas, in lines of this length.
fn list(names: &[&str], width: usize) -> String {
    let mut lines = vec![String::new()];
    for (index, name) in names.iter().enumerate() {
        let comma = if index + 1 < names.len() { "," } else { "" };
        let line = lines.last_mut().expect("there is always a line");
        if line.is_empty() {
            *line = format!("{name}{comma}");
        } else if line.len() + name.len() + 2 <= width {
            let _ = write!(line, " {name}{comma}");
        } else {
            lines.push(format!("{name}{comma}"));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_that_several_parts_share_is_written_once() {
        let part = |name: &str, text: &str, systems: &[&'static str]| Part {
            name: name.to_owned(),
            licence: "MIT".to_owned(),
            source: "https://example.com".to_owned(),
            texts: vec![text.to_owned()],
            systems: systems.iter().copied().collect(),
        };
        let both = ["macOS", "Linux"];
        let text = render(&[
            part("a", "Do what\nyou want.", &both),
            part("b", "Do nothing.", &["Linux"]),
            part("c", "Do what you  want.\n", &both),
        ]);
        assert_eq!(text.matches("Do what").count(), 1);
        assert!(text.contains("\na, c\n") && text.contains("\nb\n"));
        assert!(text.contains("- b (MIT, only on Linux): https://example.com\n"));
        assert_eq!(list(&["one", "two", "three"], 9), "one, two,\nthree");
    }
}
