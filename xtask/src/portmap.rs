// SPDX-License-Identifier: BSD-3-Clause

//! `port/map.csv`: the state of every original file, generated from the headers of the ported files.

use crate::upstream;
use crate::util::{files_under, read, root, write};
use std::collections::BTreeMap;
use std::path::Path;

const LIST: &str = "port/upstream-files.txt";
const MAP: &str = "port/map.csv";
const STATUSES: &[&str] = &["partial", "ported", "merged", "generated", "replaced"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    status: String,
    rust_path: String,
    missing: String,
}

pub fn run(check: bool) -> Result<(), String> {
    let root = root();
    let list = read(&root.join(LIST))?;
    let originals: Vec<&str> = list.lines().collect();
    let map = render(&originals, &sources()?)?;
    let done = map.lines().skip(1).filter(|line| !line.contains(",todo,")).count();
    if check {
        if read(&root.join(MAP))? != map {
            return Err(format!("{MAP} is out of date; run `cargo xtask portmap`"));
        }
    } else {
        write(&root.join(MAP), &map)?;
    }
    println!("{MAP}: {} original files, {done} started", originals.len());
    Ok(())
}

/// The originals from which code has come, with the file that has it now. What is `replaced` or `generated`
/// has none of the text of its original.
pub fn originals_of_code() -> Result<Vec<(String, String)>, String> {
    let mut found = Vec::new();
    for (rust_path, text) in sources()? {
        for (original, status, _) in parse_header(&rust_path, &text)? {
            if ["ported", "partial", "merged"].contains(&status.as_str()) {
                found.push((original, rust_path.clone()));
            }
        }
    }
    Ok(found)
}

/// Our files that can have a header, with their text.
pub fn sources() -> Result<Vec<(String, String)>, String> {
    let root = root();
    let mut sources = files_under(&root.join("crates"), "rs");
    sources.extend(files_under(&root.join("python"), "rs"));
    sources.extend(files_under(&root.join("python/torch2rust"), "py"));
    sources.extend(files_under(&root.join("xtask"), "rs"));
    let mut files = Vec::new();
    for path in sources {
        let relative = path.strip_prefix(&root).expect("file is in the workspace");
        let mut text = read(&path)?;
        if path.extension().is_some_and(|extension| extension == "py") {
            // The header is the same, but in the comments of Python.
            text = text.replace("\n# ", "\n// ");
        }
        files.push((relative.to_string_lossy().into_owned(), text));
    }
    Ok(files)
}

/// Rewrites the list of originals from the fetched source, or checks it.
pub fn check_list() -> Result<(), String> {
    let path = root().join(LIST);
    let expected = upstream::list_from_source()?.join("\n") + "\n";
    if !path.exists() {
        return write(&path, &expected);
    }
    if read(&path)? == expected {
        Ok(())
    } else {
        Err(format!("{LIST} differs from PyTorch {}", upstream::TAG))
    }
}

fn render(originals: &[&str], files: &[(String, String)]) -> Result<String, String> {
    let mut entries: BTreeMap<&str, Entry> = BTreeMap::new();
    for (rust_path, text) in files {
        for (original, status, missing) in parse_header(rust_path, text)? {
            let Ok(index) = originals.binary_search(&original.as_str()) else {
                return Err(format!("{rust_path}: `{original}` is not an original file to port"));
            };
            let entry = Entry { status, rust_path: rust_path.clone(), missing };
            if let Some(other) = entries.insert(originals[index], entry) {
                return Err(format!(
                    "`{original}` is claimed by {} and {rust_path}",
                    other.rust_path
                ));
            }
        }
    }
    let mut csv = String::from("upstream_path,status,rust_path,missing\n");
    for original in originals {
        match entries.get(original) {
            Some(e) => {
                csv += &format!("{original},{},{},{}\n", e.status, e.rust_path, e.missing);
            }
            None => csv += &format!("{original},todo,,\n"),
        }
    }
    Ok(csv)
}

/// Reads the lines `//   <status> <original> (missing: a, b)` below the `Ported from` line.
fn parse_header(rust_path: &str, text: &str) -> Result<Vec<(String, String, String)>, String> {
    let marker = format!("// Ported from PyTorch {}:", upstream::TAG);
    let mut lines = text.lines().take(5).skip_while(|line| *line != marker);
    if lines.next().is_none() {
        if text.lines().take(5).any(|line| line.starts_with("// Ported from")) {
            return Err(format!("{rust_path}: the header must read `{marker}`"));
        }
        return Ok(Vec::new());
    }
    let start = text.find(&marker).expect("marker was found") + marker.len();
    let mut found = Vec::new();
    for line in text[start..].lines().skip(1) {
        let Some(line) = line.strip_prefix("//   ") else { break };
        let (status, rest) = line.trim().split_once(' ').ok_or_else(|| bad(rust_path, line))?;
        if !STATUSES.contains(&status) {
            return Err(format!("{rust_path}: unknown status `{status}`"));
        }
        let (original, missing) = match rest.trim().split_once(" (missing: ") {
            Some((path, names)) => {
                (path, names.strip_suffix(')').ok_or_else(|| bad(rust_path, line))?)
            }
            None => (rest.trim(), ""),
        };
        if (status == "partial") == missing.is_empty() {
            return Err(format!(
                "{rust_path}: `partial` must name what is missing, and only `partial` may: {original}"
            ));
        }
        found.push((original.to_owned(), status.to_owned(), missing.replace(", ", " ")));
    }
    if found.is_empty() {
        return Err(format!("{rust_path}: the header names no original file"));
    }
    // The file `__init__.py` of a package stands for its folder.
    let stem = |path: &str| {
        let path = Path::new(path.strip_suffix("/__init__.py").unwrap_or(path));
        path.file_stem().map(|stem| stem.to_string_lossy().into_owned())
    };
    let is_index = matches!(stem(rust_path).as_deref(), Some("lib" | "mod" | "main"));
    let direct: Vec<_> =
        found.iter().filter(|(_, status, _)| status == "ported" || status == "partial").collect();
    if !is_index && !direct.is_empty() && !direct.iter().any(|(o, _, _)| stem(o) == stem(rust_path))
    {
        return Err(format!("{rust_path}: a ported file keeps the name of its original"));
    }
    Ok(found)
}

fn bad(rust_path: &str, line: &str) -> String {
    format!("{rust_path}: cannot read header line `{line}`")
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGINALS: &[&str] = &["a/Linear.cpp", "a/Linear.h", "b/linear.py", "c/x.yaml"];

    fn file(name: &str, lines: &str) -> Vec<(String, String)> {
        let text =
            format!("// SPDX\n// Ported from PyTorch {}:\n{lines}\nfn f() {{}}\n", upstream::TAG);
        vec![(name.to_owned(), text)]
    }

    #[test]
    fn one_row_per_original() {
        let files = file(
            "crates/a/Linear.rs",
            "//   ported  a/Linear.h\n//   partial a/Linear.cpp (missing: bilinear, tensordot)\n//   merged  b/linear.py",
        );
        let csv = render(ORIGINALS, &files).unwrap();
        assert_eq!(
            csv,
            "upstream_path,status,rust_path,missing\n\
             a/Linear.cpp,partial,crates/a/Linear.rs,bilinear tensordot\n\
             a/Linear.h,ported,crates/a/Linear.rs,\n\
             b/linear.py,merged,crates/a/Linear.rs,\n\
             c/x.yaml,todo,,\n"
        );
    }

    #[test]
    fn rejects_bad_headers() {
        for (lines, expected) in [
            ("//   done a/Linear.h", "unknown status"),
            ("//   ported z/Linear.h", "not an original"),
            ("//   partial a/Linear.h", "must name what is missing"),
            ("//   ported a/Linear.h (missing: x)", "must name what is missing"),
            ("fn g() {}", "names no original"),
        ] {
            let error = render(ORIGINALS, &file("crates/a/Linear.rs", lines)).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
        let renamed = render(ORIGINALS, &file("crates/a/Other.rs", "//   ported a/Linear.h"));
        assert!(renamed.unwrap_err().contains("keeps the name"));
        let mut twice = file("crates/a/Linear.rs", "//   ported a/Linear.h");
        twice.extend(file("crates/b/Linear.rs", "//   ported a/Linear.h"));
        assert!(render(ORIGINALS, &twice).unwrap_err().contains("claimed by"));
    }

    #[test]
    fn list_has_every_port_target() {
        let list = read(&root().join(LIST)).unwrap();
        assert_eq!(list.lines().count(), 7685);
        assert!(list.lines().all(upstream::is_port_target));
        assert!(list.lines().is_sorted());
    }
}
