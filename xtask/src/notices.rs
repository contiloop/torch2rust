// SPDX-License-Identifier: BSD-3-Clause

//! Checks that `LICENSE` and `NOTICE` name everybody whose code we have. Some files of PyTorch contain code of
//! others with a notice that has to come along, also with a binary. Who ports such a file sees it here.

use crate::util::{read, root};
use crate::{portmap, upstream};

/// Lines in originals whose code did not come along.
const NOT_PORTED: &[(&str, &str)] = &[
    // The distributions of Poisson and gamma, which nobody has ported.
    ("aten/src/ATen/native/Distributions.cpp", "Copyright 2005 Robert Kern"),
    ("aten/src/ATen/native/mps/kernels/Distributions.metal", "Copyright 2005 Robert Kern"),
    // `__repr__` of CPython's named tuples. Ours is written anew, with PyO3.
    ("torch/csrc/utils/structseq.cpp", "Copyright Python Software Foundation"),
];

pub fn check() -> Result<(), String> {
    let known = read(&root().join("LICENSE"))? + &read(&root().join("NOTICE"))?;
    let known = words(&known);
    let mut missing = Vec::new();
    let mut look = |place: &str, text: &str| {
        for line in holders(text) {
            let is_excused = NOT_PORTED.iter().any(|(p, l)| *p == place && line.starts_with(l));
            if !is_excused && !known.contains(&line) {
                missing.push(format!("{place}: {line}"));
            }
        }
    };
    for (path, text) in portmap::sources()? {
        // The texts in the commands here are about others.
        if !path.starts_with("xtask/") {
            look(&path, &text);
        }
    }
    let mut num_unseen = 0;
    for (original, _) in portmap::originals_of_code()? {
        // The checkout has only the folders that somebody has needed so far.
        match std::fs::read(upstream::source_dir().join(&original)) {
            Ok(bytes) => look(&original, &String::from_utf8_lossy(&bytes)),
            Err(_) => num_unseen += 1,
        }
    }
    if !missing.is_empty() {
        missing.dedup();
        return Err(format!(
            "NOTICE lacks these lines; add them with the text that belongs to them:\n       {}",
            missing.join("\n       ")
        ));
    }
    println!("NOTICE has the notices of the ported files; {num_unseen} are not in .cache");
    Ok(())
}

/// The lines that name the holder of a copyright, without the signs of comments.
fn holders(text: &str) -> Vec<String> {
    let lines = text.lines().filter_map(|line| {
        let line = &line[line.find("Copyright")?..];
        let next = line["Copyright".len()..].trim_start();
        let is_notice =
            ["(c)", "(C)", "©", "19", "20", "Python"].iter().any(|s| next.starts_with(s));
        is_notice.then(|| words(line.trim_end_matches(')')))
    });
    lines.collect()
}

/// The text with one space between words.
fn words(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_lines_with_a_holder_count() {
        let text = " * Copyright (c)  2015 A. Person\n// copyright notice, and\n//  Copyright © 2022 Apple Inc.\n\
                    IN NO EVENT SHALL THE COPYRIGHT HOLDERS\n# (Copyright 2005 Somebody)\n";
        let expected = [
            "Copyright (c) 2015 A. Person",
            "Copyright © 2022 Apple Inc.",
            "Copyright 2005 Somebody",
        ];
        assert_eq!(holders(text), expected);
    }

    /// An excuse for a line that is gone would hide the next one.
    #[test]
    fn the_excuses_are_needed() {
        for (original, line) in NOT_PORTED {
            let path = upstream::source_dir().join(original);
            let Ok(text) = std::fs::read_to_string(path) else { continue };
            assert!(holders(&text).iter().any(|holder| holder.starts_with(line)), "{original}");
        }
    }
}
