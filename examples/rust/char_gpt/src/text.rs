// SPDX-License-Identifier: BSD-3-Clause

//! Reads a text and turns its characters into numbers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use torch::{Error, Result, Tensor};
use torch2rust as torch;

/// A text as numbers, which are the places of its characters in `chars`.
pub struct Text {
    pub chars: Vec<char>,
    pub train: Tensor,
    /// The last tenth, which is only for tests.
    pub test: Tensor,
}

impl Text {
    pub fn read(path: &Path) -> Result<Text> {
        let text = std::fs::read_to_string(path).map_err(|error| {
            let message =
                format!("cannot read {}: {error}; run `cargo xtask data`", path.display());
            Error::from(error).with_message(message)
        })?;
        let chars: BTreeSet<char> = text.chars().collect();
        let numbers: BTreeMap<char, i64> = chars.iter().copied().zip(0..).collect();
        let data: Vec<i64> = text.chars().map(|char| numbers[&char]).collect();
        let (train, test) = data.split_at(data.len() * 9 / 10);
        let tensor = |part: &[i64]| Tensor::from_slice(part, [part.len() as i64]);
        Ok(Text { chars: chars.into_iter().collect(), train: tensor(train), test: tensor(test) })
    }

    pub fn decode(&self, numbers: &[i64]) -> String {
        numbers.iter().map(|number| self.chars[*number as usize]).collect()
    }
}
