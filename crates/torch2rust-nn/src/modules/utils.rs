// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/utils.py (missing: consume_prefix_in_state_dict_if_present)
//   merged  torch/nn/common_types.py

//! Sizes of images and signals as the arguments of modules.

use super::module::{Member, ModuleField};
use std::fmt;

/// A number for each of `N` dimensions: one for all of them, or one for each.
///
/// ```
/// use torch2rust_nn::Size;
///
/// let square: Size<2> = 3.into();
/// let wide: Size<2> = [1, 5].into();
/// assert_eq!((square.each(), wide.each()), ([3, 3], [1, 5]));
/// assert_eq!((square.to_string(), wide.to_string()), ("3".to_owned(), "(1, 5)".to_owned()));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size<const N: usize> {
    All(i64),
    Each([i64; N]),
}

impl<const N: usize> Size<N> {
    /// The numbers for each dimension.
    pub const fn each(self) -> [i64; N] {
        match self {
            Size::All(size) => [size; N],
            Size::Each(sizes) => sizes,
        }
    }
}

impl<const N: usize> From<i64> for Size<N> {
    fn from(size: i64) -> Self {
        Size::All(size)
    }
}

impl<const N: usize> From<[i64; N]> for Size<N> {
    fn from(sizes: [i64; N]) -> Self {
        Size::Each(sizes)
    }
}

/// As Python shows the argument.
impl<const N: usize> fmt::Display for Size<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Size::All(size) => size.fmt(f),
            Size::Each(sizes) => f.write_str(&python_tuple(sizes)),
        }
    }
}

/// The size of the output of [`crate::AdaptiveAvgPool2d`]. `None` stands for the size of the input.
///
/// ```
/// use torch2rust_nn::OutputSize;
///
/// let square: OutputSize = 7.into();
/// let rows: OutputSize = [Some(5), None].into();
/// assert_eq!((square.to_string(), rows.to_string()), ("7".to_owned(), "(5, None)".to_owned()));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputSize {
    All(i64),
    Each([Option<i64>; 2]),
}

impl OutputSize {
    /// The numbers for the height and the width.
    pub const fn each(self) -> [Option<i64>; 2] {
        match self {
            OutputSize::All(size) => [Some(size); 2],
            OutputSize::Each(sizes) => sizes,
        }
    }
}

impl From<i64> for OutputSize {
    fn from(size: i64) -> Self {
        OutputSize::All(size)
    }
}

impl From<[i64; 2]> for OutputSize {
    fn from(sizes: [i64; 2]) -> Self {
        OutputSize::Each(sizes.map(Some))
    }
}

impl From<[Option<i64>; 2]> for OutputSize {
    fn from(sizes: [Option<i64>; 2]) -> Self {
        OutputSize::Each(sizes)
    }
}

impl fmt::Display for OutputSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OutputSize::All(size) => size.fmt(f),
            OutputSize::Each(sizes) => {
                let text = |size: Option<i64>| size.map_or("None".to_owned(), |s| s.to_string());
                write!(f, "({}, {})", text(sizes[0]), text(sizes[1]))
            }
        }
    }
}

/// Settings are no part of the state.
macro_rules! settings {
    ($(<$(const $n:ident: usize)?> $ty:ty;)*) => { $(
        impl<$(const $n: usize)?> ModuleField for $ty {
            fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
        }
    )* };
}

settings! {
    <const N: usize> Size<N>;
    <> OutputSize;
}

/// How Python prints a tuple of integers.
pub(super) fn python_tuple(values: &[i64]) -> String {
    match values {
        [value] => format!("({value},)"),
        _ => {
            let values: Vec<String> = values.iter().map(i64::to_string).collect();
            format!("({})", values.join(", "))
        }
    }
}

/// How Python prints a `float`.
pub(super) fn python_float(value: f64) -> String {
    let text = format!("{value:?}");
    match text.split_once('e') {
        // Python writes a sign and at least two digits.
        Some((digits, exponent)) => {
            let (sign, exponent) = match exponent.strip_prefix('-') {
                Some(exponent) => ('-', exponent),
                None => ('+', exponent),
            };
            format!("{digits}e{sign}{exponent:0>2}")
        }
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_look_like_those_of_python() {
        for (value, text) in
            [(1e-5, "1e-05"), (0.1, "0.1"), (1.0, "1.0"), (2.5e-12, "2.5e-12"), (1e16, "1e+16")]
        {
            assert_eq!(python_float(value), text);
        }
        assert_eq!((&*python_tuple(&[3]), &*python_tuple(&[3, 4])), ("(3,)", "(3, 4)"));
    }
}
