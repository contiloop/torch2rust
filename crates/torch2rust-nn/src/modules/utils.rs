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
pub enum OutputSize<const N: usize = 2> {
    All(i64),
    Each([Option<i64>; N]),
}

impl<const N: usize> OutputSize<N> {
    /// The numbers for the height and the width.
    pub const fn each(self) -> [Option<i64>; N] {
        match self {
            OutputSize::All(size) => [Some(size); N],
            OutputSize::Each(sizes) => sizes,
        }
    }
}

impl<const N: usize> From<i64> for OutputSize<N> {
    fn from(size: i64) -> Self {
        OutputSize::All(size)
    }
}

impl<const N: usize> From<[i64; N]> for OutputSize<N> {
    fn from(sizes: [i64; N]) -> Self {
        OutputSize::Each(sizes.map(Some))
    }
}

impl<const N: usize> From<[Option<i64>; N]> for OutputSize<N> {
    fn from(sizes: [Option<i64>; N]) -> Self {
        OutputSize::Each(sizes)
    }
}

impl<const N: usize> fmt::Display for OutputSize<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OutputSize::All(size) => size.fmt(f),
            OutputSize::Each(sizes) => {
                let text = |size: Option<i64>| size.map_or("None".to_owned(), |s| s.to_string());
                let values = sizes.map(text);
                write!(f, "({}{})", values.join(", "), if N == 1 { "," } else { "" })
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
    <const N: usize> OutputSize<N>;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuples_look_like_those_of_python() {
        assert_eq!((&*python_tuple(&[3]), &*python_tuple(&[3, 4])), ("(3,)", "(3, 4)"));
    }
}
