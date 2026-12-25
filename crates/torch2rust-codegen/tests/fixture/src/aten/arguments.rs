// SPDX-License-Identifier: BSD-3-Clause

//! The forms in which a user can give a list of integers.

use super::tensor::Tensor;
use std::ops::Deref;
use torch2rust_c10::DimVector;

#[derive(Debug, Clone)]
enum Items<'a> {
    Borrowed(&'a [i64]),
    Owned(DimVector),
}

/// A list of integers: a slice, an array or a vector.
#[derive(Debug, Clone)]
pub struct IntArrayRef<'a>(Items<'a>);

/// A list with a usual length of `N`. One integer stands for `N` equal ones, as in
/// `kernel_size=3`.
#[derive(Debug, Clone)]
pub struct ExpandingArray<'a, const N: usize>(IntArrayRef<'a>);

/// A list that may be missing.
#[derive(Debug, Clone, Default)]
pub struct OptionalIntArrayRef<'a>(Option<IntArrayRef<'a>>);

#[derive(Debug, Clone, Default)]
pub struct OptionalExpandingArray<'a, const N: usize>(Option<ExpandingArray<'a, N>>);

impl Default for IntArrayRef<'_> {
    fn default() -> Self {
        IntArrayRef(Items::Borrowed(&[]))
    }
}

impl<const N: usize> Default for ExpandingArray<'_, N> {
    fn default() -> Self {
        ExpandingArray(IntArrayRef::default())
    }
}

impl Deref for IntArrayRef<'_> {
    type Target = [i64];

    fn deref(&self) -> &[i64] {
        match &self.0 {
            Items::Borrowed(items) => items,
            Items::Owned(items) => items,
        }
    }
}

impl<const N: usize> Deref for ExpandingArray<'_, N> {
    type Target = [i64];

    fn deref(&self) -> &[i64] {
        &self.0
    }
}

impl OptionalIntArrayRef<'_> {
    pub fn as_deref(&self) -> Option<&[i64]> {
        self.0.as_deref()
    }
}

impl<const N: usize> OptionalExpandingArray<'_, N> {
    pub fn as_deref(&self) -> Option<&[i64]> {
        self.0.as_deref()
    }
}

/// Adds the conversions from every kind of list, for the list itself and its three wrappers.
macro_rules! from_lists {
    ($(<$($parameter:tt $($name:ident: usize)?),*> $from:ty, $value:ident => $items:expr;)*) => { $(
        impl<$($parameter $($name: usize)?),*> From<$from> for IntArrayRef<'a> {
            fn from($value: $from) -> Self {
                IntArrayRef($items)
            }
        }

        impl<$($parameter $($name: usize)?,)* const N: usize> From<$from>
            for ExpandingArray<'a, N>
        {
            fn from(value: $from) -> Self {
                ExpandingArray(value.into())
            }
        }

        impl<$($parameter $($name: usize)?),*> From<$from> for OptionalIntArrayRef<'a> {
            fn from(value: $from) -> Self {
                OptionalIntArrayRef(Some(value.into()))
            }
        }

        impl<$($parameter $($name: usize)?,)* const N: usize> From<$from>
            for OptionalExpandingArray<'a, N>
        {
            fn from(value: $from) -> Self {
                OptionalExpandingArray(Some(value.into()))
            }
        }
    )* };
}

from_lists! {
    <'a> &'a [i64], items => Items::Borrowed(items);
    <'a, const M: usize> &'a [i64; M], items => Items::Borrowed(items);
    <'a, const M: usize> [i64; M], items => Items::Owned(DimVector::from_slice(&items));
    <'a> &'a Vec<i64>, items => Items::Borrowed(items);
    <'a> &'a DimVector, items => Items::Borrowed(items);
}

impl<const N: usize> From<i64> for ExpandingArray<'_, N> {
    fn from(value: i64) -> Self {
        ExpandingArray(IntArrayRef(Items::Owned(DimVector::from_elem(value, N))))
    }
}

impl<const N: usize> From<i64> for OptionalExpandingArray<'_, N> {
    fn from(value: i64) -> Self {
        OptionalExpandingArray(Some(value.into()))
    }
}

impl<'a, T: Into<IntArrayRef<'a>>> From<Option<T>> for OptionalIntArrayRef<'a> {
    fn from(value: Option<T>) -> Self {
        OptionalIntArrayRef(value.map(Into::into))
    }
}

impl<'a, T: Into<ExpandingArray<'a, N>>, const N: usize> From<Option<T>>
    for OptionalExpandingArray<'a, N>
{
    fn from(value: Option<T>) -> Self {
        OptionalExpandingArray(value.map(Into::into))
    }
}

/// The tensors among the arguments of a call. Here they cannot change meanwhile.
pub struct CallTensors<'t>(std::marker::PhantomData<&'t Tensor>);

impl<'t> CallTensors<'t> {
    pub fn add(&mut self, _tensor: &'t Tensor) {}

    pub fn extend(&mut self, _tensors: impl IntoIterator<Item = &'t Tensor>) {}
}

pub fn with_arguments<'t, R>(note: impl Fn(&mut CallTensors<'t>), operator: impl Fn() -> R) -> R {
    note(&mut CallTensors(std::marker::PhantomData));
    operator()
}
