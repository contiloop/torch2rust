// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/TensorIndexing.h
//   ported  aten/src/ATen/TensorIndexing.cpp

//! `x[...]` of Python: [`Tensor::i`] reads and [`Tensor::i_put_`] writes.
//!
//! | Python | Rust |
//! |---|---|
//! | `x[0]` | `x.i(0)` |
//! | `x[0, 1:3]` | `x.i((0, 1..3))` |
//! | `x[:, -1]` | `x.i((.., -1))` |
//! | `x[..., None]` | `x.i((Ellipsis, NewAxis))` |
//! | `x[::2]` | `x.i(Slice::new(None, None, Some(2)))` |
//! | `x[-2:]` | `x.i(-2..)` |
//! | `x[mask]`, `x[index]` | `x.i(&mask)`, `x.i(&index)` |
//! | `x[0, 1:3] = 5` | `x.i_put_((0, 1..3), 5)` |
//!
//! Integers, ranges, `Ellipsis` and `NewAxis` give a view, and tensors a copy, as in Python.

use crate::expand_utils::infer_size;
use crate::scalar_ops::scalar_tensor_static;
use crate::{Tensor, ops};
use std::ops::{Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};
use torch2rust_c10::{
    DimVector, Result, Scalar, ScalarType, torch_check, torch_check_index, torch_check_value,
};

/// Every dimension that the other indices do not name (`...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ellipsis;

/// A new dimension of length one (`None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NewAxis;

/// Elements at equal distances (`start:stop:step`). Negative bounds count from the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Slice {
    pub start: Option<i64>,
    pub stop: Option<i64>,
    pub step: Option<i64>,
}

impl Slice {
    pub fn new(start: Option<i64>, stop: Option<i64>, step: Option<i64>) -> Slice {
        Slice { start, stop, step }
    }
}

/// One index of [`Tensor::i`].
#[derive(Debug)]
pub enum TensorIndex {
    None,
    Ellipsis,
    Integer(i64),
    Boolean(bool),
    Slice(Slice),
    Tensor(Tensor),
}

impl From<NewAxis> for TensorIndex {
    fn from(_: NewAxis) -> Self {
        TensorIndex::None
    }
}

impl From<Ellipsis> for TensorIndex {
    fn from(_: Ellipsis) -> Self {
        TensorIndex::Ellipsis
    }
}

impl From<i64> for TensorIndex {
    fn from(index: i64) -> Self {
        TensorIndex::Integer(index)
    }
}

impl From<bool> for TensorIndex {
    fn from(index: bool) -> Self {
        TensorIndex::Boolean(index)
    }
}

impl From<&Tensor> for TensorIndex {
    fn from(index: &Tensor) -> Self {
        TensorIndex::Tensor(index.shallow_clone())
    }
}

impl From<Slice> for TensorIndex {
    fn from(slice: Slice) -> Self {
        TensorIndex::Slice(slice)
    }
}

/// `-1` as an inclusive end means the last element, after which there is nothing to exclude.
fn after(last: i64) -> Option<i64> {
    if last == -1 { None } else { Some(last + 1) }
}

macro_rules! from_ranges {
    ($($range:ty, $value:ident => ($start:expr, $stop:expr);)*) => { $(
        impl From<$range> for TensorIndex {
            fn from($value: $range) -> Self {
                TensorIndex::Slice(Slice::new($start, $stop, None))
            }
        }
    )* };
}

from_ranges! {
    RangeFull, _range => (None, None);
    Range<i64>, range => (Some(range.start), Some(range.end));
    RangeFrom<i64>, range => (Some(range.start), None);
    RangeTo<i64>, range => (None, Some(range.end));
    RangeInclusive<i64>, range => (Some(*range.start()), after(*range.end()));
    RangeToInclusive<i64>, range => (None, after(range.end));
}

/// What [`Tensor::i`] accepts: one index, or a tuple, array or vector of them.
pub trait IntoTensorIndices {
    fn into_indices(self) -> Vec<TensorIndex>;
}

impl<T: Into<TensorIndex>> IntoTensorIndices for T {
    fn into_indices(self) -> Vec<TensorIndex> {
        vec![self.into()]
    }
}

impl IntoTensorIndices for Vec<TensorIndex> {
    fn into_indices(self) -> Vec<TensorIndex> {
        self
    }
}

macro_rules! tuples {
    ($(($($name:ident),+);)*) => { $(
        impl<$($name: Into<TensorIndex>),+> IntoTensorIndices for ($($name,)+) {
            #[allow(non_snake_case)]
            fn into_indices(self) -> Vec<TensorIndex> {
                let ($($name,)+) = self;
                vec![$($name.into()),+]
            }
        }
    )* };
}

tuples! {
    (A);
    (A, B);
    (A, B, C);
    (A, B, C, D);
    (A, B, C, D, E);
    (A, B, C, D, E, F);
}

/// What [`Tensor::i_put_`] writes: a tensor or a number.
pub trait IntoIndexValue {
    /// The value as a tensor for the type and device of `like`.
    fn into_value(self, like: &Tensor) -> Result<Tensor>;
}

impl IntoIndexValue for &Tensor {
    fn into_value(self, _like: &Tensor) -> Result<Tensor> {
        Ok(self.shallow_clone())
    }
}

impl<T: Into<Scalar>> IntoIndexValue for T {
    fn into_value(self, like: &Tensor) -> Result<Tensor> {
        // On the CPU, from where a kernel of any device takes a number.
        scalar_tensor_static(self.into(), like.dtype())
    }
}

/// A view or a copy of some elements, and the tensors that still have to be applied to it.
struct Sliced {
    tensor: Tensor,
    indices: Vec<Option<Tensor>>,
}

/// How many dimensions the index takes.
fn specified_dims(index: &TensorIndex) -> i64 {
    match index {
        TensorIndex::None | TensorIndex::Ellipsis | TensorIndex::Boolean(_) => 0,
        TensorIndex::Integer(_) | TensorIndex::Slice(_) => 1,
        TensorIndex::Tensor(tensor) => consumed_dims(tensor),
    }
}

/// A mask covers as many dimensions as it has, and a tensor of places one.
fn consumed_dims(tensor: &Tensor) -> i64 {
    let is_mask = matches!(tensor.dtype(), ScalarType::Bool | ScalarType::Byte);
    if is_mask { tensor.dim() } else { 1 }
}

fn apply_select(tensor: &Tensor, dim: i64, index: i64, position: usize) -> Result<Tensor> {
    torch_check_index!(
        tensor.dim() > 0,
        "invalid index of a 0-dim tensor. Use `tensor.item()` to convert a 0-dim tensor to a number"
    );
    let size = tensor.try_size(dim)?;
    torch_check_index!(
        -size <= index && index < size,
        "index {index} is out of bounds for dimension {position} with size {size}"
    );
    ops::select::call(tensor, dim, index)
}

fn apply_slice(tensor: &Tensor, dim: i64, slice: Slice) -> Result<Tensor> {
    let step = slice.step.unwrap_or(1);
    torch_check_value!(step != 0, "slice step cannot be zero");
    torch_check_value!(step > 0, "step must be greater than zero");
    if slice.start.unwrap_or(0) == 0 && slice.stop.is_none() && step == 1 {
        return Ok(tensor.shallow_clone());
    }
    ops::slice::call(tensor, dim, slice.start, slice.stop, step)
}

/// `true` keeps the new dimension, and `false` leaves nothing of it.
fn bool_to_indexing_tensor(like: &Tensor, value: bool) -> Result<Tensor> {
    let (dtype, device) = (Some(ScalarType::Long), Some(like.device()));
    ops::zeros::call(&[i64::from(value)], dtype, None, device, None)
}

impl Sliced {
    /// Applies the indices from the left (`applySlicing`). Tensors are only collected, because all of
    /// them together select the elements.
    fn new(tensor: &Tensor, indices: &[TensorIndex]) -> Result<Sliced> {
        let specified: i64 = indices.iter().map(specified_dims).sum();
        torch_check_index!(
            specified <= tensor.dim(),
            "too many indices for tensor of dimension {}",
            tensor.dim()
        );
        let missing = tensor.dim() - specified;
        let mut sliced = Sliced { tensor: tensor.shallow_clone(), indices: Vec::new() };
        let mut dim = 0;
        for (position, index) in indices.iter().enumerate() {
            match index {
                TensorIndex::Integer(index) => {
                    sliced.tensor = apply_select(&sliced.tensor, dim, *index, position)?;
                }
                TensorIndex::Slice(slice) => {
                    sliced.tensor = apply_slice(&sliced.tensor, dim, *slice)?;
                    dim += 1;
                }
                TensorIndex::Ellipsis => dim += missing,
                TensorIndex::None => {
                    sliced.tensor = ops::unsqueeze::call(&sliced.tensor, dim)?;
                    dim += 1;
                }
                TensorIndex::Boolean(value) => sliced.record_bool(*value, &mut dim)?,
                TensorIndex::Tensor(index) => {
                    let dtype = index.dtype();
                    if index.dim() > 0 || !dtype.is_integral_type(true) {
                        sliced.record(index.shallow_clone(), &mut dim);
                    } else if matches!(dtype, ScalarType::Byte | ScalarType::Bool) {
                        sliced.record_bool(ops::item::call(index)?.to()?, &mut dim)?;
                    } else {
                        let index = ops::item::call(index)?.to()?;
                        sliced.tensor = apply_select(&sliced.tensor, dim, index, position)?;
                    }
                }
            }
        }
        Ok(sliced)
    }

    fn record(&mut self, index: Tensor, dim: &mut i64) {
        self.indices.resize_with(*dim as usize, || None);
        *dim += consumed_dims(&index);
        self.indices.push(Some(index));
    }

    fn record_bool(&mut self, value: bool, dim: &mut i64) -> Result<()> {
        self.tensor = ops::unsqueeze::call(&self.tensor, *dim)?;
        let index = bool_to_indexing_tensor(&self.tensor, value)?;
        self.record(index, dim);
        Ok(())
    }

    fn get(self, original: &Tensor) -> Result<Tensor> {
        if self.indices.is_empty() {
            // Even an index that selects everything gives another tensor.
            return if self.tensor.is_same(original) {
                ops::alias::call(&self.tensor)
            } else {
                Ok(self.tensor)
            };
        }
        ops::index::call(&self.tensor, &self.indices)
    }

    /// `converts`: whether a value of another type is converted when tensors select the elements. C++ does
    /// that and Python does not.
    fn put(self, value: &Tensor, converts: bool) -> Result<()> {
        if self.indices.is_empty() {
            return copy_to(&self.tensor, value);
        }
        let value = without_leading_ones(value)?;
        if !converts {
            ops::index_put_::call(&self.tensor, &self.indices, &value, false)?;
            return Ok(());
        }
        let value = ops::to_dtype::call(&value, self.tensor.dtype(), false, false, None)?;
        ops::index_put_::call(&self.tensor, &self.indices, &value, false)?;
        Ok(())
    }
}

/// Python drops leading dimensions of length one from a value that is assigned.
fn without_leading_ones(value: &Tensor) -> Result<Tensor> {
    let sizes = value.sizes();
    let first = sizes.iter().position(|size| *size != 1).unwrap_or(sizes.len());
    if first == 0 { Ok(value.shallow_clone()) } else { ops::view::call(value, &sizes[first..]) }
}

fn copy_to(target: &Tensor, value: &Tensor) -> Result<()> {
    if value.dim() == 0 && value.is_cpu() {
        ops::fill_::call(target, value)?;
        return Ok(());
    }
    let value = without_leading_ones(value)?;
    let sizes: DimVector = target.sizes();
    torch_check!(
        infer_size(&sizes, &value.sizes())? == sizes,
        "The expanded size of the tensor {sizes:?} must match the existing size {:?}",
        value.sizes()
    );
    ops::copy_::call(target, &value, false)?;
    Ok(())
}

impl Tensor {
    /// Some of the elements, like `x[...]` in Python. See the module
    /// [`tensor_indexing`](crate::tensor_indexing) for what an index can be.
    #[track_caller]
    pub fn i(&self, indices: impl IntoTensorIndices) -> Tensor {
        self.try_i(indices).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::i`], but returns the error.
    pub fn try_i(&self, indices: impl IntoTensorIndices) -> Result<Tensor> {
        Sliced::new(self, &indices.into_indices())?.get(self)
    }

    /// Changes some of the elements in place, like `x[...] = value` in Python. The value is a number
    /// or a tensor, and is broadcast and converted.
    #[track_caller]
    pub fn i_put_(&self, indices: impl IntoTensorIndices, value: impl IntoIndexValue) {
        self.try_i_put_(indices, value).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Tensor::i_put_`], but returns the error.
    pub fn try_i_put_(
        &self,
        indices: impl IntoTensorIndices,
        value: impl IntoIndexValue,
    ) -> Result<()> {
        let value = value.into_value(self)?;
        Sliced::new(self, &indices.into_indices())?.put(&value, true)
    }
}

/// `x[...] = value` with the rules of Python: where tensors select the elements, a value of another type
/// is an error.
#[doc(hidden)]
pub fn set_item_as_python(tensor: &Tensor, indices: &[TensorIndex], value: &Tensor) -> Result<()> {
    Sliced::new(tensor, indices)?.put(value, false)
}
