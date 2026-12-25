// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/_utils/collate.py (missing: in Rust what only the Python package has: default_collate_fn_map, arrays of NumPy)
//   merged  torch/csrc/api/include/torch/data/transforms/collate.h
//   merged  torch/csrc/api/include/torch/data/transforms/stack.h

//! Turns the items of a batch into tensors.

use crate::dataset::{Dataset, try_map};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::hash::{BuildHasher, Hash};
use torch2rust_aten::{Tensor, functions};
use torch2rust_c10::{Result, torch_check, torch_check_index, torch_error};

/// Items that [`default_collate`] can turn into a batch.
///
/// | item | batch |
/// |---|---|
/// | [`Tensor`] | a tensor with one more dimension in front |
/// | `f64` | a tensor of `float64` |
/// | `f32` | a tensor of `float32`, like `numpy.float32` in Python |
/// | integers of any size | a tensor of `int64` |
/// | `bool` | a tensor of `bool` |
/// | `String`, `&'static str` | a vector with the texts |
/// | `(A, B)`, `[A; N]`, `Vec<A>` | the same with a batch in each place; the original turns tuples into lists |
/// | `HashMap<K, A>`, `BTreeMap<K, A>` | the same with a batch for each key |
///
/// A structure can have a batch of its own:
///
/// ```
/// use torch2rust_aten::Tensor;
/// use torch2rust_c10::Result;
/// use torch2rust_data::{Collate, default_collate};
///
/// struct Example {
///     data: Tensor,
///     target: i64,
/// }
///
/// struct Examples {
///     data: Tensor,
///     target: Tensor,
/// }
///
/// impl Collate for Example {
///     type Batch = Examples;
///
///     fn collate(batch: Vec<Example>) -> Result<Examples> {
///         let (data, target) =
///             Collate::collate(batch.into_iter().map(|x| (x.data, x.target)).collect())?;
///         Ok(Examples { data, target })
///     }
///
///     fn convert(self) -> Result<Examples> {
///         let (data, target) = (self.data, self.target).convert()?;
///         Ok(Examples { data, target })
///     }
/// }
/// # torch2rust_cpu::register();
/// let example = |target| Example { data: Tensor::from_slice(&[0.5f32; 4], [4]), target };
/// let batch = default_collate(vec![example(3), example(7)]);
/// assert_eq!((batch.data.sizes()[0], batch.target.to_vec::<i64>()), (2, vec![3, 7]));
/// ```
pub trait Collate: Sized {
    type Batch;

    /// Makes a batch of items. An `Index` error if there are none.
    fn collate(batch: Vec<Self>) -> Result<Self::Batch>;

    /// Turns a single item into tensors without a dimension for the batch (`default_convert`). A
    /// loader with `batch_size: None` calls it.
    ///
    /// The original leaves numbers and texts as they are. Here the type cannot depend on
    /// the options of the loader, so a number becomes a tensor without dimensions, and a text a
    /// vector with one element.
    fn convert(self) -> Result<Self::Batch>;
}

/// Puts the items of a batch into tensors with one more dimension. See [`Collate`].
///
/// ```
/// use torch2rust_data::default_collate;
///
/// let (numbers, names) = default_collate(vec![(1.5f64, "one"), (2.5, "two")]);
/// assert_eq!(numbers.to_vec::<f64>(), [1.5, 2.5]);
/// assert_eq!(names, ["one", "two"]);
/// ```
#[track_caller]
pub fn default_collate<T: Collate>(batch: Vec<T>) -> T::Batch {
    try_default_collate(batch).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`default_collate`], but returns the error: `Index` for a batch without items, `Runtime`
/// for tensors or lists of different sizes, `Key` for maps with different keys, and `Value` for an
/// integer beyond `int64`.
pub fn try_default_collate<T: Collate>(batch: Vec<T>) -> Result<T::Batch> {
    torch_check_index!(!batch.is_empty(), "a batch needs at least one item");
    T::collate(batch)
}

impl Collate for Tensor {
    type Batch = Tensor;

    fn collate(batch: Vec<Tensor>) -> Result<Tensor> {
        functions::try_stack(&batch)
    }

    fn convert(self) -> Result<Tensor> {
        Ok(self)
    }
}

macro_rules! elements {
    ($($number:ty),*) => { $(
        impl Collate for $number {
            type Batch = Tensor;

            fn collate(batch: Vec<$number>) -> Result<Tensor> {
                Tensor::try_from_slice(&batch, [batch.len() as i64])
            }

            fn convert(self) -> Result<Tensor> {
                Tensor::try_from_slice(&[self], [])
            }
        }
    )* };
}

elements!(f32, f64, bool, i64);

/// Python has one type of integers, so the size of an integer in Rust means nothing here either.
macro_rules! other_integers {
    ($($number:ty),*) => { $(
        impl Collate for $number {
            type Batch = Tensor;

            fn collate(batch: Vec<$number>) -> Result<Tensor> {
                i64::collate(batch.into_iter().map(to_i64).collect::<Result<_>>()?)
            }

            fn convert(self) -> Result<Tensor> {
                to_i64(self)?.convert()
            }
        }
    )* };
}

other_integers!(i8, i16, i32, i128, isize, u8, u16, u32, u64, u128, usize);

fn to_i64(number: impl TryInto<i64> + Copy + Debug) -> Result<i64> {
    number.try_into().map_err(|_| torch_error!(Value, "{number:?} is too large for int64"))
}

macro_rules! texts {
    ($($text:ty),*) => { $(
        impl Collate for $text {
            type Batch = Vec<$text>;

            fn collate(batch: Vec<$text>) -> Result<Vec<$text>> {
                Ok(batch)
            }

            fn convert(self) -> Result<Vec<$text>> {
                Ok(vec![self])
            }
        }
    )* };
}

texts!(String, &'static str);

macro_rules! tuples {
    ($(($($item:ident $place:tt),+))*) => { $(
        #[allow(non_snake_case, reason = "each list has the name of the type in it")]
        impl<$($item: Collate),+> Collate for ($($item,)+) {
            type Batch = ($($item::Batch,)+);

            fn collate(batch: Vec<Self>) -> Result<Self::Batch> {
                $(let mut $item = Vec::with_capacity(batch.len());)+
                for item in batch {
                    $($item.push(item.$place);)+
                }
                Ok(($($item::collate($item)?,)+))
            }

            fn convert(self) -> Result<Self::Batch> {
                Ok(($(self.$place.convert()?,)+))
            }
        }
    )* };
}

tuples! {
    (A 0)
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, D 3)
    (A 0, B 1, C 2, D 3, E 4)
    (A 0, B 1, C 2, D 3, E 4, F 5)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7)
}

impl<T: Collate, const N: usize> Collate for [T; N] {
    type Batch = [T::Batch; N];

    fn collate(batch: Vec<[T; N]>) -> Result<[T::Batch; N]> {
        let mut columns: [Vec<T>; N] = std::array::from_fn(|_| Vec::with_capacity(batch.len()));
        for item in batch {
            columns.iter_mut().zip(item).for_each(|(column, value)| column.push(value));
        }
        try_map(columns, T::collate)
    }

    fn convert(self) -> Result<[T::Batch; N]> {
        try_map(self, T::convert)
    }
}

impl<T: Collate> Collate for Vec<T> {
    type Batch = Vec<T::Batch>;

    fn collate(batch: Vec<Vec<T>>) -> Result<Vec<T::Batch>> {
        let size = batch.first().map_or(0, Vec::len);
        torch_check!(
            batch.iter().all(|item| item.len() == size),
            "each element in list of batch should be of equal size"
        );
        let mut columns: Vec<Vec<T>> = (0..size).map(|_| Vec::with_capacity(batch.len())).collect();
        for item in batch {
            columns.iter_mut().zip(item).for_each(|(column, value)| column.push(value));
        }
        columns.into_iter().map(T::collate).collect()
    }

    fn convert(self) -> Result<Vec<T::Batch>> {
        self.into_iter().map(T::convert).collect()
    }
}

/// The first map says which keys the batch has. `remove` takes the value of a key out of a map.
fn collate_maps<M, K, V, B>(batch: Vec<M>, remove: impl Fn(&mut M, &K) -> Option<V>) -> Result<B>
where
    M: IntoIterator<Item = (K, V)>,
    K: Debug,
    V: Collate,
    B: FromIterator<(K, V::Batch)>,
{
    let mut batch = batch.into_iter();
    let first = batch.next().into_iter().flatten();
    let mut columns: Vec<(K, Vec<V>)> = first.map(|(key, value)| (key, vec![value])).collect();
    for mut item in batch {
        for (key, column) in &mut columns {
            let value = remove(&mut item, key);
            column.push(value.ok_or_else(|| torch_error!(Key, "{key:?}"))?);
        }
    }
    columns.into_iter().map(|(key, column)| Ok((key, V::collate(column)?))).collect()
}

fn convert_map<K, V: Collate, B: FromIterator<(K, V::Batch)>>(
    item: impl IntoIterator<Item = (K, V)>,
) -> Result<B> {
    item.into_iter().map(|(key, value)| Ok((key, value.convert()?))).collect()
}

impl<K, V, S> Collate for HashMap<K, V, S>
where
    K: Eq + Hash + Debug,
    V: Collate,
    S: BuildHasher + Default,
{
    type Batch = HashMap<K, V::Batch, S>;

    fn collate(batch: Vec<Self>) -> Result<Self::Batch> {
        collate_maps(batch, |item, key| item.remove(key))
    }

    fn convert(self) -> Result<Self::Batch> {
        convert_map(self)
    }
}

impl<K: Ord + Debug, V: Collate> Collate for BTreeMap<K, V> {
    type Batch = BTreeMap<K, V::Batch>;

    fn collate(batch: Vec<Self>) -> Result<Self::Batch> {
        collate_maps(batch, |item, key| item.remove(key))
    }

    fn convert(self) -> Result<Self::Batch> {
        convert_map(self)
    }
}

/// The function that makes a batch of the items that a loader fetched.
///
/// Every closure from `Vec<T>` to `Result<B>` is one. With `batch_size: None` it gets a vector with
/// one item, where the original passes the item itself.
pub trait CollateFn<T>: Send + Sync + 'static {
    /// It is made by a worker and used by the main thread.
    type Batch: Send + 'static;

    fn collate(&self, batch: Vec<T>) -> Result<Self::Batch>;

    /// Called instead of [`CollateFn::collate`] when the loader makes no batches.
    fn convert(&self, item: T) -> Result<Self::Batch>;

    /// The batch, if the dataset can make it itself. Else the loader fetches the items.
    fn get_batch<D: Dataset<Item = T>>(
        &self,
        _dataset: &D,
        _indices: &[usize],
    ) -> Option<Result<Self::Batch>> {
        None
    }
}

impl<T, B, F> CollateFn<T> for F
where
    F: Fn(Vec<T>) -> Result<B> + Send + Sync + 'static,
    B: Send + 'static,
{
    type Batch = B;

    fn collate(&self, batch: Vec<T>) -> Result<B> {
        self(batch)
    }

    fn convert(&self, item: T) -> Result<B> {
        self(vec![item])
    }
}

/// [`default_collate`] as the `collate_fn` of a loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultCollate;

impl<T: Collate> CollateFn<T> for DefaultCollate
where
    T::Batch: Send + 'static,
{
    type Batch = T::Batch;

    fn collate(&self, batch: Vec<T>) -> Result<T::Batch> {
        try_default_collate(batch)
    }

    fn convert(&self, item: T) -> Result<T::Batch> {
        item.convert()
    }

    fn get_batch<D: Dataset<Item = T>>(
        &self,
        dataset: &D,
        indices: &[usize],
    ) -> Option<Result<T::Batch>> {
        dataset.get_batch(indices)
    }
}
