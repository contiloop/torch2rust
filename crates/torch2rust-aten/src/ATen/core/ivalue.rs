// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/core/ivalue.h (missing: Storage, ComplexDouble, UInt, symbolic numbers, Blob, Future, Await, Stream, Object, PyObject, Capsule, RRef, Quantizer, Generator, Enum, type, is, hash, equals, deepcopy, WeakIValue)
//   partial aten/src/ATen/core/ivalue_inl.h (missing: lists and dictionaries of one type, NamedTuple, Future, Await, Object, EnumHolder, toCustomClass)
//   partial aten/src/ATen/core/ivalue.cpp (missing: type, visit, getSubValues, overlaps, hash, equals, operator<<, deepcopy, repr)
//   partial aten/src/ATen/core/Dict.h (missing: typed keys and values, keys that are tensors, is, keyType, valueType)
//   merged  aten/src/ATen/core/Dict_inl.h
//   merged  aten/src/ATen/core/Dict.cpp

//! Values whose type is known only when the program runs, such as what a file contains.
//!
//! A `state_dict` is a [`Dict`] of tensors, numbers, and further lists and dictionaries:
//!
//! ```
//! # use torch2rust_aten::{Dict, IValue, Tensor};
//! let weight = Tensor::from_slice(&[1.0f32, 2.0], [2]);
//! let mut model = Dict::new();
//! model.insert("weight", &weight);
//! let checkpoint = IValue::from(Dict::from([
//!     ("model", IValue::from(model)),
//!     ("epoch", 3.into()),
//!     ("betas", (0.9, 0.999).into()),
//! ]));
//!
//! assert!(checkpoint["model"]["weight"].to_tensor().is_same(&weight));
//! assert_eq!(checkpoint["epoch"].to_int(), 3);
//! assert_eq!(checkpoint["betas"][1].to_double(), 0.999);
//! ```

use crate::Tensor;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ops::Index;
use std::sync::Arc;
use torch2rust_c10::{Device, DeviceType, Result, ScalarType, torch_error};

/// One of several kinds of values, which can contain others.
///
/// Unlike in the original, lists, tuples and dictionaries are values and not references: a clone has
/// entries of its own, and nothing can contain itself. A tensor in a clone is still the same tensor.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum IValue {
    #[default]
    None,
    Tensor(Tensor),
    /// A tensor that is a `torch.nn.Parameter` in Python. Everything that wants a tensor takes it too.
    Parameter(Tensor),
    Double(f64),
    Int(i64),
    Bool(bool),
    String(Arc<str>),
    Device(Device),
    /// The original keeps a data type as an `Int` and cannot tell them apart.
    ScalarType(ScalarType),
    List(Vec<IValue>),
    Tuple(Vec<IValue>),
    /// The shape of a tensor (`torch.Size`).
    Size(Vec<i64>),
    Dict(Dict),
}

/// Defines for a kind of value the question whether it is there and the two forms of access.
macro_rules! accessors {
    ($($is:ident, $to:ident, $try_to:ident, $name:literal, $result:ty, {$($pattern:pat => $value:expr),+};)*) => {
        impl IValue { $(
            #[doc = concat!("Whether [`IValue::", stringify!($to), "`] succeeds.")]
            pub fn $is(&self) -> bool {
                self.$try_to().is_ok()
            }

            #[doc = concat!("The ", $name, ". Panics for another kind of value.")]
            #[track_caller]
            pub fn $to(&self) -> $result {
                self.$try_to().unwrap_or_else(|error| panic!("{error}"))
            }

            #[doc = concat!("Like [`IValue::", stringify!($to), "`], but returns the error.")]
            pub fn $try_to(&self) -> Result<$result> {
                match self {
                    $($pattern => Ok($value),)+
                    other => Err(expected($name, other)),
                }
            }
        )* }
    };
}

#[cold]
fn expected(name: &str, found: &IValue) -> torch2rust_c10::Error {
    torch_error!(Runtime, "Expected {name} but got {}", found.tag_kind())
}

accessors! {
    is_tensor, to_tensor, try_to_tensor, "tensor", &Tensor,
        {IValue::Tensor(tensor) => tensor, IValue::Parameter(tensor) => tensor};
    is_int, to_int, try_to_int, "integer", i64, {IValue::Int(value) => *value};
    is_bool, to_bool, try_to_bool, "boolean", bool, {IValue::Bool(value) => *value};
    is_string, to_str, try_to_str, "string", &str, {IValue::String(text) => text};
    is_device, to_device, try_to_device, "device", Device, {IValue::Device(device) => *device};
    is_scalar_type, to_scalar_type, try_to_scalar_type, "data type", ScalarType,
        {IValue::ScalarType(dtype) => *dtype};
    is_list, to_list, try_to_list, "list", &[IValue], {IValue::List(items) => items};
    is_tuple, to_tuple, try_to_tuple, "tuple", &[IValue], {IValue::Tuple(items) => items};
    is_size, to_size, try_to_size, "size", &[i64], {IValue::Size(sizes) => sizes};
    is_dict, to_dict, try_to_dict, "dictionary", &Dict, {IValue::Dict(dict) => dict};
}

impl IValue {
    pub fn is_none(&self) -> bool {
        matches!(self, IValue::None)
    }

    /// Whether the value is a number with a fraction. [`IValue::to_double`] accepts integers too.
    pub fn is_double(&self) -> bool {
        matches!(self, IValue::Double(_))
    }

    /// The number. An integer counts as well, because Python programs write `lr=1` where they mean
    /// `1.0`. Panics for another kind of value.
    #[track_caller]
    pub fn to_double(&self) -> f64 {
        self.try_to_double().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`IValue::to_double`], but returns the error.
    pub fn try_to_double(&self) -> Result<f64> {
        match self {
            IValue::Double(value) => Ok(*value),
            IValue::Int(value) => Ok(*value as f64),
            other => Err(expected("number", other)),
        }
    }

    /// The dictionary without a copy. Panics for another kind of value.
    #[track_caller]
    pub fn into_dict(self) -> Dict {
        self.try_into_dict().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`IValue::into_dict`], but returns the error.
    pub fn try_into_dict(self) -> Result<Dict> {
        match self {
            IValue::Dict(dict) => Ok(dict),
            other => Err(expected("dictionary", &other)),
        }
    }

    /// The items of a list or a tuple without a copy. Panics for another kind of value.
    #[track_caller]
    pub fn into_items(self) -> Vec<IValue> {
        self.try_into_items().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`IValue::into_items`], but returns the error.
    pub fn try_into_items(self) -> Result<Vec<IValue>> {
        match self {
            IValue::List(items) | IValue::Tuple(items) => Ok(items),
            other => Err(expected("list or tuple", &other)),
        }
    }

    /// The value for a key of a dictionary, or the item of a list or tuple at a position from 0 on.
    /// Panics if there is none; so does `value[key]`, which is the same.
    #[track_caller]
    pub fn at(&self, key: impl Into<DictKey>) -> &IValue {
        self.try_at(key).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`IValue::at`], but returns the error: `Key` or `Index` if there is no such value, and
    /// `Type` for a value that contains no others.
    pub fn try_at(&self, key: impl Into<DictKey>) -> Result<&IValue> {
        match (self, key.into()) {
            (IValue::Dict(dict), key) => dict.try_at(key),
            (IValue::List(items) | IValue::Tuple(items), DictKey::Int(position)) => {
                let item = usize::try_from(position).ok().and_then(|position| items.get(position));
                item.ok_or_else(|| {
                    torch_error!(
                        Index,
                        "index {position} is out of range for {} items",
                        items.len()
                    )
                })
            }
            (other, key) => {
                Err(torch_error!(Type, "{} has no item for the key {key:?}", other.tag_kind()))
            }
        }
    }

    /// The name of the kind of value, for messages.
    pub fn tag_kind(&self) -> &'static str {
        match self {
            IValue::None => "None",
            IValue::Tensor(_) => "Tensor",
            IValue::Parameter(_) => "Parameter",
            IValue::Double(_) => "Double",
            IValue::Int(_) => "Int",
            IValue::Bool(_) => "Bool",
            IValue::String(_) => "String",
            IValue::Device(_) => "Device",
            IValue::ScalarType(_) => "ScalarType",
            IValue::List(_) => "List",
            IValue::Tuple(_) => "Tuple",
            IValue::Size(_) => "Size",
            IValue::Dict(_) => "Dict",
        }
    }
}

impl<K: Into<DictKey>> Index<K> for IValue {
    type Output = IValue;

    #[track_caller]
    fn index(&self, key: K) -> &IValue {
        self.at(key)
    }
}

macro_rules! from_values {
    ($($from:ty => |$value:ident| $result:expr;)*) => { $(
        impl From<$from> for IValue {
            fn from($value: $from) -> IValue {
                $result
            }
        }
    )* };
}

from_values! {
    Tensor => |tensor| IValue::Tensor(tensor);
    &Tensor => |tensor| IValue::Tensor(tensor.shallow_clone());
    f64 => |value| IValue::Double(value);
    f32 => |value| IValue::Double(value.into());
    i64 => |value| IValue::Int(value);
    i32 => |value| IValue::Int(value.into());
    u32 => |value| IValue::Int(value.into());
    bool => |value| IValue::Bool(value);
    &str => |text| IValue::String(text.into());
    String => |text| IValue::String(text.into());
    Device => |device| IValue::Device(device);
    DeviceType => |device| IValue::Device(device.into());
    ScalarType => |dtype| IValue::ScalarType(dtype);
    Dict => |dict| IValue::Dict(dict);
    &Dict => |dict| IValue::Dict(dict.clone());
    &IValue => |value| value.clone();
}

impl<T: Into<IValue>> From<Option<T>> for IValue {
    fn from(value: Option<T>) -> IValue {
        value.map_or(IValue::None, Into::into)
    }
}

/// A list.
impl<T: Into<IValue>> From<Vec<T>> for IValue {
    fn from(items: Vec<T>) -> IValue {
        items.into_iter().collect()
    }
}

/// A list.
impl<T: Into<IValue>> FromIterator<T> for IValue {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> IValue {
        IValue::List(items.into_iter().map(Into::into).collect())
    }
}

macro_rules! from_tuples {
    ($(($($name:ident $field:tt),+);)*) => { $(
        impl<$($name: Into<IValue>),+> From<($($name,)+)> for IValue {
            fn from(items: ($($name,)+)) -> IValue {
                IValue::Tuple(vec![$(items.$field.into()),+])
            }
        }
    )* };
}

from_tuples! {
    (A 0);
    (A 0, B 1);
    (A 0, B 1, C 2);
}

/// A key of a [`Dict`].
///
/// Numbers are the same key when Python takes them for the same: `true`, `1` and `1.0`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DictKey {
    Int(i64),
    Double(f64),
    Bool(bool),
    String(Arc<str>),
}

/// What two equal keys have in common.
#[derive(PartialEq, Eq, Hash)]
enum Canonical<'a> {
    Integer(i64),
    /// The bits of a number that is no `i64`.
    Fraction(u64),
    String(&'a str),
}

impl DictKey {
    /// The text of a key that is a string, such as the name of a parameter. Panics for a number.
    #[track_caller]
    pub fn to_str(&self) -> &str {
        self.try_to_str().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`DictKey::to_str`], but returns the error.
    pub fn try_to_str(&self) -> Result<&str> {
        match self {
            DictKey::String(text) => Ok(text),
            other => Err(torch_error!(Type, "expected a string as the key but got {other:?}")),
        }
    }

    fn canonical(&self) -> Canonical<'_> {
        const END: f64 = 9_223_372_036_854_775_808.0; // 2^63
        match self {
            DictKey::Int(value) => Canonical::Integer(*value),
            DictKey::Bool(value) => Canonical::Integer((*value).into()),
            DictKey::Double(value) if value.trunc() == *value && (-END..END).contains(value) => {
                Canonical::Integer(*value as i64)
            }
            DictKey::Double(value) => Canonical::Fraction(value.to_bits()),
            DictKey::String(text) => Canonical::String(text),
        }
    }
}

impl PartialEq for DictKey {
    fn eq(&self, other: &DictKey) -> bool {
        self.canonical() == other.canonical()
    }
}

impl Eq for DictKey {}

impl Hash for DictKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canonical().hash(state);
    }
}

macro_rules! from_keys {
    ($($from:ty => |$value:ident| $result:expr;)*) => { $(
        impl From<$from> for DictKey {
            fn from($value: $from) -> DictKey {
                $result
            }
        }
    )* };
}

from_keys! {
    &str => |text| DictKey::String(text.into());
    String => |text| DictKey::String(text.into());
    &String => |text| DictKey::String(text.as_str().into());
    i64 => |value| DictKey::Int(value);
    i32 => |value| DictKey::Int(value.into());
    // A place in memory never reaches 2^63.
    usize => |value| DictKey::Int(value as i64);
    f64 => |value| DictKey::Double(value);
    bool => |value| DictKey::Bool(value);
    &DictKey => |key| key.clone();
}

impl From<DictKey> for IValue {
    fn from(key: DictKey) -> IValue {
        match key {
            DictKey::Int(value) => IValue::Int(value),
            DictKey::Double(value) => IValue::Double(value),
            DictKey::Bool(value) => IValue::Bool(value),
            DictKey::String(text) => IValue::String(text),
        }
    }
}

/// A dictionary that keeps the order in which its keys were inserted.
///
/// The `state_dict` of a module also has [`Dict::metadata`].
#[derive(Debug, Clone, Default)]
pub struct Dict {
    entries: Vec<(DictKey, IValue)>,
    /// What only some dictionaries have, so that the others stay small.
    rest: Option<Box<Rest>>,
}

#[derive(Debug, Clone, Default)]
struct Rest {
    /// Where each key is, as soon as there are more than [`SEARCHED`] entries.
    places: Option<HashMap<DictKey, usize>>,
    metadata: Option<Dict>,
    is_ordered: bool,
    is_counter: bool,
}

// A value is as large as its largest kind, which are the string, the lists and the dictionary.
const _: () = assert!(size_of::<IValue>() <= 4 * size_of::<u64>());

/// Up to this many entries, looking at each key is as fast as a hash table and needs no memory.
const SEARCHED: usize = 8;

impl Dict {
    pub fn new() -> Dict {
        Dict::default()
    }

    /// An empty dictionary with memory for `capacity` entries.
    pub fn with_capacity(capacity: usize) -> Dict {
        Dict { entries: Vec::with_capacity(capacity), rest: None }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn place(&self, key: &DictKey) -> Option<usize> {
        match self.rest.as_ref().and_then(|rest| rest.places.as_ref()) {
            Some(places) => places.get(key).copied(),
            None => self.entries.iter().position(|(other, _)| other == key),
        }
    }

    /// What a `state_dict` says about its modules: a dictionary from the name of each module to
    /// `{"version": 1}` or another number. It is the attribute `_metadata` in Python.
    ///
    /// It is not one of the entries. [`Dict::len`], [`Dict::iter`] and the other methods do not see it.
    pub fn metadata(&self) -> Option<&Dict> {
        self.rest.as_ref()?.metadata.as_ref()
    }

    /// Replaces [`Dict::metadata`]; `None` removes it.
    pub fn set_metadata(&mut self, metadata: Option<Dict>) {
        if metadata.is_some() || self.rest.is_some() {
            self.rest.get_or_insert_default().metadata = metadata;
        }
    }

    /// Whether the dictionary is an `OrderedDict` in Python. Here, the entries of every dictionary have an
    /// order, so this only decides about the class in a file.
    pub fn is_ordered(&self) -> bool {
        self.rest.as_ref().is_some_and(|rest| rest.is_ordered || rest.metadata.is_some())
    }

    pub fn set_ordered(&mut self, is_ordered: bool) {
        if is_ordered || self.rest.is_some() {
            self.rest.get_or_insert_default().is_ordered = is_ordered;
        }
    }

    /// Whether the dictionary is a `collections.Counter` in Python.
    pub fn is_counter(&self) -> bool {
        self.rest.as_ref().is_some_and(|rest| rest.is_counter)
    }

    pub fn set_counter(&mut self, is_counter: bool) {
        if is_counter || self.rest.is_some() {
            self.rest.get_or_insert_default().is_counter = is_counter;
        }
    }

    /// Sets the value for a key and returns the one it had. A new key comes last; one that was there
    /// keeps its place (`insert_or_assign`).
    pub fn insert(&mut self, key: impl Into<DictKey>, value: impl Into<IValue>) -> Option<IValue> {
        let (key, value) = (key.into(), value.into());
        if let Some(place) = self.place(&key) {
            return Some(std::mem::replace(&mut self.entries[place].1, value));
        }
        match self.rest.as_mut().and_then(|rest| rest.places.as_mut()) {
            Some(places) => {
                places.insert(key.clone(), self.entries.len());
                self.entries.push((key, value));
            }
            None => {
                self.entries.push((key, value));
                self.find_places();
            }
        }
        None
    }

    /// Notes where each key is, or forgets it if there are only a few.
    fn find_places(&mut self) {
        if self.entries.len() > SEARCHED {
            let keys = self.entries.iter().enumerate();
            let places = keys.map(|(place, (key, _))| (key.clone(), place)).collect();
            self.rest.get_or_insert_default().places = Some(places);
        } else if let Some(rest) = &mut self.rest {
            rest.places = None;
        }
    }

    /// Takes a key out and keeps the order of the others (`erase`). Takes time in proportion to the
    /// number of entries.
    pub fn remove(&mut self, key: impl Into<DictKey>) -> Option<IValue> {
        let place = self.place(&key.into())?;
        let (_, value) = self.entries.remove(place);
        self.find_places();
        Some(value)
    }

    pub fn contains_key(&self, key: impl Into<DictKey>) -> bool {
        self.place(&key.into()).is_some()
    }

    /// The value for a key, if there is one (`find`).
    pub fn get(&self, key: impl Into<DictKey>) -> Option<&IValue> {
        self.place(&key.into()).map(|place| &self.entries[place].1)
    }

    pub fn get_mut(&mut self, key: impl Into<DictKey>) -> Option<&mut IValue> {
        self.place(&key.into()).map(|place| &mut self.entries[place].1)
    }

    /// The value for a key. Panics if there is none; so does `dict[key]`, which is the same.
    #[track_caller]
    pub fn at(&self, key: impl Into<DictKey>) -> &IValue {
        self.try_at(key).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Dict::at`], but returns the error, which has the kind `Key`.
    pub fn try_at(&self, key: impl Into<DictKey>) -> Result<&IValue> {
        let key = key.into();
        let place = self.place(&key).ok_or_else(|| torch_error!(Key, "there is no key {key:?}"))?;
        Ok(&self.entries[place].1)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&DictKey, &IValue)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }

    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&DictKey, &mut IValue)> {
        self.entries.iter_mut().map(|(key, value)| (&*key, value))
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &DictKey> {
        self.entries.iter().map(|(key, _)| key)
    }

    pub fn values(&self) -> impl ExactSizeIterator<Item = &IValue> {
        self.entries.iter().map(|(_, value)| value)
    }
}

impl<K: Into<DictKey>> Index<K> for Dict {
    type Output = IValue;

    #[track_caller]
    fn index(&self, key: K) -> &IValue {
        self.at(key)
    }
}

impl<K: Into<DictKey>, V: Into<IValue>> Extend<(K, V)> for Dict {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, entries: I) {
        for (key, value) in entries {
            self.insert(key, value);
        }
    }
}

impl<K: Into<DictKey>, V: Into<IValue>> FromIterator<(K, V)> for Dict {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(entries: I) -> Dict {
        let mut dict = Dict::new();
        dict.extend(entries);
        dict
    }
}

impl<K: Into<DictKey>, V: Into<IValue>, const N: usize> From<[(K, V); N]> for Dict {
    fn from(entries: [(K, V); N]) -> Dict {
        entries.into_iter().collect()
    }
}

impl IntoIterator for Dict {
    type Item = (DictKey, IValue);
    type IntoIter = std::vec::IntoIter<(DictKey, IValue)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a> IntoIterator for &'a Dict {
    type Item = (&'a DictKey, &'a IValue);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (DictKey, IValue)>,
        fn(&'a (DictKey, IValue)) -> (&'a DictKey, &'a IValue),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(key, value)| (key, value))
    }
}
