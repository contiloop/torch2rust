// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_weights_only_unpickler.py (missing: names that the user adds, get_globals_in_pkl, sets, bytes, complex numbers, layouts, sparse and quantized and nested and meta tensors, subclasses and attributes of tensors)

//! Turns a pickle into a value without running anything that it contains.
//!
//! A pickle is a program for a machine with a stack. This machine knows only the operations that
//! PyTorch writes, and only the names in [`get_allowed_globals`]. A name stands for one of the few
//! things in [`Global`] that the machine does itself. No other name is ever looked up, and there is no
//! way to add one.
//!
//! # Limits
//!
//! The pickle may come from anybody, so its size limits everything that the machine does:
//!
//! - Each operation takes constant time, or time in proportion to what it takes from the stack or
//!   copies into a Counter. These copies share the limit on the size of the final value.
//! - Lists, tuples and dictionaries refer to each other by number while the machine runs, as objects do
//!   in Python. Neither a deep value nor one that contains itself needs recursion then.
//! - Only at the end does [`Machine::value`] copy the result into an [`IValue`]. It limits the depth, and
//!   how much the value may grow because the pickle uses the same object in several places.

use crate::caffe2::serialize::inline_container::shorten;
use crate::torch::pickle::{MAX_DEPTH, METADATA, opcode::*};
use crate::torch::utils::{
    MAX_DIMS, TypedStorage, rebuild_parameter, rebuild_tensor_v2, rebuild_tensor_v3,
};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};
use torch2rust_aten::{Dict, DictKey, IValue, Tensor};
use torch2rust_c10::{Device, Error, Result, ScalarType, torch_error};

/// What a name in a file can stand for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Global {
    OrderedDict,
    Counter,
    Size,
    Device,
    RebuildTensorV2,
    RebuildTensorV3,
    RebuildParameter,
    Dtype(ScalarType),
    /// The type of a storage, which says what the type of its elements is.
    Storage(ScalarType),
}

/// Every name that a file may contain.
fn get_allowed_globals() -> &'static HashMap<String, Global> {
    static ALLOWED: LazyLock<HashMap<String, Global>> = LazyLock::new(|| {
        use ScalarType::*;
        let names = [
            ("collections.OrderedDict", Global::OrderedDict),
            ("collections.Counter", Global::Counter),
            ("torch.Size", Global::Size),
            ("torch.device", Global::Device),
            ("torch._utils._rebuild_tensor_v2", Global::RebuildTensorV2),
            ("torch._utils._rebuild_tensor_v3", Global::RebuildTensorV3),
            ("torch._utils._rebuild_parameter", Global::RebuildParameter),
            ("torch.storage.UntypedStorage", Global::Storage(Byte)),
        ];
        let storages = [
            Byte,
            Char,
            Short,
            Int,
            Long,
            Half,
            Float,
            Double,
            ComplexFloat,
            ComplexDouble,
            Bool,
            QInt8,
            QUInt8,
            QInt32,
            BFloat16,
            QUInt4x2,
            QUInt2x4,
        ];
        let names = names.map(|(name, global)| (name.to_owned(), global)).into_iter();
        let storages = storages.map(|t| (format!("torch.{t}Storage"), Global::Storage(t)));
        let dtypes =
            ScalarType::ALL.iter().map(|t| (format!("torch.{}", t.name()), Global::Dtype(*t)));
        names.chain(storages).chain(dtypes).collect()
    });
    &ALLOWED
}

/// A storage that a pickle refers to.
#[derive(Debug, Clone, Copy)]
pub struct PersistentId<'a> {
    pub dtype: ScalarType,
    pub key: &'a str,
    /// The device where it was when the file was written.
    pub location: &'a str,
    pub numel: i64,
}

type PersistentLoad<'a> = dyn FnMut(PersistentId) -> Result<TypedStorage> + 'a;

/// Runs the pickle. `persistent_load` provides the storages.
pub fn load(pickle: &[u8], persistent_load: &mut PersistentLoad) -> Result<IValue> {
    let mut machine = Machine::new(pickle);
    let result = machine.run(persistent_load)?;
    let mut copies = machine.copies;
    machine.value(&result, 0, &mut copies)
}

#[cold]
fn failed(why: impl std::fmt::Display) -> Error {
    torch_error!(Unpickling, "Weights only load failed. {why}")
}

macro_rules! check {
    ($cond:expr, $($message:tt)+) => {
        if !$cond {
            return Err(failed(format_args!($($message)+)));
        }
    };
}

/// A value on the stack. Lists, tuples and dictionaries are places in [`Machine::sequences`] and
/// [`Machine::dicts`].
#[derive(Debug, Clone)]
enum Object {
    None,
    Bool(bool),
    Int(i64),
    Double(f64),
    String(Arc<str>),
    Device(Device),
    Global(Global),
    Storage(TypedStorage),
    Tensor(Tensor),
    Parameter(Tensor),
    Tuple(usize),
    /// A tuple of integers that is a `torch.Size`.
    Size(usize),
    List(usize),
    Dict(usize),
    /// A dictionary of numbers that is a `collections.Counter`.
    Counter(usize),
}

impl Object {
    fn kind(&self) -> &'static str {
        match self {
            Object::None => "None",
            Object::Bool(_) => "a boolean",
            Object::Int(_) => "an integer",
            Object::Double(_) => "a number",
            Object::String(_) => "a string",
            Object::Device(_) => "a device",
            Object::Global(Global::Dtype(_)) => "a data type",
            Object::Global(_) => "a class or function",
            Object::Storage(_) => "a storage",
            Object::Tensor(_) => "a tensor",
            Object::Parameter(_) => "a parameter",
            Object::Tuple(_) => "a tuple",
            Object::Size(_) => "a size",
            Object::List(_) => "a list",
            Object::Dict(_) => "a dictionary",
            Object::Counter(_) => "a Counter",
        }
    }
}

#[derive(Debug, Default)]
struct DictObject {
    /// In the order of the pickle. A key may come several times, and the last one counts.
    entries: Vec<(Object, Object)>,
    is_ordered_dict: bool,
}

#[derive(Default)]
struct Machine<'a> {
    rest: &'a [u8],
    copies: usize,
    stack: Vec<Object>,
    /// The height of the stack at each open mark. Operations do not reach below the last one.
    marks: Vec<usize>,
    memo: HashMap<u32, Object>,
    /// The items of lists and tuples.
    sequences: Vec<Vec<Object>>,
    dicts: Vec<DictObject>,
    /// The value for the key `_metadata` in those dictionaries that have it. A state can be large and
    /// be set many times, so nobody may search it.
    metadata_entries: HashMap<usize, Object>,
    /// The dictionary that is the attribute `_metadata`, for each `OrderedDict` that has it.
    metadata: HashMap<usize, usize>,
}

impl<'a> Machine<'a> {
    fn new(pickle: &'a [u8]) -> Self {
        // Each object takes at least a byte. Allow common sharing of small tuples and lists.
        Self {
            rest: pickle,
            copies: pickle.len().saturating_mul(4).saturating_add(8192),
            ..Self::default()
        }
    }

    fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        let ends = || failed("The pickle ends too early.");
        let (taken, rest) = self.rest.split_at_checked(count).ok_or_else(ends)?;
        self.rest = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let taken = self.bytes(N)?;
        Ok(taken.try_into().expect("the length is N"))
    }

    fn byte(&mut self) -> Result<u8> {
        self.array().map(|[byte]| byte)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn line(&mut self) -> Result<&'a str> {
        let end = self.rest.iter().position(|byte| *byte == b'\n');
        let line = self.bytes(end.ok_or_else(|| failed("The pickle ends too early."))?)?;
        self.bytes(1)?;
        text(line)
    }

    fn pop(&mut self) -> Result<Object> {
        let floor = self.marks.last().copied().unwrap_or(0);
        check!(self.stack.len() > floor, "The pickle takes a value from an empty stack.");
        Ok(self.stack.pop().expect("the stack is higher than the mark"))
    }

    fn top(&self) -> Result<&Object> {
        let floor = self.marks.last().copied().unwrap_or(0);
        self.stack[floor..].last().ok_or_else(|| failed("The pickle uses an empty stack."))
    }

    fn pop_mark(&mut self) -> Result<Vec<Object>> {
        let mark =
            self.marks.pop().ok_or_else(|| failed("The pickle has no mark to go back to."))?;
        Ok(self.stack.split_off(mark))
    }

    fn new_sequence(&mut self, items: Vec<Object>) -> usize {
        self.sequences.push(items);
        self.sequences.len() - 1
    }

    fn push_tuple(&mut self, items: Vec<Object>) {
        let tuple = self.new_sequence(items);
        self.stack.push(Object::Tuple(tuple));
    }

    /// Replaces the last `len` values by a tuple of them.
    fn tuple_of_last(&mut self, len: usize) -> Result<()> {
        let mut items = Vec::with_capacity(len);
        for _ in 0..len {
            items.push(self.pop()?);
        }
        items.reverse();
        self.push_tuple(items);
        Ok(())
    }

    fn new_dict(&mut self, is_ordered_dict: bool) -> Object {
        self.dicts.push(DictObject { entries: Vec::new(), is_ordered_dict });
        Object::Dict(self.dicts.len() - 1)
    }

    fn run(&mut self, persistent_load: &mut PersistentLoad) -> Result<Object> {
        loop {
            match self.byte()? {
                PROTO => {
                    self.byte()?;
                }
                STOP => return self.pop(),
                MARK => self.marks.push(self.stack.len()),
                NONE => self.stack.push(Object::None),
                NEWTRUE => self.stack.push(Object::Bool(true)),
                NEWFALSE => self.stack.push(Object::Bool(false)),
                BININT => {
                    let value = i32::from_le_bytes(self.array()?);
                    self.stack.push(Object::Int(value.into()));
                }
                BININT1 => {
                    let value = self.byte()?;
                    self.stack.push(Object::Int(value.into()));
                }
                BININT2 => {
                    let value = u16::from_le_bytes(self.array()?);
                    self.stack.push(Object::Int(value.into()));
                }
                LONG1 => {
                    let size = self.byte()?;
                    let value = decode_long(self.bytes(size.into())?)?;
                    self.stack.push(Object::Int(value));
                }
                BINFLOAT => {
                    let value = f64::from_be_bytes(self.array()?);
                    self.stack.push(Object::Double(value));
                }
                BINUNICODE => {
                    let size = self.u32()?;
                    let text = text(self.bytes(size as usize)?)?;
                    self.stack.push(Object::String(text.into()));
                }
                SHORT_BINSTRING => {
                    let size = self.byte()?;
                    let text = text(self.bytes(size.into())?)?;
                    self.stack.push(Object::String(text.into()));
                }
                EMPTY_TUPLE => self.push_tuple(Vec::new()),
                TUPLE1 => self.tuple_of_last(1)?,
                TUPLE2 => self.tuple_of_last(2)?,
                TUPLE3 => self.tuple_of_last(3)?,
                TUPLE => {
                    let items = self.pop_mark()?;
                    self.push_tuple(items);
                }
                EMPTY_LIST => {
                    let list = self.new_sequence(Vec::new());
                    self.stack.push(Object::List(list));
                }
                APPEND => {
                    let item = self.pop()?;
                    self.top_list()?.push(item);
                }
                APPENDS => {
                    let items = self.pop_mark()?;
                    self.top_list()?.extend(items);
                }
                EMPTY_DICT => {
                    let dict = self.new_dict(false);
                    self.stack.push(dict);
                }
                SETITEM => {
                    let (value, key) = (self.pop()?, self.pop()?);
                    let dict = self.top_dict()?;
                    self.set_item(dict, key, value);
                }
                SETITEMS => {
                    let items = self.pop_mark()?;
                    check!(items.len() % 2 == 0, "The pickle has a key without a value.");
                    let mut items = items.into_iter();
                    let dict = self.top_dict()?;
                    while let (Some(key), Some(value)) = (items.next(), items.next()) {
                        self.set_item(dict, key, value);
                    }
                }
                GLOBAL => {
                    let (module, name) = (self.line()?, self.line()?);
                    let global = find_class(module, name)?;
                    self.stack.push(Object::Global(global));
                }
                REDUCE => {
                    let (arguments, function) = (self.pop()?, self.pop()?);
                    let result = self.call(&function, &arguments)?;
                    self.stack.push(result);
                }
                NEWOBJ => {
                    use Global::*;
                    let (arguments, class) = (self.pop()?, self.pop()?);
                    let is_class =
                        matches!(class, Object::Global(OrderedDict | Counter | Size | Device));
                    check!(is_class, "The pickle creates an object of {}.", class.kind());
                    let result = self.call(&class, &arguments)?;
                    self.stack.push(result);
                }
                BUILD => {
                    let state = self.pop()?;
                    self.set_attributes(&state)?;
                }
                BINPERSID => {
                    let id = self.pop()?;
                    let storage = persistent_load(self.persistent_id(&id)?)?;
                    self.stack.push(Object::Storage(storage));
                }
                BINGET => {
                    let number = self.byte()?;
                    self.recall(number.into())?;
                }
                LONG_BINGET => {
                    let number = self.u32()?;
                    self.recall(number)?;
                }
                BINPUT => {
                    let number = self.byte()?;
                    self.memo.insert(number.into(), self.top()?.clone());
                }
                LONG_BINPUT => {
                    let number = self.u32()?;
                    self.memo.insert(number, self.top()?.clone());
                }
                other => {
                    return Err(failed(format_args!(
                        "Unsupported operand {other}. torch2rust reads what torch.save writes with \
                         pickle_protocol=2."
                    )));
                }
            }
        }
    }

    fn recall(&mut self, number: u32) -> Result<()> {
        let object = self.memo.get(&number).cloned();
        let object = object.ok_or_else(|| {
            failed(format_args!("The pickle refers to an object {number} that it does not have."))
        })?;
        self.stack.push(object);
        Ok(())
    }

    fn top_list(&mut self) -> Result<&mut Vec<Object>> {
        match self.top()? {
            Object::List(list) => {
                let list = *list;
                Ok(&mut self.sequences[list])
            }
            other => {
                Err(failed(format_args!("Can only append to lists, but got {}.", other.kind())))
            }
        }
    }

    /// Adds the attributes in `state` to the `OrderedDict` on top of the stack. Only `_metadata` has a
    /// place in a [`Dict`]; the others are dropped.
    fn set_attributes(&mut self, state: &Object) -> Result<()> {
        let (state, target) = match (state, self.top()?) {
            (Object::Dict(state), Object::Dict(target)) if self.dicts[*target].is_ordered_dict => {
                (*state, *target)
            }
            (state, target) => {
                return Err(failed(format_args!(
                    "Only an OrderedDict can have attributes, but the pickle gives {} to {}.",
                    state.kind(),
                    target.kind()
                )));
            }
        };
        match self.metadata_entries.get(&state) {
            Some(Object::Dict(metadata)) => {
                self.metadata.insert(target, *metadata);
            }
            Some(_) => {
                self.metadata.remove(&target);
            }
            None => {}
        }
        Ok(())
    }

    fn set_item(&mut self, dict: usize, key: Object, value: Object) {
        if matches!(&key, Object::String(name) if &**name == METADATA) {
            self.metadata_entries.insert(dict, value.clone());
        }
        self.dicts[dict].entries.push((key, value));
    }

    fn top_dict(&self) -> Result<usize> {
        match self.top()? {
            Object::Dict(dict) | Object::Counter(dict) => Ok(*dict),
            other => Err(failed(format_args!(
                "Can only set an item of a dictionary, but got {}.",
                other.kind()
            ))),
        }
    }

    /// The reference to a storage: `("storage", type, key, location, numel)`.
    fn persistent_id(&self, id: &Object) -> Result<PersistentId<'_>> {
        if let Object::Tuple(id) = id
            && let [
                Object::String(kind),
                Object::Global(Global::Storage(dtype)),
                Object::String(key),
                Object::String(location),
                Object::Int(numel),
            ] = &self.sequences[*id][..]
            && &**kind == "storage"
        {
            return Ok(PersistentId { dtype: *dtype, key, location, numel: *numel });
        }
        Err(failed("Only references to storages are allowed, and this pickle has another one."))
    }

    /// Does what a name stands for.
    fn call(&mut self, function: &Object, arguments: &Object) -> Result<Object> {
        let Object::Global(function) = function else {
            return Err(failed(format_args!("The pickle tries to call {}.", function.kind())));
        };
        let Object::Tuple(arguments) = arguments else {
            let kind = arguments.kind();
            return Err(failed(format_args!(
                "The arguments of a call are {kind} and not a tuple."
            )));
        };
        let wrong = || failed(format_args!("The pickle calls {function:?} with wrong arguments."));
        let arguments = &self.sequences[*arguments][..];
        match (function, arguments) {
            (Global::OrderedDict, []) => Ok(self.new_dict(true)),
            (Global::Counter, [] | [Object::Dict(_)]) => {
                let mut counter = DictObject::default();
                if let [Object::Dict(source)] = arguments {
                    // Charge both key and value before allocating, even if STOP never returns this
                    // Counter. Cloning an Object keeps references to nested containers by number.
                    let entries = &self.dicts[*source].entries;
                    self.copies = self.copies.checked_sub(2 * entries.len()).ok_or_else(|| {
                        failed("The pickle copies too many entries into Counters.")
                    })?;
                    counter.entries = entries.clone();
                }
                self.dicts.push(counter);
                Ok(Object::Counter(self.dicts.len() - 1))
            }
            (Global::Size, [Object::Tuple(sizes)]) => {
                self.ints(&Object::Tuple(*sizes))?;
                Ok(Object::Size(*sizes))
            }
            (Global::Device, [Object::String(name)]) => name.parse().map(Object::Device),
            (Global::Device, [Object::String(name), Object::Int(index)]) => {
                format!("{name}:{index}").parse().map(Object::Device)
            }
            (
                Global::RebuildTensorV2,
                [
                    Object::Storage(storage),
                    Object::Int(offset),
                    size,
                    stride,
                    Object::Bool(requires_grad),
                    hooks,
                    metadata @ ..,
                ],
            ) if metadata.len() <= 1 => {
                self.check_empty(hooks, &[])?;
                let (size, stride) = (self.ints(size)?, self.ints(stride)?);
                rebuild_tensor_v2(storage, *offset, &size, &stride, *requires_grad)
                    .and_then(|tensor| self.tensor_metadata(tensor, metadata))
            }
            (
                Global::RebuildTensorV3,
                [
                    Object::Storage(storage),
                    Object::Int(offset),
                    size,
                    stride,
                    Object::Bool(requires_grad),
                    hooks,
                    Object::Global(Global::Dtype(dtype)),
                    metadata @ ..,
                ],
            ) if metadata.len() <= 1 => {
                self.check_empty(hooks, &[])?;
                let (size, stride) = (self.ints(size)?, self.ints(stride)?);
                rebuild_tensor_v3(&storage.storage, *offset, &size, &stride, *requires_grad, *dtype)
                    .and_then(|tensor| self.tensor_metadata(tensor, metadata))
            }
            (
                Global::RebuildParameter,
                [Object::Tensor(data), Object::Bool(requires_grad), hooks],
            ) => {
                self.check_empty(hooks, &[])?;
                rebuild_parameter(data, *requires_grad).map(Object::Parameter)
            }
            _ => Err(wrong()),
        }
    }

    /// The sizes or strides of a tensor.
    fn ints(&self, object: &Object) -> Result<Vec<i64>> {
        let Object::Tuple(items) = object else {
            return Err(failed(format_args!(
                "Expected a tuple of integers, but got {}.",
                object.kind()
            )));
        };
        let items = &self.sequences[*items];
        // A file could name the same long tuple for many tensors.
        check!(items.len() <= MAX_DIMS, "{} dimensions are too many for a tensor.", items.len());
        let int = |item: &Object| match item {
            Object::Int(value) => Ok(*value),
            other => Err(failed(format_args!("Expected an integer, but got {}.", other.kind()))),
        };
        items.iter().map(int).collect()
    }

    /// Only boolean math bits can change the interpretation of these storage bytes.
    fn tensor_metadata(&self, tensor: Tensor, metadata: &[Object]) -> Result<Object> {
        match metadata {
            [] | [Object::None] => (),
            [Object::Dict(index)] => {
                let entries = &self.dicts[*index].entries;
                check!(entries.len() <= 2, "Invalid tensor metadata");
                let (mut conj, mut neg) = (None, None);
                for (key, value) in entries {
                    let (Object::String(name), Object::Bool(flag)) = (key, value) else {
                        return Err(failed("Invalid tensor metadata"));
                    };
                    let bit = match name.as_ref() {
                        "conj" if tensor.dtype().is_complex_type() => &mut conj,
                        "neg" => &mut neg,
                        _ => return Err(failed("Unsupported tensor metadata")),
                    };
                    check!(bit.replace(*flag).is_none(), "Duplicate tensor metadata");
                }
                tensor.as_impl().update_meta(|m| {
                    m.set_neg(neg.unwrap_or(false));
                    m.set_conj(conj.unwrap_or(false))
                })?;
            }
            _ => return Err(failed("Invalid tensor metadata")),
        }
        Ok(Object::Tensor(tensor))
    }

    /// PyTorch never saves hooks, and it saves metadata only for tensors that are conjugated or negated
    /// later.
    fn check_empty(&self, hooks: &Object, metadata: &[Object]) -> Result<()> {
        for object in metadata.iter().chain([hooks]) {
            let is_empty = match object {
                Object::Dict(dict) => self.dicts[*dict].entries.is_empty(),
                other => matches!(other, Object::None),
            };
            check!(is_empty, "The pickle has a tensor with hooks or with metadata.");
        }
        Ok(())
    }

    /// Copies an object into a value. `copies` limits how many values and keys there may be in the end.
    fn value(&self, object: &Object, depth: usize, copies: &mut usize) -> Result<IValue> {
        check!(
            depth <= MAX_DEPTH,
            "torch2rust loads lists, tuples and dictionaries up to {MAX_DEPTH} levels deep, and none \
             that contains itself."
        );
        let count = |copies: &mut usize| {
            let too_many = || failed("The pickle uses the same lists in too many places.");
            copies.checked_sub(1).map(|rest| *copies = rest).ok_or_else(too_many)
        };
        count(copies)?;
        let mut items = |items: &usize| -> Result<Vec<IValue>> {
            let items = &self.sequences[*items];
            let mut values = Vec::with_capacity(items.len().min(*copies));
            for item in items {
                values.push(self.value(item, depth + 1, copies)?);
            }
            Ok(values)
        };
        Ok(match object {
            Object::None => IValue::None,
            Object::Bool(value) => IValue::Bool(*value),
            Object::Int(value) => IValue::Int(*value),
            Object::Double(value) => IValue::Double(*value),
            Object::String(text) => IValue::String(Arc::clone(text)),
            Object::Device(device) => IValue::Device(*device),
            Object::Global(Global::Dtype(dtype)) => IValue::ScalarType(*dtype),
            Object::Tensor(tensor) => IValue::Tensor(tensor.shallow_clone()),
            Object::Parameter(tensor) => IValue::Parameter(tensor.shallow_clone()),
            Object::Tuple(tuple) => IValue::Tuple(items(tuple)?),
            Object::Size(sizes) => IValue::Size(self.ints(&Object::Tuple(*sizes))?),
            Object::List(list) => IValue::List(items(list)?),
            Object::Dict(dict) => {
                let entries = &self.dicts[*dict].entries;
                let mut result = Dict::with_capacity(entries.len().min(*copies));
                for (key, value) in entries {
                    // With its place in the hash table, a key needs as much memory as a value.
                    count(copies)?;
                    result.insert(key_of(key)?, self.value(value, depth + 1, copies)?);
                }
                if let Some(metadata) = self.metadata.get(dict) {
                    let metadata = self.value(&Object::Dict(*metadata), depth + 1, copies)?;
                    result.set_metadata(Some(metadata.try_into_dict()?));
                }
                result.set_ordered(self.dicts[*dict].is_ordered_dict);
                IValue::Dict(result)
            }
            Object::Counter(dict) => {
                let entries = &self.dicts[*dict].entries;
                let mut result = Dict::with_capacity(entries.len().min(*copies));
                for (key, value) in entries {
                    count(copies)?;
                    let val = self.value(value, depth + 1, copies)?;
                    check!(
                        matches!(val, IValue::Int(_) | IValue::Double(_) | IValue::Bool(_)),
                        "A Counter value must be a number, but the pickle has {}.",
                        value.kind()
                    );
                    result.insert(key_of(key)?, val);
                }
                result.set_counter(true);
                IValue::Dict(result)
            }
            Object::Global(_) | Object::Storage(_) => {
                return Err(failed(format_args!(
                    "The file contains {} as a value, which torch2rust does not support. A storage \
                     needs a tensor around it.",
                    object.kind()
                )));
            }
        })
    }
}

/// Looks up a name from the file.
fn find_class(module: &str, name: &str) -> Result<Global> {
    let path = format!("{module}.{name}");
    get_allowed_globals().get(&path).copied().ok_or_else(|| {
        failed(format_args!(
            "Unsupported global: GLOBAL {} is not a name that torch2rust knows. It loads only tensors, \
             numbers, strings, data types, devices, and lists, tuples and dictionaries of them, and it \
             never runs code from a file.",
            shorten(&path)
        ))
    })
}

fn key_of(object: &Object) -> Result<DictKey> {
    Ok(match object {
        Object::Int(value) => DictKey::Int(*value),
        Object::Double(value) => DictKey::Double(*value),
        Object::Bool(value) => DictKey::Bool(*value),
        Object::String(text) => DictKey::String(Arc::clone(text)),
        other => {
            let kind = other.kind();
            return Err(failed(format_args!(
                "The keys of a dictionary can be numbers and strings, but not {kind}."
            )));
        }
    })
}

fn text(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| failed("The pickle has a string that is not UTF-8."))
}

/// A signed number with its lowest byte first.
fn decode_long(bytes: &[u8]) -> Result<i64> {
    let is_negative = bytes.last().is_some_and(|byte| *byte >= 0x80);
    let sign = if is_negative { 0xff } else { 0 };
    let mut value = [sign; 8];
    let size = bytes.len().min(8);
    value[..size].copy_from_slice(&bytes[..size]);
    let result = i64::from_le_bytes(value);
    check!(
        bytes[size..].iter().all(|byte| *byte == sign) && (result < 0) == is_negative,
        "The file has an integer that does not fit 64 bits."
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use torch2rust_parity::Suite;

    #[test]
    fn counter_keeps_the_nested_list_reference() {
        // Inspect the machine before conversion, since IValue counters require numeric counts.
        let mut machine =
            Machine::new(b"}q\0K\x01]q\x01sccollections\nCounter\nh\0\x85Rh\x01K\x02a\x86.");
        let Object::Tuple(pair) = machine.run(&mut |_| unreachable!()).unwrap() else { panic!() };
        let [Object::Counter(counter), Object::List(list)] = machine.sequences[pair].as_slice()
        else {
            panic!()
        };
        assert!(matches!(&machine.dicts[*counter].entries[0].1, Object::List(id) if id == list));
        assert!(matches!(machine.sequences[*list].as_slice(), [Object::Int(2)]));
    }

    /// Prints the names for the documentation: `cargo test -p torch2rust-serialize names -- --nocapture`.
    #[test]
    fn the_names_are_some_of_those_that_pytorch_allows() {
        let suite = Suite::load("serialize_pickles");
        let case = suite.cases.iter().find(|case| case.op == "names").unwrap();
        let original = case.args["names"].as_array().unwrap();
        let mut names: Vec<&String> = get_allowed_globals().keys().collect();
        names.sort();
        for name in names {
            println!("{name}");
            assert!(original.iter().any(|other| other == name), "{name}");
        }
    }
}
