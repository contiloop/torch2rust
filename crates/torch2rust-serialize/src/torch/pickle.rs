// SPDX-License-Identifier: BSD-3-Clause

//! Writes a value as a pickle of protocol 2. This file has no original, because PyTorch uses the module
//! `pickle` of Python.
//!
//! The result is what `torch.save` writes for the same value in Python: the operations have the same
//! order, and the memo has the same numbers. As in Python, a string is written once if it is the same
//! object in several places, which is a clone of the same `Arc` here, and not if only the text is the
//! same. A value from a file therefore becomes the same file again. The exception is text that PyTorch
//! also has in its own code, such as `"cpu"`: Python can have one object for both, and here it is
//! written twice.

use std::collections::HashMap;
use std::sync::Arc;
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::{
    Device, Result, ScalarType, Storage, torch_check, torch_check_not_implemented,
    torch_check_value, torch_error,
};

/// How deep lists, tuples and dictionaries may be nested in a file, for writing and reading. Many
/// functions go through a value by recursion, so a deeper one could overflow the stack.
pub const MAX_DEPTH: usize = 128;

/// The operations of the pickle machine that files of PyTorch use.
pub mod opcode {
    pub const PROTO: u8 = 0x80;
    pub const STOP: u8 = b'.';
    pub const MARK: u8 = b'(';
    pub const NONE: u8 = b'N';
    pub const NEWTRUE: u8 = 0x88;
    pub const NEWFALSE: u8 = 0x89;
    pub const BININT: u8 = b'J';
    pub const BININT1: u8 = b'K';
    pub const BININT2: u8 = b'M';
    pub const LONG1: u8 = 0x8a;
    pub const BINFLOAT: u8 = b'G';
    pub const BINUNICODE: u8 = b'X';
    pub const SHORT_BINSTRING: u8 = b'U';
    pub const EMPTY_TUPLE: u8 = b')';
    pub const TUPLE1: u8 = 0x85;
    pub const TUPLE2: u8 = 0x86;
    pub const TUPLE3: u8 = 0x87;
    pub const TUPLE: u8 = b't';
    pub const EMPTY_LIST: u8 = b']';
    pub const APPEND: u8 = b'a';
    pub const APPENDS: u8 = b'e';
    pub const EMPTY_DICT: u8 = b'}';
    pub const SETITEM: u8 = b's';
    pub const SETITEMS: u8 = b'u';
    pub const GLOBAL: u8 = b'c';
    pub const NEWOBJ: u8 = 0x81;
    pub const REDUCE: u8 = b'R';
    pub const BUILD: u8 = b'b';
    pub const BINPERSID: u8 = b'Q';
    pub const BINGET: u8 = b'h';
    pub const LONG_BINGET: u8 = b'j';
    pub const BINPUT: u8 = b'q';
    pub const LONG_BINPUT: u8 = b'r';
}

use opcode::*;

/// A value as a pickle, and the storages of its tensors, which are not part of it. The key of a storage
/// is its place in the list.
#[derive(Debug)]
pub struct Pickled {
    pub data: Vec<u8>,
    pub storages: Vec<PickledStorage>,
}

#[derive(Debug, Clone)]
pub struct PickledStorage {
    pub storage: Storage,
    pub dtype: ScalarType,
    /// The size at the time when the pickle was made.
    pub nbytes: usize,
}

/// `pickler.dump`.
pub fn dump(value: &IValue) -> Result<Pickled> {
    let mut pickler = Pickler::default();
    pickler.data.extend([PROTO, 2]);
    pickler.save(value, 0)?;
    pickler.data.push(STOP);
    Ok(Pickled { data: pickler.data, storages: pickler.storages })
}

/// Something that the pickle refers to by its number after it was written once.
#[derive(PartialEq, Eq, Hash)]
enum Memorized {
    /// The address of a string, which the value keeps alive.
    String(usize),
    /// Text that PyTorch has in its own code, such as the location of a storage.
    Constant(String),
    /// Module and name.
    Global(&'static str, String),
    /// The address of a tensor, which the value keeps alive.
    Tensor(usize),
    /// The same for a parameter, which has a tensor inside.
    Parameter(usize),
}

/// How many items Python adds to a list or a dictionary with one operation.
const BATCH: usize = 1000;

/// The attribute of an `OrderedDict` that [`Dict::metadata`] stands for.
pub const METADATA: &str = "_metadata";

fn check_depth(depth: usize) -> Result<()> {
    torch_check_value!(
        depth <= MAX_DEPTH,
        "torch2rust saves lists, tuples and dictionaries up to {MAX_DEPTH} levels deep"
    );
    Ok(())
}

#[derive(Default)]
struct Pickler {
    data: Vec<u8>,
    memo: HashMap<Memorized, u32>,
    /// How many numbers were given out. Not everything that has one is in `memo`.
    memorized: u32,
    storages: Vec<PickledStorage>,
    /// The key for the address of a storage.
    storage_keys: HashMap<usize, usize>,
}

impl Pickler {
    /// Gives the value on top of the stack the next number.
    fn memorize(&mut self) -> Result<u32> {
        let number = self.memorized;
        self.memorized = number
            .checked_add(1)
            .ok_or_else(|| torch_error!(Runtime, "the value is too large for a pickle"))?;
        self.numbered(BINPUT, LONG_BINPUT, number);
        Ok(number)
    }

    fn numbered(&mut self, short: u8, long: u8, number: u32) {
        match u8::try_from(number) {
            Ok(number) => self.data.extend([short, number]),
            Err(_) => {
                self.data.push(long);
                self.data.extend(number.to_le_bytes());
            }
        }
    }

    /// Writes a reference if the thing was written before.
    fn recall(&mut self, thing: &Memorized) -> bool {
        let number = self.memo.get(thing).copied();
        if let Some(number) = number {
            self.numbered(BINGET, LONG_BINGET, number);
        }
        number.is_some()
    }

    fn memorize_as(&mut self, thing: Memorized) -> Result<()> {
        let number = self.memorize()?;
        self.memo.insert(thing, number);
        Ok(())
    }

    fn save(&mut self, value: &IValue, depth: usize) -> Result<()> {
        check_depth(depth)?;
        match value {
            IValue::None => self.data.push(NONE),
            IValue::Bool(value) => self.save_bool(*value),
            IValue::Int(value) => self.save_int(*value),
            IValue::Double(value) => self.save_double(*value),
            IValue::String(text) => self.save_string(text)?,
            IValue::Device(device) => self.save_device(*device)?,
            IValue::ScalarType(dtype) => self.save_global("torch", dtype.name())?,
            IValue::Tensor(tensor) => self.save_tensor(tensor)?,
            IValue::Parameter(tensor) => self.save_parameter(tensor)?,
            IValue::Tuple(items) => self.save_tuple(items, depth)?,
            IValue::Size(sizes) => self.save_size(sizes)?,
            IValue::List(items) => self.save_list(items, depth)?,
            IValue::Dict(dict) => self.save_dict(dict, depth)?,
            other => return Err(torch_error!(NotImplemented, "cannot save {other:?} yet")),
        }
        Ok(())
    }

    fn save_bool(&mut self, value: bool) {
        self.data.push(if value { NEWTRUE } else { NEWFALSE });
    }

    fn save_int(&mut self, value: i64) {
        if let Ok(value) = u8::try_from(value) {
            self.data.extend([BININT1, value]);
        } else if let Ok(value) = u16::try_from(value) {
            self.data.push(BININT2);
            self.data.extend(value.to_le_bytes());
        } else if let Ok(value) = i32::try_from(value) {
            self.data.push(BININT);
            self.data.extend(value.to_le_bytes());
        } else {
            // As few bytes as keep the sign.
            let sign_bits = if value < 0 { value.leading_ones() } else { value.leading_zeros() };
            let size = 8 - (sign_bits as usize - 1) / 8;
            self.data.extend([LONG1, size as u8]);
            self.data.extend(&value.to_le_bytes()[..size]);
        }
    }

    fn save_double(&mut self, value: f64) {
        self.data.push(BINFLOAT);
        self.data.extend(value.to_be_bytes());
    }

    fn save_string(&mut self, text: &Arc<str>) -> Result<()> {
        self.save_text_as(Memorized::String(Arc::as_ptr(text).addr()), text)
    }

    fn save_constant(&mut self, text: &str) -> Result<()> {
        self.save_text_as(Memorized::Constant(text.to_owned()), text)
    }

    fn save_text_as(&mut self, thing: Memorized, text: &str) -> Result<()> {
        if self.recall(&thing) {
            return Ok(());
        }
        self.write_text(text)?;
        self.memorize_as(thing)
    }

    fn write_text(&mut self, text: &str) -> Result<()> {
        let size = u32::try_from(text.len())
            .map_err(|_| torch_error!(Runtime, "a string of {} bytes is too long", text.len()))?;
        self.data.push(BINUNICODE);
        self.data.extend(size.to_le_bytes());
        self.data.extend(text.as_bytes());
        Ok(())
    }

    fn save_global(&mut self, module: &'static str, name: impl Into<String>) -> Result<()> {
        let name = name.into();
        let line = format!("{module}\n{name}\n");
        let thing = Memorized::Global(module, name);
        if self.recall(&thing) {
            return Ok(());
        }
        self.data.push(GLOBAL);
        self.data.extend(line.as_bytes());
        self.memorize_as(thing)
    }

    /// Ends a tuple whose items were written, after a mark if there are more than three.
    fn end_tuple(&mut self, len: usize) -> Result<()> {
        self.data.push(match len {
            0 => EMPTY_TUPLE,
            1 => TUPLE1,
            2 => TUPLE2,
            3 => TUPLE3,
            _ => TUPLE,
        });
        if len > 0 {
            self.memorize()?;
        }
        Ok(())
    }

    fn save_tuple(&mut self, items: &[IValue], depth: usize) -> Result<()> {
        if items.len() > 3 {
            self.data.push(MARK);
        }
        for item in items {
            self.save(item, depth + 1)?;
        }
        self.end_tuple(items.len())
    }

    fn save_ints(&mut self, numbers: &[i64]) -> Result<()> {
        if numbers.len() > 3 {
            self.data.push(MARK);
        }
        for number in numbers {
            self.save_int(*number);
        }
        self.end_tuple(numbers.len())
    }

    /// Writes the content of a list or a dictionary in parts, like Python. A single item needs no
    /// mark: `one` adds it. Python notices that for the only item, and in an `OrderedDict`
    /// (`is_ordered_dict`) also for a last part of one item.
    fn save_batches<T>(
        &mut self,
        items: impl ExactSizeIterator<Item = T>,
        [one, many]: [u8; 2],
        is_ordered_dict: bool,
        mut save: impl FnMut(&mut Self, T) -> Result<()>,
    ) -> Result<()> {
        let len = items.len();
        for (i, item) in items.enumerate() {
            let place = i % BATCH;
            let part = (len - (i - place)).min(BATCH);
            let is_alone = part == 1 && (len == 1 || is_ordered_dict);
            if place == 0 && !is_alone {
                self.data.push(MARK);
            }
            save(self, item)?;
            if place + 1 == part {
                self.data.push(if is_alone { one } else { many });
            }
        }
        Ok(())
    }

    fn save_list(&mut self, items: &[IValue], depth: usize) -> Result<()> {
        self.data.push(EMPTY_LIST);
        self.memorize()?;
        self.save_batches(items.iter(), [APPEND, APPENDS], false, |own, item| {
            own.save(item, depth + 1)
        })
    }

    fn save_entries(&mut self, dict: &Dict, is_ordered_dict: bool, depth: usize) -> Result<()> {
        let operations = [SETITEM, SETITEMS];
        self.save_batches(dict.iter(), operations, is_ordered_dict, |own, (key, value)| {
            own.save(&key.clone().into(), depth + 1)?;
            own.save(value, depth + 1)
        })
    }

    fn save_dict(&mut self, dict: &Dict, depth: usize) -> Result<()> {
        if dict.is_counter() {
            return self.save_counter(dict, depth);
        }
        if dict.is_ordered() {
            return self.save_ordered_dict(dict, depth);
        }
        self.save_plain_dict(dict, depth)
    }

    fn save_plain_dict(&mut self, dict: &Dict, depth: usize) -> Result<()> {
        self.data.push(EMPTY_DICT);
        self.memorize()?;
        self.save_entries(dict, false, depth)?;
        // Python looks for more entries after a full part, and then ends an empty one.
        if !dict.is_empty() && dict.len().is_multiple_of(BATCH) {
            self.data.extend([MARK, SETITEMS]);
        }
        Ok(())
    }

    /// A `collections.Counter`, written as `Counter(dict)` like Python's pickle protocol 2.
    fn save_counter(&mut self, dict: &Dict, depth: usize) -> Result<()> {
        check_depth(depth)?;
        self.save_global("collections", "Counter")?;
        self.save_plain_dict(dict, depth + 1)?;
        self.end_tuple(1)?;
        self.data.push(REDUCE);
        self.memorize()?;
        Ok(())
    }

    /// An `OrderedDict`. What `Module.state_dict` returns has the attribute `_metadata`, which a plain
    /// dictionary cannot have in Python.
    fn save_ordered_dict(&mut self, dict: &Dict, depth: usize) -> Result<()> {
        check_depth(depth)?;
        self.save_empty_ordered_dict()?;
        self.save_entries(dict, true, depth)?;
        if let Some(metadata) = dict.metadata() {
            self.data.push(EMPTY_DICT);
            self.memorize()?;
            self.save_constant(METADATA)?;
            self.save_dict(metadata, depth + 1)?;
            self.data.extend([SETITEM, BUILD]);
        }
        Ok(())
    }

    fn save_empty_ordered_dict(&mut self) -> Result<()> {
        self.save_global("collections", "OrderedDict")?;
        self.end_tuple(0)?;
        self.data.push(REDUCE);
        self.memorize()?;
        Ok(())
    }

    fn save_device(&mut self, device: Device) -> Result<()> {
        self.save_global("torch", "device")?;
        // PyTorch makes a new string every time.
        self.write_text(&device.device_type().to_string())?;
        self.memorize()?;
        if device.has_index() {
            self.save_int(device.index().into());
        }
        self.end_tuple(if device.has_index() { 2 } else { 1 })?;
        self.data.push(REDUCE);
        self.memorize()?;
        Ok(())
    }

    /// `_reduce_ex_internal`: a call of `_rebuild_tensor_v2` with the storage and the view of it.
    fn save_tensor(&mut self, tensor: &Tensor) -> Result<()> {
        let thing = Memorized::Tensor(Arc::as_ptr(tensor.as_impl()).addr());
        if self.recall(&thing) {
            return Ok(());
        }
        let number = self.save_new_tensor(tensor, tensor.requires_grad())?;
        self.memo.insert(thing, number);
        Ok(())
    }

    fn save_new_tensor(&mut self, tensor: &Tensor, requires_grad: bool) -> Result<u32> {
        let meta = tensor.meta();
        torch_check_not_implemented!(
            meta.has_storage() && !meta.device().is_meta(),
            "torch2rust cannot save a tensor on the device {}, because it has no elements",
            meta.device()
        );
        let storage = meta.storage()?;
        let nbytes = storage.nbytes();
        // Such a file could not be loaded.
        meta.check_storage_bounds(nbytes)?;

        // PyTorch has no typed storage classes for the wide unsigned types.
        let untyped = use_bytes(meta.dtype());
        self.save_global(
            "torch._utils",
            if untyped { "_rebuild_tensor_v3" } else { "_rebuild_tensor_v2" },
        )?;
        self.data.push(MARK);
        self.save_storage(storage, nbytes, meta.dtype())?;
        self.save_int(meta.storage_offset());
        self.save_ints(meta.sizes())?;
        self.save_ints(meta.strides())?;
        self.save_bool(requires_grad);
        // The hooks of the tensor. PyTorch never saves any.
        self.save_empty_ordered_dict()?;
        if untyped {
            self.save_global("torch", meta.dtype().name())?;
        }
        if meta.is_conj() || meta.is_neg() {
            self.data.push(EMPTY_DICT);
            self.memorize()?;
            for (name, set) in [("neg", meta.is_neg()), ("conj", meta.is_conj())] {
                if set {
                    self.save_constant(name)?;
                    self.save_bool(true);
                    self.data.push(SETITEM);
                }
            }
        }
        self.data.push(TUPLE);
        self.memorize()?;
        self.data.push(REDUCE);
        self.memorize()
    }

    /// A call of `_rebuild_parameter` with the tensor inside.
    fn save_parameter(&mut self, parameter: &Tensor) -> Result<()> {
        let thing = Memorized::Parameter(Arc::as_ptr(parameter.as_impl()).addr());
        if self.recall(&thing) {
            return Ok(());
        }
        self.save_global("torch._utils", "_rebuild_parameter")?;
        // Python makes a new object for the tensor inside, so nothing refers to it a second time.
        self.save_new_tensor(parameter, false)?;
        self.save_bool(parameter.requires_grad());
        self.save_empty_ordered_dict()?;
        self.end_tuple(3)?;
        self.data.push(REDUCE);
        self.memorize_as(thing)
    }

    /// `torch.Size` is a tuple with a class of its own, which gets the plain one.
    fn save_size(&mut self, sizes: &[i64]) -> Result<()> {
        self.save_global("torch", "Size")?;
        self.save_ints(sizes)?;
        self.end_tuple(1)?;
        self.data.push(REDUCE);
        self.memorize()?;
        Ok(())
    }

    /// `persistent_id`: the storage itself becomes a record of the archive.
    fn save_storage(&mut self, storage: &Storage, nbytes: usize, dtype: ScalarType) -> Result<()> {
        let next = self.storages.len();
        let key = *self.storage_keys.entry(Arc::as_ptr(storage.as_arc()).addr()).or_insert(next);
        if key == next {
            self.storages.push(PickledStorage { storage: storage.clone(), dtype, nbytes });
        }
        let first = &self.storages[key];
        torch_check!(
            nbytes == 0 || first.dtype == dtype,
            "Cannot save multiple tensors or storages that view the same data as different types"
        );
        torch_check!(first.nbytes == nbytes, "a storage changed its size while it was saved");
        torch_check!(
            nbytes.is_multiple_of(dtype.element_size()),
            "a storage of {nbytes} bytes does not consist of elements of type {dtype}"
        );

        self.data.push(MARK);
        self.save_constant("storage")?;
        let bytes = use_bytes(dtype);
        if bytes {
            self.save_global("torch.storage", "UntypedStorage")?;
        } else {
            self.save_global("torch", format!("{dtype}Storage"))?;
        }
        self.save_constant(&key.to_string())?;
        self.save_constant(&location_tag(storage))?;
        self.save_int(if bytes { nbytes } else { nbytes / dtype.element_size() } as i64);
        self.data.push(TUPLE);
        self.memorize()?;
        self.data.push(BINPERSID);
        Ok(())
    }
}

/// `location_tag`: the device as files name it.
fn location_tag(storage: &Storage) -> String {
    let device = storage.device();
    if device.is_cuda() { device.to_string() } else { device.device_type().to_string() }
}

fn use_bytes(dtype: ScalarType) -> bool {
    dtype.is_barebones_unsigned_type() || dtype == ScalarType::ComplexHalf
}
