// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/serialization.py (missing: files before the zip format, weights_only=False, pickle_module, mmap, skip_data, functions as map_location, register_package, safe_globals, the settings of torch.utils.serialization.config, other devices than cpu and mps and cuda)

//! [`save`] and [`load`] for `.pt` files.

use crate::atomic_file::{AtomicFile, folder_of, open};
use crate::caffe2::serialize::inline_container::{
    DEFAULT_ARCHIVE_NAME, PyTorchStreamReader, PyTorchStreamWriter, STORAGE_ALIGNMENT, basename,
    shorten,
};
use crate::torch::pickle::{PickledStorage, dump};
use crate::torch::utils::{TypedStorage, rebuild_tensor};
use crate::torch::weights_only_unpickler::{self, PersistentId};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use torch2rust_aten::IValue;
use torch2rust_aten::backend::get_backend;
use torch2rust_c10::{
    Access, Device, DeviceType, Error, Result, ScalarType, Storage, get_allocator, lock_storages,
    torch_check, torch_check_not_implemented, torch_check_value, torch_error,
};

/// Saves a value to a file that [`load`] and `torch.load` can read.
///
/// ```no_run
/// # use torch2rust_aten::{Dict, IValue, Tensor};
/// # use torch2rust_serialize::{load, save};
/// let weight = Tensor::from_slice(&[1.0f32, 2.0], [2]);
/// let checkpoint = Dict::from([("weight", IValue::from(weight)), ("epoch", 3.into())]);
/// save(checkpoint, "checkpoint.pt");
/// assert_eq!(load("checkpoint.pt")["epoch"].to_int(), 3);
/// ```
///
/// A dictionary with [`torch2rust_aten::Dict::metadata`] becomes an `OrderedDict` with `_metadata`, like
/// the `state_dict` of a module, and one without it a `dict`.
///
/// Tensors that share memory share it again after loading. The whole memory is saved, also when the
/// tensors use only a part of it; `x.clone()` has only what it needs.
///
/// The file gets its name when it is complete. If saving fails, a file that was there before is
/// unchanged. When `path` is a symbolic link, the file that it points to is replaced, and the link stays.
#[track_caller]
pub fn save(value: impl Into<IValue>, path: impl AsRef<Path>) {
    try_save(value, path).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`save`], but returns the error: `Runtime` when the file cannot be created, and `Io` when
/// writing fails.
pub fn try_save(value: impl Into<IValue>, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    // PyTorch gives a name with other characters to a part of its code that does not know the name.
    let name = path.to_str().filter(|name| name.is_ascii());
    let archive_name = name.map_or(DEFAULT_ARCHIVE_NAME, basename);
    torch_check!(!archive_name.is_empty(), "invalid file name: {}", path.display());
    let folder = folder_of(path);
    torch_check!(folder.is_dir(), "Parent directory {} does not exist.", folder.display());

    let file = AtomicFile::create(path)
        .map_err(|error| torch_error!(Runtime, "open file failed with strerror: {error}"))?;
    write(&value.into(), file, archive_name)?.commit()?;
    Ok(())
}

/// Like [`save`], to anything that takes bytes, such as a `Vec<u8>`.
#[track_caller]
pub fn save_to(value: impl Into<IValue>, output: impl Write) {
    try_save_to(value, output).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`save_to`], but returns the error.
pub fn try_save_to(value: impl Into<IValue>, output: impl Write) -> Result<()> {
    write(&value.into(), output, DEFAULT_ARCHIVE_NAME)?.flush()?;
    Ok(())
}

/// `_save`.
fn write<W: Write>(value: &IValue, output: W, archive_name: &str) -> Result<W> {
    let pickled = dump(value)?;
    let mut archive = PyTorchStreamWriter::new(output, archive_name);
    archive.write_record("data.pkl", &pickled.data)?;
    // Version 1 has the storages in the order of their numbers.
    archive.write_record(".format_version", b"1")?;
    archive.write_record(".storage_alignment", STORAGE_ALIGNMENT.to_string().as_bytes())?;
    archive.write_record("byteorder", BYTE_ORDER.as_bytes())?;
    for (key, PickledStorage { storage, nbytes, .. }) in pickled.storages.iter().enumerate() {
        let on_cpu;
        let storage = if storage.device().is_cpu() {
            storage
        } else {
            on_cpu = move_storage(storage, DeviceType::CPU.into())?;
            &on_cpu
        };
        // Other threads may read the tensors meanwhile, and wait if they want to change them.
        let locked = lock_storages([(storage, Access::Read)])?;
        torch_check!(storage.nbytes() == *nbytes, "a storage changed its size while it was saved");
        archive.write_record(&format!("data/{key}"), locked.slice(storage, 0, *nbytes)?)?;
    }
    archive.write_end_of_file()
}

const BYTE_ORDER: &str = if cfg!(target_endian = "little") { "little" } else { "big" };

/// Optional arguments of [`load`].
#[derive(Debug, Clone)]
pub struct LoadOpts {
    /// Where the tensors go. Without it, each goes to the device from which it was saved.
    pub map_location: Option<MapLocation>,
    /// Has to be `true`: torch2rust never runs code from a file.
    pub weights_only: bool,
}

impl Default for LoadOpts {
    fn default() -> LoadOpts {
        LoadOpts { map_location: None, weights_only: true }
    }
}

/// The devices for the tensors of a file. It comes from a device or its name, or from pairs of names:
///
/// ```
/// # use torch2rust_c10::DeviceType;
/// # use torch2rust_serialize::MapLocation;
/// let all_to_the_cpu = MapLocation::from(DeviceType::CPU);
/// let some = MapLocation::from([("cuda:0", "mps"), ("cuda:1", "cpu")]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MapLocation {
    All(String),
    /// From the name in the file to another one. Names that are missing stay as they are.
    Each(HashMap<String, String>),
}

impl From<&str> for MapLocation {
    fn from(location: &str) -> MapLocation {
        MapLocation::All(location.to_owned())
    }
}

impl From<Device> for MapLocation {
    fn from(device: Device) -> MapLocation {
        MapLocation::All(device.to_string())
    }
}

impl From<DeviceType> for MapLocation {
    fn from(device: DeviceType) -> MapLocation {
        MapLocation::All(device.to_string())
    }
}

impl<const N: usize> From<[(&str, &str); N]> for MapLocation {
    fn from(locations: [(&str, &str); N]) -> MapLocation {
        let owned = locations.map(|(from, to)| (from.to_owned(), to.to_owned()));
        MapLocation::Each(owned.into())
    }
}

/// Loads a file that [`save`] or `torch.save` wrote.
///
/// The file may come from anybody. Nothing in it is run, no number in it is trusted, and memory is
/// reserved only for what the file really contains.
///
/// Some Python types become simpler ones: an `OrderedDict` a [`torch2rust_aten::Dict`], a `torch.Size`
/// a tuple, and a parameter a tensor that requires a gradient. Of the attributes of an `OrderedDict`,
/// only the versions of the modules of a `state_dict` are kept ([`torch2rust_aten::Dict::metadata`]). A
/// list that is in several places of the value is loaded as several lists, while a tensor stays one
/// tensor.
#[track_caller]
pub fn load(path: impl AsRef<Path>) -> IValue {
    try_load(path).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load`], but returns the error.
///
/// - `Io` when the file cannot be read; [`Error::is_not_found`] tells whether it is missing.
/// - `Unpickling` when the file has an old format, or contains something else than tensors, numbers,
///   strings, data types, devices, lists, tuples and dictionaries. If it is a name, the message has it.
/// - `Runtime` when the file is damaged, or needs a device that is not there.
/// - `NotImplemented` for tensors of a type that torch2rust does not have.
pub fn try_load(path: impl AsRef<Path>) -> Result<IValue> {
    try_load_opts(path, LoadOpts::default())
}

#[track_caller]
pub fn load_opts(path: impl AsRef<Path>, opts: LoadOpts) -> IValue {
    try_load_opts(path, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load_opts`], but returns the error.
pub fn try_load_opts(path: impl AsRef<Path>, opts: LoadOpts) -> Result<IValue> {
    try_load_from_opts(open(path.as_ref())?, opts)
}

/// Like [`load`], from the current position of a file or of `std::io::Cursor::new(bytes)` to the end.
#[track_caller]
pub fn load_from(input: impl Read + Seek) -> IValue {
    try_load_from(input).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load_from`], but returns the error.
pub fn try_load_from(input: impl Read + Seek) -> Result<IValue> {
    try_load_from_opts(input, LoadOpts::default())
}

#[track_caller]
pub fn load_from_opts(input: impl Read + Seek, opts: LoadOpts) -> IValue {
    try_load_from_opts(input, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load_from_opts`], but returns the error.
pub fn try_load_from_opts(mut input: impl Read + Seek, opts: LoadOpts) -> Result<IValue> {
    torch_check_not_implemented!(
        opts.weights_only,
        "torch2rust has no weights_only=False, because it never runs code from a file"
    );
    if !is_zipfile(&mut input)? {
        return Err(old_format());
    }
    let mut archive = PyTorchStreamReader::new(input)?;
    torch_check!(
        !archive.has_record("constants.pkl"),
        "Cannot use weights_only=True with TorchScript archives. This file comes from torch.jit.save, \
         and torch2rust does not run TorchScript."
    );
    let byte_order = match archive.has_record("byteorder") {
        true => archive.get_record("byteorder")?,
        false => b"little".to_vec(),
    };
    torch_check_value!(
        byte_order == b"little" || byte_order == b"big",
        "Unknown endianness type: {}",
        shorten(&String::from_utf8_lossy(&byte_order))
    );
    let swap = byte_order != BYTE_ORDER.as_bytes();

    let pickle = archive.get_record("data.pkl")?;
    let mut loaded: HashMap<String, TypedStorage> = HashMap::new();
    weights_only_unpickler::load(&pickle, &mut |id: PersistentId| {
        if let Some(storage) = loaded.get(id.key) {
            return Ok(storage.clone());
        }
        let storage = load_storage(&mut archive, id, swap)?;
        let location = match &opts.map_location {
            None => id.location,
            Some(MapLocation::All(location)) => location,
            Some(MapLocation::Each(locations)) => {
                locations.get(id.location).map_or(id.location, String::as_str)
            }
        };
        let storage = restore_location(storage, location)?;
        let storage = TypedStorage { storage, dtype: id.dtype };
        loaded.insert(id.key.to_owned(), storage.clone());
        Ok(storage)
    })
}

/// Whether the input continues with a zip archive. Only the first bytes count, because the bytes of an
/// archive can also be somewhere in another file.
fn is_zipfile(input: &mut (impl Read + Seek)) -> Result<bool> {
    let start = input.stream_position()?;
    let mut magic = Vec::new();
    input.by_ref().take(4).read_to_end(&mut magic)?;
    input.seek(SeekFrom::Start(start))?;
    Ok(magic == b"PK\x03\x04")
}

fn old_format() -> Error {
    torch_error!(
        Unpickling,
        "This is not a zip archive, which torch.save writes since PyTorch 1.6. torch2rust does not \
         read the formats before that, because reading them safely is not possible. If it is such a \
         file, convert it with PyTorch: torch.save(torch.load(path, weights_only=True), new_path). \
         PyTorch loads the oldest files, which are tar archives, only with weights_only=False. That \
         runs code from the file, so do it only if you trust its source."
    )
}

/// `load_tensor`: reads a record right into the memory of a new storage.
fn load_storage(
    archive: &mut PyTorchStreamReader<impl Read + Seek>,
    id: PersistentId,
    swap: bool,
) -> Result<Storage> {
    let PersistentId { dtype, key, numel, .. } = id;
    dtype.check_storage_supported()?;
    let name = format!("data/{key}");
    let record_size = archive.record_size(&name)?;
    let element_size = dtype.element_size();
    let nbytes = u64::try_from(numel).ok().and_then(|n| n.checked_mul(element_size as u64));
    torch_check!(
        nbytes == Some(record_size),
        "record size ({record_size} bytes) does not match expected size ({numel} elements * \
         {element_size} bytes/element) for dtype {dtype}"
    );
    let nbytes = usize::try_from(record_size)
        .map_err(|_| torch_error!(OutOfMemory, "a storage of {record_size} bytes is too large"))?;

    // It cannot grow, like the original.
    let storage = Storage::allocate(nbytes, get_allocator(DeviceType::CPU)?, false)?;
    let mut locked = lock_storages([(&storage, Access::Write)])?;
    let data = locked.slice_mut::<u8>(&storage, 0, nbytes)?;
    archive.read_record(&name, data)?;
    if swap {
        data.chunks_exact_mut(element_size).for_each(<[u8]>::reverse);
    }
    drop(locked);
    Ok(storage)
}

/// `default_restore_location`: moves a storage to the device that a name stands for.
fn restore_location(storage: Storage, location: &str) -> Result<Storage> {
    let device = if location == "cpu" {
        return Ok(storage);
    } else if location.starts_with("mps") {
        // There is only one, whatever number follows.
        DeviceType::MPS.into()
    } else if location.strip_prefix("cuda").is_some_and(|rest| {
        rest.is_empty() || rest.starts_with(|c: char| c == ':' || c.is_ascii_digit())
    }) {
        location.parse()?
    } else {
        return Err(torch_error!(
            Runtime,
            "don't know how to restore data location of torch.storage.UntypedStorage (tagged with {})",
            shorten(location)
        ));
    };
    validate_device(device)?;
    move_storage(&storage, device)
}

/// `_validate_device`.
fn validate_device(device: Device) -> Result<()> {
    let name = device.device_type().to_string();
    let backend = get_backend(device.device_type()).map_err(|_| {
        torch_error!(
            Runtime,
            "Attempting to deserialize object on a {} device, which is not available. If you are \
             running on a machine without it, please use load_opts with map_location \"cpu\" to map \
             your storages to the CPU.",
            name.to_uppercase()
        )
    })?;
    let count = backend.device_count();
    torch_check!(
        !device.has_index() || usize::try_from(device.index()).is_ok_and(|index| index < count),
        "Attempting to deserialize object on {} device {} but there are only {count}. Please use \
         load_opts with map_location to map your storages to an existing device.",
        name.to_uppercase(),
        device.index()
    );
    Ok(())
}

/// A copy of the whole storage on another device.
fn move_storage(storage: &Storage, device: Device) -> Result<Storage> {
    let nbytes = storage.nbytes() as i64;
    rebuild_tensor(storage, ScalarType::Byte, 0, &[nbytes], &[1])?.try_to(device)?.try_storage()
}
