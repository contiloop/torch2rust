// SPDX-License-Identifier: BSD-3-Clause

//! Files in the format safetensors: a JSON header with the name, type, shape and place of each tensor,
//! and then the bytes of the tensors. This file has no original in PyTorch. It follows the Python
//! package `safetensors` and the checks of the Rust crate with that name
//! (<https://github.com/huggingface/safetensors>).
//!
//! [`save_file`] and [`load_file`] work with files, [`save`] and [`load`] with bytes.

use crate::atomic_file::{AtomicFile, open};
use crate::caffe2::serialize::inline_container::{shorten, zeroed};
use crate::torch::utils::{MAX_DIMS, rebuild_tensor};
use serde::de::{Deserialize, Deserializer, Error as _, MapAccess, Visitor};
use serde::{Deserialize as DeriveDeserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::strides::contiguous_strides;
use torch2rust_c10::{
    Access, Device, DeviceType, MemoryFormat, Result, ScalarType, Storage, get_allocator,
    lock_storages, torch_check, torch_check_value, torch_error,
};

/// The types in the order in which a file has them: those with the largest alignment first.
const DTYPES: [(&str, ScalarType); 18] = {
    use ScalarType::*;
    [
        ("U64", UInt64),
        ("I64", Long),
        ("F64", Double),
        ("C64", ComplexFloat),
        ("F32", Float),
        ("U32", UInt32),
        ("I32", Int),
        ("BF16", BFloat16),
        ("F16", Half),
        ("U16", UInt16),
        ("I16", Short),
        ("F8_E5M2FNUZ", Float8_e5m2fnuz),
        ("F8_E4M3FNUZ", Float8_e4m3fnuz),
        ("F8_E4M3", Float8_e4m3fn),
        ("F8_E5M2", Float8_e5m2),
        ("I8", Char),
        ("U8", Byte),
        ("BOOL", Bool),
    ]
};

const MAX_HEADER_SIZE: u64 = 100_000_000;
/// The size of the number in front of the header.
const LENGTH_SIZE: u64 = 8;
const METADATA: &str = "__metadata__";

/// Text that a file can have besides the tensors, such as `{"format": "pt"}`.
pub type Metadata = BTreeMap<String, String>;

#[derive(Debug, Serialize, DeriveDeserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<u64>,
    /// Start and end, counted from the end of the header.
    data_offsets: (u64, u64),
}

#[derive(Debug, Default)]
struct Header {
    metadata: Metadata,
    tensors: Vec<(String, TensorInfo)>,
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Header, D::Error> {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with the tensors")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Header, A::Error> {
                let mut header = Header::default();
                let mut names = HashSet::new();
                while let Some(name) = map.next_key::<String>()? {
                    // The format forbids it, and other programs may see the other tensor.
                    if !names.insert(name.clone()) {
                        let name = shorten(&name);
                        return Err(A::Error::custom(format_args!("the name {name} comes twice")));
                    }
                    if name == METADATA {
                        header.metadata = map.next_value::<Option<_>>()?.unwrap_or_default();
                    } else {
                        header.tensors.push((name, map.next_value()?));
                    }
                }
                Ok(header)
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// Optional arguments of [`save_file`].
#[derive(Debug, Clone, Default)]
pub struct SaveFileOpts {
    pub metadata: Metadata,
}

/// Saves the tensors of a dictionary under their names, such as a `state_dict`.
///
/// The format has no views. As in Python, a tensor that is not contiguous is an error, and so are two
/// tensors that share elements; `x.clone()` has elements of its own.
///
/// The file gets its name when it is complete, as with [`crate::save`].
///
/// ```no_run
/// # use torch2rust_aten::{Dict, Tensor};
/// # use torch2rust_serialize::{load_file, save_file};
/// let tensors = Dict::from([("weight", Tensor::from_slice(&[1.0f32, 2.0], [2]))]);
/// save_file(&tensors, "model.safetensors");
/// assert_eq!(load_file("model.safetensors")["weight"].to_tensor().to_vec::<f32>(), [1.0, 2.0]);
/// ```
#[track_caller]
pub fn save_file(tensors: &Dict, path: impl AsRef<Path>) {
    try_save_file(tensors, path).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`save_file`], but returns the error: `Value` for something else than contiguous tensors with
/// names, `Runtime` for tensors that share elements, and `Io` when writing fails.
pub fn try_save_file(tensors: &Dict, path: impl AsRef<Path>) -> Result<()> {
    try_save_file_opts(tensors, path, SaveFileOpts::default())
}

#[track_caller]
pub fn save_file_opts(tensors: &Dict, path: impl AsRef<Path>, opts: SaveFileOpts) {
    try_save_file_opts(tensors, path, opts).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`save_file_opts`], but returns the error.
pub fn try_save_file_opts(
    tensors: &Dict,
    path: impl AsRef<Path>,
    opts: SaveFileOpts,
) -> Result<()> {
    let prepared = prepare(tensors, &opts.metadata)?;
    let mut file = AtomicFile::create(path.as_ref())?;
    write(&prepared, &mut file)?;
    file.commit()?;
    Ok(())
}

/// The bytes of the file that [`save_file_opts`] writes.
#[track_caller]
pub fn save(tensors: &Dict, metadata: &Metadata) -> Vec<u8> {
    try_save(tensors, metadata).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`save`], but returns the error.
pub fn try_save(tensors: &Dict, metadata: &Metadata) -> Result<Vec<u8>> {
    let prepared = prepare(tensors, metadata)?;
    let mut bytes = Vec::new();
    write(&prepared, &mut bytes)?;
    Ok(bytes)
}

struct Prepared {
    /// The first part of the file, with the length in front.
    header: Vec<u8>,
    /// The tensors in the order in which they follow, with their sizes in bytes.
    tensors: Vec<(Tensor, usize)>,
}

fn write(prepared: &Prepared, output: &mut impl Write) -> Result<()> {
    output.write_all(&prepared.header)?;
    for (tensor, nbytes) in &prepared.tensors {
        let on_cpu;
        let meta = if tensor.is_cpu() {
            tensor.meta()
        } else {
            on_cpu = tensor.try_cpu()?;
            on_cpu.meta()
        };
        torch_check!(
            meta.is_contiguous(MemoryFormat::Contiguous)
                && meta.numel() as usize * meta.itemsize() == *nbytes,
            "another thread changed the shape of a tensor while it was saved"
        );
        let storage = meta.storage()?;
        let locked = lock_storages([(storage, Access::Read)])?;
        meta.check_storage_bounds(storage.nbytes())?;
        let start = meta.storage_offset() as usize * meta.itemsize();
        output.write_all(locked.slice(storage, start, *nbytes)?)?;
    }
    Ok(())
}

fn prepare(tensors: &Dict, metadata: &Metadata) -> Result<Prepared> {
    let mut entries = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        let name = name.try_to_str()?;
        torch_check_value!(name != METADATA, "a tensor cannot have the name {METADATA}");
        let IValue::Tensor(tensor) = tensor else {
            return Err(torch_error!(
                Value,
                "safetensors stores only tensors, but `{name}` is {}",
                tensor.tag_kind()
            ));
        };
        torch_check_value!(
            tensor.is_contiguous(MemoryFormat::Contiguous),
            "the tensor `{name}` is not contiguous, and safetensors cannot store a view; save \
             x.contiguous() instead"
        );
        let place = DTYPES.iter().position(|(_, dtype)| *dtype == tensor.dtype());
        let place = place.ok_or_else(|| {
            torch_error!(Value, "safetensors has no name for the type {}", tensor.dtype())
        })?;
        entries.push((place, name, tensor));
    }
    check_not_shared(&entries)?;
    entries.sort_by_key(|(place, name, _)| (*place, *name));

    let json = |error| torch_error!(Value, "cannot write the header: {error}");
    let mut parts = Vec::with_capacity(entries.len() + 1);
    if !metadata.is_empty() {
        let metadata = serde_json::to_string(metadata).map_err(json)?;
        parts.push(format!("\"{METADATA}\":{metadata}"));
    }
    let mut end = 0;
    let mut sized = Vec::with_capacity(entries.len());
    for (place, name, tensor) in entries {
        let sizes = tensor.sizes();
        let nbytes = sizes.iter().product::<i64>() as usize * tensor.itemsize();
        sized.push((tensor.try_resolve_conj()?.try_resolve_neg()?, nbytes));
        let start = end;
        end += nbytes as u64;
        let info = TensorInfo {
            dtype: DTYPES[place].0.to_owned(),
            shape: sizes.iter().map(|size| *size as u64).collect(),
            data_offsets: (start, end),
        };
        let name = serde_json::to_string(name).map_err(json)?;
        parts.push(format!("{name}:{}", serde_json::to_string(&info).map_err(json)?));
    }
    let mut header = format!("{{{}}}", parts.join(","));
    // Spaces up to a multiple of 8, so that the tensors are aligned when a program maps the file.
    let size = header.len().next_multiple_of(LENGTH_SIZE as usize);
    header.extend(std::iter::repeat_n(' ', size - header.len()));
    torch_check_value!(
        size as u64 <= MAX_HEADER_SIZE,
        "the header has {size} bytes, but only {MAX_HEADER_SIZE} are allowed"
    );

    let mut bytes = (size as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    Ok(Prepared { header: bytes, tensors: sized })
}

/// `_find_shared_tensors`: fails if an element belongs to several of the tensors, which are contiguous.
fn check_not_shared(entries: &[(usize, &str, &Tensor)]) -> Result<()> {
    let mut areas = Vec::with_capacity(entries.len());
    for (_, name, tensor) in entries {
        let meta = tensor.meta();
        if meta.numel() > 0 {
            let start = meta.storage_offset();
            let storage = Arc::as_ptr(meta.storage()?.as_arc()).addr();
            areas.push((storage, start, start + meta.numel(), *name));
        }
    }
    areas.sort_unstable();
    for pair in areas.windows(2) {
        let [(storage, _, end, name), (next_storage, next_start, _, next_name)] = pair else {
            continue;
        };
        torch_check!(
            storage != next_storage || next_start >= end,
            "the tensors `{name}` and `{next_name}` share elements, which safetensors cannot store; \
             save one of them, or x.clone() of one"
        );
    }
    Ok(())
}

/// Optional arguments of [`load_file`].
#[derive(Debug, Clone)]
pub struct LoadFileOpts {
    /// Where the tensors go.
    pub device: Device,
}

impl Default for LoadFileOpts {
    fn default() -> LoadFileOpts {
        LoadFileOpts { device: DeviceType::CPU.into() }
    }
}

/// Loads the tensors of a file with their names, in the order in which the file has them.
///
/// The file may come from anybody: no number in it is trusted, and memory is reserved only for what the
/// file really contains.
#[track_caller]
pub fn load_file(path: impl AsRef<Path>) -> Dict {
    try_load_file(path).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load_file`], but returns the error: `Value` for a file that is damaged or has another format,
/// `NotImplemented` for a tensor of a type that torch2rust does not have, and `Io` when the file cannot
/// be read.
pub fn try_load_file(path: impl AsRef<Path>) -> Result<Dict> {
    try_load_file_opts(path, LoadFileOpts::default())
}

#[track_caller]
pub fn load_file_opts(path: impl AsRef<Path>, opts: LoadFileOpts) -> Dict {
    try_load_file_opts(path, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load_file_opts`], but returns the error.
pub fn try_load_file_opts(path: impl AsRef<Path>, opts: LoadFileOpts) -> Result<Dict> {
    read(open(path.as_ref())?, opts.device)
}

/// Like [`load_file`], from the bytes of a file.
#[track_caller]
pub fn load(bytes: &[u8]) -> Dict {
    try_load(bytes).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load`], but returns the error.
pub fn try_load(bytes: &[u8]) -> Result<Dict> {
    read(Cursor::new(bytes), DeviceType::CPU.into())
}

/// The text that a file has besides the tensors.
#[track_caller]
pub fn load_metadata(path: impl AsRef<Path>) -> Metadata {
    try_load_metadata(path).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`load_metadata`], but returns the error.
pub fn try_load_metadata(path: impl AsRef<Path>) -> Result<Metadata> {
    Ok(read_header(&mut open(path.as_ref())?)?.0)
}

/// What the header says about a tensor, after it was checked.
struct Entry {
    name: String,
    dtype: ScalarType,
    sizes: Vec<i64>,
    nbytes: usize,
}

fn read(mut input: impl Read + Seek, device: Device) -> Result<Dict> {
    let (_, entries) = read_header(&mut input)?;
    let allocator = get_allocator(DeviceType::CPU)?;
    let mut tensors = Dict::new();
    for Entry { name, dtype, sizes, nbytes } in entries {
        // It cannot grow, like that of the original.
        let storage = Storage::allocate(nbytes, allocator, false)?;
        let mut locked = lock_storages([(&storage, Access::Write)])?;
        // The tensors follow each other without a gap, so the input is at the right place.
        input.read_exact(locked.slice_mut(&storage, 0, nbytes)?)?;
        drop(locked);
        // Fails only for sizes that are too large, next to one that is 0.
        let tensor = contiguous_strides(&sizes)
            .and_then(|strides| rebuild_tensor(&storage, dtype, 0, &sizes, &strides))
            .map_err(|error| torch_error!(Value, "tensor `{}`: {error}", shorten(&name)))?;
        tensors.insert(name, if device.is_cpu() { tensor } else { tensor.try_to(device)? });
    }
    Ok(tensors)
}

/// Reads the header and checks it against the size of the file. The tensors come in the order of their
/// places, and the input is at the first one afterwards.
fn read_header(input: &mut (impl Read + Seek)) -> Result<(Metadata, Vec<Entry>)> {
    let file_size = input.seek(SeekFrom::End(0))?;
    input.seek(SeekFrom::Start(0))?;
    let after_length = file_size.checked_sub(LENGTH_SIZE);
    let after_length = after_length
        .ok_or_else(|| torch_error!(Value, "a safetensors file has at least 8 bytes"))?;
    let mut length = [0; LENGTH_SIZE as usize];
    input.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    torch_check_value!(
        length <= MAX_HEADER_SIZE,
        "the header has {length} bytes, but only {MAX_HEADER_SIZE} are allowed"
    );
    let data_size = after_length.checked_sub(length);
    let data_size =
        data_size.ok_or_else(|| torch_error!(Value, "the header is longer than the file"))?;

    let mut header = zeroed(length)?;
    input.read_exact(&mut header)?;
    let Header { metadata, mut tensors } = serde_json::from_slice(&header)
        .map_err(|error| torch_error!(Value, "the header is not valid: {error}"))?;
    tensors.sort_by_key(|(_, info)| info.data_offsets);
    let mut end = 0;
    let mut entries = Vec::with_capacity(tensors.len());
    for (name, info) in tensors {
        entries.push(check(name, &info, end)?);
        end = info.data_offsets.1;
    }
    torch_check_value!(
        end == data_size,
        "the tensors need {end} bytes, but the file has {data_size}"
    );
    Ok((metadata, entries))
}

/// Checks a tensor that has to start at `expected_start`.
fn check(name: String, info: &TensorInfo, expected_start: u64) -> Result<Entry> {
    let (start, end) = info.data_offsets;
    torch_check_value!(
        start == expected_start && end >= start,
        "the tensor `{}` does not start where the one before it ends",
        shorten(&name)
    );
    let dtype = DTYPES.iter().find(|(name, _)| *name == info.dtype).map(|(_, dtype)| *dtype);
    let dtype = dtype.ok_or_else(|| {
        torch_error!(
            Value,
            "the type {} of tensor `{}` is unknown",
            shorten(&info.dtype),
            shorten(&name)
        )
    })?;
    torch_check_value!(
        info.shape.len() <= MAX_DIMS,
        "{} dimensions are too many for tensor `{}`",
        info.shape.len(),
        shorten(&name)
    );
    let overflows =
        || torch_error!(Value, "the size of tensor `{}` does not fit 64 bits", shorten(&name));
    let numel = info.shape.iter().try_fold(1u64, |numel, size| numel.checked_mul(*size));
    let nbytes = numel.and_then(|numel| numel.checked_mul(dtype.element_size() as u64));
    let nbytes = nbytes.ok_or_else(overflows)?;
    torch_check_value!(
        nbytes == end - start,
        "the shape and the place of tensor `{}` have different sizes",
        shorten(&name)
    );
    dtype.check_storage_supported()?;
    let sizes: Result<_, _> = info.shape.iter().map(|size| i64::try_from(*size)).collect();
    let (Ok(sizes), Ok(nbytes)) = (sizes, usize::try_from(nbytes)) else {
        return Err(overflows());
    };
    Ok(Entry { name, dtype, sizes, nbytes })
}
