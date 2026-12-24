// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial caffe2/serialize/inline_container.h (missing: ChunkRecordIterator, reading with several readers, getRecordOffsetNoRead, debug records)
//   partial caffe2/serialize/inline_container.cc (missing: ChunkRecordIterator, reading with several readers, getRecordOffsetNoRead, debug records, compressed records)
//   partial caffe2/serialize/versions.h (missing: versions of the byte code)
//   replaced caffe2/serialize/read_adapter_interface.h
//   replaced caffe2/serialize/read_adapter_interface.cc
//   replaced caffe2/serialize/file_adapter.h
//   replaced caffe2/serialize/file_adapter.cc
//   replaced caffe2/serialize/istream_adapter.h
//   replaced caffe2/serialize/istream_adapter.cc
//   replaced caffe2/serialize/in_memory_adapter.h
//   replaced caffe2/serialize/crc_alt.h
//   replaced caffe2/serialize/crc.cc

//! The container of a `.pt` file: a zip archive whose records are stored without compression, all in
//! one folder, and with their data at multiples of 64 bytes.
//!
//! The writer produces the same bytes as the original with its library `miniz`. The reader takes any
//! zip archive that follows these rules. It trusts no number in the file: every record has to lie in
//! a part of the file of its own, so all records together are never larger than the file.

use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use torch2rust_c10::{Error, Result, torch_check, torch_error};

const MIN_SUPPORTED_FILE_FORMAT_VERSION: u64 = 1;
const MAX_SUPPORTED_FILE_FORMAT_VERSION: u64 = 10;
const PRODUCED_FILE_FORMAT_VERSION: u64 = 3;

const SERIALIZATION_ID_RECORD_NAME: &str = ".data/serialization_id";

/// Where the data of a record may start: at multiples of this number.
pub const STORAGE_ALIGNMENT: u64 = 64;

/// The name of the folder in an archive that has no file name.
pub const DEFAULT_ARCHIVE_NAME: &str = "archive";

const LOCAL_HEADER: u32 = 0x0403_4b50;
const DATA_DESCRIPTOR: u32 = 0x0807_4b50;
const DIRECTORY_ENTRY: u32 = 0x0201_4b50;
const DIRECTORY_END: u32 = 0x0605_4b50;
const DIRECTORY_END_64: u32 = 0x0606_4b50;
const DIRECTORY_LOCATOR_64: u32 = 0x0706_4b50;

const LOCAL_HEADER_SIZE: u64 = 30;
const DIRECTORY_ENTRY_SIZE: u64 = 46;
const DIRECTORY_END_SIZE: u64 = 22;
const DIRECTORY_END_64_SIZE: u64 = 56;
const DIRECTORY_LOCATOR_64_SIZE: u64 = 20;

/// Encryption of three kinds, and data that is only a change to an older file.
const FLAGS_UNSUPPORTED: u16 = 1 | 1 << 5 | 1 << 6 | 1 << 13;
const FLAG_HAS_DESCRIPTOR: u16 = 1 << 3;
const FLAG_UTF8: u16 = 1 << 11;

/// The extra field with the numbers that do not fit 32 bits.
const EXTRA_ZIP64: u16 = 1;

const MAX_32: u64 = u32::MAX as u64;

#[cold]
fn broken(what: impl std::fmt::Display) -> Error {
    torch_error!(
        Runtime,
        "PytorchStreamReader failed {what}. The file is corrupted. This can happen if it was not \
         saved properly, was transferred incorrectly, or was modified after saving."
    )
}

/// Takes numbers from the start of some bytes and fails at their end.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        let ends = || broken("reading zip archive: a header ends too early");
        let (taken, rest) = self.0.split_at_checked(count).ok_or_else(ends)?;
        self.0 = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let taken = self.bytes(N)?;
        Ok(taken.try_into().expect("the length is N"))
    }

    fn u16(&mut self) -> Result<u16> {
        self.array().map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }
}

#[derive(Debug, Clone, Copy)]
struct Record {
    /// Where the header in front of the data starts.
    header: u64,
    /// Where the next record or the directory starts, which the data must not reach.
    end: u64,
    size: u64,
    is_compressed: bool,
}

/// Reads the records of an archive.
///
/// Like the original, it does not compare the checksums of the records. PyTorch can write files
/// without them, and they would not protect against somebody who changes a file on purpose.
pub struct PyTorchStreamReader<R> {
    input: BufReader<R>,
    /// The position of `input`, counted from the start of the archive.
    position: u64,
    size: u64,
    records: HashMap<String, Record>,
}

impl<R: Read + Seek> PyTorchStreamReader<R> {
    /// Reads the directory of the archive that starts at the current position of `input` and ends with
    /// it.
    pub fn new(mut input: R) -> Result<PyTorchStreamReader<R>> {
        let start = input.stream_position()?;
        let end = input.seek(SeekFrom::End(0))?;
        input.seek(SeekFrom::Start(start))?;
        let mut reader = PyTorchStreamReader {
            input: BufReader::new(input),
            position: 0,
            size: end.saturating_sub(start),
            records: HashMap::new(),
        };
        reader.read_directory()?;
        reader.check_version()?;
        Ok(reader)
    }

    pub fn has_record(&self, name: &str) -> bool {
        self.records.contains_key(name)
    }

    /// The number of bytes of a record. All records together are not larger than the file.
    pub fn record_size(&self, name: &str) -> Result<u64> {
        self.record(name).map(|record| record.size)
    }

    fn record(&self, name: &str) -> Result<Record> {
        let record = self.records.get(name).copied();
        let record = record.ok_or_else(|| {
            broken(format_args!("locating file {}: file not found", shorten(name)))
        })?;
        torch_check!(
            !record.is_compressed,
            "The record {} is compressed. torch2rust reads only records without compression, as \
             torch.save writes them.",
            shorten(name)
        );
        Ok(record)
    }

    /// A whole record.
    pub fn get_record(&mut self, name: &str) -> Result<Vec<u8>> {
        let mut data = zeroed(self.record_size(name)?)?;
        self.read_record(name, &mut data)?;
        Ok(data)
    }

    /// Reads a record to its place. The length of `data` has to be [`PyTorchStreamReader::record_size`].
    pub fn read_record(&mut self, name: &str, data: &mut [u8]) -> Result<()> {
        let record = self.record(name)?;
        torch_check!(
            record.size == data.len() as u64,
            "record size {} mismatch with dst size {}",
            record.size,
            data.len()
        );
        let mut header = [0; LOCAL_HEADER_SIZE as usize];
        self.read_at(record.header, &mut header)?;
        let mut fields = Fields(&header);
        if fields.u32()? != LOCAL_HEADER {
            return Err(broken(format_args!("reading file {}: no header", shorten(name))));
        }
        fields.bytes(22)?;
        let (name_size, extra_size) = (fields.u16()?, fields.u16()?);
        let start =
            record.header + LOCAL_HEADER_SIZE + u64::from(name_size) + u64::from(extra_size);
        if start.checked_add(record.size).is_none_or(|end| end > record.end) {
            return Err(broken(format_args!(
                "reading file {}: it reaches into the next one",
                shorten(name)
            )));
        }
        self.read_at(start, data)
    }

    /// The caller has checked that the position is not beyond the end of the file.
    fn read_at(&mut self, position: u64, data: &mut [u8]) -> Result<()> {
        // Keeps what is in the buffer. The records usually follow each other.
        self.input.seek_relative(position.wrapping_sub(self.position) as i64)?;
        self.input.read_exact(data)?;
        self.position = position + data.len() as u64;
        Ok(())
    }

    fn read_vec(&mut self, position: u64, size: u64) -> Result<Vec<u8>> {
        let mut data = zeroed(size)?;
        self.read_at(position, &mut data)?;
        Ok(data)
    }

    fn read_directory(&mut self) -> Result<()> {
        let (start, size, count) = self.find_directory()?;
        let directory = self.read_vec(start, size)?;
        let mut fields = Fields(&directory);

        let mut folder = None;
        let mut starts = Vec::new();
        for _ in 0..count {
            let (path, record) = read_entry(&mut fields)?;
            let folder = match folder {
                Some(folder) => folder,
                None => {
                    let end = path.find('/').ok_or_else(|| {
                        let path = shorten(path);
                        torch_error!(Runtime, "file in archive is not in a subdirectory: {path}")
                    })?;
                    *folder.insert(&path[..=end])
                }
            };
            let name = path.strip_prefix(folder).ok_or_else(|| {
                let (folder, path) = (shorten(folder), shorten(path));
                torch_error!(Runtime, "file in archive is not in a subdirectory {folder}: {path}")
            })?;
            starts.push((record.header, path.len(), name));
            if self.records.insert(name.to_owned(), record).is_some() {
                return Err(broken(format_args!(
                    "reading zip archive: there are two files {}",
                    shorten(name)
                )));
            }
        }

        // Gives every record the bytes up to the next one.
        starts.sort_unstable();
        let ends = starts.iter().skip(1).map(|(next, ..)| *next).chain([start]);
        for (&(header, path_size, name), end) in starts.iter().zip(ends) {
            let record = self.records.get_mut(name).expect("the name is from the same list");
            record.end = end;
            let smallest = header
                .checked_add(LOCAL_HEADER_SIZE + path_size as u64)
                .and_then(|data| data.checked_add(record.size));
            if smallest.is_none_or(|smallest| smallest > end) {
                return Err(broken(format_args!(
                    "reading zip archive: file {} is outside the archive or overlaps with another",
                    shorten(name)
                )));
            }
        }
        Ok(())
    }

    /// The start, the size and the number of entries of the directory, which lies inside the file.
    fn find_directory(&mut self) -> Result<(u64, u64, u64)> {
        // Only a comment may follow the last header, and its length has 16 bits.
        let tail_size = self.size.min(DIRECTORY_END_SIZE + u64::from(u16::MAX));
        let tail_start = self.size - tail_size;
        let tail = self.read_vec(tail_start, tail_size)?;
        let place = tail
            .windows(DIRECTORY_END_SIZE as usize)
            .rposition(|bytes| bytes.starts_with(&DIRECTORY_END.to_le_bytes()))
            .ok_or_else(|| broken("reading zip archive: failed finding central directory"))?;
        let mut fields = Fields(&tail[place..]);
        fields.bytes(4)?;
        let disks = (fields.u16()?, fields.u16()?);
        let mut counts = (u64::from(fields.u16()?), u64::from(fields.u16()?));
        let mut end = tail_start + place as u64;
        let (mut size, mut start) = (u64::from(fields.u32()?), u64::from(fields.u32()?));
        let mut disks = (u32::from(disks.0), u32::from(disks.1));

        if let Some(locator) = end.checked_sub(DIRECTORY_LOCATOR_64_SIZE) {
            let bytes = self.read_vec(locator, DIRECTORY_LOCATOR_64_SIZE)?;
            let mut fields = Fields(&bytes);
            if fields.u32()? == DIRECTORY_LOCATOR_64 {
                fields.bytes(4)?;
                let (position, parts) = (fields.u64()?, fields.u32()?);
                if parts != 1
                    || locator.checked_sub(DIRECTORY_END_64_SIZE).is_none_or(|last| position > last)
                {
                    return Err(broken("reading zip archive: invalid header"));
                }
                let bytes = self.read_vec(position, DIRECTORY_END_64_SIZE)?;
                let mut fields = Fields(&bytes);
                if fields.u32()? != DIRECTORY_END_64 {
                    return Err(broken("reading zip archive: invalid header"));
                }
                fields.bytes(12)?;
                disks = (fields.u32()?, fields.u32()?);
                counts = (fields.u64()?, fields.u64()?);
                (size, start) = (fields.u64()?, fields.u64()?);
                end = position;
            }
        }

        if disks != (0, 0) || counts.0 != counts.1 {
            return Err(broken("reading zip archive: it has several parts"));
        }
        let count = counts.0;
        torch_check!(count > 0, "archive does not contain any files");
        if start.checked_add(size).is_none_or(|last| last > end)
            || count > size / DIRECTORY_ENTRY_SIZE
        {
            return Err(broken("reading zip archive: the directory is outside the archive"));
        }
        Ok((start, size, count))
    }

    fn check_version(&mut self) -> Result<()> {
        let name = if self.has_record(".data/version") { ".data/version" } else { "version" };
        let record = self.get_record(name)?;
        let version = std::str::from_utf8(&record).ok().and_then(|text| text.trim().parse().ok());
        let version: u64 = version.ok_or_else(|| {
            let text = shorten(&String::from_utf8_lossy(&record));
            torch_error!(Runtime, "Couldn't parse the version {text} as Long Long.")
        })?;
        torch_check!(
            version >= MIN_SUPPORTED_FILE_FORMAT_VERSION,
            "Attempted to read a PyTorch file with version {version}, but the minimum supported \
             version for reading is {MIN_SUPPORTED_FILE_FORMAT_VERSION}. Your PyTorch script module \
             file is too old. Please regenerate it with latest version of PyTorch to mitigate this \
             issue."
        );
        torch_check!(
            version <= MAX_SUPPORTED_FILE_FORMAT_VERSION,
            "Attempted to read a PyTorch file with version {version}, but the maximum supported \
             version for reading is {MAX_SUPPORTED_FILE_FORMAT_VERSION}. The file comes from a newer \
             PyTorch than torch2rust knows."
        );
        Ok(())
    }
}

/// Reads one entry of the directory: the path and the record, whose end is not known yet.
fn read_entry<'a>(fields: &mut Fields<'a>) -> Result<(&'a str, Record)> {
    if fields.u32()? != DIRECTORY_ENTRY {
        return Err(broken("reading zip archive: invalid header"));
    }
    fields.bytes(4)?;
    let (flags, method) = (fields.u16()?, fields.u16()?);
    fields.bytes(8)?;
    let mut numbers = [0u64; 3];
    let (stored_size, size) = (fields.u32()?, fields.u32()?);
    let (path_size, extra_size, comment_size) = (fields.u16()?, fields.u16()?, fields.u16()?);
    let disk = fields.u16()?;
    fields.bytes(6)?;
    let header = fields.u32()?;
    let path = fields.bytes(path_size.into())?;
    let mut extra = Fields(fields.bytes(extra_size.into())?);
    fields.bytes(comment_size.into())?;

    // Numbers that do not fit are in the extra field, in this order.
    let short = [size, stored_size, header];
    let mut large = Fields(&[]);
    while short.contains(&u32::MAX) && !extra.0.is_empty() {
        let (id, size) = (extra.u16()?, extra.u16()?);
        let content = extra.bytes(size.into())?;
        if id == EXTRA_ZIP64 {
            large = Fields(content);
            break;
        }
    }
    for (number, short) in numbers.iter_mut().zip(short) {
        *number = if short == u32::MAX { large.u64()? } else { short.into() };
    }
    let [size, stored_size, header] = numbers;

    let path = std::str::from_utf8(path)
        .map_err(|_| broken("reading zip archive: the name of a file is not UTF-8"))?;
    torch_check!(
        flags & FLAGS_UNSUPPORTED == 0,
        "The record {} is encrypted or not complete.",
        shorten(path)
    );
    if disk != 0 {
        return Err(broken("reading zip archive: it has several parts"));
    }
    let is_compressed = method != 0;
    if !is_compressed && size != stored_size {
        return Err(broken(format_args!(
            "reading zip archive: file {} has two sizes",
            shorten(path)
        )));
    }
    // What a compressed record takes in the file. Nobody can read it, so its real size does not matter.
    Ok((path, Record { header, end: 0, size: stored_size, is_compressed }))
}

/// Text from a file, for a message: without line breaks and other control characters, and not longer
/// than a message should be.
pub(crate) fn shorten(text: &str) -> String {
    const LONGEST: usize = 100;
    let mut result: String = text.chars().take(LONGEST).flat_map(char::escape_debug).collect();
    if text.chars().nth(LONGEST).is_some() {
        result.push_str("...");
    }
    result
}

/// Memory for bytes from a file. The caller has compared `size` with the size of the file. Memory that
/// is missing nevertheless is an error and does not end the program.
pub(crate) fn zeroed(size: u64) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    let size = usize::try_from(size).ok().filter(|size| data.try_reserve_exact(*size).is_ok());
    let size =
        size.ok_or_else(|| torch_error!(OutOfMemory, "not enough memory to read the file"))?;
    data.resize(size, 0);
    Ok(data)
}

/// The name of the folder in the archive with the given file name: without directories and without the
/// part from the last point on.
pub fn basename(name: &str) -> &str {
    let name = name.rsplit(['/', '\\']).next().unwrap_or_default();
    name.rfind('.').map_or(name, |end| &name[..end])
}

/// `c10::hash_combine`.
fn hash_combine(seed: u64, value: u64) -> u64 {
    let mixed = value.wrapping_add(0x9e37_79b9).wrapping_add(seed << 6).wrapping_add(seed >> 2);
    seed ^ mixed
}

/// A record whose data is being written.
struct OpenRecord {
    path: String,
    /// Where its header starts.
    header: u64,
    size: u64,
    flags: u16,
}

/// The extra field with those numbers of a record that do not fit 32 bits, or nothing
/// (`mz_zip_writer_create_zip64_extra_data`).
fn extra_for_large(size: u64, stored_size: u64, header: u64) -> Vec<u8> {
    let mut numbers = Vec::new();
    if size >= MAX_32 {
        numbers.extend([size, stored_size]);
    }
    if header >= MAX_32 {
        numbers.push(header);
    }
    let mut extra = Vec::new();
    if !numbers.is_empty() {
        extra.extend(EXTRA_ZIP64.to_le_bytes());
        extra.extend((8 * numbers.len() as u16).to_le_bytes());
        extra.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    }
    extra
}

/// Writes an archive from its first byte to its last.
pub struct PyTorchStreamWriter<W> {
    output: W,
    position: u64,
    /// The name of the archive with a slash.
    folder: String,
    names: HashSet<String>,
    /// The entries for the records that are written.
    directory: Vec<u8>,
    combined_record_name_hash: u64,
    combined_uncomp_crc32: u64,
}

impl<W: Write> PyTorchStreamWriter<W> {
    pub fn new(output: W, archive_name: &str) -> PyTorchStreamWriter<W> {
        PyTorchStreamWriter {
            output,
            position: 0,
            folder: format!("{archive_name}/"),
            names: HashSet::new(),
            directory: Vec::new(),
            combined_record_name_hash: 0,
            combined_uncomp_crc32: 0,
        }
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        self.output.write_all(data)?;
        self.position += data.len() as u64;
        Ok(())
    }

    pub fn write_record(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let record = self.begin_record(name, data.len() as u64)?;
        let mut checksum = crc32fast::Hasher::new();
        // The checksum and the output then find the same part in the cache of the processor.
        const CHUNK: usize = 256 * 1024;
        for chunk in data.chunks(CHUNK) {
            checksum.update(chunk);
            self.write(chunk)?;
        }
        self.end_record(record, checksum.finalize())
    }

    /// Writes everything in front of the data of a record.
    fn begin_record(&mut self, name: &str, size: u64) -> Result<OpenRecord> {
        torch_check!(self.names.insert(name.to_owned()), "Tried to serialize file twice: {name}");
        let path = format!("{}{name}", self.folder);
        let header = self.position;
        let path_size = u16::try_from(path.len())
            .map_err(|_| torch_error!(Runtime, "the name {} is too long", shorten(&path)))?;

        // The original does not know yet how much space the data will take, and writes 0.
        let extra = extra_for_large(size, 0, header);
        let start = header + LOCAL_HEADER_SIZE + u64::from(path_size) + extra.len() as u64 + 4;
        let padding = (start.next_multiple_of(STORAGE_ALIGNMENT) - start) as u16;
        let local_extra_size = extra.len() as u16 + 4 + padding;

        // The sizes and the checksum follow the data, so that nothing has to be written twice.
        let flags = FLAG_UTF8 | if size > 0 { FLAG_HAS_DESCRIPTOR } else { 0 };
        let mut bytes = Vec::with_capacity(256);
        bytes.extend(LOCAL_HEADER.to_le_bytes());
        bytes.extend([0; 2]);
        bytes.extend(flags.to_le_bytes());
        bytes.extend([0; 18]);
        bytes.extend(path_size.to_le_bytes());
        bytes.extend(local_extra_size.to_le_bytes());
        bytes.extend(path.as_bytes());
        bytes.extend(&extra);
        bytes.extend(b"FB");
        bytes.extend(padding.to_le_bytes());
        bytes.resize(bytes.len() + usize::from(padding), b'Z');
        self.write(&bytes)?;

        self.combined_record_name_hash =
            hash_combine(self.combined_record_name_hash, hash_of_name(name));
        Ok(OpenRecord { path, header, size, flags })
    }

    /// Writes what follows the data of a record, and its entry for the directory.
    fn end_record(&mut self, record: OpenRecord, checksum: u32) -> Result<()> {
        let OpenRecord { path, header, size, flags } = record;
        let extra = extra_for_large(size, size, header);
        if size > 0 {
            let mut bytes = Vec::with_capacity(24);
            bytes.extend(DATA_DESCRIPTOR.to_le_bytes());
            bytes.extend(checksum.to_le_bytes());
            if extra.is_empty() {
                bytes.extend([size as u32; 2].map(u32::to_le_bytes).as_flattened());
            } else {
                bytes.extend([size; 2].map(u64::to_le_bytes).as_flattened());
            }
            self.write(&bytes)?;
            self.combined_uncomp_crc32 = hash_combine(self.combined_uncomp_crc32, checksum.into());
        }

        let short = |number: u64| (number.min(MAX_32) as u32).to_le_bytes();
        let entry = &mut self.directory;
        entry.extend(DIRECTORY_ENTRY.to_le_bytes());
        entry.extend([0; 4]);
        entry.extend(flags.to_le_bytes());
        entry.extend([0; 6]);
        entry.extend(checksum.to_le_bytes());
        entry.extend(short(size));
        entry.extend(short(size));
        // `begin_record` checked the length.
        entry.extend((path.len() as u16).to_le_bytes());
        entry.extend((extra.len() as u16).to_le_bytes());
        entry.extend([0; 10]);
        entry.extend(short(header));
        entry.extend(path.as_bytes());
        entry.extend(&extra);
        Ok(())
    }

    /// Writes the records that every archive has and the directory, and returns the output.
    pub fn write_end_of_file(mut self) -> Result<W> {
        self.write_record("version", format!("{PRODUCED_FILE_FORMAT_VERSION}\n").as_bytes())?;
        self.write_serialization_id()?;

        let (start, size) = (self.position, self.directory.len() as u64);
        let count = self.names.len() as u64;
        let mut bytes = std::mem::take(&mut self.directory);
        let end = start + size;
        bytes.extend(DIRECTORY_END_64.to_le_bytes());
        bytes.extend((DIRECTORY_END_64_SIZE - 12).to_le_bytes());
        // Written by version 3.0 on Unix, and readable from version 4.5 on.
        bytes.extend([0x1e, 3, 45, 0]);
        bytes.extend([0; 8]);
        bytes.extend([count, count, size, start].map(u64::to_le_bytes).as_flattened());
        bytes.extend(DIRECTORY_LOCATOR_64.to_le_bytes());
        bytes.extend([0; 4]);
        bytes.extend(end.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(DIRECTORY_END.to_le_bytes());
        bytes.extend([0; 4]);
        bytes.extend([count.min(u16::MAX.into()) as u16; 2].map(u16::to_le_bytes).as_flattened());
        bytes.extend(
            [size, start].map(|n| n.min(MAX_32) as u32).map(u32::to_le_bytes).as_flattened(),
        );
        bytes.extend([0; 2]);
        self.write(&bytes)?;
        Ok(self.output)
    }

    /// Writes 40 digits that depend on the names and the contents of the records.
    ///
    /// The last 20 are those of the original. The first 20 come there from the hash function and the
    /// order of a set in the C++ library, which differ between systems. Here they do not.
    fn write_serialization_id(&mut self) -> Result<()> {
        let (names, contents) = (self.combined_record_name_hash, self.combined_uncomp_crc32);
        let id = format!("{names:020}{contents:020}");
        self.write_record(SERIALIZATION_ID_RECORD_NAME, id.as_bytes())
    }
}

/// FNV-1a.
fn hash_of_name(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use torch2rust_parity::Suite;

    /// A file with zeros in the middle that take no memory.
    struct Sparse {
        head: Vec<u8>,
        zeros: u64,
        tail: Vec<u8>,
        position: u64,
    }

    impl Read for Sparse {
        fn read(&mut self, data: &mut [u8]) -> std::io::Result<usize> {
            let end = self.head.len() as u64 + self.zeros;
            let mut count = 0;
            for byte in data {
                let place = self.position;
                *byte = match (self.head.get(place as usize), place.checked_sub(end)) {
                    (Some(byte), _) => *byte,
                    (None, None) => 0,
                    (None, Some(place)) => match self.tail.get(place as usize) {
                        Some(byte) => *byte,
                        None => break,
                    },
                };
                self.position += 1;
                count += 1;
            }
            Ok(count)
        }
    }

    impl Seek for Sparse {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            let end = self.head.len() as u64 + self.zeros + self.tail.len() as u64;
            self.position = match to {
                SeekFrom::Start(position) => position,
                SeekFrom::End(offset) => end.checked_add_signed(offset).unwrap(),
                SeekFrom::Current(offset) => self.position.checked_add_signed(offset).unwrap(),
            };
            Ok(self.position)
        }
    }

    /// PyTorch made the file without writing the data of the tensors, and the test does the same.
    #[test]
    fn archives_beyond_4_gb_have_the_same_bytes_as_in_pytorch() {
        let cases = Suite::load("serialize_large").cases;
        for case in &cases {
            let (head, tail) = (&case.outputs[0].bytes, &case.outputs[1].bytes);
            let zeros = case.args["zeros"].as_u64().unwrap();
            let (head, tail) = (head.clone(), tail.clone());
            let whole = [&head[..], &tail].concat();
            let mut reader =
                PyTorchStreamReader::new(Sparse { head, zeros, tail, position: 0 }).unwrap();
            assert_eq!(reader.record_size("data/0").unwrap(), zeros);
            assert_eq!(reader.get_record("data/1").unwrap(), [0; 8]);

            let mut writer = PyTorchStreamWriter::new(Vec::new(), "large");
            for name in ["data.pkl", ".format_version", ".storage_alignment", "byteorder"] {
                writer.write_record(name, &reader.get_record(name).unwrap()).unwrap();
            }
            for (name, size) in [("data/0", zeros), ("data/1", 8)] {
                let record = writer.begin_record(name, size).unwrap();
                if size == zeros {
                    writer.position += zeros;
                } else {
                    writer.write(&[0; 8]).unwrap();
                }
                writer.end_record(record, 0).unwrap();
            }
            let mut written = writer.write_end_of_file().unwrap();
            assert_eq!(written.len(), whole.len());
            // The first 20 digits of the number that identifies the file and its two checksums.
            let hidden = |i: usize| {
                let id = "large/.data/serialization_id".len();
                let find = |magic: &[u8]| whole.windows(4).rposition(|b| b == magic).unwrap();
                let (entry, descriptor) = (find(b"PK\x01\x02"), find(b"PK\x07\x08"));
                assert!(whole[entry + 46..].len() > id);
                (descriptor - 40..descriptor - 20).contains(&i)
                    || (descriptor + 4..descriptor + 8).contains(&i)
                    || (entry + 16..entry + 20).contains(&i)
            };
            for i in (whole.len() - 1000..whole.len()).filter(|i| hidden(*i)) {
                written[i] = whole[i];
            }
            assert!(written == whole, "{}", case.name);
        }
        assert_eq!(cases.len(), 3);
    }

    #[test]
    fn the_folder_has_the_name_of_the_file() {
        for (path, name) in [
            ("a.pt", "a"),
            ("/tmp/model.v2.pt", "model.v2"),
            ("folder.d/model", "model"),
            ("..\\model.pt", "model"),
            (".pt", ""),
            ("folder/", ""),
        ] {
            assert_eq!(basename(path), name);
        }
    }
}
