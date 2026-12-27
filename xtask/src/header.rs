// SPDX-License-Identifier: BSD-3-Clause

//! Writes the header of the C interface from the functions of `torch2rust-capi`, and checks that it is
//! current.
//!
//! `abi.txt` has the same declarations without comments. It is what programs were compiled with so far, so
//! a change that breaks them is noticed when the number of the interface stays the same.

use crate::util::{read, root, write};
use torch2rust_c10::{DeviceType, ErrorKind, MemoryFormat, ScalarType};
use torch2rust_codegen::c::header::{Constants, Header, check_abi, write as write_header};
use torch2rust_codegen::{Codegen, Model, Selection, c};

const HEADER: &str = "crates/torch2rust-capi/include/torch2rust.h";
const ABI: &str = "crates/torch2rust-capi/abi.txt";

pub fn run(only_checks: bool) -> Result<(), String> {
    let Header { text, abi } = generate().map_err(|error| error.to_string())?;
    let (header_path, abi_path) = (root().join(HEADER), root().join(ABI));
    let old = if abi_path.exists() { read(&abi_path)? } else { String::new() };
    check_abi(&old, &abi).map_err(|error| error.to_string())?;
    if only_checks {
        if read(&header_path)? != text || old != abi {
            return Err(format!("{HEADER} is not current; run `cargo xtask header`"));
        }
        println!("{HEADER} is current, with {} declarations", abi.lines().count());
        return Ok(());
    }
    write(&header_path, &text)?;
    write(&abi_path, &abi)
}

fn generate() -> torch2rust_codegen::Result<Header> {
    let model = Model::load()?;
    let codegen = Codegen::new(&model, &Selection::stage1())?;
    let sources = c::interface(&root().join("crates/torch2rust-capi/src"), &codegen)?;
    write_header(&sources, &constants())
}

/// The numbers that `torch2rust-c10` defines.
fn constants() -> Vec<Constants> {
    let mut statuses = vec![("T2R_OK".to_owned(), 0, "success".to_owned())];
    statuses.extend(ErrorKind::ALL.iter().map(|kind| {
        let python = match kind {
            ErrorKind::Internal => "a bug in torch2rust",
            ErrorKind::LinAlg => "a matrix without the wanted result, such as a singular one",
            kind => kind.python_name(),
        };
        (constant("T2R_ERROR", kind.name()), kind.code().into(), python.to_owned())
    }));
    let is_stored = |dtype: &&ScalarType| dtype.check_storage_supported().is_ok();
    let dtypes = ScalarType::ALL.iter().filter(is_stored).map(|dtype| {
        (format!("T2R_{}", dtype.name().to_uppercase()), *dtype as i64, String::new())
    });
    let devices = [DeviceType::CPU, DeviceType::CUDA, DeviceType::MPS, DeviceType::Meta];
    let devices = devices.map(|device| {
        let about = if device == DeviceType::Meta { "shapes without numbers" } else { "" };
        (constant("T2R_DEVICE", &device.to_string()), device as i64, about.to_owned())
    });
    let formats = [
        ("T2R_CONTIGUOUS_FORMAT", MemoryFormat::Contiguous, "row by row"),
        ("T2R_PRESERVE_FORMAT", MemoryFormat::Preserve, "that of the input"),
        ("T2R_CHANNELS_LAST", MemoryFormat::ChannelsLast, "for images: those of a pixel together"),
        ("T2R_CHANNELS_LAST_3D", MemoryFormat::ChannelsLast3d, "the same with five dimensions"),
    ];
    let formats =
        formats.map(|(name, format, doc)| (name.to_owned(), format as i64, doc.to_owned()));
    let strided = torch2rust_c10::Layout::Strided as i64;
    let layouts =
        [("T2R_STRIDED".to_owned(), strided, "the only one that torch2rust has".to_owned())];
    vec![
        Constants { of: "t2r_status", values: statuses },
        Constants { of: "t2r_dtype", values: dtypes.collect() },
        Constants { of: "t2r_device_type", values: devices.into() },
        Constants { of: "t2r_memory_format", values: formats.into() },
        Constants { of: "t2r_layout", values: layouts.into() },
    ]
}

/// `T2R_ERROR_OUT_OF_MEMORY` for `OutOfMemory`.
fn constant(prefix: &str, name: &str) -> String {
    let mut constant = format!("{prefix}_");
    for (i, c) in name.chars().enumerate() {
        if i > 0 && c.is_uppercase() {
            constant.push('_');
        }
        constant.push(c.to_ascii_uppercase());
    }
    constant
}
