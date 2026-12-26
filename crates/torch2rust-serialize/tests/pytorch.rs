// SPDX-License-Identifier: BSD-3-Clause

//! `.pt` files that PyTorch wrote, and those that it can read.

mod common;

use common::{Folder, check_with_pytorch, describe, kind};
use serde_json::{Value, json};
use std::io::Cursor;
use std::sync::Arc;
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::{DeviceType, ErrorKind, Result, ScalarType, bf16, f16};
use torch2rust_parity::{Case, Suite};
use torch2rust_serialize::{
    LoadOpts, MapLocation, save, save_to, try_load, try_load_from, try_load_from_opts, try_save,
    try_save_to,
};

fn map_location(case: &Case) -> Option<MapLocation> {
    match &case.args["map_location"] {
        Value::Null => None,
        Value::String(name) => Some(name.as_str().into()),
        Value::Object(names) => {
            let name = |name: &Value| name.as_str().unwrap().to_owned();
            Some(MapLocation::Each(names.iter().map(|(k, v)| (k.clone(), name(v))).collect()))
        }
        other => panic!("{other}"),
    }
}

/// Hides what depends on the C++ library: the first half of the number that identifies the file, and
/// the checksums of the record with this number, which is the last one.
fn without_id(file: &[u8]) -> Vec<u8> {
    let mut file = file.to_vec();
    let name = b".data/serialization_id";
    let last = |file: &[u8], part: &[u8]| {
        file.windows(part.len()).rposition(|bytes| bytes == part).expect("the part is there")
    };
    let entry = last(&file, b"PK\x01\x02");
    assert!(file[entry..].windows(name.len()).any(|bytes| bytes == name));
    let descriptor = last(&file, b"PK\x07\x08");
    file[entry + 16..entry + 20].fill(0);
    file[descriptor + 4..descriptor + 8].fill(0);
    file[descriptor - 40..descriptor - 20].fill(0);
    file
}

#[test]
fn loads_what_pytorch_saves_and_writes_the_same_bytes() {
    torch2rust_autograd::register();
    let mut again = Vec::new();
    for case in Suite::load("serialize_pt").cases {
        let file = &case.outputs[0].bytes;
        let opts = LoadOpts { map_location: map_location(&case), ..LoadOpts::default() };
        let value = try_load_from_opts(Cursor::new(file), opts)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let (description, storages) = describe(&value);
        assert_eq!(description, case.args["value"], "{}", case.name);
        let expected: Vec<&Vec<u8>> =
            case.outputs[1..].iter().map(|storage| &storage.bytes).collect();
        assert_eq!(storages.iter().collect::<Vec<_>>(), expected, "{}", case.name);

        let mut written = Vec::new();
        if let Some(name) = case.args["path"].as_str() {
            let folder = Folder::new();
            save(&value, folder.join(name));
            written = std::fs::read(folder.join(name)).unwrap();
        } else {
            save_to(&value, &mut written);
        }
        if case.args["identical"] == true {
            assert!(without_id(&written) == without_id(file), "{}: the files differ", case.name);
        }
        let copy = try_load_from(Cursor::new(&written)).unwrap();
        assert_eq!(describe(&copy), (description, storages), "{}", case.name);
        again.push((written, value));
    }

    // All files together, because PyTorch takes a second to start.
    let folder = Folder::new();
    for (i, (file, _)) in again.iter().enumerate() {
        std::fs::write(folder.join(&format!("{i:03}.pt")), file).unwrap();
    }
    let expected: Vec<_> = again.iter().map(|(_, value)| describe(value)).collect();
    check_with_pytorch(&folder, &expected);
}

/// `load_state_dict` decides with the versions which entries an old file cannot have.
#[test]
fn a_state_dict_keeps_the_versions_of_its_modules() {
    let cases = Suite::load("serialize_pt").cases;
    let load = |name: &str| {
        let case = cases.iter().find(|case| case.name == name).unwrap();
        try_load_from(Cursor::new(&case.outputs[0].bytes)).unwrap().into_dict()
    };
    let model = load("module");
    let versions = model.metadata().unwrap();
    // The second module is a `BatchNorm1d`.
    assert_eq!((versions["0"]["version"].to_int(), versions["1"]["version"].to_int()), (1, 2));
    assert!(model.contains_key("1.num_batches_tracked") && !model.contains_key("_metadata"));
    let empty = load("module without parameters");
    assert!(empty.is_empty() && empty.metadata().unwrap().contains_key(""));
    assert!(load("ordered").metadata().is_none());
}

/// Values that no file of PyTorch has, or that come from Rust.
#[test]
fn pytorch_loads_what_rust_builds() {
    torch2rust_autograd::register();
    let shared = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3]);
    let leaf = Tensor::from_slice(&[0.5f64], [1, 1]);
    leaf.as_impl().set_requires_grad(true).unwrap();
    let mut deep = IValue::from(vec![1]);
    for _ in 0..50 {
        deep = IValue::from(vec![deep]);
    }
    let mut model = Dict::from([("weight", &shared), ("tied", &shared)]);
    let version = |version| Dict::from([("version", version)]);
    model.set_metadata(Some(Dict::from([("", version(1)), ("norm", version(2))])));
    let mut empty = Dict::new();
    empty.set_metadata(Some(Dict::new()));
    let mut counter = Dict::from([(30i64, 1i64), (80i64, 2i64)]);
    counter.set_counter(true);
    let value = Dict::from([
        ("model", IValue::from(model)),
        ("empty model", empty.into()),
        ("counter", counter.into()),
        ("half", Tensor::from_slice(&[f16::from_f32(1.5), f16::NAN], [2]).into()),
        ("bfloat", Tensor::from_slice(&[bf16::from_f32(-2.5)], []).into()),
        ("bool", Tensor::from_slice(&[true, false], [2, 1]).into()),
        ("bytes", Tensor::from_slice(&[0u8, 255], [2]).into()),
        ("empty", Tensor::from_slice::<i64>(&[], [2, 0]).into()),
        ("leaf", leaf.into()),
        ("state", Dict::from([(0, Dict::from([("step", 1.5)])), (17, Dict::new())]).into()),
        ("settings", (Some("text"), None::<f64>, vec![(1, true)]).into()),
        ("dtype", ScalarType::BFloat16.into()),
        ("device", DeviceType::MPS.into()),
        ("deep", deep),
    ]);
    let mut value = IValue::from(value);
    let folder = Folder::new();
    save(&value, folder.join("a.pt"));
    let copy = try_load(folder.join("a.pt")).unwrap();
    assert_eq!(describe(&copy), describe(&value));

    // A program that changes a loaded value and saves it again.
    let IValue::Dict(dict) = &mut value else { unreachable!() };
    dict.remove("deep");
    dict.insert("model", &shared);
    save(&value, folder.join("b.pt"));
    check_with_pytorch(&folder, &[describe(&copy), describe(&value)]);
}

/// Each error of the original has the same kind here, except where a comment says why not.
#[test]
fn hand_written_pickles_end_as_in_pytorch() {
    torch2rust_autograd::register();
    for case in Suite::load("serialize_pickles").cases {
        if case.op == "names" {
            continue;
        }
        let result = try_load_from(Cursor::new(&case.outputs[0].bytes));
        let Some(expected) = case.args["error"].as_str() else {
            let value = result.unwrap_or_else(|error| panic!("{}: {error}", case.name));
            assert_eq!(describe(&value).0, case.args["value"], "{}", case.name);
            continue;
        };
        let expected = match expected {
            "UnpicklingError" => ErrorKind::Unpickling,
            "RuntimeError" => ErrorKind::Runtime,
            "ValueError" => ErrorKind::Value,
            // What Python happens to raise while it runs a broken pickle.
            "IndexError" | "KeyError" | "TypeError" | "EOFError" | "UnicodeDecodeError" => {
                ErrorKind::Unpickling
            }
            other => panic!("{}: {other}", case.name),
        };
        assert_eq!(kind(result), expected, "{}", case.name);
    }
}

#[test]
fn names_that_are_not_allowed_are_in_the_message() {
    let mut names = 0;
    for case in Suite::load("serialize_pickles").cases {
        let Some(name) = case.name.strip_prefix("name ") else { continue };
        let error = try_load_from(Cursor::new(&case.outputs[0].bytes)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unpickling);
        assert!(error.message().contains(name), "{error}");
        names += 1;
    }
    assert!(names > 5);
}

#[test]
fn what_cannot_be_saved_or_loaded_says_so() {
    let refused = |result: Result<IValue>, word: &str| {
        let error = result.unwrap_err();
        assert!(error.message().contains(word), "{error}");
        error.kind()
    };
    let load = |file: &[u8]| try_load_from(Cursor::new(file.to_vec()));
    // Formats before the zip archive: a pickle, a tar archive and nothing at all.
    let mut tar = vec![0; 1024];
    tar[257..262].copy_from_slice(b"ustar");
    for file in [&b"\x80\x02\x8a\nl\xfc\x9cF\xf9 j\xa8P\x19."[..], &tar, b"", b"PK"] {
        assert_eq!(refused(load(file), "torch.save"), ErrorKind::Unpickling);
    }
    let opts = LoadOpts { weights_only: false, ..LoadOpts::default() };
    let result = try_load_from_opts(Cursor::new(b""), opts);
    assert_eq!(refused(result, "weights_only"), ErrorKind::NotImplemented);
    let error = try_load("no/such/file.pt").unwrap_err();
    assert!(error.is_not_found() && error.message().contains("no/such/file.pt"), "{error}");

    let mut deep = IValue::None;
    for _ in 0..129 {
        deep = IValue::from(vec![deep]);
    }
    assert_eq!(kind(try_save_to(&deep, Vec::new())), ErrorKind::Value);
    let IValue::List(inner) = deep else { unreachable!() };
    try_save_to(&inner[0], Vec::new()).unwrap();
    assert_eq!(kind(try_save(&IValue::None, ".pt")), ErrorKind::Runtime);
}

/// Another thread that looks at the same tensors does not have to wait until they are saved.
#[test]
fn tensors_can_be_read_while_they_are_saved() {
    let x = Tensor::from_slice(&[1.0f32, 2.0], [2]);
    struct Reads(Tensor);
    impl std::io::Write for Reads {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let tensor = self.0.shallow_clone();
            let read = move || tensor.to_vec::<f32>();
            assert_eq!(std::thread::spawn(read).join().unwrap(), [1.0, 2.0]);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    save_to(&x, Reads(x.shallow_clone()));
    assert_eq!(Arc::strong_count(x.as_impl()), 1);
}

/// Which bytes of an archive belong to records that torch2rust does not read, headers included.
fn unread(file: &[u8]) -> Vec<bool> {
    let is_header = |i: &usize| {
        let magics = [b"PK\x03\x04", b"PK\x01\x02", b"PK\x06\x06"];
        magics.iter().any(|magic| file[*i..].starts_with(*magic))
    };
    let mut starts: Vec<usize> = (0..file.len()).filter(is_header).collect();
    starts.push(file.len());
    let mut unread = vec![false; file.len()];
    for region in starts.windows(2) {
        // The header has at most 46 bytes, and the longest name follows it.
        let name = &file[region[0]..region[1].min(region[0] + 80)];
        let has = |part: &str| name.windows(part.len()).any(|bytes| bytes == part.as_bytes());
        if [".format_version", ".storage_alignment", ".data/serialization_id"].into_iter().any(has)
        {
            unread[region[0]..region[1]].fill(true);
        }
    }
    unread
}

/// Whatever torch2rust accepts of a damaged file is what PyTorch loads.
#[test]
fn changed_files_load_as_in_pytorch_or_not_at_all() {
    torch2rust_autograd::register();
    let cases = Suite::load("serialize_changes").cases;
    let file = &cases[0].outputs[0].bytes;
    let load = |file: &[u8]| {
        let (value, storages) = describe(&try_load_from(Cursor::new(file)).ok()?);
        let hex = |bytes: &Vec<u8>| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        Some(json!({"value": value, "storages": storages.iter().map(hex).collect::<Vec<_>>()}))
    };
    let (unchanged, unread) = (load(file).unwrap(), unread(file));
    let mut counts = [0; 3];
    for change in cases[0].args["changes"].as_array().unwrap() {
        let (place, byte) = (change[0].as_u64().unwrap() as usize, change[1].as_u64().unwrap());
        let expected = if change[2].is_null() { &unchanged } else { &change[2] };
        let mut changed = file.clone();
        changed[place] = byte as u8;
        match load(&changed) {
            None => counts[0] += 1,
            Some(value) if value == *expected => counts[1] += 1,
            Some(_) => {
                counts[2] += 1;
                // PyTorch takes a record with this attribute for a folder and does not read its data.
                let is_attribute =
                    place.checked_sub(38).is_some_and(|i| file[i..].starts_with(b"PK\x01\x02"));
                let is_folder = is_attribute && byte & 0x10 != 0;
                assert!(unread[place] || is_folder, "byte {place} as {byte}: {expected}");
            }
        }
    }
    // Refused, the same, and other than in PyTorch for the reasons above.
    assert!(counts[0] > 1000 && counts[1] > 1000 && counts[2] < 500, "{counts:?}");
}
