// SPDX-License-Identifier: BSD-3-Clause

//! Files of the package `safetensors`, and those that it can read.

mod common;

use common::{Folder, check_with_pytorch, describe, kind};
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::{ErrorKind, bf16, f16};
use torch2rust_parity::{Case, Suite};
use torch2rust_serialize::safetensors::{load, load_metadata, save, try_load, try_save};
use torch2rust_serialize::{
    SaveFileOpts, load_file, save_file, save_file_opts, try_load_file, try_save_file,
};

fn cases(op: &str) -> Vec<Case> {
    let cases = Suite::load("serialize_safetensors").cases;
    cases.into_iter().filter(|case| case.op == op).collect()
}

/// The suite has the tensors in the order of their names.
fn sorted(tensors: &Dict) -> IValue {
    let mut entries: Vec<_> = tensors.clone().into_iter().collect();
    entries.sort_by(|(a, _), (b, _)| a.to_str().cmp(b.to_str()));
    entries.into_iter().collect::<Dict>().into()
}

fn check(case: &Case, tensors: &Dict) {
    let (description, storages) = describe(&sorted(tensors));
    assert_eq!(description, case.args["value"], "{}", case.name);
    let expected: Vec<&Vec<u8>> = case.outputs[1..].iter().map(|storage| &storage.bytes).collect();
    assert_eq!(storages.iter().collect::<Vec<_>>(), expected, "{}", case.name);
}

#[test]
fn loads_what_the_package_saves_and_writes_the_same_bytes() {
    let folder = Folder::new();
    let path = folder.join("x.safetensors");
    for case in cases("file") {
        let file = &case.outputs[0].bytes;
        let tensors = load(file);
        check(&case, &tensors);

        std::fs::write(&path, file).unwrap();
        assert_eq!(describe(&load_file(&path).into()), describe(&tensors.clone().into()));
        let metadata = load_metadata(&path);
        let expected = case.args["metadata"].as_object().into_iter().flatten();
        assert!(
            metadata
                .clone()
                .into_iter()
                .eq(expected.map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))),
            "{metadata:?}"
        );

        assert!(save(&tensors, &metadata) == *file, "{}: the files differ", case.name);
        save_file_opts(&tensors, &path, SaveFileOpts { metadata });
        assert!(std::fs::read(&path).unwrap() == *file, "{}: the files differ", case.name);
    }
}

/// Files are valid for torch2rust exactly when they are for the package.
#[test]
fn judges_headers_like_the_package() {
    for case in cases("header") {
        let result = try_load(&case.outputs[0].bytes);
        if case.args["error"].is_null() {
            check(&case, &result.unwrap_or_else(|error| panic!("{}: {error}", case.name)));
        } else {
            assert_eq!(kind(result), ErrorKind::Value, "{}", case.name);
        }
    }
}

#[test]
fn the_package_loads_what_rust_saves() {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let tensors = Dict::from([
        ("x", x),
        ("half", Tensor::from_slice(&[f16::from_f32(1.5), f16::INFINITY], [2])),
        ("bfloat", Tensor::from_slice(&[bf16::from_f32(-2.5)], [])),
        ("bool", Tensor::from_slice(&[true, false], [2, 1])),
        ("double", Tensor::from_slice(&[0.1f64], [1])),
        ("empty", Tensor::from_slice::<i32>(&[], [0, 3])),
        ("name with \"quotes\"\n", Tensor::from_slice(&[7u8], [1])),
    ]);
    let folder = Folder::new();
    save_file(&tensors, folder.join("a.safetensors"));
    save_file(&Dict::new(), folder.join("b.safetensors"));
    let loaded = load_file(folder.join("a.safetensors"));
    check_with_pytorch(&folder, &[describe(&loaded.into()), describe(&Dict::new().into())]);
}

#[test]
fn refuses_to_save_what_the_package_refuses() {
    let x = Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], [6]);
    // Views without the dispatcher, which needs a backend.
    let view = |sizes: &[i64], strides: &[i64], offset| {
        let view = x.as_impl().shallow_copy_and_detach(x.as_impl().version_counter());
        view.update_meta(|meta| meta.set_sizes_and_strides(sizes, strides, Some(offset))).unwrap();
        Tensor::from_impl(view.into())
    };
    for case in cases("save") {
        let tensors: Dict = match case.name.as_str() {
            "save shared" => Dict::from([("a", &x), ("b", &x)]),
            "save overlapping" => {
                Dict::from([("a", view(&[4], &[1], 0)), ("b", view(&[3], &[1], 3))])
            }
            "save not contiguous" => Dict::from([("a", view(&[3, 2], &[1, 3], 0))]),
            "save no tensor" => Dict::from([("a", 3)]),
            other => panic!("{other}"),
        };
        let expected = match case.error.as_deref() {
            Some("RuntimeError") => ErrorKind::Runtime,
            Some("ValueError") => ErrorKind::Value,
            other => panic!("{other:?}"),
        };
        assert_eq!(kind(try_save(&tensors, &Default::default())), expected, "{}", case.name);
    }
    let parts = Dict::from([
        ("a", view(&[3], &[1], 0)),
        ("b", view(&[3], &[1], 3)),
        ("c", view(&[0], &[1], 1)),
    ]);
    let loaded = load(&save(&parts, &Default::default()));
    assert_eq!(loaded["b"].to_tensor().to_vec::<f32>(), [3.0, 4.0, 5.0]);

    assert_eq!(kind(try_save(&Dict::from([(0, &x)]), &Default::default())), ErrorKind::Type);
    let reserved = Dict::from([("__metadata__", &x)]);
    assert_eq!(kind(try_save(&reserved, &Default::default())), ErrorKind::Value);
    let folder = Folder::new();
    assert_eq!(kind(try_save_file(&Dict::from([("a", 3)]), folder.join("a"))), ErrorKind::Value);
    assert!(folder.names().is_empty());
    assert!(try_load_file(folder.join("a")).unwrap_err().is_not_found());
}
