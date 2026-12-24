// SPDX-License-Identifier: BSD-3-Clause

//! Files with tensors that are or were on a GPU. Without one, only the errors are tested.

mod common;

use common::{Folder, bytes_of, check_with_pytorch, describe, kind};
use std::io::Cursor;
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::{DeviceType, ErrorKind, Result, ScalarType};
use torch2rust_serialize::{
    LoadFileOpts, LoadOpts, MapLocation, load_file_opts, load_from, load_from_opts, save,
    save_file, save_to, try_load_from, try_load_from_opts,
};

fn register() {
    torch2rust_cpu::native::registration::register();
    torch2rust_gpu::register();
}

/// Tests that need the GPU of a Mac do nothing elsewhere, and say so.
fn has_mps() -> bool {
    register();
    let has_mps = Tensor::from_slice(&[0.0f32], [1]).try_to(DeviceType::MPS).is_ok();
    if !has_mps {
        eprintln!("skipped: this machine has no device mps");
    }
    has_mps
}

fn to(location: impl Into<MapLocation>) -> LoadOpts {
    LoadOpts { map_location: Some(location.into()), ..LoadOpts::default() }
}

fn saved(value: impl Into<IValue>) -> Vec<u8> {
    let mut file = Vec::new();
    save_to(&value.into(), &mut file);
    file
}

fn numbers() -> Tensor {
    Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], [2, 3])
}

#[test]
fn tensors_on_the_gpu_are_saved_with_their_device() {
    if !has_mps() {
        return;
    }
    let x = numbers().to(DeviceType::MPS);
    let flags = Tensor::from_slice(&[true, false, true], [3]).to(DeviceType::MPS);
    let half = numbers().to(ScalarType::BFloat16).to(DeviceType::MPS);
    let empty = Tensor::from_slice::<f32>(&[], [0]).to(DeviceType::MPS);
    let on_gpu = IValue::from(Dict::from([
        ("x", &x),
        ("transposed", &x.t()),
        ("row", &x.select(0, 1)),
        ("flags", &flags),
        ("half", &half),
        ("empty", &empty),
    ]));
    let folder = Folder::new();
    save(&on_gpu, folder.join("a.pt"));
    let file = std::fs::read(folder.join("a.pt")).unwrap();

    let same = load_from(Cursor::new(&file));
    assert!(same["x"].to_tensor().is_mps() && same["empty"].to_tensor().is_mps());
    assert!(same["x"].to_tensor().is_alias_of(same["row"].to_tensor()));
    assert_eq!(same["row"].to_tensor().to_vec::<f32>(), [3.0, 4.0, 5.0]);
    assert_eq!(same["transposed"].to_tensor().to_vec::<f32>(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert_eq!(same["flags"].to_tensor().to_vec::<bool>(), [true, false, true]);
    // A change through one view is visible in the other, on the GPU as well.
    same["row"].to_tensor().fill__scalar(9.0);
    assert_eq!(same["x"].to_tensor().to_vec::<f32>(), [0.0, 1.0, 2.0, 9.0, 9.0, 9.0]);

    for location in [MapLocation::from("cpu"), [("mps", "cpu")].into(), DeviceType::CPU.into()] {
        let on_cpu = load_from_opts(Cursor::new(&file), to(location));
        let x = on_cpu["x"].to_tensor();
        assert!(x.is_cpu() && x.is_alias_of(on_cpu["transposed"].to_tensor()));
        assert_eq!(x.to_vec::<f32>(), numbers().to_vec::<f32>());
        assert_eq!(bytes_of(&on_cpu["half"].to_tensor().storage()).len(), 12);
    }
    // PyTorch puts the tensors on the same GPU.
    let (value, storages) = describe(&load_from_opts(Cursor::new(&file), to("cpu")));
    let value = value.to_string().replace(r#""device":"cpu""#, r#""device":"mps""#);
    check_with_pytorch(&folder, &[(value.parse().unwrap(), storages)]);
}

#[test]
fn tensors_move_to_the_device_that_the_program_names() {
    if !has_mps() {
        return;
    }
    let file = saved(numbers());
    for location in ["mps", "mps:0", "mps:7"] {
        let x = load_from_opts(Cursor::new(&file), to(location));
        assert!(x.to_tensor().is_mps());
        assert_eq!(x.to_tensor().to_vec::<f32>(), numbers().to_vec::<f32>());
    }
    let x = load_from_opts(Cursor::new(&file), to([("cpu", "mps"), ("cuda:0", "cpu")]));
    assert!(x.to_tensor().is_mps());
    let x = load_from_opts(Cursor::new(&file), to([("cuda:0", "mps")]));
    assert!(x.to_tensor().is_cpu());
    let double = saved(Tensor::from_slice(&[1.0f64], [1]));
    assert_eq!(kind(try_load_from_opts(Cursor::new(double), to("mps"))), ErrorKind::Type);

    let folder = Folder::new();
    let path = folder.join("x.safetensors");
    save_file(&Dict::from([("x", numbers().to(DeviceType::MPS))]), &path);
    let opts = LoadFileOpts { device: DeviceType::MPS.into() };
    let x = &load_file_opts(&path, opts)["x"];
    assert!(x.to_tensor().is_mps());
    assert_eq!(x.to_tensor().to_vec::<f32>(), numbers().to_vec::<f32>());
}

#[test]
fn a_device_that_is_missing_is_an_error_that_says_what_to_do() {
    register();
    let says = |result: Result<IValue>, word: &str| {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert!(error.message().contains(word), "{error}");
    };
    let file = saved(numbers());
    let load = |location: &str| try_load_from_opts(Cursor::new(&file), to(location));
    says(load("cuda:0"), "map_location");
    says(load("cuda"), "map_location");
    says(load("cuda0"), "Invalid device string");
    says(load("moon"), "tagged with moon");
    says(load("cpu:0"), "tagged with cpu:0");
    says(load(""), "tagged with");
    assert!(try_load_from(Cursor::new(&file)).unwrap().to_tensor().is_cpu());
}
