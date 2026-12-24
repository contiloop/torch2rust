// SPDX-License-Identifier: BSD-3-Clause

//! How a new file takes the place of an old one, and what is left when saving fails.
#![cfg(unix)]

mod common;

use common::{Folder, kind};
use std::fs::{self, Permissions};
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::os::unix::net::UnixListener;
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::{ErrorKind, Result};
use torch2rust_serialize::{load, load_file, save, save_file, try_save, try_save_file};

fn value(number: i64) -> IValue {
    let tensor = Tensor::from_vec(vec![number; 100_000], [100_000]);
    Dict::from([("x", IValue::from(tensor)), ("number", number.into())]).into()
}

fn tensors(number: i64) -> Dict {
    Dict::from([("x", Tensor::from_vec(vec![number; 100_000], [100_000]))])
}

#[test]
fn a_new_file_replaces_the_old_one() {
    let folder = Folder::new();
    for number in 0..3 {
        save(&value(number), folder.join("a.pt"));
        save_file(&tensors(number), folder.join("a.safetensors"));
        assert_eq!(load(folder.join("a.pt"))["number"].to_int(), number);
        assert_eq!(
            load_file(folder.join("a.safetensors"))["x"].to_tensor().to_vec::<i64>()[7],
            number
        );
        assert_eq!(folder.names(), ["a.pt", "a.safetensors"]);
    }
    // The loaded tensors do not need the file any more.
    let loaded = load(folder.join("a.pt"));
    fs::remove_file(folder.join("a.pt")).unwrap();
    assert_eq!(loaded["x"].to_tensor().to_vec::<i64>(), vec![2; 100_000]);
}

/// The limit for the size of files makes writing fail in the middle, as a full disk does.
#[test]
fn a_failure_while_writing_leaves_the_old_file() {
    // The limit counts for the whole process, so the test runs in one of its own.
    if std::env::var_os("TORCH2RUST_LIMITED").is_none() {
        let test = "a_failure_while_writing_leaves_the_old_file";
        let command = r#"trap "" XFSZ; ulimit -f 200; exec "$0" "$@""#;
        let output = std::process::Command::new("/bin/sh")
            .args(["-c", command])
            .arg(std::env::current_exe().unwrap())
            .args([test, "--exact", "--nocapture"])
            .env("TORCH2RUST_LIMITED", "1")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && text.contains("1 passed"), "{text}");
        return;
    }
    let folder = Folder::new();
    let (pt, safetensors) = (folder.join("a.pt"), folder.join("a.safetensors"));
    let small = IValue::from("old");
    save(&small, &pt);
    save_file(&Dict::from([("old", Tensor::from_slice(&[1i64], [1]))]), &safetensors);
    let old = [&pt, &safetensors].map(|path| fs::read(path).unwrap());

    // 800 KB, where 200 blocks of 512 or 1024 bytes are allowed.
    assert_eq!(kind(try_save(&value(1), &pt)), ErrorKind::Io);
    assert_eq!(kind(try_save_file(&tensors(1), &safetensors)), ErrorKind::Io);
    assert_eq!(kind(try_save(&value(1), folder.join("new.pt"))), ErrorKind::Io);
    assert_eq!([&pt, &safetensors].map(|path| fs::read(path).unwrap()), old);
    assert_eq!(folder.names(), ["a.pt", "a.safetensors"]);
}

#[test]
fn links_and_permissions_stay_as_in_pytorch() {
    let folder = Folder::new();
    fs::create_dir(folder.join("data")).unwrap();
    let real = folder.join("data/real.pt");
    save(&value(0), &real);
    fs::set_permissions(&real, Permissions::from_mode(0o640)).unwrap();
    // Relative links, one through the other.
    symlink("data/real.pt", folder.join("one.pt")).unwrap();
    symlink("one.pt", folder.join("two.pt")).unwrap();
    save(&value(1), folder.join("two.pt"));
    assert_eq!(load(&real)["number"].to_int(), 1);
    assert_eq!(fs::metadata(&real).unwrap().mode() & 0o777, 0o640);
    for link in ["one.pt", "two.pt"] {
        assert!(fs::symlink_metadata(folder.join(link)).unwrap().is_symlink());
    }

    symlink("data/new.pt", folder.join("to nothing.pt")).unwrap();
    save(&value(2), folder.join("to nothing.pt"));
    assert_eq!(load(folder.join("data/new.pt"))["number"].to_int(), 2);

    symlink("circle.pt", folder.join("circle.pt")).unwrap();
    assert_eq!(kind(try_save(&value(3), folder.join("circle.pt"))), ErrorKind::Runtime);
    assert_eq!(folder.names(), ["circle.pt", "data", "one.pt", "to nothing.pt", "two.pt"]);
}

#[test]
fn what_is_no_file_is_not_replaced() {
    let folder = Folder::new();
    let refused = |result: Result<()>, word: &str| {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert!(error.message().to_lowercase().contains(word), "{error}");
    };
    fs::create_dir(folder.join("folder.pt")).unwrap();
    refused(try_save(&value(0), folder.join("folder.pt")), "directory");
    refused(try_save(&value(0), folder.join("missing/a.pt")), "does not exist");
    let _socket = UnixListener::bind(folder.join("s")).unwrap();
    refused(try_save(&value(0), folder.join("s")), "regular file");
    assert_eq!(kind(try_save_file(&tensors(0), folder.join("missing/a"))), ErrorKind::Io);

    let read_only = folder.join("read only.pt");
    save(&value(0), &read_only);
    fs::set_permissions(&read_only, Permissions::from_mode(0o444)).unwrap();
    // The administrator may write to any file.
    if fs::OpenOptions::new().write(true).open(&read_only).is_err() {
        refused(try_save(&value(1), &read_only), "permission denied");
    }
    assert_eq!(load(&read_only)["number"].to_int(), 0);
    assert_eq!(folder.names(), ["folder.pt", "read only.pt", "s"]);
}

#[test]
fn a_file_without_a_folder_goes_to_the_current_one() {
    // The current folder belongs to the whole process, so nothing else may use it here.
    let name = format!("torch2rust-serialize-{}.pt", std::process::id());
    save(&value(4), &name);
    let loaded = load(&name);
    fs::remove_file(&name).unwrap();
    assert_eq!(loaded["number"].to_int(), 4);
}
