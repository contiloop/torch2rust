// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use torch2rust_aten::{IValue, Tensor};
use torch2rust_c10::{Access, ErrorKind, Result, Storage, lock_storages};

pub fn kind<T>(result: Result<T>) -> ErrorKind {
    match result {
        Ok(_) => panic!("the call must fail"),
        Err(error) => error.kind(),
    }
}

/// A value as `Description` in `tests/parity/suites/serialize_pt.py` describes it, and the bytes of its
/// storages.
#[derive(Default)]
pub struct Description {
    pub storages: Vec<Vec<u8>>,
    numbers: HashMap<usize, usize>,
    tensors: HashMap<usize, usize>,
}

pub fn describe(value: &IValue) -> (Value, Vec<Vec<u8>>) {
    let mut description = Description::default();
    let value = description.value(value);
    (value, description.storages)
}

pub fn bytes_of(storage: &Storage) -> Vec<u8> {
    let locked = lock_storages([(storage, Access::Read)]).unwrap();
    locked.slice(storage, 0, storage.nbytes()).unwrap().to_vec()
}

impl Description {
    fn tensor(&mut self, tensor: &Tensor, is_parameter: bool) -> Value {
        let storage = tensor.storage();
        let number = (storage.nbytes() > 0).then(|| {
            let next = self.numbers.len();
            let address = Arc::as_ptr(storage.as_arc()).addr();
            let number = *self.numbers.entry(address).or_insert(next);
            if number == next {
                self.storages.push(bytes_of(&storage));
            }
            number
        });
        let next = self.tensors.len();
        let address = Arc::as_ptr(tensor.as_impl()).addr();
        json!({
            "tensor": *self.tensors.entry(address).or_insert(next),
            "dtype": tensor.dtype().name(),
            "sizes": tensor.sizes().to_vec(),
            "strides": tensor.strides().to_vec(),
            "offset": tensor.storage_offset(),
            "storage": number,
            "requires_grad": tensor.requires_grad(),
            "is_parameter": is_parameter,
            "device": tensor.device().device_type().to_string(),
        })
    }

    fn value(&mut self, value: &IValue) -> Value {
        match value {
            IValue::None => Value::Null,
            IValue::Bool(value) => json!(value),
            IValue::String(text) => json!(&**text),
            IValue::Int(value) => json!({"int": value.to_string()}),
            IValue::Double(value) => json!({"float": format!("{:016x}", value.to_bits())}),
            IValue::Tensor(tensor) => self.tensor(tensor, false),
            IValue::Parameter(tensor) => self.tensor(tensor, true),
            IValue::ScalarType(dtype) => json!({"dtype": dtype.name()}),
            IValue::Device(device) => json!({"device": device.to_string()}),
            IValue::List(items) => json!({"list": self.values(items)}),
            IValue::Tuple(items) => json!({"tuple": self.values(items)}),
            IValue::Size(sizes) => json!({"size": sizes}),
            IValue::Dict(dict) => {
                let mut entry = |(key, value): (&_, _)| {
                    let key = IValue::from(torch2rust_aten::DictKey::clone(key));
                    json!([self.value(&key), self.value(value)])
                };
                let entries = dict.iter().map(&mut entry).collect::<Vec<_>>();
                let mut result = json!({"dict": entries, "is_ordered": dict.is_ordered()});
                if let Some(metadata) = dict.metadata() {
                    result["metadata"] = self.value(&metadata.clone().into());
                }
                result
            }
            other => panic!("the tests do not know {other:?}"),
        }
    }

    fn values(&mut self, items: &[IValue]) -> Vec<Value> {
        items.iter().map(|item| self.value(item)).collect()
    }
}

/// An empty folder that is deleted at the end of the test.
pub struct Folder(PathBuf);

impl Folder {
    pub fn new() -> Folder {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let number = COUNTER.fetch_add(1, Ordering::Relaxed);
        // Keep the socket in tests/files.rs below the Unix path limit in long worktrees.
        let name = format!("t2rs-{}-{number}", std::process::id());
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// The names of the files, sorted.
    pub fn names(&self) -> Vec<String> {
        let entries = std::fs::read_dir(&self.0).unwrap();
        let mut names: Vec<String> =
            entries.map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Lets PyTorch and `safetensors` open every file in a folder and compares what they see with the
/// results of [`describe`], which are in the order of the names of the files.
pub fn check_with_pytorch(folder: &Folder, expected: &[(Value, Vec<Vec<u8>>)]) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new(root.join(".venv/bin/python"))
        .arg(root.join("tests/parity/suites/serialize_pt.py"))
        .arg(folder.path())
        .env("PYTHONPATH", root.join("tests/parity"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("Python starts; if not, run `cargo xtask setup`");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "PyTorch cannot read the files:\n{errors}");
    let output = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<Value> = output.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), expected.len());
    for (line, (value, storages)) in lines.iter().zip(expected) {
        assert_eq!(line["value"], *value, "{}", line["name"]);
        let hex = |bytes: &Vec<u8>| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(line["storages"], json!(storages.iter().map(hex).collect::<Vec<_>>()));
    }
}
