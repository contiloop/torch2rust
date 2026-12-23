// SPDX-License-Identifier: BSD-3-Clause

//! Compares the parsing and printing of devices with the reference PyTorch.

mod common;

use common::int64s;
use torch2rust_c10::{Device, DeviceType, ErrorKind};
use torch2rust_parity::Suite;

#[test]
fn strings_parse_as_in_pytorch() {
    for case in &Suite::load("c10_device").cases {
        let parsed = case.args["text"].as_str().unwrap().parse::<Device>();
        if case.error.is_some() {
            assert_eq!(parsed.unwrap_err().kind(), ErrorKind::Runtime, "{}", case.name);
            continue;
        }
        let device = parsed.unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let mut expected = int64s(&case.outputs[0]);
        assert_eq!(i64::from(device.index()), expected.pop().unwrap(), "{}", case.name);
        let text: Vec<i64> = device.to_string().bytes().map(i64::from).collect();
        assert_eq!(text, expected, "{}", case.name);
    }
}

#[test]
fn a_missing_index_differs_from_index_zero() {
    let current = Device::from(DeviceType::CUDA);
    assert!(!current.has_index());
    assert_ne!(current, Device::new(DeviceType::CUDA, 0));
    assert_eq!(current.to_string(), "cuda");
}
