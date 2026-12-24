// SPDX-License-Identifier: BSD-3-Clause

//! Values of any type: building them, taking them apart, and the order and keys of dictionaries.

use torch2rust_aten::{Dict, DictKey, IValue, Tensor};
use torch2rust_c10::{Device, DeviceType, ErrorKind, Result, ScalarType};

fn kind<T>(result: Result<T>) -> ErrorKind {
    match result {
        Ok(_) => panic!("the call must fail"),
        Err(error) => error.kind(),
    }
}

fn names(dict: &Dict) -> Vec<&str> {
    dict.keys().map(DictKey::to_str).collect()
}

#[test]
fn the_state_of_an_optimizer_goes_in_and_comes_out() {
    let average = Tensor::from_slice(&[0.5f32, 0.25], [2]);
    let state = Dict::from([
        ("step", IValue::from(7)),
        ("exp_avg", (&average).into()),
        ("max_exp_avg", None::<Tensor>.into()),
    ]);
    let group = Dict::from([
        ("lr", IValue::from(1)),
        ("betas", (0.9, 0.999).into()),
        ("amsgrad", false.into()),
        ("params", vec![0, 1].into()),
    ]);
    let optimizer = IValue::from(Dict::from([
        ("state", IValue::from(Dict::from([(0, state)]))),
        ("param_groups", vec![group].into()),
    ]));

    let state = &optimizer["state"][0];
    assert_eq!(state["step"].to_int(), 7);
    assert!(state["exp_avg"].to_tensor().is_same(&average));
    assert!(state["max_exp_avg"].is_none());
    let group = &optimizer["param_groups"][0];
    assert_eq!((group["lr"].to_double(), group["lr"].is_double()), (1.0, false));
    assert_eq!(group["betas"].to_tuple()[1].to_double(), 0.999);
    assert!(!group["amsgrad"].to_bool());
    let parameters = group["params"].to_list().iter().map(IValue::to_int);
    assert_eq!(parameters.collect::<Vec<_>>(), [0, 1]);

    // A clone has entries of its own and the same tensors.
    let mut copy = optimizer.clone().into_dict();
    copy.insert("state", IValue::None);
    assert!(optimizer["state"].is_dict() && copy["state"].is_none());
    let copy = optimizer.clone();
    assert!(copy["state"][0]["exp_avg"].to_tensor().is_same(&average));
}

#[test]
fn a_wrong_kind_or_key_is_an_error() {
    let value = IValue::from(Dict::from([
        ("list", IValue::from(vec!["a", "b"])),
        ("cpu", DeviceType::CPU.into()),
        ("dtype", ScalarType::Half.into()),
    ]));
    assert_eq!(value["list"][1].to_str(), "b");
    assert_eq!(value["cpu"].to_device(), Device::from(DeviceType::CPU));
    assert_eq!(value["dtype"].to_scalar_type(), ScalarType::Half);
    assert_eq!(kind(value.try_to_tensor()), ErrorKind::Runtime);
    assert_eq!(kind(value["cpu"].try_to_double()), ErrorKind::Runtime);
    assert_eq!(kind(value["cpu"].clone().try_into_dict()), ErrorKind::Runtime);
    assert_eq!(kind(value.try_at("missing")), ErrorKind::Key);
    assert_eq!(kind(value["list"].try_at(2)), ErrorKind::Index);
    assert_eq!(kind(value["list"].try_at(-1)), ErrorKind::Index);
    assert_eq!(kind(value["list"].try_at("a")), ErrorKind::Type);
    assert_eq!(kind(value["cpu"].try_at(0)), ErrorKind::Type);
    assert_eq!(kind(DictKey::from(0).try_to_str()), ErrorKind::Type);
}

/// A dictionary changes its way of searching when it grows, which must not be visible.
#[test]
fn a_dictionary_keeps_the_order_at_every_size() {
    for size in [0, 1, 7, 8, 9, 10, 100] {
        let all: Vec<String> = (0..size).map(|i| format!("layer.{}", (i * 37) % 101)).collect();
        let mut dict: Dict = all.iter().zip(0..size).collect();
        assert_eq!(
            (names(&dict), dict.len()),
            (all.iter().map(String::as_str).collect(), all.len())
        );
        assert!(all.iter().zip(0..size).all(|(name, i)| dict[name].to_int() == i));
        assert!(dict.get("layer").is_none() && dict.remove("layer").is_none());

        if let Some(name) = all.get(all.len() / 2) {
            assert_eq!(dict.insert(name, "new").unwrap().to_int(), size / 2);
            assert_eq!(names(&dict), all);
            *dict.get_mut(name).unwrap() = true.into();
            assert!(dict.remove(name).unwrap().to_bool() && !dict.contains_key(name));
            let others: Vec<&String> = all.iter().filter(|other| *other != name).collect();
            assert_eq!(names(&dict), others);
            assert!(others.iter().all(|name| dict.contains_key(*name)));
            dict.insert(name, 0);
            assert_eq!(names(&dict).last(), Some(&name.as_str()));
        }
    }
}

#[test]
fn numbers_are_the_same_key_as_in_python() {
    let mut dict =
        Dict::from([(DictKey::from(1), "int"), (0.5.into(), "half"), ("1".into(), "text")]);
    dict.insert(true, "bool");
    dict.insert(1.0, "double");
    assert_eq!((dict.len(), dict[1].to_str()), (3, "double"));
    // The key stays the one that came first.
    assert!(matches!(dict.keys().next(), Some(DictKey::Int(1))));
    assert_eq!((dict[0.5].to_str(), dict["1"].to_str()), ("half", "text"));
    // 2^63 is no `i64`, and the largest `i64` is another number.
    dict.insert(i64::MAX, 0);
    assert!(!dict.contains_key(i64::MAX as f64) && dict.contains_key(i64::MAX));
    dict.insert(f64::NAN, 0);
    assert!(dict.contains_key(f64::NAN) && dict.contains_key(-0.0) == dict.contains_key(0));
}

#[test]
fn metadata_is_no_entry() {
    let versions = || Dict::from([("", Dict::from([("version", 2)]))]);
    let version = |dict: &Dict| dict.metadata().unwrap()[""]["version"].to_int();
    let mut dict = Dict::new();
    assert!(dict.metadata().is_none());
    dict.set_metadata(Some(versions()));
    assert!(dict.is_empty() && dict.get("").is_none() && dict.iter().next().is_none());

    // It stays when the dictionary grows, shrinks or is copied.
    for i in 0..20 {
        dict.insert(i, i);
        assert_eq!((dict.len(), dict[i / 2].to_int(), version(&dict)), (i as usize + 1, i / 2, 2));
    }
    for i in 0..20 {
        assert_eq!((dict.remove(i).unwrap().to_int(), version(&dict)), (i, 2));
    }
    dict.insert("a", 1);
    let mut copy = dict.clone();
    copy.set_metadata(None);
    assert!(copy.metadata().is_none() && copy.contains_key("a"));
    assert_eq!(version(&IValue::from(dict).into_dict()), 2);

    // A large dictionary finds its keys with and without it.
    let mut large: Dict = (0..100).map(|i| (i, i)).collect();
    for metadata in [Some(versions()), None, Some(versions())] {
        large.set_metadata(metadata);
        assert!((0..100).all(|i| large[i].to_int() == i));
    }
}
