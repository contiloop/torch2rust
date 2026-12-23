// SPDX-License-Identifier: BSD-3-Clause

//! Compares dispatch keys and key sets with the reference PyTorch.

mod common;

use common::{case, int64s, numbers};
use std::collections::BTreeSet;
use torch2rust_c10::dispatch_key::{NUM_BACKENDS, NUM_RUNTIME_ENTRIES};
use torch2rust_c10::dispatch_key_set::{
    AFTER_AD_INPLACE_OR_VIEW_KEYSET, AFTER_AUTOGRAD_KEYSET, AUTOGRADOTHER_BACKENDS,
    get_backend_key_set_from_autograd, get_runtime_dispatch_key_set, is_included_in_alias,
};
use torch2rust_c10::local_dispatch_key_set::{
    ExcludeDispatchKeyGuard, IncludeDispatchKeyGuard, tls_is_dispatch_key_excluded,
    tls_is_dispatch_key_included, tls_local_dispatch_key_set, tls_set_dispatch_key_excluded,
};
use torch2rust_c10::{
    BackendComponent, Device, DeviceType, DispatchKey, DispatchKeySet, ErrorKind, InferenceMode,
    Layout, ScalarType, TensorImpl, compute_dispatch_key,
};
use torch2rust_parity::Suite;

fn bits(set: DispatchKeySet) -> i64 {
    set.raw_repr() as i64
}

fn set(bits: i64) -> DispatchKeySet {
    DispatchKeySet::from_raw_repr(bits as u64)
}

fn key(number: i64) -> DispatchKey {
    DispatchKey::from_u16(number.try_into().unwrap()).unwrap()
}

#[test]
fn numbers_and_names_match_pytorch() {
    let suite = Suite::load("c10_dispatch_key");
    for (name, number) in case(&suite, "members").args["members"].as_object().unwrap() {
        // The ends of the ranges are second names of the last key in the range.
        if name.starts_with("EndOf") {
            continue;
        }
        let key = key(number.as_i64().unwrap());
        assert_eq!(format!("{key:?}"), *name);
    }
    let names = case(&suite, "names");
    let list = names.args["names"].as_array().unwrap();
    assert_eq!(list.len(), DispatchKey::ALL.len());
    for ((key, name), expected) in DispatchKey::ALL.iter().zip(list).zip(int64s(&names.outputs[0]))
    {
        let name = name.as_str().unwrap();
        assert_eq!(key.to_string(), name);
        let parsed = name.parse::<DispatchKey>();
        match parsed {
            Ok(parsed) => assert_eq!(parsed as i64, expected, "{name}"),
            Err(error) => {
                assert_eq!((expected, error.kind()), (-1, ErrorKind::Runtime), "{name}");
            }
        }
    }
}

#[test]
fn sets_of_one_key_match_pytorch() {
    let suite = Suite::load("c10_dispatch_key");
    let table = |name: &str| numbers(&case(&suite, name).outputs[0]);
    for (((key, own), alias), backends) in DispatchKey::ALL
        .iter()
        .zip(table("keyset_of_key"))
        .zip(table("is_alias"))
        .zip(table("backend_keyset_from_autograd"))
    {
        assert_eq!(bits(DispatchKeySet::from(*key)), own, "{key:?}");
        assert_eq!(i64::from(key.is_alias()), alias, "{key:?}");
        assert_eq!(bits(get_backend_key_set_from_autograd(*key)), backends, "{key:?}");
    }
    let included = case(&suite, "included_in_alias");
    let aliases = included.args["aliases"].as_array().unwrap();
    let expected = numbers(&included.outputs[0]);
    for (row, alias) in expected.chunks(DispatchKey::ALL.len()).zip(aliases) {
        let alias = key(alias.as_i64().unwrap());
        for (key, expected) in DispatchKey::ALL.iter().zip(row) {
            assert_eq!(
                i64::from(is_included_in_alias(*key, alias)),
                *expected,
                "{key:?} {alias:?}"
            );
        }
    }
}

#[test]
fn constants_match_pytorch() {
    let suite = Suite::load("c10_dispatch_key");
    let local = tls_local_dispatch_key_set();
    assert_eq!(
        int64s(&case(&suite, "constants").outputs[0]),
        [
            bits(DispatchKeySet::FULL),
            bits(AFTER_AUTOGRAD_KEYSET),
            bits(AFTER_AD_INPLACE_OR_VIEW_KEYSET),
            bits(AUTOGRADOTHER_BACKENDS),
            bits(local.included),
            bits(local.excluded),
            NUM_BACKENDS.into(),
        ]
    );
}

#[test]
fn set_operations_match_pytorch() {
    let suite = Suite::load("c10_dispatch_key");
    let case = case(&suite, "set_operations");
    let [lhs, rhs, keys] = ["lhs", "rhs", "keys"].map(|name| int64s(&case.inputs[name]));
    let strings = case.args["strings"].as_array().unwrap();
    let expected = int64s(&case.outputs[0]);
    for (i, row) in expected.chunks(7).enumerate() {
        let (a, b, k) = (set(lhs[i]), set(rhs[i]), key(keys[i]));
        let actual = [
            bits(a | b),
            bits(a & b),
            bits(a - b),
            bits(a.add(k)),
            bits(a.remove(k)),
            a.has(k).into(),
            a.highest_priority_type_id() as i64,
        ];
        assert_eq!(actual, row, "{a} and {b} with {k:?}");
        assert_eq!(a.to_string(), strings[i].as_str().unwrap());
    }
}

#[test]
fn every_runtime_key_has_its_own_table_index() {
    let mut seen = BTreeSet::new();
    for key in DispatchKeySet::FULL.iter() {
        let index = DispatchKeySet::from(key).get_dispatch_table_index_for_dispatch_key_set();
        assert!(index < usize::from(NUM_RUNTIME_ENTRIES), "{key:?}");
        assert!(seen.insert(index), "{key:?} shares index {index}");
    }
    // Index 0 belongs to the empty set.
    assert_eq!(DispatchKeySet::EMPTY.get_dispatch_table_index_for_dispatch_key_set(), 0);
    assert_eq!(seen.len() + 1, usize::from(NUM_RUNTIME_ENTRIES));
    assert!(!seen.contains(&0));
}

#[test]
fn the_table_index_belongs_to_the_highest_key() {
    let suite = Suite::load("c10_dispatch_key");
    for raw in int64s(&case(&suite, "set_operations").inputs["lhs"]) {
        let set = set(raw);
        // Without a backend bit, a per-backend functionality has no runtime key.
        if set.highest_backend_key() == BackendComponent::InvalidBit {
            continue;
        }
        let highest = DispatchKeySet::from(set.highest_priority_type_id());
        assert_eq!(
            set.get_dispatch_table_index_for_dispatch_key_set(),
            highest.get_dispatch_table_index_for_dispatch_key_set(),
            "{set}"
        );
    }
}

#[test]
fn keys_of_devices_match_pytorch() {
    let suite = Suite::load("c10_dispatch_key");
    for case in suite.cases.iter().filter(|case| case.op == "key_for_device") {
        let device: Device = case.args["device"].as_str().unwrap().parse().unwrap();
        let key = compute_dispatch_key(None, None, Some(device)).unwrap();
        assert_eq!([key as i64], *int64s(&case.outputs[0]), "{}", case.name);
    }
    let opengl = Some(Device::from(DeviceType::OPENGL));
    assert_eq!(compute_dispatch_key(None, None, opengl).unwrap_err().kind(), ErrorKind::Runtime);
    let sparse_metal =
        compute_dispatch_key(None, Some(Layout::Sparse), Some(DeviceType::Metal.into()));
    assert_eq!(sparse_metal.unwrap_err().kind(), ErrorKind::NotImplemented);
}

#[test]
fn tensors_get_the_keys_of_pytorch() {
    let suite = Suite::load("c10_dispatch_key");
    let cases: Vec<_> = suite.cases.iter().filter(|case| case.op == "tensor_keys").collect();
    assert!(cases.len() >= 6);
    for case in cases {
        let _mode = InferenceMode::new(case.args["inference"].as_bool().unwrap());
        let (layout, device) = match case.args["kind"].as_str().unwrap() {
            "sparse" => (Layout::Sparse, DeviceType::CPU),
            device => (Layout::Strided, device.parse::<Device>().unwrap().device_type()),
        };
        let key = compute_dispatch_key(None, Some(layout), Some(device.into())).unwrap();
        let tensor =
            TensorImpl::without_storage(key.into(), ScalarType::Float, Device::from(device));
        assert_eq!([bits(tensor.key_set())], *int64s(&case.outputs[0]), "{}", case.name);
    }
}

#[test]
fn guards_restore_the_state_of_the_thread() {
    use DispatchKey::{Autograd, AutogradCPU, Tracer};
    assert!(!tls_is_dispatch_key_included(Tracer));
    {
        let _include = IncludeDispatchKeyGuard::new(Tracer);
        let _exclude = ExcludeDispatchKeyGuard::new(AutogradCPU);
        assert!(tls_is_dispatch_key_included(Tracer));
        assert!(tls_is_dispatch_key_excluded(AutogradCPU));
        std::thread::spawn(|| assert!(!tls_is_dispatch_key_included(Tracer))).join().unwrap();
    }
    assert!(!tls_is_dispatch_key_included(Tracer));
    assert!(!tls_is_dispatch_key_excluded(AutogradCPU));

    tls_set_dispatch_key_excluded(Tracer, true);
    assert!(tls_is_dispatch_key_excluded(Tracer));
    tls_set_dispatch_key_excluded(Tracer, false);
    assert!(!tls_is_dispatch_key_excluded(Tracer));
    assert!(get_runtime_dispatch_key_set(Autograd).has(AutogradCPU));
}
