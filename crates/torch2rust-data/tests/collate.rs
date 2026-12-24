// SPDX-License-Identifier: BSD-3-Clause

//! Batches of `default_collate`, next to PyTorch. The names are those in
//! `tests/parity/suites/data_collate.py`.

mod support;

use std::collections::{BTreeMap, HashMap};
use support::{assert_fails, assert_same, cases, suite};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;
use torch2rust_data::{
    Collate, DataLoader, DataLoaderOpts, List, default_collate, try_default_collate,
};
use torch2rust_parity::Case;

/// The tensors of a batch from left to right. Text becomes its bytes.
trait Leaves {
    fn leaves(self) -> Vec<Tensor>;
}

impl Leaves for Tensor {
    fn leaves(self) -> Vec<Tensor> {
        vec![self]
    }
}

impl Leaves for &str {
    fn leaves(self) -> Vec<Tensor> {
        vec![Tensor::from_slice(self.as_bytes(), [self.len() as i64])]
    }
}

impl<T: Leaves> Leaves for Vec<T> {
    fn leaves(self) -> Vec<Tensor> {
        self.into_iter().flat_map(T::leaves).collect()
    }
}

impl<T: Leaves, const N: usize> Leaves for [T; N] {
    fn leaves(self) -> Vec<Tensor> {
        self.into_iter().flat_map(T::leaves).collect()
    }
}

impl<T: Leaves> Leaves for BTreeMap<&'static str, T> {
    fn leaves(self) -> Vec<Tensor> {
        self.into_values().flat_map(T::leaves).collect()
    }
}

impl<A: Leaves, B: Leaves> Leaves for (A, B) {
    fn leaves(self) -> Vec<Tensor> {
        [self.0.leaves(), self.1.leaves()].concat()
    }
}

impl<A: Leaves, B: Leaves, C: Leaves> Leaves for (A, B, C) {
    fn leaves(self) -> Vec<Tensor> {
        [self.0.leaves(), self.1.leaves(), self.2.leaves()].concat()
    }
}

fn check<T: Collate<Batch: Leaves>>(case: &Case, batch: Vec<T>) {
    let leaves = default_collate(batch).leaves();
    assert_eq!(leaves.len(), case.outputs.len(), "{}", case.name);
    for (actual, expected) in leaves.iter().zip(&case.outputs) {
        assert_same(&case.name, actual, expected);
    }
}

/// The numbers from 0 to 5.
fn x() -> Tensor {
    Tensor::from_vec((0..6u8).map(f32::from).collect(), [6])
}

fn part(from: i64, to: i64) -> Tensor {
    x().narrow(0, from, to - from)
}

fn every_second(from: i64) -> Tensor {
    x().reshape([3, 2]).select(1, from)
}

#[test]
fn batches_are_those_of_pytorch() {
    let suite = suite("data_collate");
    for case in cases(&suite, "collate") {
        match case.name.as_str() {
            "tensors" => check(case, vec![part(0, 3), part(3, 6)]),
            "tensors with gaps" => check(case, vec![every_second(0), every_second(1)]),
            "tensors without dimensions" => check(case, vec![x().select(0, 1), x().select(0, 4)]),
            "tensors without elements" => check(case, vec![part(0, 0), part(0, 0)]),
            "tensors of different types" => {
                check(case, vec![part(0, 2), Tensor::from_slice(&[7i64, 8], [2])]);
            }
            "one tensor" => check(case, vec![x()]),
            "f64" => check(case, vec![1.5, -2.0]),
            "f32" => check(case, vec![1.5f32, -2.0]),
            "integers" => {
                check(case, vec![3, -4, 1i64 << 62]);
                check(case, vec![3, -4, 1i128 << 62]);
                check(case, vec![3, -4, 1isize << 62]);
            }
            "bool" => check(case, vec![true, false, true]),
            "text" => check(case, vec!["a", "", "long"]),
            "tuples" => check(case, vec![(1, 2.0, true), (3, 4.0, false)]),
            "arrays" => {
                check(case, vec![[1, 2, 3], [4, 5, 6]]);
                check(case, vec![[1u8, 2, 3], [4, 5, 6]]);
                check(case, vec![vec![1usize, 2, 3], vec![4, 5, 6]]);
            }
            "arrays without elements" => {
                check(case, vec![[0i64; 0]; 2]);
                check(case, vec![Vec::<i64>::new(); 2]);
            }
            "maps" => check(case, vec![map([("a", 1), ("b", 5)]), map([("b", 6), ("a", 2)])]),
            "maps with more keys later" => {
                check(case, vec![map([("a", 1)]), map([("a", 2), ("b", 6)])]);
            }
            "nested" => check(
                case,
                vec![((part(0, 2), 1), vec!["p", "q"]), ((part(2, 4), 2), vec!["r", "s"])],
            ),
            other => panic!("the test has no batch for {other}"),
        }
    }
}

fn map<const N: usize>(entries: [(&'static str, i64); N]) -> BTreeMap<&'static str, i64> {
    entries.into()
}

#[test]
fn bad_batches_fail_like_in_pytorch() {
    let suite = suite("data_collate");
    for case in cases(&suite, "error") {
        match case.name.as_str() {
            "nothing" => assert_fails(case, try_default_collate(Vec::<i64>::new())),
            "tensors of different shapes" => {
                assert_fails(case, try_default_collate(vec![part(0, 2), part(0, 3)]));
            }
            "lists of different lengths" => {
                assert_fails(case, try_default_collate(vec![vec![1], vec![1, 2]]));
            }
            "a missing key" => {
                assert_fails(case, try_default_collate(vec![map([("a", 1)]), map([("b", 2)])]));
                let maps = [[("a", 1)], [("b", 2)]].map(HashMap::from);
                assert_fails(case, try_default_collate(maps.into()));
            }
            "an integer beyond int64" => {
                assert_fails(case, try_default_collate(vec![1, 1u64 << 63]));
            }
            other => panic!("the test has no batch for {other}"),
        }
    }
}

/// Without batches, an item keeps its shape. Numbers become tensors because the type of a batch does
/// not depend on the options.
#[test]
fn single_items_are_converted() -> Result<()> {
    torch2rust_cpu::register();
    let items = List(vec![(part(0, 2), 5i32, "a".to_owned(), HashMap::from([("k", [0.5, 1.5])]))]);
    let loader = DataLoader::new(items, DataLoaderOpts { batch_size: None, ..Default::default() });
    let (tensor, number, text, map) = loader.try_iter()?.next().unwrap()?;
    assert_eq!((&tensor.sizes()[..], number.sizes().len()), (&[2][..], 0));
    assert_eq!((number.to_vec::<i64>(), text), (vec![5], vec!["a".to_owned()]));
    let numbers: &[Tensor; 2] = &map["k"];
    assert_eq!(numbers.each_ref().map(|x| x.to_vec::<f64>()), [[0.5], [1.5]]);
    Ok(())
}
