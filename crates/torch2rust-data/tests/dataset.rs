// SPDX-License-Identifier: BSD-3-Clause

//! Datasets and `random_split`, next to PyTorch. See `tests/parity/suites/data_dataset.py`.

mod support;

use std::sync::Arc;
use support::{assert_fails, assert_same, case, cases, count, flag, int64, state, suite, tensor};
use torch2rust_aten::Tensor;
use torch2rust_aten::cpu_generator_impl::create_cpu_generator;
use torch2rust_c10::{DeviceType, Result, ScalarType};
use torch2rust_data::{
    DataLoader, DataLoaderOpts, Dataset, List, RandomSplitOpts, SplitLengths, Subset,
    TensorDataset, default_collate, random_split, try_random_split_opts,
};

#[test]
fn random_split_gives_the_parts_of_pytorch() {
    let suite = suite("data_dataset");
    for case in cases(&suite, "random_split") {
        let lengths = &case.inputs["lengths"];
        let lengths = if lengths.dtype == "int64" {
            let counts: Vec<usize> = int64(lengths).into_iter().map(|n| n as usize).collect();
            SplitLengths::from(counts)
        } else {
            let bytes = lengths.bytes.as_chunks::<8>().0;
            let fractions: Vec<f64> = bytes.iter().map(|b| f64::from_le_bytes(*b)).collect();
            SplitLengths::from(fractions)
        };
        let (n, seed) = (count(case, "n"), case.args["seed"].as_u64().unwrap());
        // The default generator is shared with other tests. One with its seed gives the same.
        let generator = create_cpu_generator(seed + u64::from(flag(case, "own")));
        let items = List((0..n as i64).collect());
        let opts = RandomSplitOpts { generator: Some(&generator) };
        let parts = try_random_split_opts(items, lengths, opts);
        if case.error.is_some() {
            assert_fails(case, parts);
            continue;
        }
        let parts = parts.unwrap();
        let sizes: Vec<i64> = parts.iter().map(|part| part.len() as i64).collect();
        assert_eq!(sizes, int64(&case.outputs[1]), "{}", case.name);
        let items = |part: &Subset<_>| (0..part.len()).map(|i| part.get(i).unwrap()).collect();
        let items: Vec<Vec<i64>> = parts.iter().map(items).collect();
        assert_eq!(items.concat(), int64(&case.outputs[0]), "{}", case.name);
        assert!(state(&generator) == case.outputs[3].bytes, "state after {}", case.name);
    }
}

#[test]
fn items_are_those_of_pytorch() {
    let suite = suite("data_dataset");
    let dataset = |name: &str| {
        let case = case(&suite, name);
        (case, TensorDataset::new(["x", "y"].map(|name| tensor(&case.inputs[name]))))
    };
    let check = |name: &str, item: [Tensor; 2], expected: &[_]| {
        assert_eq!(expected.len(), 2);
        item.iter().zip(expected).for_each(|(item, expected)| assert_same(name, item, expected));
    };
    let (case, tensors) = dataset("tensor item");
    let item = tensors.get(count(case, "index")).unwrap();
    assert!(item[0].is_alias_of(&tensors.tensors()[0]), "an item is a view");
    check("tensor item", item, &case.outputs);

    let (case, tensors) = dataset("subset item");
    let indices = case.args["indices"].as_array().unwrap();
    let indices = indices.iter().map(|index| index.as_u64().unwrap() as usize).collect();
    let subset = Subset::new(tensors, indices);
    check("subset item", subset.get(count(case, "index")).unwrap(), &case.outputs);
}

#[test]
fn datasets_fail_like_those_of_pytorch() {
    let suite = suite("data_dataset");
    let tensors = |num_labels| {
        let labels = Tensor::from_vec((0..num_labels).collect::<Vec<i64>>(), [num_labels]);
        [Tensor::from_vec(vec![0.0f32; 24], [6, 4]), labels]
    };
    let subset = |index| Subset::new(TensorDataset::new(tensors(6)), vec![index]);
    let fails = |name: &str, result: Result<()>| assert_fails(case(&suite, name), result);
    assert_eq!(cases(&suite, "error").len(), 5);
    fails("tensors of different lengths", TensorDataset::try_new(tensors(5)).map(drop));
    let number = Tensor::from_slice(&[1.0f32], []);
    fails("tensor without dimensions", TensorDataset::try_new([number]).map(drop));
    fails("index after the end", TensorDataset::new(tensors(6)).get(6).map(drop));
    fails("index after the end of a subset", subset(1).get(1).map(drop));
    fails("subset with an index after the end", subset(6).get(0).map(drop));

    // The way with a whole batch at once gives the same kinds of errors.
    let kind = |name: &str| case(&suite, name).error.clone().unwrap();
    for (name, result) in [
        ("index after the end", TensorDataset::new(tensors(6)).get_batch(&[0, 6]).unwrap()),
        ("index after the end of a subset", subset(1).get_batch(&[1]).unwrap()),
        ("subset with an index after the end", subset(6).get_batch(&[0]).unwrap()),
    ] {
        assert_eq!(result.unwrap_err().kind().python_name(), kind(name), "{name}");
    }
}

/// A dataset of tensors copies the items of a batch at once. The result is that of stacking them.
#[test]
fn a_batch_equals_its_stacked_items() {
    torch2rust_cpu::register();
    let numbers = |shape: &[i64]| {
        let count = shape.iter().product::<i64>();
        Tensor::from_vec((0..count).map(|i| i as f32).collect(), shape)
    };
    let matrix = numbers(&[7, 6]);
    let tensors = [
        matrix.shallow_clone(),
        matrix.to(ScalarType::Byte),
        matrix.to(ScalarType::Double).select(1, 2),
        matrix.gt_scalar(20.0),
        numbers(&[5, 7]).t(),
        numbers(&[4, 7, 3]).transpose(0, 1),
        numbers(&[7, 0]),
    ];
    let dataset = Arc::new(TensorDataset::new(tensors));
    let subset = Subset::new(Arc::clone(&dataset), vec![6, 5, 4, 3, 2, 1, 0]);
    for indices in [vec![0], vec![3, 3, 6, 0, 1], vec![6, 5, 4, 3, 2, 1, 0]] {
        let datasets: [&dyn Dataset<Item = [Tensor; 7]>; 2] = [&dataset, &subset];
        for dataset in datasets {
            let items = indices.iter().map(|index| dataset.get(*index).unwrap()).collect();
            let batch = dataset.get_batch(&indices).unwrap().unwrap();
            for (at_once, stacked) in batch.iter().zip(default_collate(items)) {
                assert_eq!(at_once.dtype(), stacked.dtype());
                assert!(at_once.equal(&stacked), "{indices:?}: {at_once:?} and {stacked:?}");
            }
        }
    }
    assert!(dataset.get_batch(&[]).is_none(), "an empty batch fails as with single items");
}

/// The indices go to the device of each tensor. Tensors without memory stand for those on a GPU.
#[test]
fn tensors_can_be_on_another_device() {
    torch2rust_cpu::register();
    let on_cpu = Tensor::from_vec(vec![0.0f32; 24], [6, 4]);
    let dataset = TensorDataset::new([on_cpu.to(DeviceType::Meta), on_cpu]);
    let [meta, cpu] = dataset.get_batch(&[5, 0, 5]).unwrap().unwrap();
    assert!(meta.is_meta() && cpu.is_cpu());
    assert_eq!((&meta.sizes()[..], &cpu.sizes()[..]), (&[3, 4][..], &[3, 4][..]));
}

/// Fetches all items of a batch together.
struct Table;

impl Dataset for Table {
    type Item = usize;

    fn len(&self) -> usize {
        10
    }

    fn get(&self, _index: usize) -> Result<usize> {
        panic!("one request for every item")
    }

    fn get_items(&self, indices: &[usize]) -> Option<Result<Vec<usize>>> {
        Some(Ok(indices.to_vec()))
    }
}

#[test]
fn several_items_are_fetched_with_one_request() {
    torch2rust_cpu::register();
    let parts = random_split(Table, [4, 6]);
    let expected = parts[1].indices.clone();
    let opts = DataLoaderOpts {
        batch_size: Some(6),
        ..DataLoaderOpts::with_collate_fn(|items: Vec<usize>| Ok(items))
    };
    assert_eq!(DataLoader::new(parts[1].clone(), opts).iter().next(), Some(expected));
}
