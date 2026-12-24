// SPDX-License-Identifier: BSD-3-Clause

//! The order of samplers and of the loader, and the random numbers that they leave to the program,
//! next to PyTorch. See `follow` in `tests/parity/suites/data_sampler.py`.

mod support;

use serde_json::Value;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use support::{
    LIMIT, assert_fails, assert_same, case, cases, count, flag, int64, state, suite, within,
};
use torch2rust_aten::cpu_generator_impl::create_cpu_generator;
use torch2rust_aten::{Tensor, default_generator, manual_seed};
use torch2rust_c10::{DeviceType, Result, SharedGenerator};
use torch2rust_data::{
    BatchSampler, DataLoader, DataLoaderOpts, Dataset, List, RandomSampler, RandomSamplerOpts,
    Sampler, SequentialSampler, SubsetRandomSampler, TensorDataset, WeightedRandomSampler,
    WeightedRandomSamplerOpts, WorkerInfo, draw_seed, get_worker_info,
};
use torch2rust_parity::Case;

/// Every test here looks at the default generator, so they take turns.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

fn default() -> SharedGenerator {
    default_generator(DeviceType::CPU.into()).unwrap()
}

type Steps = Box<dyn Iterator<Item = Vec<usize>>>;

/// Runs the program of `follow` in Python with the epochs that `start` gives, and compares.
fn follow<S: Fn() -> Steps>(case: &Case, prepare: impl FnOnce(Option<SharedGenerator>) -> S) {
    let seed = case.args["seed"].as_u64().unwrap();
    manual_seed(seed).unwrap();
    let own = flag(case, "own").then(|| create_cpu_generator(seed + 1));
    let start = prepare(own.clone());
    let generators: Vec<SharedGenerator> = [default()].into_iter().chain(own).collect();
    let epochs = case.args.get("epochs").map_or(2, |epochs| epochs.as_u64().unwrap());
    let stop_after = case.args.get("stop_after").and_then(Value::as_u64);

    let (mut indices, mut sizes, mut lengths, mut draws) = (vec![], vec![], vec![], vec![]);
    let mut draw = || {
        draws.extend(generators.iter().map(|source| draw_seed(Some(source)).unwrap() as i64));
    };
    for epoch in 0..epochs {
        let steps = start();
        draw();
        let mut length = 0;
        for step in steps {
            sizes.push(step.len() as i64);
            indices.extend(step.into_iter().map(|index| index as i64));
            draw();
            length += 1;
            if epoch == 0 && Some(length as u64) == stop_after {
                break;
            }
        }
        lengths.push(length);
    }
    let name = &case.name;
    assert_eq!(indices, int64(&case.outputs[0]), "indices of {name}");
    assert_eq!(sizes, int64(&case.outputs[1]), "sizes of {name}");
    assert_eq!(lengths, int64(&case.outputs[2]), "lengths of {name}");
    assert_eq!(draws, int64(&case.outputs[3]), "numbers of the program in {name}");
    assert_eq!(case.outputs.len(), 4 + generators.len());
    for (generator, expected) in generators.iter().zip(&case.outputs[4..]) {
        assert!(state(generator) == expected.bytes, "state after {name}");
    }
}

/// Compares the sampler that `make` returns for a generator.
fn follow_sampler<S: Sampler + 'static>(
    case: &Case,
    make: impl FnOnce(Option<SharedGenerator>) -> S,
) {
    follow(case, |generator| {
        let sampler = make(generator);
        move || Box::new(sampler.iter().map(|step| vec![step.unwrap()]))
    });
}

fn optional(value: &Value) -> Option<usize> {
    value.as_u64().map(|number| number as usize)
}

fn list(value: &Value) -> Vec<usize> {
    value.as_array().unwrap().iter().map(|index| index.as_u64().unwrap() as usize).collect()
}

#[test]
fn samplers_give_the_order_of_pytorch() {
    let _turn = turn();
    let suite = suite("data_sampler");
    for case in cases(&suite, "sequential") {
        follow_sampler(case, |_| SequentialSampler::new(count(case, "n")));
    }
    for case in cases(&suite, "random") {
        let num_samples = optional(&case.args["num_samples"]);
        let replacement = flag(case, "replacement");
        follow_sampler(case, |generator| {
            let opts = RandomSamplerOpts { replacement, num_samples, generator };
            let sampler = RandomSampler::new(count(case, "n"), opts);
            assert_eq!(sampler.len(), Some(num_samples.unwrap_or(count(case, "n"))));
            sampler
        });
    }
    for case in cases(&suite, "subset_random") {
        let indices = list(&case.args["indices"]);
        follow_sampler(case, |generator| SubsetRandomSampler::new(indices, generator));
    }
    for case in cases(&suite, "weighted_random") {
        // With MKL, PyTorch takes these numbers from a generator of Intel. torch2rust gives those of
        // the Mac everywhere.
        if flag(case, "from_mkl") {
            eprintln!("skipped, because this PyTorch draws with MKL: {}", case.name);
            continue;
        }
        let weights = case.args["weights"].as_array().unwrap();
        let weights: Vec<f64> = weights.iter().map(|weight| weight.as_f64().unwrap()).collect();
        let replacement = flag(case, "replacement");
        follow_sampler(case, |generator| {
            let opts = WeightedRandomSamplerOpts { replacement, generator };
            WeightedRandomSampler::new(weights, count(case, "num_samples"), opts)
        });
    }
    for case in cases(&suite, "batch") {
        follow(case, |generator| {
            let opts = RandomSamplerOpts { generator, ..Default::default() };
            let sampler = Arc::new(RandomSampler::new(count(case, "n"), opts));
            let sampler =
                BatchSampler::new(sampler, count(case, "batch_size"), flag(case, "drop_last"));
            assert_eq!(sampler.len(), Some(epoch_length(case)), "{}", case.name);
            move || Box::new(sampler.iter().map(Result::unwrap))
        });
    }
}

#[test]
fn samplers_fail_like_those_of_pytorch() {
    let _turn = turn();
    let suite = suite("data_sampler");
    let all = |sampler: &dyn Sampler| sampler.iter().collect::<Result<Vec<usize>>>();
    let random = |num_items, replacement, num_samples| {
        RandomSampler::try_new(
            num_items,
            RandomSamplerOpts { replacement, num_samples, ..Default::default() },
        )
    };
    let weighted = |weights: &[f64], num_samples, replacement| {
        let opts = WeightedRandomSamplerOpts { replacement, generator: None };
        WeightedRandomSampler::try_new(weights, num_samples, opts)
    };
    let failures = cases(&suite, "error");
    assert_eq!(failures.len(), 8);
    let fails = |name: &str, result: Result<()>| assert_fails(case(&suite, name), result);
    fails("random of nothing", random(0, false, None).map(drop));
    fails("no samples", random(3, false, Some(0)).map(drop));
    fails("with replacement from nothing", all(&random(0, true, Some(3)).unwrap()).map(drop));
    fails("no weighted samples", weighted(&[1.0], 0, true).map(drop));
    fails("too many weighted samples", all(&weighted(&[1.0, 2.0], 3, false).unwrap()).map(drop));
    fails("negative weight", all(&weighted(&[1.0, -2.0], 3, true).unwrap()).map(drop));
    fails("no weight", all(&weighted(&[0.0, 0.0], 3, true).unwrap()).map(drop));
    let sampler = Arc::new(SequentialSampler::new(3));
    fails("no batch size", BatchSampler::try_new(sampler, 0, false).map(drop));

    // The original divides by zero, which is no kind of error here.
    assert!(all(&random(0, false, Some(3)).unwrap()).is_err());
}

/// The options of a case with the names of Python.
fn options(args: &Value, n: usize, generator: Option<SharedGenerator>) -> DataLoaderOpts {
    let mut opts = DataLoaderOpts { generator: generator.clone(), ..Default::default() };
    for (name, value) in args.as_object().unwrap() {
        match name.as_str() {
            "batch_size" => opts.batch_size = optional(value),
            "shuffle" => opts.shuffle = value.as_bool().unwrap(),
            "drop_last" => opts.drop_last = value.as_bool().unwrap(),
            "num_workers" => opts.num_workers = optional(value).unwrap(),
            "sampler" => opts.sampler = Some(Arc::new(List(list(value)))),
            "batch_sampler" => {
                let batches: Vec<_> = value.as_array().unwrap().iter().map(list).collect();
                opts.batch_sampler = Some(Arc::new(List(batches)));
            }
            "replacement" => {
                let generator = generator.clone();
                let random = RandomSamplerOpts {
                    replacement: true,
                    num_samples: optional(value),
                    generator,
                };
                opts.sampler = Some(Arc::new(RandomSampler::new(n, random)));
            }
            "n" | "iterate" => {}
            other => panic!("the test does not know the option {other}"),
        }
    }
    opts
}

/// The steps of an epoch in PyTorch. The last one is complete in every case.
fn epoch_length(case: &Case) -> usize {
    *int64(&case.outputs[2]).last().unwrap() as usize
}

#[test]
fn the_loader_gives_the_batches_of_pytorch() {
    let _turn = turn();
    let suite = suite("data_dataloader");
    within(LIMIT, move || {
        for case in cases(&suite, "loader") {
            let n = count(case, "n");
            follow(case, |generator| {
                let opts = options(&case.args["options"], n, generator);
                let loader = DataLoader::new(List((0..n).collect()), opts);
                assert_eq!(loader.len(), epoch_length(case), "{}", case.name);
                move || {
                    let indices = |batch: Vec<i64>| batch.into_iter().map(|index| index as usize);
                    Box::new(
                        loader.iter().map(move |batch: Tensor| indices(batch.to_vec()).collect()),
                    )
                }
            });
        }
    });
}

#[test]
fn options_that_exclude_each_other_fail_like_in_pytorch() {
    let _turn = turn();
    let suite = suite("data_dataloader");
    for case in cases(&suite, "error") {
        let n = optional(&case.args["n"]).unwrap_or(4);
        let loader = DataLoader::try_new(List(vec![0i64; n]), options(&case.args, n, None));
        if case.args.get("iterate").is_some() {
            assert_fails(case, loader.unwrap().try_iter().unwrap().collect::<Result<Vec<_>>>());
        } else {
            assert_fails(case, loader.map(drop));
        }
    }
}

struct Workers;

impl Dataset for Workers {
    type Item = (usize, [u64; 3]);

    fn len(&self) -> usize {
        10
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        let WorkerInfo { id, num_workers, seed } = get_worker_info().unwrap();
        Ok((index, [id as u64, num_workers as u64, seed]))
    }
}

#[test]
fn workers_have_the_batches_and_seeds_of_pytorch() {
    let _turn = turn();
    let suite = suite("data_dataloader");
    let case = case(&suite, "worker info").clone();
    within(LIMIT, move || {
        manual_seed(3).unwrap();
        let num_workers = count(&case, "num_workers");
        let opts = DataLoaderOpts { batch_size: Some(2), num_workers, ..Default::default() };
        let loader = DataLoader::new(Workers, opts);
        let mut rows = vec![Vec::new(); 4];
        for (index, info) in (0..2).flat_map(|_| loader.iter()) {
            for (row, values) in rows.iter_mut().zip([index].iter().chain(&info)) {
                row.extend(values.to_vec::<i64>());
            }
        }
        assert_eq!(rows.concat(), int64(&case.outputs[0]));
        assert!(state(&default()) == case.outputs[1].bytes);
        assert_eq!(get_worker_info(), None);
    });
}

#[test]
fn tensors_come_in_the_batches_of_pytorch() {
    let _turn = turn();
    let suite = suite("data_dataloader");
    let case = case(&suite, "tensors");
    let tensors = ["x", "y"].map(|name| support::tensor(&case.inputs[name]));
    manual_seed(5).unwrap();
    let opts = DataLoaderOpts { batch_size: Some(6), shuffle: true, ..Default::default() };
    let batches = DataLoader::new(TensorDataset::new(tensors), opts).iter().flatten();
    let batches: Vec<_> = batches.collect();
    assert_eq!(batches.len(), case.outputs.len());
    for (actual, expected) in batches.iter().zip(&case.outputs) {
        assert_same("tensors", actual, expected);
    }
}
