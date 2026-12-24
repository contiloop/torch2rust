// SPDX-License-Identifier: BSD-3-Clause

//! Worker threads: the order of the batches, errors, panics and stopping. Items wait for each other
//! where a test needs an order of events, never for a time.

mod support;

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use support::{LIMIT, case, suite, within};
use torch2rust_aten::cpu_generator_impl::create_cpu_generator;
use torch2rust_c10::{ErrorKind, Result, torch_error};
use torch2rust_data::{DataLoader, DataLoaderOpts, Dataset, List, Sampler, SamplerIter, draw_seed};

const NUM_WORKERS: [usize; 4] = [0, 1, 2, 7];

/// A place where threads wait until something happened.
#[derive(Default)]
struct Events {
    seen: Mutex<BTreeSet<usize>>,
    changed: Condvar,
}

impl Events {
    fn happens(&self, event: usize) {
        self.seen.lock().unwrap().insert(event);
        self.changed.notify_all();
    }

    fn wait_for(&self, event: usize) {
        let seen = self.seen.lock().unwrap();
        drop(self.changed.wait_while(seen, |seen| !seen.contains(&event)).unwrap());
    }
}

/// A dataset from a function, whose loader gives the items themselves.
struct Items<F> {
    len: usize,
    get: F,
}

impl<T, F: Fn(usize) -> Result<T> + Send + Sync> Dataset for Items<F> {
    type Item = T;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<T> {
        (self.get)(index)
    }
}

type Collected<T> = fn(Vec<T>) -> Result<Vec<T>>;

fn loader<T, F>(
    len: usize,
    batch_size: usize,
    num_workers: usize,
    get: F,
) -> DataLoader<Items<F>, Collected<T>>
where
    T: Send + 'static,
    F: Fn(usize) -> Result<T> + Send + Sync + 'static,
{
    let collate_fn: Collected<T> = |items| Ok(items);
    let opts = DataLoaderOpts {
        batch_size: Some(batch_size),
        num_workers,
        ..DataLoaderOpts::with_collate_fn(collate_fn)
    };
    DataLoader::new(Items { len, get }, opts)
}

/// Every second batch is finished only after the one behind it, which another worker makes.
#[test]
fn batches_keep_their_order_when_later_ones_are_faster() {
    const NUM_BATCHES: usize = 20;
    for num_workers in NUM_WORKERS {
        within(LIMIT, move || {
            let events = Events::default();
            let loader = loader(NUM_BATCHES * 3, 3, num_workers, move |index| {
                let batch = index / 3;
                if num_workers > 1 && batch % 2 == 0 && batch + 1 < NUM_BATCHES {
                    events.wait_for(batch + 1);
                }
                if index % 3 == 2 {
                    events.happens(batch);
                }
                Ok(index)
            });
            let batches: Vec<Vec<usize>> = loader.iter().collect();
            assert_eq!(batches.len(), NUM_BATCHES);
            assert!(batches.concat().into_iter().eq(0..NUM_BATCHES * 3), "{num_workers} workers");
        });
    }
}

/// Also when the items need random numbers, if they follow the advice for [`Dataset`].
#[test]
fn the_number_of_workers_changes_nothing() {
    let epochs = |num_workers| {
        let generator = create_cpu_generator(11);
        let noise = |index: usize| {
            let seed = draw_seed(Some(&create_cpu_generator(5 + index as u64)))?;
            Ok((index, seed))
        };
        let collate_fn: Collected<(usize, u64)> = |items| Ok(items);
        let opts = DataLoaderOpts {
            batch_size: Some(4),
            shuffle: true,
            num_workers,
            generator: Some(generator),
            ..DataLoaderOpts::with_collate_fn(collate_fn)
        };
        let loader = DataLoader::new(Items { len: 50, get: noise }, opts);
        (0..3).map(|_| loader.iter().collect()).collect::<Vec<Vec<_>>>()
    };
    let expected = epochs(0);
    assert_ne!(expected[0], expected[1], "every epoch has another order");
    for num_workers in NUM_WORKERS {
        assert!(within(LIMIT, move || epochs(num_workers)) == expected, "{num_workers} workers");
    }
}

/// What a dataset does with a bad item.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Failure {
    Error,
    MissingFile,
    Text,
    Formatted,
    OtherPayload,
}

impl Failure {
    fn happen(self, index: usize) -> Result<usize> {
        match self {
            Failure::Error => Err(torch_error!(Value, "cannot read {index}")),
            Failure::MissingFile => Err(std::io::Error::from(std::io::ErrorKind::NotFound).into()),
            Failure::Text => panic!("broken"),
            Failure::Formatted => panic!("broken item {index}"),
            Failure::OtherPayload => std::panic::panic_any(index),
        }
    }

    fn kind(self) -> ErrorKind {
        match self {
            Failure::Error => ErrorKind::Value,
            Failure::MissingFile => ErrorKind::Io,
            _ => ErrorKind::Internal,
        }
    }

    fn message(self, index: usize, worker: usize) -> String {
        let (name, text) = match self {
            Failure::Error => ("ValueError", format!("cannot read {index}")),
            Failure::MissingFile => ("OSError", "entity not found".to_owned()),
            Failure::Text => ("panic", "broken".to_owned()),
            Failure::Formatted => ("panic", format!("broken item {index}")),
            Failure::OtherPayload => ("panic", "a value that is no text".to_owned()),
        };
        format!("Caught {name} in DataLoader worker thread {worker}.\nOriginal {name}: {text}")
    }
}

#[test]
fn failures_come_in_the_place_of_their_batch() {
    const LEN: usize = 10;
    use Failure::*;
    for failure in [Error, MissingFile, Text, Formatted, OtherPayload] {
        for num_workers in [1, 2, 7] {
            for bad in [vec![0], vec![4], vec![LEN - 1], vec![2, 3, 4], (0..LEN).collect()] {
                within(LIMIT, move || {
                    let is_bad = bad.clone();
                    let loader = loader(LEN, 1, num_workers, move |index| {
                        if is_bad.contains(&index) { failure.happen(index) } else { Ok(index) }
                    });
                    let results: Vec<Result<Vec<usize>>> = loader.try_iter().unwrap().collect();
                    assert_eq!(results.len(), LEN);
                    for (index, result) in results.into_iter().enumerate() {
                        if !bad.contains(&index) {
                            assert_eq!(result.unwrap(), [index]);
                            continue;
                        }
                        let error = result.unwrap_err();
                        assert_eq!(error.kind(), failure.kind());
                        assert_eq!(error.is_not_found(), failure == MissingFile);
                        assert_eq!(error.message(), failure.message(index, index % num_workers));
                    }
                });
            }
        }
    }
}

/// The first line of the message is that of PyTorch, except that its workers are processes.
#[test]
fn errors_have_the_order_and_the_text_of_pytorch() {
    let suite = suite("data_dataloader");
    for num_workers in [0, 2] {
        let case = case(&suite, &format!("failing items with {num_workers} workers")).clone();
        within(LIMIT, move || {
            let loader = loader(5, 1, num_workers, |index| match index {
                0 | 2 | 4 => Failure::Error.happen(index),
                _ => Ok(index),
            });
            let (mut results, mut message) = (Vec::new(), None);
            for batch in loader.try_iter().unwrap() {
                match batch {
                    Ok(items) => results.push(items[0] as i64),
                    Err(error) => {
                        assert_eq!(error.kind(), ErrorKind::Value);
                        message.get_or_insert(error.message().to_owned());
                        results.push(-1);
                    }
                }
            }
            assert_eq!(results, support::int64(&case.outputs[0]));
            let expected = String::from_utf8(case.outputs[1].bytes.clone()).unwrap();
            let first_line = message.unwrap().lines().next().unwrap().to_owned();
            assert_eq!(first_line, expected.replace("process", "thread"));
        });
    }
}

#[test]
fn a_for_loop_panics_with_the_error() {
    for num_workers in NUM_WORKERS {
        within(LIMIT, move || {
            let loader = loader(4, 1, num_workers, |index| match index {
                2 => Failure::Error.happen(index),
                _ => Ok(index),
            });
            let mut seen = Vec::new();
            let result = catch_unwind(AssertUnwindSafe(|| {
                for batch in &loader {
                    seen.extend(batch);
                }
            }));
            let message = *result.unwrap_err().downcast::<String>().unwrap();
            assert!(message.ends_with("cannot read 2"), "{message}");
            assert_eq!(seen, [0, 1]);
        });
    }
}

/// Gives two indices and then an error, in every epoch.
struct Broken;

impl Sampler for Broken {
    fn iter(&self) -> SamplerIter {
        let error = || Err(torch_error!(Runtime, "no more"));
        Box::new([Ok(3), Ok(1), error(), Ok(2)].into_iter())
    }
}

/// The original raises it when it prepares the batch, which depends on the number of workers.
#[test]
fn an_error_of_the_sampler_ends_the_epoch_in_its_place() {
    for num_workers in NUM_WORKERS {
        within(LIMIT, move || {
            let opts = DataLoaderOpts {
                sampler: Some(Arc::new(Broken)),
                num_workers,
                ..DataLoaderOpts::with_collate_fn(|items: Vec<usize>| Ok(items))
            };
            let loader = DataLoader::new(List((0..5).collect()), opts);
            assert_eq!(loader.try_len().unwrap_err().kind(), ErrorKind::Type);
            let mut batches = loader.try_iter().unwrap();
            assert_eq!(batches.next().unwrap().unwrap(), [3]);
            assert_eq!(batches.next().unwrap().unwrap(), [1]);
            assert_eq!(batches.next().unwrap().unwrap_err().message(), "no more");
            assert!(batches.next().is_none() && batches.next().is_none());
        });
    }
}

#[test]
fn two_iterators_of_one_loader_are_independent() {
    for num_workers in NUM_WORKERS {
        within(LIMIT, move || {
            let loader = loader(12, 2, num_workers, Ok);
            let (mut first, mut second) = (loader.iter(), loader.iter());
            assert_eq!((first.next(), first.next()), (Some(vec![0, 1]), Some(vec![2, 3])));
            assert_eq!(second.next(), Some(vec![0, 1]));
            assert_eq!(first.next(), Some(vec![4, 5]));
            drop(first);
            assert_eq!(second.collect::<Vec<_>>().concat(), (2..12).collect::<Vec<_>>());
        });
    }
}

/// While the program looks at batch `n`, the workers may work on the `2 * num_workers` behind it.
#[test]
fn no_more_than_two_batches_per_worker_are_prepared() {
    for num_workers in [1, 2, 7] {
        within(LIMIT, move || {
            let events = Arc::new(Events::default());
            let started = Arc::new(AtomicUsize::new(0));
            let (fetched, count) = (Arc::clone(&events), Arc::clone(&started));
            let loader = loader(40, 1, num_workers, move |index| {
                count.fetch_max(index + 1, Ordering::SeqCst);
                fetched.happens(index);
                Ok(index)
            });
            let mut batches = loader.iter();
            for returned in 0..10 {
                // The batches that may be prepared are, and none of them is beyond the limit.
                events.wait_for(returned + 2 * num_workers - 1);
                assert_eq!(started.load(Ordering::SeqCst), returned + 2 * num_workers);
                assert_eq!(batches.next(), Some(vec![returned]));
            }
        });
    }
}

/// Items need not be `Send`, because each stays on one thread. Only batches move.
#[test]
fn items_stay_on_their_worker() {
    within(LIMIT, || {
        let opts = DataLoaderOpts {
            batch_size: Some(3),
            num_workers: 2,
            ..DataLoaderOpts::with_collate_fn(|items: Vec<std::rc::Rc<usize>>| {
                Ok(items.iter().map(|item| **item).sum::<usize>())
            })
        };
        let dataset = Items { len: 7, get: |index| Ok(std::rc::Rc::new(index)) };
        assert_eq!(DataLoader::new(dataset, opts).iter().collect::<Vec<_>>(), [3, 12, 6]);
    });
}
