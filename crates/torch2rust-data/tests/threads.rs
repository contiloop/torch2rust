// SPDX-License-Identifier: BSD-3-Clause

//! No thread is left when an iterator is gone. The only test of this program, because it counts all
//! threads of the process.

mod support;

use std::time::{Duration, Instant};
use support::{LIMIT, within};
use torch2rust_c10::{Result, torch_error};
use torch2rust_data::{DataLoader, DataLoaderOpts, Dataset};

/// The threads of this process as the operating system sees them.
fn num_threads() -> usize {
    if cfg!(target_os = "linux") {
        return std::fs::read_dir("/proc/self/task").unwrap().count();
    }
    let id = std::process::id().to_string();
    let output = std::process::Command::new("ps").args(["-M", "-p", &id]).output().unwrap();
    assert!(output.status.success());
    // One line for each thread below the title.
    String::from_utf8(output.stdout).unwrap().lines().count() - 1
}

/// A thread that was joined can stay in the list for a moment, but one that is left stays forever.
fn wait_for_threads(expected: usize, what: &str) {
    let start = Instant::now();
    while num_threads() != expected {
        assert!(start.elapsed() < LIMIT / 4, "{what}: {} threads, not {expected}", num_threads());
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct Numbers;

impl Dataset for Numbers {
    type Item = usize;

    fn len(&self) -> usize {
        100
    }

    fn get(&self, index: usize) -> Result<usize> {
        match index {
            40 => Err(torch_error!(Value, "bad item")),
            50 => panic!("very bad item"),
            _ => Ok(index),
        }
    }
}

#[test]
fn no_thread_is_left() {
    within(LIMIT, || {
        for num_workers in [1, 2, 7] {
            let before = num_threads();
            let opts = DataLoaderOpts {
                num_workers,
                ..DataLoaderOpts::with_collate_fn(|items: Vec<usize>| Ok(items))
            };
            let loader = DataLoader::new(Numbers, opts);

            let mut batches = loader.try_iter().unwrap();
            wait_for_threads(before + num_workers, "at the start");
            assert_eq!(batches.by_ref().count(), 100);
            wait_for_threads(before, "after the last batch");
            drop(batches);

            for num_batches in [0, 1, 3, 41, 60] {
                let mut batches = loader.try_iter().unwrap();
                assert_eq!(batches.by_ref().take(num_batches).count(), num_batches);
                drop(batches);
                wait_for_threads(before, &format!("dropped after {num_batches} batches"));
            }
        }
    });
}
