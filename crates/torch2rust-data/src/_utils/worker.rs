// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/_utils/worker.py (missing: datapipes, and in Rust what only the Python package has: worker processes, worker_init_fn, WorkerInfo::dataset, IterableDataset, persistent workers)
//   merged  torch/csrc/api/include/torch/data/worker_exception.h

//! What a worker of the loader does. Here it is a thread.
//!
//! The original gives each worker process one thread for its operators. Worker threads share the
//! threads of the whole program instead, as every other thread does.

use crate::collate::CollateFn;
use crate::dataset::Dataset;
use crate::fetch::{Index, MapDatasetFetcher};
use std::any::Any;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use torch2rust_c10::{Error, Result, torch_error};

/// What a dataset can find out about the thread that calls it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerInfo {
    /// From 0 to `num_workers - 1`. Worker `id` makes the batches `id`, `id + num_workers` and so on.
    pub id: usize,
    pub num_workers: usize,
    /// The number that the loader drew for this epoch, plus `id`.
    pub seed: u64,
}

thread_local! {
    static WORKER_INFO: Cell<Option<WorkerInfo>> = const { Cell::new(None) };
}

/// Describes the worker of the `DataLoader` that this thread is, or `None` for every other thread.
/// That includes the main thread when the loader has no workers.
pub fn get_worker_info() -> Option<WorkerInfo> {
    WORKER_INFO.get()
}

/// Works on the indices in the queue until the other side of it is gone or `is_done` is set. The
/// number in front of an index comes back with its batch.
pub(crate) fn worker_loop<D: Dataset, C: CollateFn<D::Item>>(
    fetcher: MapDatasetFetcher<D, C>,
    info: WorkerInfo,
    index_queue: Receiver<(usize, Index)>,
    data_queue: Sender<(usize, Result<C::Batch>)>,
    is_done: &AtomicBool,
) {
    WORKER_INFO.set(Some(info));
    for (number, index) in index_queue {
        // A panic of the dataset is reported like an error. What it leaves in the dataset is seen
        // by other threads as after any other panic.
        let result = catch_unwind(AssertUnwindSafe(|| {
            fetcher.fetch(index, || is_done.load(Ordering::Relaxed))
        }));
        let data = match result {
            Ok(None) => return,
            Ok(Some(data)) => data.map_err(|error| caught(error, info.id)),
            Err(panic) => Err(caught_panic(panic, info.id)),
        };
        if data_queue.send((number, data)).is_err() {
            return;
        }
    }
}

/// The error with the place where it happened, in the words of the original (`ExceptionWrapper`).
fn caught(error: Error, id: usize) -> Error {
    let name = error.kind().python_name();
    let message = format!(
        "Caught {name} in DataLoader worker thread {id}.\nOriginal {name}: {}",
        error.message()
    );
    error.with_message(message)
}

fn caught_panic(panic: Box<dyn Any + Send>, id: usize) -> Error {
    let message = match panic.downcast::<String>() {
        Ok(message) => *message,
        Err(panic) => match panic.downcast::<&'static str>() {
            Ok(message) => (*message).to_owned(),
            Err(panic) => {
                // Dropping a value of an unknown type could panic again and end the worker, for
                // whose batches the main thread would then wait forever.
                std::mem::forget(panic);
                "a value that is no text".to_owned()
            }
        },
    };
    torch_error!(
        Internal,
        "Caught panic in DataLoader worker thread {id}.\nOriginal panic: {message}"
    )
}

// The function `numpy_seed` is adapted from `numpy.random.SeedSequence`, by way of PyTorch:
// https://github.com/numpy/numpy/blob/main/numpy/random/bit_generator.pyx
//
// Copyright (c) 2015 Melissa E. O'Neill
// Copyright (c) 2019 NumPy Developers
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

/// The seed of NumPy in a worker (`_generate_state`), which has four numbers so that workers whose seeds
/// follow each other get numbers that have nothing to do with each other. It is the mixing of the
/// `SeedSequence` of NumPy.
pub fn numpy_seed(base_seed: u64, worker_id: u64) -> [u32; 4] {
    fn hash(value: u32, constant: &mut u32, factor: u32) -> u32 {
        let value = value ^ *constant;
        *constant = constant.wrapping_mul(factor);
        let value = value.wrapping_mul(*constant);
        value ^ (value >> 16)
    }
    fn mix(x: u32, y: u32) -> u32 {
        let result = 0xca01_f9dd_u32.wrapping_mul(x).wrapping_sub(0x4973_f715_u32.wrapping_mul(y));
        result ^ (result >> 16)
    }

    let mut constant = 0x43b0_d7e5;
    let mut hash_input = |value| hash(value, &mut constant, 0x931e_8875);
    let mut pool =
        [worker_id as u32, base_seed as u32, (base_seed >> 32) as u32, 0].map(&mut hash_input);
    for source in 0..pool.len() {
        for target in 0..pool.len() {
            if source != target {
                pool[target] = mix(pool[target], hash_input(pool[source]));
            }
        }
    }
    let mut constant = 0x8b51_f9dd;
    pool.map(|value| hash(value, &mut constant, 0x58f3_8ded))
}

#[cfg(test)]
mod tests {
    use super::numpy_seed;

    #[test]
    fn seeds_of_numpy_are_those_of_pytorch() {
        // `torch.utils.data._utils.worker._generate_state(base_seed, worker_id)`
        for (base_seed, worker_id, expected) in [
            (0, 0, [2968811710, 3677149159, 745650761, 2884920346]),
            (0, 1, [1835504127, 1731038949, 1320224556, 2330041505]),
            (1234567890123456789, 3, [3714970031, 1666893669, 960429497, 3195686626]),
            (9223372036854775807, 17, [3800880543, 317924268, 1915668647, 1232968305]),
        ] {
            assert_eq!(numpy_seed(base_seed, worker_id), expected, "{base_seed} {worker_id}");
        }
    }
}
