// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/data/_utils/worker.py (missing: worker processes, worker_init_fn, WorkerInfo::dataset, WorkerInfo::rng, the seed of NumPy, IterableDataset, persistent workers)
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
