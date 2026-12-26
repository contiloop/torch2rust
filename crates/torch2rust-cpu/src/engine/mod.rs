// SPDX-License-Identifier: BSD-3-Clause

//! What every CPU kernel builds on: which instructions the processor has, and the threads that
//! share the work.

pub mod capability;
pub mod fork;
mod once;
#[path = "Parallel.rs"]
pub mod parallel;
mod pool;

pub use capability::{CpuCapability, get_cpu_capability};
pub(crate) use parallel::default_threads;
pub use parallel::{
    divup, get_num_threads, get_thread_num, in_parallel_region, parallel_for,
    parallel_for_balanced, parallel_reduce, set_num_threads, try_set_num_threads,
};
