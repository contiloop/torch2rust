// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial  aten/src/ATen/Parallel.h (missing: init_num_threads, get_parallel_info, set_num_interop_threads, get_num_interop_threads, launch, intraop_launch)
//   ported   aten/src/ATen/Parallel-inl.h
//   partial  aten/src/ATen/ParallelCommon.cpp (missing: get_parallel_info)
//   replaced aten/src/ATen/ParallelNative.cpp
//   replaced aten/src/ATen/ParallelNative.h
//   replaced aten/src/ATen/ParallelOpenMP.cpp
//   replaced aten/src/ATen/ParallelOpenMP.h

//! Splitting a loop over the threads of the pool.
//!
//! The ranges are divided as in the OpenMP version of the original, which the wheels of PyTorch
//! use, so a reduction adds the same partial results in the same order. The number of threads
//! holds for the whole process and can change at any time.
//!
//! The functions passed in run on worker threads. Thread-local state such as the grad mode is not
//! copied there, so they should touch only plain memory.

use super::once::OnceNumber;
use super::pool::{MAX_TASKS, Pool};
use std::cell::Cell;
#[cfg(target_os = "linux")]
use std::collections::HashSet;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use torch2rust_c10::{Result, torch_check};

thread_local! {
    static IN_PARALLEL_REGION: Cell<bool> = const { Cell::new(false) };
    static THREAD_NUM: Cell<usize> = const { Cell::new(0) };
}

/// The number that the user set, or 0.
static NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

pub const fn divup(x: usize, y: usize) -> usize {
    x.div_ceil(y)
}

/// Sets how many threads a parallel region may use, the calling one included.
#[track_caller]
pub fn set_num_threads(num_threads: usize) {
    try_set_num_threads(num_threads).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`set_num_threads`], but returns the error: `Runtime` for 0.
pub fn try_set_num_threads(num_threads: usize) -> Result<()> {
    torch_check!(num_threads > 0, "Expected positive number of threads");
    NUM_THREADS.store(num_threads, Ordering::Relaxed);
    Ok(())
}

/// Fixed at startup so changing the worker pool does not change reduction order.
pub(crate) fn default_threads() -> usize {
    static DEFAULT: OnceNumber = OnceNumber::new();
    DEFAULT.get_or_init(intraop_default_num_threads)
}

/// The most threads that a parallel region uses.
pub fn get_num_threads() -> usize {
    match NUM_THREADS.load(Ordering::Relaxed) {
        0 => default_threads(),
        num_threads => num_threads,
    }
}

/// The number of this thread in the current parallel region, or 0 outside of one.
pub fn get_thread_num() -> usize {
    THREAD_NUM.get()
}

pub fn in_parallel_region() -> bool {
    IN_PARALLEL_REGION.get()
}

/// Marks this thread as part of a parallel region while it exists (`ThreadIdGuard` and
/// `ParallelGuard` in the original).
struct RegionGuard {
    was_in_region: bool,
    old_thread_num: usize,
}

impl RegionGuard {
    fn new(thread_num: usize) -> RegionGuard {
        RegionGuard {
            was_in_region: IN_PARALLEL_REGION.replace(true),
            old_thread_num: THREAD_NUM.replace(thread_num),
        }
    }
}

impl Drop for RegionGuard {
    fn drop(&mut self) {
        IN_PARALLEL_REGION.set(self.was_in_region);
        THREAD_NUM.set(self.old_thread_num);
    }
}

/// How many threads a region opened here could use: one inside another region.
pub(crate) fn available_threads() -> usize {
    if in_parallel_region() { 1 } else { get_num_threads().min(MAX_TASKS) }
}

/// Calls `f` with every number below `num_tasks`, each on a thread of its own as far as threads
/// are free. `num_tasks` is at most [`available_threads`].
pub(crate) fn run_tasks(num_tasks: usize, f: impl Fn(usize) + Sync) {
    let warnings = std::sync::Mutex::new(Vec::new());
    let task = |index: usize| {
        let _region = RegionGuard::new(index);
        let (_, pending) = torch2rust_c10::warnings::collect(|| f(index));
        if !pending.is_empty() {
            warnings.lock().unwrap().extend(pending);
        }
    };
    if num_tasks <= 1 {
        (0..num_tasks).for_each(task);
    } else {
        Pool::get().run(num_tasks, &task);
    }
    for warning in warnings.into_inner().unwrap() {
        warning.submit();
    }
}

/// Into how many ranges `len` elements are divided, and the length of all but the last.
fn calc_num_tasks_and_chunk_size(len: usize, grain_size: usize) -> (usize, usize) {
    let threads = available_threads();
    if len <= grain_size.max(1) || threads == 1 {
        return (1, len);
    }
    let num_tasks = if grain_size > 0 { threads.min(divup(len, grain_size)) } else { threads };
    let chunk_size = divup(len, num_tasks);
    (divup(len, chunk_size), chunk_size)
}

/// Divides `range` over the threads and calls `f` with each part. `grain_size` is the length that
/// is worth a thread: a range that is not longer stays on this one. Inside another parallel region
/// `f` gets the whole range. If `f` panics, the panic continues here.
pub fn parallel_for(range: Range<usize>, grain_size: usize, f: impl Fn(Range<usize>) + Sync) {
    if range.is_empty() {
        return;
    }
    let (num_tasks, chunk_size) = calc_num_tasks_and_chunk_size(range.len(), grain_size);
    run_tasks(num_tasks, |index| {
        let begin = range.start + index * chunk_size;
        f(begin..range.end.min(begin + chunk_size));
    });
}

/// Like [`parallel_for`], for calls whose result does not depend on how the range is divided.
///
/// In a long range, each thread has several parts next to each other, and takes over parts of the
/// others when it is done with its own. With one part each, everybody waits for a thread that lost its
/// core to another program for a while. Starting with the own parts finds memory again in the cache
/// that the loop before left there.
pub fn parallel_for_balanced(
    range: Range<usize>,
    grain_size: usize,
    f: impl Fn(Range<usize>) + Sync,
) {
    const PARTS_PER_THREAD: usize = 4;
    if range.is_empty() {
        return;
    }
    let (num_tasks, _) = calc_num_tasks_and_chunk_size(range.len(), grain_size);
    let part = range.len().div_ceil(num_tasks * PARTS_PER_THREAD).max(grain_size);
    if num_tasks == 1 || range.len().div_ceil(part) <= num_tasks {
        return parallel_for(range, grain_size, f);
    }
    let parts = range.len().div_ceil(part);
    let parts_per_thread = parts.div_ceil(num_tasks);
    // How many parts of each thread somebody has taken.
    let taken: Vec<AtomicUsize> = (0..num_tasks).map(|_| AtomicUsize::new(0)).collect();
    run_tasks(num_tasks, |own| {
        for thread in (own..num_tasks).chain(0..own) {
            let parts = thread * parts_per_thread..parts.min((thread + 1) * parts_per_thread);
            while taken[thread].load(Ordering::Relaxed) < parts.len() {
                let index = taken[thread].fetch_add(1, Ordering::Relaxed);
                if index < parts.len() {
                    let begin = range.start + (parts.start + index) * part;
                    f(begin..range.end.min(begin + part));
                }
            }
        }
    });
}

/// Divides `range` as [`parallel_for`] does, calls `f` with each part and `ident`, and combines
/// the results with `sf` in the order of the parts. `sf(ident, x)` must be `x`.
pub fn parallel_reduce<T: Copy + Send + Sync>(
    range: Range<usize>,
    grain_size: usize,
    ident: T,
    f: impl Fn(Range<usize>, T) -> T + Sync,
    sf: impl Fn(T, T) -> T,
) -> T {
    if range.is_empty() {
        return ident;
    }
    let (num_tasks, chunk_size) = calc_num_tasks_and_chunk_size(range.len(), grain_size);
    let results: Vec<OnceLock<T>> = (0..num_tasks).map(|_| OnceLock::new()).collect();
    run_tasks(num_tasks, |index| {
        let begin = range.start + index * chunk_size;
        let _ = results[index].set(f(begin..range.end.min(begin + chunk_size), ident));
    });
    let partial = results.iter().map(|result| *result.get().expect("every task has run"));
    if num_tasks == 1 {
        return partial.last().unwrap_or(ident);
    }
    partial.fold(ident, sf)
}

/// The value of a variable that sets the number of threads. A bad one is reported and ignored.
fn get_env_num_threads(name: &str) -> Option<usize> {
    let value = std::env::var_os(name)?;
    let parsed = value.to_str().and_then(|value| value.trim().parse().ok()).filter(|n| *n > 0);
    if parsed.is_none() {
        eprintln!("warning: Invalid {name} variable value, {}", value.display());
    }
    parsed
}

/// `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, or the number of performance cores, as in PyTorch.
///
/// It leaves the efficiency cores of Apple's processors out, because the parts of a loop have equal
/// lengths and the slowest core would hold up all others. Where a core runs two threads, they share its
/// arithmetic units, and one keeps them busy. On an EPYC 9V45 and a Xeon 6975P with two cores, products of
/// matrices were no faster with four threads than with two.
pub fn intraop_default_num_threads() -> usize {
    get_env_num_threads("MKL_NUM_THREADS")
        .or_else(|| get_env_num_threads("OMP_NUM_THREADS"))
        .or_else(num_performance_cores)
        .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
        .unwrap_or(1)
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn num_performance_cores() -> Option<usize> {
    let cores = sysctl_i32(c"hw.perflevel0.physicalcpu")?;
    usize::try_from(cores).ok().filter(|cores| *cores > 1)
}

/// The cores on which this process may run, as far as its share of the time allows.
#[cfg(target_os = "linux")]
fn num_performance_cores() -> Option<usize> {
    let mut allowed = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
    // SAFETY: the system writes at most as many bytes as the set has, for which zeros are valid.
    let allowed = unsafe {
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), allowed.as_mut_ptr()) != 0 {
            return None;
        }
        allowed.assume_init()
    };
    // SAFETY: the number is below that of the bits in the set.
    let is_allowed = |cpu: &usize| unsafe { libc::CPU_ISSET(*cpu, &allowed) };
    // Threads of one core have the same list.
    let siblings = |cpu: usize| {
        let folder = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        std::fs::read_to_string(format!("{folder}/thread_siblings_list")).ok()
    };
    let cores: Option<HashSet<String>> =
        (0..libc::CPU_SETSIZE as usize).filter(is_allowed).map(siblings).collect();
    let share = std::thread::available_parallelism().map_or(usize::MAX, usize::from);
    cores.map(|cores| cores.len().min(share)).filter(|cores| *cores > 0)
}

#[cfg(not(any(all(target_arch = "aarch64", target_os = "macos"), target_os = "linux")))]
fn num_performance_cores() -> Option<usize> {
    None
}

/// A number that the system knows about the machine.
#[cfg(target_os = "macos")]
pub(super) fn sysctl_i32(name: &std::ffi::CStr) -> Option<i32> {
    let mut value = 0i32;
    let mut size = size_of::<i32>();
    // SAFETY: `name` ends with a zero byte, `value` has room for `size` bytes, and the system
    // writes at most that many.
    let status = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && size == size_of::<i32>()).then_some(value)
}
