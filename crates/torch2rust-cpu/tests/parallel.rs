// SPDX-License-Identifier: BSD-3-Clause

//! The thread pool behind `parallel_for` and `parallel_reduce`.

use std::collections::HashSet;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use torch2rust_c10::ErrorKind;
use torch2rust_cpu::engine::{
    get_num_threads, get_thread_num, in_parallel_region, parallel_for, parallel_for_balanced,
    parallel_reduce, set_num_threads,
};

/// The number of threads belongs to the process, so tests that depend on it take turns. The old
/// number comes back at the end.
struct Threads {
    old: usize,
    _turn: MutexGuard<'static, ()>,
}

impl Threads {
    fn set(count: usize) -> Threads {
        static TURN: Mutex<()> = Mutex::new(());
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        let old = get_num_threads();
        set_num_threads(count).unwrap();
        Threads { old, _turn: turn }
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        set_num_threads(self.old).unwrap();
    }
}

/// Fails the whole process when the test takes too long, because a hanging pool never returns.
struct Watchdog(std::sync::Arc<AtomicBool>);

impl Watchdog {
    fn new(limit: Duration) -> Watchdog {
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let seen = done.clone();
        std::thread::spawn(move || {
            let start = Instant::now();
            while !seen.load(Ordering::Relaxed) {
                if start.elapsed() > limit {
                    eprintln!("the pool hangs");
                    std::process::abort();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        Watchdog(done)
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn ranges_of(range: Range<usize>, grain_size: usize) -> Vec<Range<usize>> {
    let ranges = Mutex::new(Vec::new());
    parallel_for(range, grain_size, |part| ranges.lock().unwrap().push(part));
    let mut ranges = ranges.into_inner().unwrap();
    ranges.sort_by_key(|part| part.start);
    ranges
}

#[test]
fn every_index_runs_once() {
    let _watchdog = Watchdog::new(Duration::from_secs(120));
    for threads in [1, 2, 3, 8, 13] {
        let _threads = Threads::set(threads);
        for len in [0, 1, 2, 7, 8, 9, 100, 1000] {
            for grain_size in [0, 1, 3, 100, 5000] {
                let counts: Vec<AtomicU32> = (0..len + 5).map(|_| AtomicU32::new(0)).collect();
                parallel_for(5..len + 5, grain_size, |part| {
                    assert!(!part.is_empty());
                    part.for_each(|i| {
                        counts[i].fetch_add(1, Ordering::Relaxed);
                    });
                });
                for (i, count) in counts.iter().enumerate() {
                    assert_eq!(count.load(Ordering::Relaxed), u32::from(i >= 5));
                }
            }
        }
    }
}

#[test]
fn ranges_are_divided_as_in_the_original() {
    let _threads = Threads::set(4);
    assert_eq!(ranges_of(0..10, 1), [0..3, 3..6, 6..9, 9..10]);
    assert_eq!(ranges_of(0..10, 0), [0..3, 3..6, 6..9, 9..10]);
    // At most ceil(10 / 4) parts, each of ceil(10 / 3) elements.
    assert_eq!(ranges_of(0..10, 4), [0..4, 4..8, 8..10]);
    assert_eq!(ranges_of(0..10, 9), [0..5, 5..10]);
    assert_eq!(ranges_of(0..10, 10).as_slice(), std::slice::from_ref(&(0..10)));
    // Four parts of two elements leave nothing for a fourth thread.
    assert_eq!(ranges_of(0..5, 1), [0..2, 2..4, 4..5]);
}

#[test]
fn balanced_loops_run_every_index_once() {
    let _threads = Threads::set(4);
    for (len, grain_size) in [(0, 1), (1, 1), (7, 1), (100, 30), (1000, 1), (1000, 0), (4097, 64)] {
        let counts: Vec<AtomicU32> = (0..len).map(|_| AtomicU32::new(0)).collect();
        parallel_for_balanced(5..5 + len, grain_size, |range| {
            assert!(!range.is_empty() && in_parallel_region());
            range.for_each(|i| _ = counts[i - 5].fetch_add(1, Ordering::Relaxed));
        });
        assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1), "{len}");
    }
}

/// The others do the work of a thread that is held up.
#[test]
fn balanced_loops_do_not_wait_for_equal_parts() {
    let _threads = Threads::set(4);
    let of_the_slow_one = AtomicUsize::new(0);
    parallel_for_balanced(0..1600, 1, |range| {
        if range.start == 0 {
            std::thread::sleep(Duration::from_millis(100));
            of_the_slow_one.fetch_add(range.len(), Ordering::Relaxed);
        }
    });
    assert_eq!(of_the_slow_one.into_inner(), 100);
}

#[test]
fn uses_as_many_threads_as_allowed() {
    let _threads = Threads::set(4);
    assert!(four_threads_meet());
    let numbers = Mutex::new(HashSet::new());
    parallel_for(0..4, 1, |part| {
        assert!(in_parallel_region());
        assert_eq!(get_thread_num(), part.start);
        numbers.lock().unwrap().insert(get_thread_num());
    });
    assert_eq!(numbers.into_inner().unwrap(), HashSet::from([0, 1, 2, 3]));
    assert!(!in_parallel_region());
    assert_eq!(get_thread_num(), 0);
}

#[test]
fn nested_loops_run_inline() {
    let _threads = Threads::set(4);
    parallel_for(0..4, 1, |_| {
        let (thread, number) = (std::thread::current().id(), get_thread_num());
        let calls = AtomicUsize::new(0);
        parallel_for(0..1000, 1, |part| {
            assert_eq!(part, 0..1000);
            assert_eq!(std::thread::current().id(), thread);
            assert_eq!(get_thread_num(), 0);
            assert!(in_parallel_region());
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.into_inner(), 1);
        assert_eq!(get_thread_num(), number);
        assert!(in_parallel_region());
        let sum = parallel_reduce(0..100, 1, 0, |part, x| x + part.sum::<usize>(), |x, y| x + y);
        assert_eq!(sum, 4950);
    });
}

#[test]
fn a_loop_that_stays_on_one_thread_is_a_region_too() {
    parallel_for(0..1, 1, |_| assert!(in_parallel_region()));
    assert!(!in_parallel_region());
}

#[test]
fn reductions_combine_in_order() {
    for threads in [1, 2, 5, 8] {
        let _threads = Threads::set(threads);
        for len in [0, 1, 10, 4097] {
            let sum =
                parallel_reduce(0..len, 16, 0, |part, x| x + part.sum::<usize>(), |x, y| x + y);
            assert_eq!(sum, (0..len).sum());
        }
        // Not commutative: the whole range comes back only if neighbours meet in order.
        let joined = parallel_reduce(
            0..1000,
            1,
            (usize::MAX, 0),
            |part, _| (part.start, part.end),
            |x: (usize, usize), y| {
                if x.0 == usize::MAX {
                    y
                } else {
                    assert_eq!(x.1, y.0);
                    (x.0, y.1)
                }
            },
        );
        assert_eq!(joined, (0, 1000));
    }
}

#[test]
fn panics_reach_the_caller() {
    let _watchdog = Watchdog::new(Duration::from_secs(60));
    let _threads = Threads::set(4);
    for culprit in 0..4 {
        for _ in 0..20 {
            let finished = AtomicUsize::new(0);
            let result = catch_unwind(AssertUnwindSafe(|| {
                parallel_for(0..4, 1, |part| {
                    if part.start == culprit {
                        std::panic::resume_unwind(Box::new(culprit));
                    }
                    finished.fetch_add(1, Ordering::Relaxed);
                });
            }));
            assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), culprit);
            assert_eq!(finished.into_inner(), 3);
            assert!(!in_parallel_region());
            assert_eq!(get_thread_num(), 0);
        }
    }
    // Every thread fails, and the pool still works afterwards.
    let result = catch_unwind(AssertUnwindSafe(|| {
        parallel_for(0..4, 1, |_| std::panic::resume_unwind(Box::new("all")));
    }));
    assert_eq!(*result.unwrap_err().downcast::<&str>().unwrap(), "all");
    assert_eq!(ranges_of(0..4, 1).len(), 4);
}

#[test]
fn the_number_of_threads_can_change() {
    let _threads = Threads::set(2);
    assert_eq!(ranges_of(0..100, 1).len(), 2);
    for count in [7, 1, 12, 3] {
        set_num_threads(count).unwrap();
        assert_eq!(get_num_threads(), count);
        assert_eq!(ranges_of(0..1200, 1).len(), count);
    }
    let error = set_num_threads(0).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    assert_eq!(error.message(), "Expected positive number of threads");
    assert_eq!(get_num_threads(), 3);
}

/// More regions at once than the pool has slots, from threads that start and end, with sleeps
/// that send the workers to sleep in between.
#[test]
fn several_threads_open_regions_at_once() {
    let _watchdog = Watchdog::new(Duration::from_secs(120));
    let _threads = Threads::set(8);
    for round in 0..5 {
        std::thread::scope(|scope| {
            for user in 0..12usize {
                scope.spawn(move || {
                    for i in 0..400usize {
                        let expected: usize = (user..1000 + i).sum();
                        let sum = parallel_reduce(
                            user..1000 + i,
                            1,
                            0,
                            |part, x| x + part.sum::<usize>(),
                            |x, y| x + y,
                        );
                        assert_eq!(sum, expected);
                        if i % 97 == user {
                            std::thread::sleep(Duration::from_micros(400 * (round + 1)));
                        }
                    }
                });
            }
        });
    }
}

/// Regions of every length with pauses around the time after which workers go to sleep. A lost
/// wake-up or a miscounted task would hang here.
#[test]
fn stress_with_pauses() {
    let _watchdog = Watchdog::new(Duration::from_secs(120));
    let _threads = Threads::set(8);
    let mut state = 1u64;
    let mut random = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let start = Instant::now();
    let mut total = 0;
    while start.elapsed() < Duration::from_secs(5) {
        let len = random(64) as usize + 1;
        let work = random(300);
        let count = AtomicUsize::new(0);
        parallel_for(0..len, 1, |part| {
            for i in 0..work {
                std::hint::black_box(i);
            }
            count.fetch_add(part.len(), Ordering::Relaxed);
        });
        assert_eq!(count.into_inner(), len);
        total += 1;
        if random(20) == 0 {
            let pause = Duration::from_micros(150 + random(120));
            let start = Instant::now();
            while start.elapsed() < pause {
                std::hint::spin_loop();
            }
        }
    }
    assert!(total > 1000, "{total}");
}

/// The processor time of the process stands still once the workers sleep.
#[cfg(unix)]
#[test]
fn an_idle_pool_uses_no_processor_time() {
    fn processor_time() -> Duration {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` has room for the result, and all of its bit patterns are valid.
        let usage = unsafe {
            assert_eq!(libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()), 0);
            usage.assume_init()
        };
        [usage.ru_utime, usage.ru_stime]
            .iter()
            .map(|t| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000))
            .sum()
    }
    let _threads = Threads::set(8);
    // Other tests may run at the same time, so one quiet period out of many is enough.
    let quiet = (0..100).any(|_| {
        ranges_of(0..8, 1);
        std::thread::sleep(Duration::from_millis(5));
        let before = processor_time();
        std::thread::sleep(Duration::from_millis(100));
        processor_time() - before < Duration::from_millis(5)
    });
    assert!(quiet);
}

/// Runs a region of four tasks that all wait for each other, and returns whether they met.
fn four_threads_meet() -> bool {
    let running = AtomicUsize::new(0);
    let start = Instant::now();
    parallel_for(0..4, 1, |_| {
        running.fetch_add(1, Ordering::SeqCst);
        while running.load(Ordering::SeqCst) < 4 && start.elapsed() < Duration::from_secs(10) {
            std::hint::spin_loop();
        }
    });
    start.elapsed() < Duration::from_secs(10)
}

/// Runs a region whose caller has to sleep, because the other tasks take longer than it watches.
fn caller_sleeps() {
    parallel_for(0..4, 1, |part| {
        if part.start > 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
    });
}

/// A forked child has none of the workers. It must build a new pool with workers of its own, even
/// when the parent forks while its pool is busy, and while threads start and end, which holds locks
/// of the standard library. The forking thread has slept before, in the pool and by itself. What it
/// slept with may be invalid in the child, where it sleeps again.
#[cfg(unix)]
#[test]
fn a_forked_child_gets_its_own_pool() {
    let _threads = Threads::set(4);
    let stop = AtomicBool::new(false);
    /// Lets the other thread end also when an assertion fails.
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    std::thread::scope(|scope| {
        let _stop = StopOnDrop(&stop);
        scope.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                ranges_of(0..100, 1);
            }
        });
        for _ in 0..4 {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    std::thread::spawn(|| {}).join().unwrap();
                }
            });
        }
        for _ in 0..100 {
            ranges_of(0..100, 1);
            caller_sleeps();
            std::thread::park_timeout(Duration::from_micros(10));
            // SAFETY: the child calls only the pool, which is made for this, and leaves with
            // `_exit`, so it runs none of the parent's cleanup.
            let child = unsafe { libc::fork() };
            assert!(child >= 0);
            if child == 0 {
                // SAFETY: plain system calls. The alarm ends a child that hangs.
                unsafe { libc::alarm(20) };
                let mut is_right = !in_parallel_region() && four_threads_meet();
                caller_sleeps();
                for _ in 0..50 {
                    let sum = parallel_reduce(
                        0..100,
                        1,
                        0,
                        |part, x| x + part.sum::<usize>(),
                        |x, y| x + y,
                    );
                    is_right &= sum == 4950;
                }
                // SAFETY: ends the child without returning into the test.
                unsafe { libc::_exit(if is_right { 0 } else { 1 }) };
            }
            let mut status = 0;
            // SAFETY: `child` is a child of this process and `status` has room for the result.
            assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
            assert!(libc::WIFEXITED(status), "the child was killed: {status}");
            assert_eq!(libc::WEXITSTATUS(status), 0);
        }
    });
}
