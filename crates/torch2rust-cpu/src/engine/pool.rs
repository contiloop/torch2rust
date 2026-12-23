// SPDX-License-Identifier: BSD-3-Clause

//! The worker threads behind `parallel_for`.
//!
//! A region is a number of tasks and a function to call with each task's number. The caller puts
//! it into a slot, runs task 0 and then every task that nobody has taken yet, and waits for the
//! rest. So a region never waits for a worker that has not started, only for tasks that are
//! running, and it finishes even without any worker.
//!
//! Waking a sleeping thread takes 5 to 13 µs on an M4 Pro, longer than many regions last. So a
//! worker that runs out of work watches for more during [`SPIN_TIME`] and only then goes to sleep.
//! It waits with `wfe`, which stops the core until the watched cache line changes. A region that
//! finds all eight threads awake costs about 0.6 µs.
//!
//! Several threads may open regions at once. Each takes a slot of its own, and the workers serve
//! all slots. When every slot is taken, the caller runs its region alone.

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError, RwLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// How long an idle worker, or a caller whose last tasks still run, watches before it sleeps. It
/// covers the gaps between the operators of a training step and keeps the threads from using the
/// processor for longer than that once the work is over.
const SPIN_TIME: Duration = Duration::from_micros(200);

/// Regions that can be open at the same time.
const NUM_SLOTS: usize = 8;

/// The most tasks of one region, given by the width of the fields in [`Ticket`].
pub const MAX_TASKS: usize = (1 << Ticket::FIELD_BITS) - 1;

/// Keeps what different threads write on different cache lines, which have 128 bytes on Apple's
/// processors.
#[repr(align(128))]
struct Padded<T>(T);

/// The state of a slot in one number, so that a thread can take a task and check that the region
/// is still the one it looked at in a single step.
#[derive(Clone, Copy)]
struct Ticket(u64);

impl Ticket {
    const FIELD_BITS: u32 = 12;

    fn new(region: u64, next: usize, total: usize) -> Ticket {
        let (next, total) = (next as u64, total as u64);
        Ticket(region << (2 * Self::FIELD_BITS) | total << Self::FIELD_BITS | next)
    }

    /// The first task that nobody has taken.
    fn next(self) -> usize {
        self.0 as usize & MAX_TASKS
    }

    fn total(self) -> usize {
        (self.0 >> Self::FIELD_BITS) as usize & MAX_TASKS
    }

    /// Counts the regions of the slot. It has 40 bits and wraps.
    fn region(self) -> u64 {
        self.0 >> (2 * Self::FIELD_BITS)
    }
}

/// The function of a region, without its lifetime.
#[derive(Clone, Copy)]
struct Task(*const (dyn Fn(usize) + Sync));

struct Slot {
    is_taken: AtomicBool,
    ticket: AtomicU64,
    /// Written by the owner of the slot while no task can be taken, read by those who took one.
    task: UnsafeCell<Option<Task>>,
    /// The number of tasks that have not finished, and [`WAITING`] when the caller sleeps.
    pending: AtomicU32,
    caller: Mutex<Option<Thread>>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

const WAITING: u32 = 1 << 31;

// SAFETY: `task` is the only field that is not `Sync`. The owner of the slot writes it before it
// publishes a ticket with free tasks, and until all tasks have finished it does not write again.
// Others read it only after they took a task from that ticket and before they report it finished.
unsafe impl Sync for Slot {}

impl Slot {
    const fn new() -> Slot {
        Slot {
            is_taken: AtomicBool::new(false),
            ticket: AtomicU64::new(0),
            task: UnsafeCell::new(None),
            pending: AtomicU32::new(0),
            caller: Mutex::new(None),
            panic: Mutex::new(None),
        }
    }

    /// Takes a task, if one is left. Returns its number and how many are left after it.
    fn take_task(&self) -> Option<(usize, usize)> {
        let mut current = self.ticket.load(Ordering::Relaxed);
        loop {
            let ticket = Ticket(current);
            if ticket.next() >= ticket.total() {
                return None;
            }
            // `next` is the lowest field, so this advances it alone. If the region ended and
            // another one began in the meantime, the number of the region differs and it fails.
            match self.ticket.compare_exchange_weak(
                current,
                current + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some((ticket.next(), ticket.total() - ticket.next() - 1)),
                Err(changed) => current = changed,
            }
        }
    }

    /// Runs a task that the caller of this function took, and reports it finished.
    fn run_task(&self, index: usize) {
        // SAFETY: this thread took a task that has not finished, so the owner does not write, and
        // it wrote before it published the ticket.
        let task = unsafe { *self.task.get() }.expect("an open region has a function");
        // SAFETY: `Pool::run` keeps the function alive until every task has finished.
        let function = unsafe { &*task.0 };
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| function(index))) {
            let mut first = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
            first.get_or_insert(payload);
        }
        if self.pending.fetch_sub(1, Ordering::AcqRel) == WAITING | 1 {
            // The slot may belong to another region by now. Then its caller, or nobody, gets a
            // wake-up that it did not need, and `wait` looks again.
            let caller = self.caller.lock().unwrap_or_else(PoisonError::into_inner).clone();
            if let Some(caller) = caller {
                caller.unpark();
            }
        }
    }

    /// Waits until every task has finished.
    fn wait(&self) {
        if watch(&self.pending, |pending| pending == 0) {
            return;
        }
        *self.caller.lock().unwrap_or_else(PoisonError::into_inner) = Some(std::thread::current());
        self.pending.fetch_or(WAITING, Ordering::AcqRel);
        while self.pending.load(Ordering::Acquire) != WAITING {
            std::thread::park();
        }
    }
}

struct Worker {
    is_asleep: AtomicBool,
    thread: OnceLock<Thread>,
}

pub struct Pool {
    /// Changes with every region. Idle workers watch it.
    signal: Padded<AtomicU32>,
    /// How many workers sleep, so that a region that finds all awake looks at nothing else.
    num_asleep: Padded<AtomicUsize>,
    slots: [Padded<Slot>; NUM_SLOTS],
    /// Every worker that was started. Entries are only added.
    workers: RwLock<Vec<&'static Padded<Worker>>>,
    num_workers: AtomicUsize,
}

impl Pool {
    fn new() -> Pool {
        Pool {
            signal: Padded(AtomicU32::new(0)),
            num_asleep: Padded(AtomicUsize::new(0)),
            slots: [const { Padded(Slot::new()) }; NUM_SLOTS],
            workers: RwLock::new(Vec::new()),
            num_workers: AtomicUsize::new(0),
        }
    }

    /// The pool of this process. It is created on first use and stays until the process ends.
    pub fn get() -> &'static Pool {
        let pool = POOL.load(Ordering::Acquire);
        if pool.is_null() {
            return Pool::create();
        }
        // SAFETY: a pointer in `POOL` comes from `Box::into_raw` in `create`, and no pool is ever
        // freed.
        unsafe { &*pool }
    }

    #[cold]
    fn create() -> &'static Pool {
        // Before the pool is visible, so that no process forked later sees it. Two threads may
        // both get here; registering the handler twice does no harm.
        #[cfg(unix)]
        if !IS_FORK_HANDLED.load(Ordering::Acquire) {
            // SAFETY: the handler only stores to an atomic, which is allowed after a fork.
            unsafe { libc::pthread_atfork(None, None, Some(forget_pool)) };
            IS_FORK_HANDLED.store(true, Ordering::Release);
        }
        let created = Box::into_raw(Box::new(Pool::new()));
        let winner = POOL.compare_exchange(
            std::ptr::null_mut(),
            created,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        let pool = match winner {
            Ok(_) => created,
            Err(existing) => {
                // SAFETY: `created` comes from `Box::into_raw` above and nobody else has seen it.
                drop(unsafe { Box::from_raw(created) });
                existing
            }
        };
        // SAFETY: as in `get`.
        unsafe { &*pool }
    }

    /// Calls `function` with every number below `num_tasks`, on up to that many threads, and
    /// returns when all calls have returned. Number 0 runs on this thread. If a call panics, the
    /// panic continues here after the other threads have finished.
    pub fn run(&'static self, num_tasks: usize, function: &(dyn Fn(usize) + Sync)) {
        debug_assert!(num_tasks <= MAX_TASKS);
        let slot = self
            .slots
            .iter()
            .map(|slot| &slot.0)
            .filter(|_| num_tasks > 1)
            .find(|slot| !slot.is_taken.swap(true, Ordering::Acquire));
        let Some(slot) = slot else {
            return (0..num_tasks).for_each(function);
        };
        if self.num_workers.load(Ordering::Relaxed) < num_tasks - 1 {
            self.start_workers(num_tasks - 1);
        }

        // SAFETY: only the lifetime changes. The function is called by tasks of this region alone,
        // and `wait` below returns only when all of them have finished.
        let function = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(
                function,
            )
        };
        // SAFETY: this thread owns the slot, and no task of it can be taken: the last region of
        // the slot gave out all of its tasks before it ended.
        unsafe { *slot.task.get() = Some(Task(function)) };
        slot.pending.store(num_tasks as u32, Ordering::Relaxed);
        let region = Ticket(slot.ticket.load(Ordering::Relaxed)).region().wrapping_add(1);
        slot.ticket.store(Ticket::new(region, 1, num_tasks).0, Ordering::Release);
        self.signal.0.fetch_add(1, Ordering::SeqCst);
        self.wake_workers(num_tasks - 1);

        slot.run_task(0);
        while let Some((index, _)) = slot.take_task() {
            slot.run_task(index);
        }
        slot.wait();

        let panic = slot.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
        slot.is_taken.store(false, Ordering::Release);
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
    }

    /// Wakes a worker for each task that is left, but at most two. Each of them wakes more while
    /// tasks are left, so that no thread spends long on it.
    fn wake_workers(&self, num_left: usize) {
        if num_left == 0 || self.num_asleep.0.load(Ordering::SeqCst) == 0 {
            return;
        }
        let workers = self.workers.read().unwrap_or_else(PoisonError::into_inner);
        let asleep = workers.iter().filter(|worker| {
            worker.0.is_asleep.load(Ordering::Relaxed)
                && worker.0.is_asleep.swap(false, Ordering::AcqRel)
        });
        for worker in asleep.take(num_left.min(2)) {
            self.num_asleep.0.fetch_sub(1, Ordering::Relaxed);
            if let Some(thread) = worker.0.thread.get() {
                thread.unpark();
            }
        }
    }

    /// Starts workers until there are `count`, or as many as the system allows.
    #[cold]
    fn start_workers(&'static self, count: usize) {
        let mut workers = self.workers.write().unwrap_or_else(PoisonError::into_inner);
        while workers.len() < count {
            let worker: &'static Padded<Worker> = Box::leak(Box::new(Padded(Worker {
                is_asleep: AtomicBool::new(false),
                thread: OnceLock::new(),
            })));
            let started = std::thread::Builder::new()
                .name(format!("torch2rust-cpu-{}", workers.len() + 1))
                .spawn(move || self.work(&worker.0));
            // The callers run the tasks of the missing workers.
            let Ok(handle) = started else { break };
            let _ = worker.0.thread.set(handle.thread().clone());
            workers.push(worker);
            self.num_workers.store(workers.len(), Ordering::Relaxed);
        }
    }

    /// The life of a worker.
    fn work(&'static self, worker: &Worker) {
        prefer_performance_cores();
        loop {
            // Read before looking at the slots: a region that opens later changes it.
            let seen = self.signal.0.load(Ordering::SeqCst);
            for slot in &self.slots {
                while let Some((index, num_left)) = slot.0.take_task() {
                    self.wake_workers(num_left);
                    slot.0.run_task(index);
                }
            }
            if watch(&self.signal.0, |signal| signal != seen) {
                continue;
            }
            worker.is_asleep.store(true, Ordering::Relaxed);
            self.num_asleep.0.fetch_add(1, Ordering::SeqCst);
            // A caller changes `signal` and then reads `num_asleep`; this thread does it the other
            // way round. So one of the two sees what the other did, and no region is missed.
            while worker.is_asleep.load(Ordering::Acquire) {
                if self.signal.0.load(Ordering::SeqCst) == seen {
                    std::thread::park();
                } else if worker.is_asleep.swap(false, Ordering::AcqRel) {
                    self.num_asleep.0.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }
    }
}

static POOL: AtomicPtr<Pool> = AtomicPtr::new(std::ptr::null_mut());

#[cfg(unix)]
static IS_FORK_HANDLED: AtomicBool = AtomicBool::new(false);

/// A forked process has the memory of the pool but none of its threads, and other threads may have
/// held its locks. So it starts with a new one.
#[cfg(unix)]
extern "C" fn forget_pool() {
    POOL.store(std::ptr::null_mut(), Ordering::Release);
}

/// Waits until the value satisfies the condition or [`SPIN_TIME`] is over. Returns whether it did.
fn watch(value: &AtomicU32, is_done: impl Fn(u32) -> bool) -> bool {
    let mut current = value.load(Ordering::Acquire);
    if is_done(current) {
        return true;
    }
    let start = Instant::now();
    loop {
        for _ in 0..8 {
            current = wait_for_change(value, current);
            if is_done(current) {
                return true;
            }
        }
        if start.elapsed() >= SPIN_TIME {
            return false;
        }
    }
}

/// Rests until the value is no longer `current`, or for a moment, and returns the value.
#[cfg(target_arch = "aarch64")]
fn wait_for_change(value: &AtomicU32, current: u32) -> u32 {
    let found: u32;
    // SAFETY: `ldaxr` is an atomic load with acquire ordering from a valid address. It also makes
    // the core watch the cache line, and `wfe` rests until another core writes to the line. The
    // operating system wakes it every 1.2 µs in any case.
    unsafe {
        std::arch::asm!(
            "ldaxr {found:w}, [{address}]",
            "cmp {found:w}, {current:w}",
            "b.ne 2f",
            "wfe",
            "2:",
            found = out(reg) found,
            address = in(reg) value.as_ptr(),
            current = in(reg) current,
            options(nostack),
        );
    }
    if found == current { value.load(Ordering::Acquire) } else { found }
}

#[cfg(not(target_arch = "aarch64"))]
fn wait_for_change(value: &AtomicU32, current: u32) -> u32 {
    // Reading less often keeps the cache line with the thread that will write to it.
    for _ in 0..16 {
        std::hint::spin_loop();
    }
    let _ = current;
    value.load(Ordering::Acquire)
}

/// Asks for the class of threads that the scheduler places on performance cores first and does not
/// move to efficiency cores while one of the former is free.
#[cfg(target_os = "macos")]
fn prefer_performance_cores() {
    // SAFETY: the call changes only the scheduling of this thread. A failure leaves it as it was.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
}

#[cfg(not(target_os = "macos"))]
fn prefer_performance_cores() {}
