// SPDX-License-Identifier: BSD-3-Clause

//! The worker threads behind `parallel_for`.
//!
//! A region is a number of tasks and a function to call with each task's number. The caller puts
//! it into a slot and runs task 0, and worker `i` runs task `i`. Whoever has finished takes the
//! tasks that nobody has started. So a region never waits for a worker that is late, only for
//! tasks that are running, and it finishes even without any worker.
//!
//! Waking a sleeping thread takes 5 to 13 µs on an M4 Pro, longer than many regions last. So an
//! idle worker watches for the next region during [`SPIN_TIME`] and only then goes to sleep. It
//! waits with `wfe`, which stops the core until the watched cache line changes.
//!
//! What a region costs is mostly cache lines that move between cores, about 0.1 µs each. A worker
//! finds everything about a region in one line, the [`Board`]. Each task has a line of its own
//! that says who works on it, so the threads do not compete for a common counter.
//!
//! Several threads may open regions at once. Each takes a slot of its own, and the workers serve
//! all slots. When every slot is taken, the caller runs its region alone.
//!
//! A forked child builds a new pool. For that to work, nothing here may depend on what a thread
//! did before the fork. `std::thread::park` does on macOS: it waits with a semaphore that belongs to
//! the thread and is invalid in the child, where using it ends the process. The contended paths of
//! `RwLock` and `OnceLock` use it too. So threads sleep only with a [`Bell`] and at a `Mutex`, which
//! are part of the pool.

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How long an idle worker, or a caller whose last tasks still run, watches before it sleeps. It
/// covers the gaps between the operators of a training step, and once the work is over the threads
/// use the processor for no longer than that.
const SPIN_TIME: Duration = Duration::from_micros(200);

/// Regions that can be open at the same time, as many as fit on the [`Board`].
const NUM_SLOTS: usize = 4;

/// The most tasks of one region.
pub const MAX_TASKS: usize = 256;

/// Keeps what different threads write on different cache lines, which have 128 bytes on Apple's
/// processors.
#[repr(align(128))]
struct Padded<T>(T);

/// Where a thread sleeps until another one changes something and rings.
struct Bell {
    mutex: Mutex<()>,
    condvar: Condvar,
}

impl Bell {
    const fn new() -> Bell {
        Bell { mutex: Mutex::new(()), condvar: Condvar::new() }
    }

    /// Sleeps until the condition holds. It is checked at first and after each ring.
    fn sleep_until(&self, is_done: impl Fn() -> bool) {
        let guard = self.mutex.lock().unwrap_or_else(PoisonError::into_inner);
        let is_waiting = |_: &mut ()| !is_done();
        drop(self.condvar.wait_while(guard, is_waiting).unwrap_or_else(PoisonError::into_inner));
    }

    /// Wakes the sleeper after a change that may fulfill its condition.
    fn ring(&self) {
        // Between checking the condition and falling asleep, the sleeper holds the lock. So after
        // this it has either seen the change or hears the bell.
        drop(self.mutex.lock().unwrap_or_else(PoisonError::into_inner));
        self.condvar.notify_all();
    }
}

/// The function of a region, without its lifetime.
#[derive(Clone, Copy)]
struct Function(*const (dyn Fn(usize) + Sync));

/// A region of a slot: how many tasks it has and which one in the history of the slot it is.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Region(u64);

impl Region {
    /// Enough for `MAX_TASKS`. The other 48 bits count regions, one per microsecond for 8 years.
    const TOTAL_BITS: u32 = 16;

    fn after(self, num_tasks: usize) -> Region {
        Region(((self.0 >> Self::TOTAL_BITS) + 1) << Self::TOTAL_BITS | num_tasks as u64)
    }

    fn num_tasks(self) -> usize {
        self.0 as usize & ((1 << Self::TOTAL_BITS) - 1)
    }

    /// The state of a task of this region that somebody works on. The state of a task that waits
    /// is lower, because an earlier region left it.
    fn started(self) -> u64 {
        self.0 >> Self::TOTAL_BITS << 1
    }

    fn finished(self) -> u64 {
        self.started() + 1
    }
}

/// What the workers watch, all on one cache line.
#[repr(C, align(128))]
struct Board {
    /// The newest region of each slot, open or not.
    regions: [AtomicU64; NUM_SLOTS],
    /// Written by the owner of the slot while none of its tasks runs or waits, read by those who
    /// started a task.
    functions: [UnsafeCell<Option<Function>>; NUM_SLOTS],
}

const _: () = assert!(size_of::<Board>() == 128);

// SAFETY: `functions` is the only field that is not `Sync`. The owner of a slot writes its function
// before it publishes the region, and does not write again until every task has finished. Others
// read it only between starting a task of that region and reporting it finished.
unsafe impl Sync for Board {}

struct Slot {
    is_taken: AtomicBool,
    /// `Region::started` or `Region::finished` of the last region that used the task.
    tasks: [Padded<AtomicU64>; MAX_TASKS],
    is_caller_asleep: AtomicBool,
    caller: Bell,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            is_taken: AtomicBool::new(false),
            tasks: [const { Padded(AtomicU64::new(0)) }; MAX_TASKS],
            is_caller_asleep: AtomicBool::new(false),
            caller: Bell::new(),
            panic: Mutex::new(None),
        }
    }

    /// Makes this thread the one that runs the task, unless another one is or the region is over.
    fn start_task(&self, region: Region, index: usize) -> bool {
        let task = &self.tasks[index].0;
        let state = task.load(Ordering::Relaxed);
        // The states of a task only grow, so one that waits for an older region cannot be mistaken
        // for one of this region: by the time a region is over, all its tasks have been started.
        state < region.started()
            && task
                .compare_exchange(state, region.started(), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
    }

    /// Waits until every task has finished.
    fn wait(&self, region: Region) {
        let tasks = &self.tasks[..region.num_tasks()];
        let unfinished = |ordering| {
            // Looks at every task instead of stopping at the first, so that the processor fetches
            // all the cache lines at once.
            let mut unfinished = None;
            for task in tasks {
                if task.0.load(ordering) != region.finished() {
                    unfinished = Some(&task.0);
                }
            }
            unfinished
        };
        let start = Instant::now();
        while let Some(task) = unfinished(Ordering::Relaxed) {
            if watch(task, start, || task.load(Ordering::Relaxed) == region.finished()) {
                continue;
            }
            // This thread sets the flag and then reads the tasks; one that finishes a task does it
            // the other way round. So one of the two sees what the other did.
            self.is_caller_asleep.store(true, Ordering::SeqCst);
            self.caller.sleep_until(|| unfinished(Ordering::SeqCst).is_none());
            self.is_caller_asleep.store(false, Ordering::Relaxed);
            break;
        }
        // What the tasks wrote is visible after this.
        fence(Ordering::Acquire);
    }
}

struct Worker {
    is_asleep: AtomicBool,
    bell: Bell,
}

/// What a new worker needs to know.
struct Start {
    pool: &'static Pool,
    number: usize,
    worker: &'static Worker,
}

/// Starts a worker. Returns false if the system refuses.
///
/// This calls the system directly, because the threads of the standard library take a global lock
/// when they start and end. If another thread holds that lock while the process forks, no such thread
/// ever gets going in the child.
#[cfg(unix)]
fn start_thread(start: Start) -> bool {
    /// As much as the standard library gives its threads. The default of macOS is 512 KiB.
    const STACK_BYTES: usize = 2 << 20;

    extern "C" fn run(start: *mut libc::c_void) -> *mut libc::c_void {
        // SAFETY: `start_thread` passes a box that it gave up, once.
        let start = unsafe { Box::from_raw(start.cast::<Start>()) };
        start.pool.work(start.number, start.worker);
        std::ptr::null_mut()
    }

    let argument = Box::into_raw(Box::new(start));
    let mut attributes = std::mem::MaybeUninit::<libc::pthread_attr_t>::uninit();
    let mut thread = std::mem::MaybeUninit::<libc::pthread_t>::uninit();
    // SAFETY: the attributes are initialized before their use and destroyed after it, and `run`
    // takes the argument that is passed. If no thread starts, the box is still ours.
    unsafe {
        if libc::pthread_attr_init(attributes.as_mut_ptr()) != 0 {
            drop(Box::from_raw(argument));
            return false;
        }
        let attributes = attributes.as_mut_ptr();
        libc::pthread_attr_setstacksize(attributes, STACK_BYTES);
        libc::pthread_attr_setdetachstate(attributes, libc::PTHREAD_CREATE_DETACHED);
        let status = libc::pthread_create(thread.as_mut_ptr(), attributes, run, argument.cast());
        libc::pthread_attr_destroy(attributes);
        if status != 0 {
            drop(Box::from_raw(argument));
        }
        status == 0
    }
}

#[cfg(not(unix))]
fn start_thread(start: Start) -> bool {
    std::thread::Builder::new().spawn(move || start.pool.work(start.number, start.worker)).is_ok()
}

pub struct Pool {
    board: Board,
    /// How many workers sleep, so that a region that finds all awake looks at nothing else.
    num_asleep: Padded<AtomicUsize>,
    slots: [Slot; NUM_SLOTS],
    /// Every worker that was started, the first one with the number 1. Entries are only added.
    workers: Mutex<Vec<&'static Padded<Worker>>>,
    num_workers: AtomicUsize,
}

impl Pool {
    const fn new() -> Pool {
        Pool {
            board: Board {
                regions: [const { AtomicU64::new(0) }; NUM_SLOTS],
                functions: [const { UnsafeCell::new(None) }; NUM_SLOTS],
            },
            num_asleep: Padded(AtomicUsize::new(0)),
            slots: [const { Slot::new() }; NUM_SLOTS],
            workers: Mutex::new(Vec::new()),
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
        let free = (0..NUM_SLOTS)
            .filter(|_| num_tasks > 1)
            .find(|&i| !self.slots[i].is_taken.swap(true, Ordering::Acquire));
        let Some(slot) = free else {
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
        // SAFETY: this thread owns the slot, and the last region of the slot is over, so no thread
        // has started a task of it that has not finished, and none can start one any more.
        unsafe { *self.board.functions[slot].get() = Some(Function(function)) };
        let newest = &self.board.regions[slot];
        let region = Region(newest.load(Ordering::Relaxed)).after(num_tasks);
        newest.store(region.0, Ordering::Release);
        self.wake_workers(num_tasks - 1);

        for index in 0..num_tasks {
            self.try_task(slot, region, index);
        }
        let slot = &self.slots[slot];
        slot.wait(region);

        let panic = slot.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
        slot.is_taken.store(false, Ordering::Release);
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
    }

    /// Runs a task unless another thread has started it.
    fn try_task(&self, slot: usize, region: Region, index: usize) {
        let function = self.board.functions[slot].get();
        let slot = &self.slots[slot];
        if !slot.start_task(region, index) {
            return;
        }
        // SAFETY: this thread started a task of the region that has not finished, so the owner does
        // not write, and it wrote before it published the region.
        let function = unsafe { *function }.expect("an open region has a function");
        // SAFETY: `run` keeps the function alive until every task has finished.
        let function = unsafe { &*function.0 };
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| function(index))) {
            let mut first = slot.panic.lock().unwrap_or_else(PoisonError::into_inner);
            first.get_or_insert(payload);
        }
        slot.tasks[index].0.store(region.finished(), Ordering::SeqCst);
        if slot.is_caller_asleep.load(Ordering::SeqCst) {
            // The slot may belong to another region by now. Then its caller looks at its tasks once
            // more than it had to.
            slot.caller.ring();
        }
    }

    /// Wakes up to two of the first `count` workers. Each of them wakes more, so that no thread
    /// spends long on it.
    fn wake_workers(&self, count: usize) {
        // A worker that falls asleep at this moment may be missed. The region then does without it,
        // and the next one wakes it. A stronger ordering would let every region wait until the new
        // region has reached the memory.
        if self.num_asleep.0.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut woken = [None; 2];
        {
            let workers = self.workers.lock().unwrap_or_else(PoisonError::into_inner);
            let asleep = workers.iter().take(count).filter(|worker| {
                worker.0.is_asleep.load(Ordering::Relaxed)
                    && worker.0.is_asleep.swap(false, Ordering::AcqRel)
            });
            for (place, worker) in woken.iter_mut().zip(asleep) {
                *place = Some(*worker);
            }
        }
        // After the lock is free, because the workers that wake up need it next.
        for worker in woken.into_iter().flatten() {
            self.num_asleep.0.fetch_sub(1, Ordering::Relaxed);
            worker.0.bell.ring();
        }
    }

    /// Starts workers until there are `count`, or as many as the system allows.
    #[cold]
    fn start_workers(&'static self, count: usize) {
        let mut workers = self.workers.lock().unwrap_or_else(PoisonError::into_inner);
        while workers.len() < count {
            let worker: *mut Padded<Worker> = Box::into_raw(Box::new(Padded(Worker {
                is_asleep: AtomicBool::new(false),
                bell: Bell::new(),
            })));
            // SAFETY: the pointer comes from a box, which is freed only if no thread got it.
            let shared: &'static Padded<Worker> = unsafe { &*worker };
            // The other threads run the tasks of the missing workers.
            if !start_thread(Start { pool: self, number: workers.len() + 1, worker: &shared.0 }) {
                // SAFETY: no thread has started, so `shared` was the only use, and it is over.
                drop(unsafe { Box::from_raw(worker) });
                break;
            }
            workers.push(shared);
            self.num_workers.store(workers.len(), Ordering::Relaxed);
        }
    }

    /// The life of a worker.
    fn work(&self, number: usize, worker: &Worker) {
        prefer_performance_cores();
        let mut last = [Region(0); NUM_SLOTS];
        loop {
            for (slot, last) in last.iter_mut().enumerate() {
                let region = Region(self.board.regions[slot].load(Ordering::Acquire));
                if region == *last {
                    continue;
                }
                *last = region;
                if number >= region.num_tasks() {
                    continue;
                }
                self.wake_workers(region.num_tasks() - 1);
                for index in (number..region.num_tasks()).chain(1..number) {
                    self.try_task(slot, region, index);
                }
            }
            let has_changed = || {
                last.iter().zip(&self.board.regions).any(|(l, r)| l.0 != r.load(Ordering::Relaxed))
            };
            if watch(&self.board.regions[0], Instant::now(), has_changed) {
                continue;
            }
            worker.is_asleep.store(true, Ordering::Relaxed);
            self.num_asleep.0.fetch_add(1, Ordering::SeqCst);
            worker.bell.sleep_until(|| !worker.is_asleep.load(Ordering::Acquire) || has_changed());
            if worker.is_asleep.swap(false, Ordering::AcqRel) {
                self.num_asleep.0.fetch_sub(1, Ordering::Relaxed);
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

/// Waits until `is_done`, which looks at `value` or its neighbours on the cache line, or until
/// [`SPIN_TIME`] has passed since `start`. Returns the last answer of `is_done`.
fn watch(value: &AtomicU64, start: Instant, is_done: impl Fn() -> bool) -> bool {
    loop {
        for _ in 0..8 {
            if rest_unless(value, &is_done) {
                return true;
            }
        }
        if start.elapsed() >= SPIN_TIME {
            return is_done();
        }
    }
}

/// Returns true if `is_done`. Otherwise rests until another core writes to the cache line of
/// `value`, or for a moment.
#[cfg(target_arch = "aarch64")]
fn rest_unless(value: &AtomicU64, is_done: impl Fn() -> bool) -> bool {
    // SAFETY: `ldxr` is an atomic load from a valid address. It makes the core watch the cache
    // line, so a write after it is not missed.
    unsafe {
        std::arch::asm!(
            "ldxr {found}, [{address}]",
            found = out(reg) _,
            address = in(reg) value.as_ptr(),
            options(nostack, preserves_flags),
        );
    }
    if is_done() {
        return true;
    }
    // SAFETY: `wfe` rests until the watched line changes, or returns at once if it has. The
    // operating system wakes it every 1.2 µs in any case.
    unsafe { std::arch::asm!("wfe", options(nostack, preserves_flags)) };
    false
}

#[cfg(not(target_arch = "aarch64"))]
fn rest_unless(_value: &AtomicU64, is_done: impl Fn() -> bool) -> bool {
    if is_done() {
        return true;
    }
    // Reading less often keeps the cache line with the thread that will write to it, but a region begins
    // and ends later. With 5 µs of work for each of two threads, a region took 0.40 µs longer than that on
    // an EPYC 9V74 with one of these pauses, 0.44 with two, 0.86 with 16 and 1.38 with 32. On a Xeon 6975P it
    // was 0.57, 0.57, 0.68 and 0.79.
    for _ in 0..2 {
        std::hint::spin_loop();
    }
    false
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
