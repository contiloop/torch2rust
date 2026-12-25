// SPDX-License-Identifier: BSD-3-Clause

//! Copies of the process (`fork`).
//!
//! A copy has only the thread that made it, but the memory of all of them. A lock that another thread held
//! at that moment is never released in the copy. torch2rust has many locks: every storage and every tensor
//! has some, as have the allocators, the default generators and the queue of the GPU, and `parking_lot`
//! keeps a table with locks of its own. So instead of releasing them one by one, a copy is only made while
//! no other thread has any.
//!
//! The languages that call torch2rust from outside [`enter`] it for each call. [`before`] waits until no
//! other thread is inside and keeps new ones out until [`after`]. `torch2rust-cpu` lets the operating
//! system call these two around every `fork`, and replaces its threads in the copy.
//!
//! A program in Rust calls operators directly. One that computes in several threads and then uses
//! torch2rust in a copy of itself has to `enter` as well.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Keeps the counters of different threads on different cache lines.
#[repr(align(128))]
struct Counter(AtomicUsize);

const NUM_COUNTERS: usize = 16;

/// How many threads are inside. Each thread counts in one of them.
static INSIDE: [Counter; NUM_COUNTERS] = [const { Counter(AtomicUsize::new(0)) }; NUM_COUNTERS];

/// Whether a copy is being made, so that nobody may enter.
static IS_CLOSED: AtomicBool = AtomicBool::new(false);

static IS_COPY: AtomicBool = AtomicBool::new(false);

/// How long a copy waits for the others. A thread can compute for longer, and most copies only start
/// another program, for which none of this matters.
const PATIENCE: Duration = Duration::from_secs(10);

fn own_counter() -> &'static AtomicUsize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static OWN: usize = NEXT.fetch_add(1, Ordering::Relaxed) % NUM_COUNTERS;
    }
    &INSIDE[OWN.with(|own| *own)].0
}

thread_local! {
    static IS_INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Shows that this thread may hold locks of torch2rust, until it is dropped.
#[must_use = "the thread is inside as long as this exists"]
pub struct Inside {
    /// Whether the thread was inside before, so that this changes nothing.
    is_nested: bool,
}

/// Waits while a copy of the process is being made. A thread that is inside can enter again.
#[inline]
pub fn enter() -> Inside {
    let is_nested = IS_INSIDE.replace(true);
    if !is_nested {
        count_in();
    }
    Inside { is_nested }
}

#[inline]
fn count_in() {
    let counter = own_counter();
    // This thread counts itself and then looks whether it may enter, and `before` does it the other way
    // round. So one of the two sees what the other did.
    counter.fetch_add(1, Ordering::SeqCst);
    while IS_CLOSED.load(Ordering::SeqCst) {
        counter.fetch_sub(1, Ordering::SeqCst);
        while IS_CLOSED.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_micros(20));
        }
        counter.fetch_add(1, Ordering::SeqCst);
    }
}

impl Drop for Inside {
    #[inline]
    fn drop(&mut self) {
        if !self.is_nested {
            IS_INSIDE.set(false);
            own_counter().fetch_sub(1, Ordering::Release);
        }
    }
}

/// Runs a function of the program, such as a hook, which must hold no lock of torch2rust. Meanwhile this
/// thread is outside. Otherwise a copy would wait for the hook, and the hook perhaps for the thread that
/// makes the copy.
pub fn outside<R>(run: impl FnOnce() -> R) -> R {
    /// Goes back inside, also after a panic.
    struct Return;

    impl Drop for Return {
        fn drop(&mut self) {
            count_in();
            IS_INSIDE.set(true);
        }
    }

    if !IS_INSIDE.replace(false) {
        return run();
    }
    own_counter().fetch_sub(1, Ordering::Release);
    let _return = Return;
    run()
}

/// Closes the door and waits until all other threads are outside.
pub fn before() {
    IS_CLOSED.store(true, Ordering::SeqCst);
    let own = usize::from(IS_INSIDE.get());
    let start = Instant::now();
    let count = || INSIDE.iter().map(|counter| counter.0.load(Ordering::SeqCst)).sum::<usize>();
    while count() > own && start.elapsed() < PATIENCE {
        std::thread::sleep(Duration::from_micros(20));
    }
}

/// Opens the door again, in the process and in its copy.
pub fn after(is_copy: bool) {
    if is_copy {
        IS_COPY.store(true, Ordering::Relaxed);
        // The others do not exist here, also if one of them was still inside.
        for counter in &INSIDE {
            counter.0.store(0, Ordering::Relaxed);
        }
        if IS_INSIDE.get() {
            own_counter().store(1, Ordering::Relaxed);
        }
    }
    IS_CLOSED.store(false, Ordering::SeqCst);
}

/// Whether this process is a copy of another one that used torch2rust. The drivers of GPUs do not work in
/// a copy.
#[inline]
pub fn is_copy() -> bool {
    IS_COPY.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::mpsc::channel;

    /// The door is one for the whole process.
    static ALONE: Mutex<()> = Mutex::new(());

    #[test]
    fn a_copy_waits_for_the_others_but_not_for_their_hooks() {
        let _alone = ALONE.lock().unwrap();
        let (inside, wait_inside) = channel();
        let (leave, wait_leave) = channel::<()>();
        let is_done = &AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let _outer = enter();
                let _inner = enter();
                inside.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(50));
                is_done.store(true, Ordering::SeqCst);
                outside(|| {
                    inside.send(()).unwrap();
                    wait_leave.recv().unwrap();
                });
                assert!(!IS_CLOSED.load(Ordering::SeqCst), "nobody comes in through a closed door");
            });
            wait_inside.recv().unwrap();
            before();
            assert!(is_done.load(Ordering::SeqCst), "the other thread was inside");
            wait_inside.recv().unwrap();
            leave.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(50));
            after(false);
        });
        assert!(!is_copy());
        assert!(INSIDE.iter().all(|counter| counter.0.load(Ordering::SeqCst) == 0));
    }

    #[test]
    fn a_thread_that_is_inside_does_not_wait_for_itself() {
        let _alone = ALONE.lock().unwrap();
        let _inside = enter();
        let start = Instant::now();
        before();
        after(false);
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
