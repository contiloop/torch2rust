// SPDX-License-Identifier: BSD-3-Clause

//! Warning handlers and delivery at the outermost safe call boundary.

use crate::fork;
use parking_lot::Mutex;
use std::cell::RefCell;
use std::io::Write;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The two categories in c10.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarningCategory {
    UserWarning,
    DeprecationWarning,
}

/// A diagnostic without an internal source location.
#[derive(Debug)]
pub struct Warning {
    pub category: WarningCategory,
    pub message: String,
}

/// A callback shared by any number of calling threads.
pub type WarningHandler = Arc<dyn Fn(&Warning) + Send + Sync>;

static PROCESS: Mutex<Option<WarningHandler>> = Mutex::new(None);
static ALWAYS: AtomicBool = AtomicBool::new(false);

// Count guards because storage locks can be released in any order.
struct Queue {
    depth: usize,
    pending: Vec<Pending>,
}

thread_local! {
    static HANDLER: RefCell<Option<WarningHandler>> = const { RefCell::new(None) };
    static QUEUE: RefCell<Queue> = const { RefCell::new(Queue { depth: 0, pending: Vec::new() }) };
}

/// Replace the process handler and return its previous value. With `None`, stderr
/// receives the category, a colon, a space and the message on one line.
/// A concurrent call may still be using the previous handler.
pub fn set_warning_handler(handler: Option<WarningHandler>) -> Option<WarningHandler> {
    let _inside = fork::enter();
    // A Rust program can install a handler before its first tensor. Register
    // the fork hooks before another thread can inherit the locked mutex.
    crate::ensure_registered();
    std::mem::replace(&mut *PROCESS.lock(), handler)
}

/// Override the process handler on this thread. Returns the previous override.
/// Pass `None` to follow the process handler again.
pub fn set_thread_warning_handler(handler: Option<WarningHandler>) -> Option<WarningHandler> {
    HANDLER.replace(handler)
}

/// If enabled, report even once-only warnings on every call.
pub fn set_warn_always(enabled: bool) {
    ALWAYS.store(enabled, Ordering::Relaxed);
}

/// Whether once-only warnings are repeated.
pub fn is_warn_always_enabled() -> bool {
    ALWAYS.load(Ordering::Relaxed)
}

/// A retry or a worker must not consume a once-only warning.
pub struct Pending(Warning, Option<&'static AtomicBool>);

impl Pending {
    pub fn commit(self) -> Option<Warning> {
        if let Some(sent) = self.1
            && !is_warn_always_enabled()
            && sent.swap(true, Ordering::Relaxed)
        {
            return None;
        }
        Some(self.0)
    }

    pub fn submit(self) {
        let pending = QUEUE
            .try_with(|queue| {
                let mut queue = queue.borrow_mut();
                if queue.depth == 0 {
                    Some(self)
                } else {
                    queue.pending.push(self);
                    None
                }
            })
            .ok()
            .flatten();
        let Some(warning) = pending.and_then(Self::commit) else { return };
        let handler =
            HANDLER.try_with(|handler| handler.borrow().clone()).ok().flatten().or_else(|| {
                let _inside = fork::enter();
                crate::ensure_registered();
                PROCESS.lock().clone()
            });
        if let Some(handler) = handler {
            fork::outside(move || handler(&warning));
        } else {
            let _inside = fork::enter();
            let _ = writeln!(std::io::stderr(), "{:?}: {}", warning.category, warning.message);
        }
    }
}

pub fn warn(category: WarningCategory, message: String, once: Option<&'static AtomicBool>) {
    Pending(Warning { category, message }, once).submit();
}

/// Buffer until locks acquired after this guard have gone. A nested call only
/// remembers its starting position so that retrying it can undo its own warnings.
#[must_use]
pub struct Scope {
    start: usize,
    thread: PhantomData<*const ()>,
}

pub fn defer() -> Scope {
    let start = QUEUE
        .try_with(|queue| {
            let mut queue = queue.borrow_mut();
            queue.depth += 1;
            queue.pending.len()
        })
        .unwrap_or_default();
    Scope { start, thread: PhantomData }
}

impl Scope {
    pub(crate) fn retry(&self) {
        let _ = QUEUE.try_with(|queue| queue.borrow_mut().pending.truncate(self.start));
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let pending = QUEUE.try_with(|queue| {
            let mut queue = queue.borrow_mut();
            queue.depth -= 1;
            if queue.depth == 0 { std::mem::take(&mut queue.pending) } else { Vec::new() }
        });
        if let Ok(pending) = pending
            && !std::thread::panicking()
        {
            for warning in pending {
                warning.submit();
            }
        }
    }
}

/// Isolate a pool task or language binding, including reentrant calls from hooks.
pub fn collect<T>(run: impl FnOnce() -> T) -> (T, Vec<Pending>) {
    let scope = defer();
    let result = run();
    let pending = QUEUE
        .try_with(|queue| queue.borrow_mut().pending.split_off(scope.start))
        .unwrap_or_default();
    (result, pending)
}

/// Report a user warning. Use `torch_warn!(DeprecationWarning, "…")` for deprecations.
#[macro_export]
macro_rules! torch_warn {
    ($category:ident, $format:literal $(, $($args:tt)*)?) => {
        $crate::warnings::warn($crate::warnings::WarningCategory::$category, format!($format $(, $($args)*)?), None)
    };
    ($format:literal $(, $($args:tt)*)?) => {
        $crate::torch_warn!(UserWarning, $format $(, $($args)*)?)
    };
}

/// Report a user warning once per source site across all threads.
#[macro_export]
macro_rules! torch_warn_once {
    ($($args:tt)*) => {{
        static SENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        $crate::warnings::warn($crate::warnings::WarningCategory::UserWarning, format!($($args)*), Some(&SENT))
    }};
}
