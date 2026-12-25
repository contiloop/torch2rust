// SPDX-License-Identifier: BSD-3-Clause

//! Registers what happens when the process makes a copy of itself. This is the only place that does, for
//! all crates. See [`torch2rust_c10::fork`] for the locks and [`super::pool`] for the threads.

use super::pool::forget_pool;
use std::sync::Once;
use torch2rust_c10::fork::{after, before};

/// Later calls do nothing.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: the functions live as long as the program. The one for the copy only stores to atomics,
        // which is allowed there.
        #[cfg(unix)]
        unsafe {
            libc::pthread_atfork(Some(before_fork), Some(after_in_parent), Some(after_in_copy))
        };
    });
}

extern "C" fn before_fork() {
    before();
}

extern "C" fn after_in_parent() {
    after(false);
}

extern "C" fn after_in_copy() {
    forget_pool();
    after(true);
}
