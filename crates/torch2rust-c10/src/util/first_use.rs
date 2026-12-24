// SPDX-License-Identifier: BSD-3-Clause

//! Registration at the first use.
//!
//! In the original, the constructors of static objects register the backends and autograd while the
//! program is loaded. Rust has no such constructors, and nobody should have to call a function first.
//! So the crate that knows all others notes its function here, and everything that looks for something
//! registered calls [`ensure_registered`] before it.

use std::sync::{Once, OnceLock};

static REGISTER: OnceLock<fn()> = OnceLock::new();

/// Notes the function that registers everything. It runs once, when something registered is needed for
/// the first time. Later calls change nothing.
///
/// This can be called before `main`, because it only stores the function.
pub fn register_on_first_use(register: fn()) {
    let _ = REGISTER.set(register);
}

/// Runs the function of [`register_on_first_use`] if that has not happened. Another thread that comes
/// meanwhile waits until everything is registered. Without a function, nothing happens.
pub fn ensure_registered() {
    static ONCE: Once = Once::new();
    if let Some(register) = REGISTER.get() {
        ONCE.call_once(register);
    }
}
