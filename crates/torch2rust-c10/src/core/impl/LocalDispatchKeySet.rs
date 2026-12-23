// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/impl/LocalDispatchKeySet.h
//   ported  c10/core/impl/LocalDispatchKeySet.cpp

//! Keys that a thread adds to every dispatch or leaves out of it. Exclusion wins.

use crate::dispatch_key_set::{DEFAULT_EXCLUDED_SET, DEFAULT_INCLUDED_SET};
use crate::{DispatchKey, DispatchKeySet};
use std::cell::Cell;
use std::marker::PhantomData;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalDispatchKeySet {
    pub included: DispatchKeySet,
    pub excluded: DispatchKeySet,
}

thread_local! {
    static LOCAL: Cell<LocalDispatchKeySet> = const {
        Cell::new(LocalDispatchKeySet {
            included: DEFAULT_INCLUDED_SET,
            excluded: DEFAULT_EXCLUDED_SET,
        })
    };
}

#[inline]
pub fn tls_local_dispatch_key_set() -> LocalDispatchKeySet {
    LOCAL.get()
}

/// Replaces the state of the thread. Prefer [`ForceDispatchKeyGuard`], which restores it.
pub fn force_tls_local_dispatch_key_set(key_set: LocalDispatchKeySet) {
    LOCAL.set(key_set);
}

/// Defines a guard that restores one of the two sets when it is dropped. It cannot move to another
/// thread, whose state it would overwrite.
macro_rules! key_guard {
    ($(#[$doc:meta])* $name:ident, $field:ident) => {
        $(#[$doc])*
        #[must_use = "the change ends when the guard is dropped"]
        pub struct $name {
            saved: DispatchKeySet,
            not_send: PhantomData<*const ()>,
        }

        impl $name {
            pub fn new(keys: impl Into<DispatchKeySet>) -> $name {
                let mut local = LOCAL.get();
                let saved = local.$field;
                local.$field = saved | keys.into();
                LOCAL.set(local);
                $name { saved, not_send: PhantomData }
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                LOCAL.set(LocalDispatchKeySet { $field: self.saved, ..LOCAL.get() });
            }
        }
    };
}

key_guard! {
    /// Adds keys to every dispatch of this thread.
    IncludeDispatchKeyGuard, included
}

key_guard! {
    /// Leaves keys out of every dispatch of this thread.
    ExcludeDispatchKeyGuard, excluded
}

/// Replaces both sets.
#[must_use = "the change ends when the guard is dropped"]
pub struct ForceDispatchKeyGuard {
    saved: LocalDispatchKeySet,
    not_send: PhantomData<*const ()>,
}

impl ForceDispatchKeyGuard {
    pub fn new(key_set: LocalDispatchKeySet) -> ForceDispatchKeyGuard {
        ForceDispatchKeyGuard { saved: LOCAL.replace(key_set), not_send: PhantomData }
    }
}

impl Drop for ForceDispatchKeyGuard {
    fn drop(&mut self) {
        LOCAL.set(self.saved);
    }
}

pub fn tls_is_dispatch_key_excluded(key: DispatchKey) -> bool {
    LOCAL.get().excluded.has(key)
}

pub fn tls_is_dispatch_key_included(key: DispatchKey) -> bool {
    LOCAL.get().included.has(key)
}

pub fn tls_is_dispatch_keyset_excluded(keys: DispatchKeySet) -> bool {
    LOCAL.get().excluded.has_all(keys)
}

pub fn tls_is_dispatch_keyset_included(keys: DispatchKeySet) -> bool {
    LOCAL.get().included.has_all(keys)
}

fn with_key(set: DispatchKeySet, key: DispatchKey, desired: bool) -> DispatchKeySet {
    match (set.has(key), desired) {
        (false, true) => set.add(key),
        (true, false) => set.remove(key),
        _ => set,
    }
}

/// For callers such as Python that cannot hold a guard; the caller restores the state.
pub fn tls_set_dispatch_key_excluded(key: DispatchKey, desired: bool) {
    let mut local = LOCAL.get();
    local.excluded = with_key(local.excluded, key, desired);
    LOCAL.set(local);
}

/// For callers such as Python that cannot hold a guard; the caller restores the state.
pub fn tls_set_dispatch_key_included(key: DispatchKey, desired: bool) {
    let mut local = LOCAL.get();
    local.included = with_key(local.included, key, desired);
    LOCAL.set(local);
}
