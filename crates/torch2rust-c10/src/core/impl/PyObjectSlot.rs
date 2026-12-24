// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/impl/PyObjectSlot.h
//   replaced c10/core/impl/PyInterpreter.h
//   replaced c10/core/impl/PyInterpreter.cpp
//   replaced c10/core/impl/PyInterpreterHooks.h
//   replaced c10/core/impl/PyInterpreterHooks.cpp
//   replaced c10/core/impl/HermeticPyObjectTLS.h
//   replaced c10/core/impl/HermeticPyObjectTLS.cpp

//! The place where a binding for another language notes which of its objects stands for a tensor.
//!
//! In Python a tensor has one object, whatever way it takes through Rust: `x.grad is x.grad`. In the
//! original, the count of references keeps the object alive as long as the tensor. That needs the lock of
//! the interpreter whenever a reference is copied, also while another lock is held. Here the tensor does
//! not own the object. When the object goes before the tensor, the binding leaves in the slot what it
//! needs to make another one that nobody can tell from it.

use std::any::Any;
use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};
use std::sync::atomic::{AtomicPtr, Ordering};

/// What a binding keeps for a tensor without an object. It can be dropped on any thread, also while
/// other locks are held, so dropping it must not wait for anything.
pub type KeptState = Box<dyn Any + Send + Sync>;

/// Marks an address as that of a [`KeptState`]. Objects have even addresses.
const KEPT: usize = 1;

/// Either nothing, an object of the binding, or a [`KeptState`]. That is one word, because every tensor
/// has a slot.
///
/// This crate gives the pointer to the object no meaning and never follows it. The binding has to make
/// sure that the object exists, by a lock of its own under which it reads and changes the slot.
#[derive(Default)]
pub struct PyObjectSlot(AtomicPtr<c_void>);

impl PyObjectSlot {
    /// The object that stands for the tensor now.
    #[inline]
    pub fn load_pyobj(&self) -> Option<NonNull<c_void>> {
        let pointer = self.0.load(Ordering::Acquire);
        if pointer.addr() & KEPT == 0 { NonNull::new(pointer) } else { None }
    }

    /// Notes the object, and returns what was kept until now. The address must be even.
    #[inline]
    pub fn store_pyobj(&self, object: NonNull<c_void>) -> Option<KeptState> {
        debug_assert!(object.addr().get() & KEPT == 0, "the address of an object is even");
        into_kept(self.0.swap(object.as_ptr(), Ordering::AcqRel))
    }

    /// Takes the state, if there is one.
    pub fn take_kept(&self) -> Option<KeptState> {
        let pointer = self.0.load(Ordering::Acquire);
        if pointer.addr() & KEPT == 0 {
            return None;
        }
        let taken =
            self.0.compare_exchange(pointer, null_mut(), Ordering::AcqRel, Ordering::Acquire);
        into_kept(taken.ok()?)
    }

    /// Keeps a state, unless there is an object or another state.
    pub fn keep(&self, state: KeptState) {
        let new = marked(state);
        let empty = null_mut();
        if self.0.compare_exchange(empty, new, Ordering::AcqRel, Ordering::Acquire).is_err() {
            drop(into_kept(new));
        }
    }

    /// Forgets the object, and keeps the state instead if there is one. Another object that has taken
    /// its place stays.
    pub fn clear(&self, object: NonNull<c_void>, state: Option<KeptState>) {
        let new = state.map_or(null_mut(), marked);
        let current = object.as_ptr();
        if self.0.compare_exchange(current, new, Ordering::AcqRel, Ordering::Acquire).is_err() {
            drop(into_kept(new));
        }
    }
}

fn marked(state: KeptState) -> *mut c_void {
    Box::into_raw(Box::new(state)).cast::<c_void>().map_addr(|address| address | KEPT)
}

/// The opposite of [`marked`]. `None` for the address of an object and for none.
fn into_kept(pointer: *mut c_void) -> Option<KeptState> {
    if pointer.addr() & KEPT == 0 {
        return None;
    }
    let state = pointer.map_addr(|address| address & !KEPT).cast::<KeptState>();
    // SAFETY: only `marked` makes such an address, that of a box which it has given up. Everybody who
    // comes here has made it or has taken it out of the slot by an atomic exchange, so nobody else has it.
    Some(*unsafe { Box::from_raw(state) })
}

impl Drop for PyObjectSlot {
    fn drop(&mut self) {
        drop(into_kept(*self.0.get_mut()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_state_takes_the_place_of_an_object() {
        let mut objects = [0u64; 2];
        let [first, second] = objects.each_mut().map(|o| NonNull::from(o).cast::<c_void>());
        let state = Arc::new(());
        let kept = || -> Option<KeptState> { Some(Box::new(state.clone())) };

        let slot = PyObjectSlot::default();
        assert!(slot.load_pyobj().is_none());
        assert!(slot.store_pyobj(first).is_none());
        assert_eq!(slot.load_pyobj(), Some(first));
        slot.clear(first, kept());
        assert!(slot.load_pyobj().is_none());
        assert_eq!(Arc::strong_count(&state), 2);
        assert!(slot.store_pyobj(second).unwrap().is::<Arc<()>>());

        // The first object has gone long ago, so nothing happens.
        slot.clear(first, kept());
        assert_eq!((slot.load_pyobj(), Arc::strong_count(&state)), (Some(second), 1));

        slot.clear(second, kept());
        slot.keep(slot.take_kept().unwrap());
        slot.keep(kept().unwrap());
        assert_eq!(Arc::strong_count(&state), 2);
        drop(slot);
        assert_eq!(Arc::strong_count(&state), 1);
    }
}
