// SPDX-License-Identifier: BSD-3-Clause

//! The tensors of a call must look the same from the check of the arguments to the end of the kernel. This file
//! has no original: there, replacing the data of a tensor while another thread computes with it is a mistake of
//! the user, but safe Rust must not reach memory outside of a tensor.
//!
//! An operator looks at the sizes, types and devices of its arguments, and its kernel then computes without
//! further checks. In between, another thread could give an argument other data (`x.data = y`, `module.to(..)`,
//! `resize_`). The locks of the storages do not help, because the tensor has another storage then.
//!
//! - [`with_arguments`] surrounds each call of an operator and notes how often its tensors have changed.
//! - [`hold_arguments`] follows when a kernel has locked its storages. It fails if a tensor of the innermost call
//!   has changed since, and otherwise keeps all of them as they are until the kernel has finished.
//! - After such a failure, the operator starts again. So its result belongs to the tensors before the change or
//!   after it. Only if it has already written to an argument, the caller gets the error.
//!
//! Data of the same sizes, type and device may take the place of the old at any time, as in a loop that
//! averages weights while others read them: a call then uses either.
//!
//! # Why this cannot deadlock
//!
//! Who holds the arguments has all of its storages and waits for nobody. So a thread that wants to change one of
//! these tensors waits only for the end of a kernel.

use crate::{Error, Result, Storage, TensorImpl, TensorMeta, torch_check, torch_error};
use parking_lot::RecursiveRwLockReadGuard;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::mem::transmute;
use std::ptr::from_ref;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How often the metadata of a tensor has changed: in the upper half the changes after which old checks mean
/// nothing, and in the lower half those that only brought another storage.
#[derive(Debug, Default)]
pub(crate) struct ChangeCounter(AtomicU64);

/// A state of the counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Changes(u64);

/// What a change of the metadata means for a call that has checked it before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Change {
    Shape,
    OnlyStorage,
}

impl ChangeCounter {
    fn get(&self) -> Changes {
        // Whoever sees a change also sees the lock under which it happened, and so waits for its end.
        Changes(self.0.load(Ordering::Acquire))
    }

    /// Runs under the write lock of the metadata.
    pub(crate) fn count(&self, tensor: &TensorImpl, change: Change) {
        let step = if change == Change::Shape { 1 << 32 } else { 1 };
        let old = self.0.fetch_add(step, Ordering::Release);
        follow(tensor, Changes(old), Changes(old.wrapping_add(step)));
    }
}

impl Changes {
    fn has_same_shape(self, other: Changes) -> bool {
        self.0 >> 32 == other.0 >> 32
    }
}

struct Note {
    tensor: &'static TensorImpl,
    changes: Changes,
}

/// A call of an operator.
struct Call {
    /// Counts the calls of the thread, from 1 on.
    id: u64,
    /// Where its tensors begin in [`Calls::notes`].
    notes: usize,
    /// Where their locks begin in [`Calls::held`].
    held: usize,
    /// Where its storages begin in [`Calls::written`].
    written: usize,
    /// How many kernels hold them, which is usually none or one.
    num_holders: usize,
    /// Whether a kernel has rejected a tensor whose shape is the same ([`HeldArguments::reject`]).
    is_outdated: bool,
}

/// The calls that this thread is in, the innermost last.
struct Calls {
    last_id: u64,
    calls: Vec<Call>,
    notes: Vec<Note>,
    /// The locks of the calls that hold their tensors.
    held: Vec<RecursiveRwLockReadGuard<'static, TensorMeta>>,
    /// The addresses of the storages to which their kernels have written.
    written: Vec<usize>,
}

thread_local! {
    static CALLS: RefCell<Calls> =
        const { RefCell::new(Calls { last_id: 0, calls: Vec::new(), notes: Vec::new(), held: Vec::new(), written: Vec::new() }) };
}

/// Takes the tensors of a call.
pub struct Arguments<'t, 'c> {
    notes: &'c mut Vec<Note>,
    tensors: PhantomData<&'t TensorImpl>,
}

impl<'t> Arguments<'t, '_> {
    #[inline]
    pub fn add(&mut self, tensor: &'t TensorImpl) {
        let changes = tensor.changes().get();
        // SAFETY: `with_arguments` forgets the reference before it returns, and `'t` lasts until then.
        let tensor = unsafe { transmute::<&'t TensorImpl, &'static TensorImpl>(tensor) };
        self.notes.push(Note { tensor, changes });
    }
}

/// Runs an operator whose arguments are the tensors that `note` names. `note` must not use tensors in another
/// way.
///
/// If another thread changes one of them meanwhile and no kernel has written to an argument yet, the operator
/// starts again, so that its caller sees the tensors as they were before the change or after it.
#[inline]
pub fn with_arguments<'t, R>(
    note: impl Fn(&mut Arguments<'t, '_>),
    operator: impl Fn() -> Result<R>,
) -> Result<R> {
    let warnings = crate::warnings::defer();
    match run(&note, &operator) {
        (_, true) => run_again(note, operator, &warnings),
        (result, false) => result,
    }
}

/// How long an operator starts again. Only a thread that does nothing but change a tensor can prevent its success
/// for so long.
const PATIENCE: Duration = Duration::from_secs(1);

#[cold]
fn run_again<'t, R>(
    note: impl Fn(&mut Arguments<'t, '_>),
    operator: impl Fn() -> Result<R>,
    warnings: &crate::warnings::Scope,
) -> Result<R> {
    let start = Instant::now();
    loop {
        warnings.retry();
        let (result, must_repeat) = run(&note, &operator);
        if !must_repeat || start.elapsed() > PATIENCE {
            return result;
        }
        std::thread::yield_now();
    }
}

/// Returns also whether the operator has to start again.
#[inline]
fn run<'t, R>(
    note: impl Fn(&mut Arguments<'t, '_>),
    operator: impl Fn() -> Result<R>,
) -> (Result<R>, bool) {
    /// Ends the call, also if the operator panics.
    struct End;

    impl Drop for End {
        #[inline]
        fn drop(&mut self) {
            // It cannot fail, because the values of a thread do not go while a function runs that uses them.
            let _ = CALLS.try_with(|calls| {
                let calls = &mut *calls.borrow_mut();
                if let Some(call) = calls.calls.pop() {
                    calls.notes.truncate(call.notes);
                    calls.held.truncate(call.held);
                }
                if calls.calls.is_empty() {
                    calls.written.clear();
                }
            });
        }
    }

    /// Forgets the tensors if `note` panics.
    struct Noting<'c> {
        calls: &'c mut Calls,
        start: usize,
        is_done: bool,
    }

    impl Drop for Noting<'_> {
        #[inline]
        fn drop(&mut self) {
            if !self.is_done {
                self.calls.notes.truncate(self.start);
            }
        }
    }

    // While a thread ends, its values may be gone. No kernel starts then either ([`hold_arguments`]).
    let begun = CALLS.try_with(|calls| {
        let calls = &mut *calls.borrow_mut();
        let start = calls.notes.len();
        let mut noting = Noting { calls, start, is_done: false };
        note(&mut Arguments { notes: &mut noting.calls.notes, tensors: PhantomData });
        let calls = &mut *noting.calls;
        calls.last_id += 1;
        calls.calls.push(Call {
            id: calls.last_id,
            notes: start,
            held: calls.held.len(),
            written: calls.written.len(),
            num_holders: 0,
            is_outdated: false,
        });
        noting.is_done = true;
    });
    let _end = begun.is_ok().then_some(End);
    let result = operator();
    let must_repeat = result.is_err() && must_repeat();
    (result, must_repeat)
}

/// Whether the innermost call has failed because of a change, and has written to none of its arguments before.
#[cold]
fn must_repeat() -> bool {
    let answer = CALLS.try_with(|calls| {
        let calls = calls.borrow();
        let Some(call) = calls.calls.last() else { return false };
        let notes = &calls.notes[call.notes..];
        // The error can also come from the operator, if it has seen a tensor before the change and after it.
        let has_changed = |note: &Note| !note.tensor.changes().get().has_same_shape(note.changes);
        if !call.is_outdated && !notes.iter().any(has_changed) {
            return false;
        }
        let written = &calls.written[call.written..];
        let is_written = |note: &Note| {
            let storage = note.tensor.with_meta(|meta| meta.storage().map(address).ok());
            storage.is_some_and(|storage| written.contains(&storage))
        };
        !notes.iter().any(is_written)
    });
    answer.unwrap_or(false)
}

fn address(storage: &Storage) -> usize {
    Arc::as_ptr(storage.as_arc()).addr()
}

/// Keeps the tensors of the innermost call as they are, until it is dropped.
#[derive(Debug)]
#[must_use = "the tensors can change as soon as this is dropped"]
pub struct HeldArguments {
    /// The call. 0 stands for a kernel outside of any call.
    call: u64,
    has_other_storage: bool,
    /// The number of storages to which kernels have written before.
    written: usize,
    /// The locks belong to the thread that took them.
    not_send: PhantomData<*const ()>,
}

impl HeldArguments {
    /// Whether an argument has got another storage since the call began. What the operator found out about
    /// tensors that share memory is worth nothing then.
    pub fn has_other_storage(&self) -> bool {
        self.has_other_storage
    }

    /// Lets the operator start again because of that. The kernel must not have written anything.
    pub fn reject(self) -> Error {
        let _ = CALLS.try_with(|calls| {
            let calls = &mut *calls.borrow_mut();
            if let Some(call) = calls.calls.last_mut().filter(|call| call.id == self.call) {
                call.is_outdated = true;
                calls.written.truncate(self.written);
            }
        });
        torch_error!(
            Runtime,
            "another thread has given a tensor of this operation other memory while the operation was \
             running"
        )
    }
}

/// Fails with a `Runtime` error if another thread has given a tensor of the innermost call another shape, type or
/// device since the call began. The caller has locked the storages of its kernel, which writes to those in
/// `written`, and calls no operator while the result lives.
pub fn hold_arguments<'s>(written: impl Iterator<Item = &'s Storage>) -> Result<HeldArguments> {
    let result = CALLS.try_with(|calls| {
        let calls = &mut *calls.borrow_mut();
        let mut held = HeldArguments {
            call: 0,
            has_other_storage: false,
            written: calls.written.len(),
            not_send: PhantomData,
        };
        let Some(call) = calls.calls.last_mut() else { return Ok(held) };
        let notes = &calls.notes[call.notes..];
        if call.num_holders == 0 {
            for note in notes {
                calls.held.push(note.tensor.lock_meta());
                let is_like_before = note.tensor.changes().get().has_same_shape(note.changes);
                if !is_like_before {
                    calls.held.truncate(call.held);
                }
                torch_check!(
                    is_like_before,
                    "another thread has given a tensor of this operation another shape, type or device \
                     while the operation was running"
                );
            }
        }
        call.num_holders += 1;
        held.call = call.id;
        held.has_other_storage = notes.iter().any(|note| note.tensor.changes().get() != note.changes);
        calls.written.extend(written.map(address));
        Ok(held)
    });
    result.unwrap_or_else(|_| Err(crate::storage_lock::thread_ends()))
}

impl Drop for HeldArguments {
    #[inline]
    fn drop(&mut self) {
        if self.call == 0 {
            return;
        }
        let _ = CALLS.try_with(|calls| {
            let calls = &mut *calls.borrow_mut();
            // If the call has ended already, so has the hold.
            if let Some(call) = calls.calls.last_mut().filter(|call| call.id == self.call) {
                call.num_holders = call.num_holders.saturating_sub(1);
                if call.num_holders == 0 {
                    calls.held.truncate(call.held);
                }
            }
        });
    }
}

/// An operator may change its own arguments, such as the shape of `out`. That is no surprise for it.
fn follow(tensor: &TensorImpl, old: Changes, new: Changes) {
    let _ = CALLS.try_with(|calls| {
        for note in &mut calls.borrow_mut().notes {
            if std::ptr::eq(note.tensor, tensor) && note.changes == old {
                note.changes = new;
            }
        }
    });
}

/// Panics if this thread itself holds the tensor, because it would wait for itself.
#[inline]
pub(crate) fn assert_not_held(tensor: &TensorImpl) {
    let is_held = CALLS.try_with(|calls| {
        let calls = calls.borrow();
        !calls.held.is_empty()
            && calls.notes.iter().any(|note| std::ptr::eq(note.tensor, from_ref(tensor)))
    });
    assert!(
        !is_held.unwrap_or(false),
        "a kernel changes the shape of an argument while it holds the memory"
    );
}
