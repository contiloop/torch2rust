// SPDX-License-Identifier: BSD-3-Clause

//! # Errors
//!
//! Every function returns a t2r_status, except the few that cannot fail: those whose names end with
//! `_free` or begin with `t2r_scalar_`, t2r_last_error(), t2r_version() and t2r_abi_version(). The status says which exception Python
//! would raise. If a function fails, its results are NULL or 0, so they can be freed in any case.

use crate::give::Outputs;
use parking_lot::Mutex;
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, PanicHookInfo, catch_unwind};
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use torch2rust::{Error, ErrorKind, Result};

#[cfg(panic = "abort")]
compile_error!("a panic has to become a status code, so it must not end the program");

/// T2R_OK, or the kind of error.
pub type t2r_status = i32;

/// The numbers of the errors are those of [`ErrorKind`].
const OK: t2r_status = 0;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
    /// Whether the thread is inside of a function of the interface.
    static IS_INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// How many functions of the interface run now.
static NUM_RUNNING: AtomicUsize = AtomicUsize::new(0);

/// Where the last panic inside of such a function happened.
static PLACE: Mutex<String> = Mutex::new(String::new());

/// The message of the last error on this thread, in English and UTF-8, or an empty text if there was none.
/// The text belongs to the library and stays valid until this thread calls its next function. Functions that
/// succeed and those that free something keep the message, so it can be printed after cleaning up.
#[unsafe(no_mangle)]
pub extern "C" fn t2r_last_error() -> *const c_char {
    // Nothing is left when the thread has already ended and another destructor calls this.
    LAST_ERROR.try_with(|error| error.borrow().as_ptr()).unwrap_or(c"".as_ptr())
}

/// Runs the body of a function and hands its value to the outputs, which stay NULL or 0 if it fails.
///
/// # Safety
///
/// Each output is NULL or points to memory for its type.
pub unsafe fn returning<V, O: Outputs<V>>(
    outputs: O,
    body: impl FnOnce() -> Result<V>,
) -> t2r_status {
    // SAFETY: the promise of the caller.
    unsafe { outputs.clear() };
    let result = inside(|| {
        outputs.check()?;
        let value = body()?;
        // SAFETY: as above, and `check` has found that none is NULL.
        unsafe { outputs.write(value) }
    });
    match result {
        Ok(()) => OK,
        Err(error) => {
            remember(&error);
            error.kind().code()
        }
    }
}

/// For the functions that return nothing.
pub fn freeing(body: impl FnOnce()) {
    if let Err(error) = inside(|| {
        body();
        Ok(())
    }) {
        remember(&error);
    }
}

/// Turns a panic into an error, and makes everything ready for the first call.
fn inside<T>(body: impl FnOnce() -> Result<T>) -> Result<T> {
    static FIRST: Once = Once::new();
    FIRST.call_once(|| {
        // In a static library, nothing else does it.
        torch2rust::register();
        keep_places_of_panics();
    });
    let was_inside = IS_INSIDE.replace(true);
    NUM_RUNNING.fetch_add(1, Ordering::Relaxed);
    let result = catch_unwind(AssertUnwindSafe(body));
    NUM_RUNNING.fetch_sub(1, Ordering::Relaxed);
    IS_INSIDE.set(was_inside);
    result.unwrap_or_else(|panic| Err(error_of(&*panic)))
}

/// Without this, Rust prints a panic, which is no business of a program in C. The message then says where it
/// happened.
fn keep_places_of_panics() {
    let others = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info: &PanicHookInfo| {
        // The threads that help a function have no names. They hand their panic to the thread that waits.
        let is_helper =
            || std::thread::current().name().is_none() && NUM_RUNNING.load(Ordering::Relaxed) > 0;
        if IS_INSIDE.try_with(Cell::get).unwrap_or(false) || is_helper() {
            *PLACE.lock() = info.location().map(ToString::to_string).unwrap_or_default();
        } else {
            others(info);
        }
    }));
}

fn error_of(panic: &(dyn Any + Send)) -> Error {
    let text = panic.downcast_ref::<String>().map(String::as_str);
    let text = text.or_else(|| panic.downcast_ref::<&str>().copied()).unwrap_or("no message");
    let place = std::mem::take(&mut *PLACE.lock());
    let message = format!("torch2rust has a bug, please report it: {text} ({place})");
    Error::new(ErrorKind::Internal, message)
}

fn remember(error: &Error) {
    // A text in C ends with the first zero.
    let message = CString::new(error.message().replace('\0', "")).unwrap_or_default();
    // Without the thread's memory, nobody can ask for the message any more.
    let _ = LAST_ERROR.try_with(|last| *last.borrow_mut() = message);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::t2r_tensor;
    use std::ffi::CStr;

    fn last_error() -> String {
        // SAFETY: the text stays until the next call.
        unsafe { CStr::from_ptr(t2r_last_error()) }.to_str().unwrap().to_owned()
    }

    #[test]
    fn a_panic_becomes_a_status() {
        let mut result = std::ptr::dangling_mut::<t2r_tensor>();
        // SAFETY: the result is a place for a pointer.
        let status = unsafe {
            returning(&raw mut result, || -> Result<torch2rust::Tensor> {
                panic!("index {} is wrong\0", 7)
            })
        };
        assert_eq!(status, ErrorKind::Internal.code());
        assert_eq!(status, 12);
        assert!(result.is_null());
        let message = last_error();
        assert!(
            message.contains("index 7 is wrong (crates/torch2rust-capi/src/error.rs:"),
            "{message}"
        );

        freeing(|| std::panic::panic_any(3));
        assert!(last_error().contains("no message"));
    }

    #[test]
    fn a_panic_of_the_thread_pool_becomes_a_status() {
        // SAFETY: there is no result.
        let status = unsafe {
            returning((), || {
                torch2rust_cpu::engine::parallel_for(0..1 << 20, 1, |_| panic!("on some thread"));
                Ok(())
            })
        };
        assert_eq!(status, 12);
        assert!(last_error().contains("on some thread"));
    }

    #[test]
    fn a_message_stays_until_the_next_error_of_the_thread() {
        let fail = |text: &'static str| {
            // SAFETY: there is no result.
            unsafe { returning((), || Err::<(), _>(Error::new(ErrorKind::Key, text))) }
        };
        assert_eq!(fail("first"), 8);
        // SAFETY: as above.
        assert_eq!(unsafe { returning((), || Ok(())) }, 0);
        freeing(|| ());
        assert_eq!(last_error(), "first");
        std::thread::spawn(|| assert_eq!(last_error(), "")).join().unwrap();
        assert_eq!(fail("second"), 8);
        assert_eq!(last_error(), "second");
    }
}
