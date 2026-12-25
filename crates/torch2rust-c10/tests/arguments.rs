// SPDX-License-Identifier: BSD-3-Clause

//! Threads that change a tensor while another one is in an operator that has it as an argument.

use std::cell::Cell;
use std::iter::empty;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;
use torch2rust_c10::{
    DispatchKey, ErrorKind, HeldArguments, Result, ScalarType, Storage, TensorImpl,
    get_cpu_allocator, hold_arguments, torch_check, with_arguments,
};

fn tensor(sizes: &[i64]) -> Arc<TensorImpl> {
    let elements: i64 = sizes.iter().product();
    let storage = Storage::allocate(elements as usize * 4, get_cpu_allocator(), true).unwrap();
    let mut tensor = TensorImpl::new(storage, DispatchKey::CPU.into(), ScalarType::Float);
    tensor.get_mut().set_sizes_contiguous(sizes).unwrap();
    Arc::new(tensor)
}

/// Another thread does `x.data = data` and has finished.
fn replace_elsewhere(x: &Arc<TensorImpl>, data: &Arc<TensorImpl>) {
    thread::scope(|scope| scope.spawn(|| x.shallow_copy_from(data).unwrap()).join().unwrap());
}

/// What a kernel does that writes only to new tensors.
fn hold() -> Result<HeldArguments> {
    hold_arguments(empty())
}

/// Runs an operator on `x`, which gets the number of the attempt, and returns how many it took.
fn call<R>(x: &Arc<TensorImpl>, operator: impl Fn(u32) -> Result<R>) -> (Result<R>, u32) {
    let attempts = Cell::new(0);
    let result = with_arguments(
        |arguments| arguments.add(x),
        || {
            attempts.set(attempts.get() + 1);
            operator(attempts.get())
        },
    );
    (result, attempts.get())
}

#[test]
fn an_operator_starts_again_with_the_new_shape() {
    let (x, other) = (tensor(&[2, 3]), tensor(&[3, 2]));
    let (sizes, attempts) = call(&x, |attempt| {
        drop(hold()?);
        let sizes = x.sizes();
        if attempt == 1 {
            replace_elsewhere(&x, &other);
            let error = hold().unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Runtime);
            // Nothing is held after the error, so this does not wait forever.
            replace_elsewhere(&x, &other);
            return Err(error);
        }
        let _held = hold()?;
        Ok(sizes)
    });
    assert_eq!((&sizes.unwrap()[..], attempts), (&[3, 2][..], 2));
}

#[test]
fn the_same_shape_again_after_another_one_is_a_change_too() {
    let (x, same, other) = (tensor(&[2]), tensor(&[2]), tensor(&[3]));
    let (result, attempts) = call(&x, |attempt| {
        if attempt == 1 {
            replace_elsewhere(&x, &other);
            replace_elsewhere(&x, &same);
        }
        hold().map(drop)
    });
    assert_eq!((result.is_ok(), attempts), (true, 2));
}

/// The operator has seen the old sizes and the new ones, which do not belong together.
#[test]
fn an_error_of_the_operator_itself_may_come_from_a_change() {
    let (x, other) = (tensor(&[2, 3]), tensor(&[3]));
    let (result, attempts) = call(&x, |attempt| {
        let dim = x.dim();
        if attempt == 1 {
            replace_elsewhere(&x, &other);
        }
        torch_check!(x.sizes().len() == dim, "this cannot be");
        Ok(())
    });
    assert_eq!((result.is_ok(), attempts), (true, 2));
    // Without a change, an error is an error.
    let (result, attempts) = call(&x, |_| {
        torch_check!(x.dim() == 2, "expected a matrix");
        Ok(())
    });
    assert_eq!((result.unwrap_err().message(), attempts), ("expected a matrix", 1));
}

#[test]
fn an_operator_that_has_written_to_an_argument_does_not_start_again() {
    let (x, other) = (tensor(&[2, 3]), tensor(&[3, 2]));
    let own = x.meta().storage().unwrap().clone();
    let (result, attempts) = call(&x, |_| {
        drop(hold_arguments([&own].into_iter())?);
        // The new shape comes with the old memory, as after `t_`.
        x.update_meta(|_| ());
        thread::scope(|scope| scope.spawn(|| x.update_meta(|_| ())).join().unwrap());
        hold().map(drop)
    });
    assert_eq!((result.unwrap_err().kind(), attempts), (ErrorKind::Runtime, 1));

    // What a kernel has written to a tensor of its own does not matter.
    let temporary = other.meta().storage().unwrap().clone();
    let (result, attempts) = call(&x, |attempt| {
        drop(hold_arguments([&temporary].into_iter())?);
        if attempt == 1 {
            replace_elsewhere(&x, &tensor(&[1]));
        }
        hold().map(drop)
    });
    assert_eq!((result.is_ok(), attempts), (true, 2));
}

#[test]
fn data_of_the_same_shape_may_take_the_place() {
    let (x, same) = (tensor(&[2, 3]), tensor(&[2, 3]));
    let (result, attempts) = call(&x, |attempt| {
        assert!(!hold()?.has_other_storage());
        if attempt > 1 {
            return Ok(());
        }
        replace_elsewhere(&x, &same);
        let held = hold()?;
        assert!(held.has_other_storage());
        // A kernel whose tensors share memory now does not want that.
        Err(held.reject())
    });
    assert_eq!((result.is_ok(), attempts), (true, 2));
}

#[test]
fn an_operator_may_change_its_own_arguments() {
    let (out, other) = (tensor(&[0]), tensor(&[4]));
    let (result, attempts) = call(&out, |_| {
        // As in a composite operator, whose argument is one of another call as well.
        let (result, attempts) = call(&out, |_| {
            out.shallow_copy_from(&other)?;
            assert!(!hold()?.has_other_storage());
            Ok(())
        });
        assert_eq!((result.is_ok(), attempts), (true, 1));
        hold().map(drop)
    });
    assert_eq!((result.is_ok(), attempts), (true, 1));
}

#[test]
fn a_change_waits_for_the_kernel() {
    let (x, other) = (tensor(&[2, 3]), tensor(&[3, 2]));
    let is_changed = AtomicBool::new(false);
    thread::scope(|scope| {
        let (result, _) = call(&x, |_| {
            let (first, second) = (hold()?, hold()?);
            scope.spawn(|| {
                x.shallow_copy_from(&other).unwrap();
                is_changed.store(true, Ordering::SeqCst);
            });
            thread::sleep(Duration::from_millis(30));
            drop(first);
            thread::sleep(Duration::from_millis(30));
            assert!(!is_changed.load(Ordering::SeqCst));
            assert_eq!(x.sizes()[..], [2, 3]);
            drop(second);
            Ok(())
        });
        result.unwrap();
    });
    assert!(is_changed.load(Ordering::SeqCst));
    assert_eq!(x.sizes()[..], [3, 2]);
}

/// The value that keeps the tensors has no way to outlive the call.
#[test]
fn the_end_of_the_call_lets_the_tensors_go() {
    let (x, other) = (tensor(&[2]), tensor(&[3]));
    let held = Cell::new(Some(call(&x, |_| hold()).0.unwrap()));
    replace_elsewhere(&x, &other);
    // It belongs to a call that is over, and does not end the hold of the next one.
    let is_changed = AtomicBool::new(false);
    thread::scope(|scope| {
        let (result, _) = call(&x, |_| {
            let next = hold()?;
            drop(held.take());
            scope.spawn(|| {
                x.shallow_copy_from(&tensor(&[4])).unwrap();
                is_changed.store(true, Ordering::SeqCst);
            });
            thread::sleep(Duration::from_millis(30));
            assert!(!is_changed.load(Ordering::SeqCst));
            drop(next);
            Ok(())
        });
        result.unwrap();
    });
    assert!(is_changed.load(Ordering::SeqCst));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        call(&x, |_| -> Result<()> {
            let _held = hold()?;
            panic!("in a kernel");
        })
    }));
    assert!(panicked.is_err());
    replace_elsewhere(&x, &other);
}

#[test]
#[should_panic = "while it holds the memory"]
fn a_kernel_must_not_change_what_it_holds() {
    let (x, other) = (tensor(&[2]), tensor(&[3]));
    let _ = call(&x, |_| {
        let _held = hold()?;
        x.shallow_copy_from(&other)
    });
}

#[test]
fn a_kernel_outside_of_a_call_holds_nothing() {
    let (x, other) = (tensor(&[2]), tensor(&[3]));
    let held = hold().unwrap();
    replace_elsewhere(&x, &other);
    drop(held);
}
