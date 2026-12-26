// SPDX-License-Identifier: BSD-3-Clause
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use torch2rust::{
    ones, set_thread_warning_handler, set_warning_handler, torch_warn, torch_warn_once,
};

#[test]
fn delivery() {
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    set_warning_handler(Some(Arc::new(move |_| {
        seen.fetch_add(1, Ordering::Relaxed);
    })));
    std::thread::scope(|s| {
        for _ in 0..16 {
            s.spawn(|| torch_warn_once!("once"));
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 1);
    let x = ones([1]);
    let alias = x.shallow_clone();
    set_thread_warning_handler(Some(Arc::new(move |_| {
        set_thread_warning_handler(None);
        let _result = alias.relu();
        alias.with_data_mut::<f32, _>(|_| ());
        torch_warn!("nested");
    })));
    x.with_data::<f32, _>(|_| torch_warn!("locked"));
    assert_eq!(count.load(Ordering::Relaxed), 2);
    set_thread_warning_handler(Some(Arc::new(|warning| {
        assert_eq!(warning.category, torch2rust::WarningCategory::DeprecationWarning);
        assert_eq!(warning.message, "old name");
    })));
    torch_warn!(DeprecationWarning, "old name");
    set_thread_warning_handler(Some(Arc::new(|_| panic!("handler"))));
    assert!(std::panic::catch_unwind(|| torch_warn!("panic")).is_err());
    set_thread_warning_handler(None);
    torch_warn!("after panic");
    assert_eq!(count.load(Ordering::Relaxed), 3);
    set_warning_handler(None);
}

#[test]
fn retry_and_failure() {
    use std::cell::Cell;
    use torch2rust_c10::{torch_error, with_arguments};
    let x = ones([1]);
    let attempts = Cell::new(0);
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let messages = seen.clone();
    set_thread_warning_handler(Some(Arc::new(move |warning| {
        messages.lock().unwrap().push(warning.message.clone());
    })));
    let result: torch2rust::Result<()> = with_arguments(
        |args| args.add(x.as_impl()),
        || {
            let i = attempts.get();
            attempts.set(i + 1);
            torch_warn!("attempt {i}");
            torch_warn_once!("once {i}");
            if i == 0 {
                std::thread::scope(|s| {
                    s.spawn(|| x.set_data(&ones([2])));
                });
            }
            Err(torch_error!(Runtime, "failed"))
        },
    );
    assert!(result.is_err());
    assert_eq!(attempts.get(), 2);
    assert_eq!(*seen.lock().unwrap(), ["attempt 1", "once 1"]);
    set_thread_warning_handler(None);
}

#[test]
fn parallel_region() {
    use torch2rust_cpu::engine::{in_parallel_region, parallel_for, set_num_threads};
    torch2rust::register();
    set_num_threads(4);
    let caller = std::thread::current().id();
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    set_thread_warning_handler(Some(Arc::new(move |_| {
        assert_eq!(caller, std::thread::current().id());
        assert!(!in_parallel_region());
        seen.fetch_add(1, Ordering::Relaxed);
    })));
    parallel_for(0..16, 1, |range| {
        for i in range {
            torch_warn!("part {i}");
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 16);
    set_thread_warning_handler(None);
}
