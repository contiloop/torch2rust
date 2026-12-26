// SPDX-License-Identifier: BSD-3-Clause

//! Locking of storages with real threads. A deadlock fails the test instead of hanging it.

mod common;

use common::within;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;
use torch2rust_c10::Access::{Read, Write};
use torch2rust_c10::{
    DataPtr, Device, DeviceType, ErrorKind, Storage, bf16, get_cpu_allocator, lock_storages,
};

const LIMIT: Duration = Duration::from_secs(20);

fn storage(nbytes: usize) -> Storage {
    Storage::allocate(nbytes, get_cpu_allocator(), true).unwrap()
}

/// Two storages in the order of their addresses, which is the order in which they are locked.
fn ordered_pair() -> (Storage, Storage) {
    let (a, b) = (storage(64), storage(64));
    if std::ptr::from_ref(&*a) < std::ptr::from_ref(&*b) { (a, b) } else { (b, a) }
}

#[test]
fn a_storage_may_appear_several_times() {
    within(LIMIT, || {
        let a = storage(16);
        let mut guard = lock_storages([(&a, Read), (&a, Write), (&a, Read), (&a, Write)]).unwrap();
        // One use writes, so the storage can be written although others only read it.
        guard.slice_mut::<i32>(&a, 0, 4).unwrap().copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(guard.slice::<i32>(&a, 1, 2).unwrap(), [2, 3]);
        drop(guard);
        assert_eq!(lock_storages([(&a, Read)]).unwrap().slice::<i32>(&a, 0, 1).unwrap(), [1]);
    });
}

#[test]
fn many_storages_with_duplicates() {
    within(LIMIT, || {
        let storages: Vec<Storage> = (0..40).map(|_| storage(8)).collect();
        let uses =
            (0..200).map(|i| (&storages[(i * 7) % 40], if i % 5 == 0 { Write } else { Read }));
        let mut guard = lock_storages(uses).unwrap();
        for (i, storage) in storages.iter().enumerate() {
            // 7 has an inverse modulo 40, and i % 5 is kept by it, so these are the written ones.
            assert_eq!(guard.slice_mut::<u8>(storage, 0, 8).is_ok(), i % 5 == 0, "{i}");
            assert!(guard.slice::<u8>(storage, 0, 8).is_ok());
        }
    });
}

#[test]
fn opposite_orders_do_not_deadlock() {
    within(LIMIT, || {
        let (a, b) = (storage(8), storage(8));
        // Memory of the caching allocator may hold what an earlier storage left in it.
        for counter in [&a, &b] {
            lock_storages([(counter, Write)]).unwrap().slice_mut::<u64>(counter, 0, 1).unwrap()
                [0] = 0;
        }
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let (a, b) = (&a, &b);
                scope.spawn(move || {
                    for i in 0..50_000 {
                        let (first, second) = if thread % 2 == 0 { (a, b) } else { (b, a) };
                        let other = if i % 3 == 0 { Read } else { Write };
                        let mut guard =
                            lock_storages([(first, Write), (second, other), (first, Read)])
                                .unwrap();
                        let slice = guard.slice_mut::<u64>(first, 0, 1).unwrap();
                        slice[0] += 1;
                    }
                });
            }
        });
        let guard = lock_storages([(&a, Read), (&b, Read)]).unwrap();
        // No increment is lost, so the write locks exclude each other.
        assert_eq!(guard.slice::<u64>(&a, 0, 1).unwrap(), [100_000]);
        assert_eq!(guard.slice::<u64>(&b, 0, 1).unwrap(), [100_000]);
    });
}

#[test]
fn readers_run_at_the_same_time() {
    within(LIMIT, || {
        let a = storage(8);
        // Every reader waits for the others while it holds the lock.
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let _guard = lock_storages([(&a, Read)]).unwrap();
                    barrier.wait();
                });
            }
        });
    });
}

#[test]
fn a_writer_waits_for_readers_and_readers_for_a_writer() {
    within(LIMIT, || {
        for (first, second) in [(Read, Write), (Write, Read), (Write, Write)] {
            let a = storage(8);
            let (held, acquired) = (Barrier::new(2), AtomicBool::new(false));
            std::thread::scope(|scope| {
                let guard = lock_storages([(&a, first)]).unwrap();
                scope.spawn(|| {
                    held.wait();
                    let _guard = lock_storages([(&a, second)]).unwrap();
                    acquired.store(true, Ordering::SeqCst);
                });
                held.wait();
                std::thread::sleep(Duration::from_millis(30));
                assert!(!acquired.load(Ordering::SeqCst), "{first:?} then {second:?}");
                drop(guard);
            });
            assert!(acquired.load(Ordering::SeqCst));
        }
    });
}

#[test]
fn a_storage_in_use_by_the_same_thread_is_an_error() {
    within(LIMIT, || {
        let (a, b) = (storage(8), storage(8));
        for held in [Read, Write] {
            for wanted in [Read, Write] {
                let guard = lock_storages([(&a, held)]).unwrap();
                let error = lock_storages([(&b, Read), (&a, wanted)]).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Runtime);
                // The failed call holds nothing.
                assert!(lock_storages([(&b, Write)]).is_ok());
                drop(guard);
                assert!(lock_storages([(&a, wanted)]).is_ok());
            }
        }
    });
}

#[test]
fn guards_may_be_released_in_any_order() {
    within(LIMIT, || {
        let (a, b) = ordered_pair();
        let first = lock_storages([(&a, Write)]).unwrap();
        let second = lock_storages([(&b, Write)]).unwrap();
        drop(first);
        assert!(lock_storages([(&b, Read)]).is_err());
        assert!(lock_storages([(&a, Write)]).is_ok());
        drop(second);
        assert!(lock_storages([(&a, Write), (&b, Write)]).is_ok());
    });
}

/// Two threads each hold one storage and want the other, as with nested `with_data` calls.
#[test]
fn nested_locks_in_opposite_orders_end_with_an_error() {
    within(LIMIT, || {
        let (a, b) = ordered_pair();
        for (hold, want) in [(Write, Write), (Read, Write), (Write, Read)] {
            let both_hold = Barrier::new(2);
            let failures = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for (mine, other) in [(&a, &b), (&b, &a)] {
                    let (both_hold, failures) = (&both_hold, &failures);
                    scope.spawn(move || {
                        let _guard = lock_storages([(mine, hold)]).unwrap();
                        both_hold.wait();
                        if let Err(error) = lock_storages([(other, want)]) {
                            assert_eq!(error.kind(), ErrorKind::Runtime);
                            failures.fetch_add(1, Ordering::SeqCst);
                        }
                    });
                }
            });
            assert_eq!(failures.load(Ordering::SeqCst), 1, "{hold:?} then {want:?}");
        }
    });
}

#[test]
fn a_nested_lock_waits_when_no_deadlock_is_possible() {
    within(LIMIT, || {
        let (a, b) = ordered_pair();
        let held = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _guard = lock_storages([(&a, Write)]).unwrap();
                held.wait();
                std::thread::sleep(Duration::from_millis(400));
            });
            held.wait();
            let _outer = lock_storages([(&b, Write)]).unwrap();
            assert!(lock_storages([(&a, Write)]).is_ok());
        });
    });
}

#[test]
fn random_nested_use_never_hangs() {
    within(LIMIT, || {
        let storages: Vec<Storage> = (0..5).map(|_| storage(8)).collect();
        let succeeded = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for thread in 1..=6u64 {
                let (storages, succeeded) = (&storages, &succeeded);
                scope.spawn(move || {
                    let mut state = thread;
                    let mut random = |n: u64| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(thread);
                        ((state >> 33) % n) as usize
                    };
                    for _ in 0..40 {
                        let mut pick = || {
                            let access = if random(2) == 0 { Read } else { Write };
                            (&storages[random(5)], access)
                        };
                        let outer = [pick(), pick()];
                        let middle = [pick()];
                        let inner = [pick(), pick()];
                        let _outer = lock_storages(outer).unwrap();
                        let Ok(_middle) = lock_storages(middle) else { continue };
                        if lock_storages(inner).is_ok() {
                            succeeded.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert!(succeeded.load(Ordering::Relaxed) > 0);
    });
}

#[test]
fn a_panic_releases_the_locks() {
    within(LIMIT, || {
        let a = storage(8);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = lock_storages([(&a, Write)]).unwrap();
            std::panic::resume_unwind(Box::new(()));
        }));
        assert!(result.is_err());
        assert!(lock_storages([(&a, Write)]).is_ok());
    });
}

#[test]
fn slices_check_access_bounds_and_alignment() {
    let a = storage(16);
    let b = storage(16);
    let mut guard = lock_storages([(&a, Read)]).unwrap();
    let kind = |result: torch2rust_c10::Result<usize>| result.unwrap_err().kind();
    assert_eq!(guard.slice::<f32>(&a, 0, 4).unwrap().len(), 4);
    assert_eq!(guard.slice::<f32>(&a, 4, 0).unwrap().len(), 0);
    assert_eq!(kind(guard.slice::<f32>(&a, 0, 5).map(<[f32]>::len)), ErrorKind::Runtime);
    assert_eq!(kind(guard.slice::<f32>(&a, 1, 4).map(<[f32]>::len)), ErrorKind::Runtime);
    assert_eq!(kind(guard.slice::<f32>(&a, usize::MAX, 2).map(<[f32]>::len)), ErrorKind::Runtime);
    assert!(guard.slice_mut::<f32>(&a, 0, 1).is_err(), "the storage was locked for reading");
    assert!(guard.slice::<f32>(&b, 0, 1).is_err(), "the storage was not locked");
    assert!(guard.write_ptr(&a).is_err());
    assert!(guard.read_ptr(&a).is_ok());
}

#[test]
fn only_valid_bools_are_readable_as_bool() {
    let a = storage(2);
    let mut guard = lock_storages([(&a, Write)]).unwrap();
    guard.slice_mut::<u8>(&a, 0, 2).unwrap().copy_from_slice(&[1, 0]);
    assert_eq!(guard.slice::<bool>(&a, 0, 2).unwrap(), [true, false]);
    guard.slice_mut::<u8>(&a, 0, 2).unwrap()[1] = 7;
    assert_eq!(guard.slice::<bool>(&a, 0, 1).unwrap(), [true]);
    assert!(guard.slice::<bool>(&a, 0, 2).is_err());
    assert!(guard.slice_mut::<bool>(&a, 0, 2).is_err());
}

#[test]
fn replacing_the_data_needs_the_write_lock_and_enough_memory() {
    let a = storage(8);
    let new = |nbytes| get_cpu_allocator().allocate(nbytes).unwrap();
    let mut guard = lock_storages([(&a, Read)]).unwrap();
    assert!(guard.set_data_ptr(&a, new(32), 32).is_err());
    drop(guard);
    let mut guard = lock_storages([(&a, Write)]).unwrap();
    assert!(guard.set_data_ptr(&a, new(32), 4096).is_err());
    let old = guard.set_data_ptr(&a, new(32), 32).unwrap();
    assert_eq!((old.is_null(), a.nbytes()), (false, 32));
    assert_eq!(guard.slice::<bf16>(&a, 0, 16).unwrap().len(), 16);
}

#[test]
fn outside_memory_is_not_protected_and_is_released_once() {
    within(LIMIT, || {
        static RELEASED: AtomicUsize = AtomicUsize::new(0);
        let mut memory = vec![1.0f64, 2.0, 3.0];
        let data = memory.as_mut_ptr().cast::<u8>();
        // SAFETY: `memory` moves into the release function, so it lives until the storage is gone,
        // and nothing else in this test touches it.
        let data_ptr = unsafe {
            DataPtr::external(data, 24, DeviceType::CPU.into(), move || {
                RELEASED.fetch_add(1, Ordering::SeqCst);
                drop(memory);
            })
        };
        let borrowed = Storage::new(24, data_ptr, None, false).unwrap();
        let mut guard = lock_storages([(&borrowed, Write)]).unwrap();
        guard.slice_mut::<f64>(&borrowed, 0, 3).unwrap()[1] = 5.0;
        std::thread::scope(|scope| {
            // Another thread gets the storage for writing although this one has it.
            scope.spawn(|| assert!(lock_storages([(&borrowed, Write)]).is_ok()));
        });
        // Within one thread it would give two mutable slices of the same memory.
        assert!(lock_storages([(&borrowed, Write)]).is_err());
        assert_eq!(guard.slice::<f64>(&borrowed, 0, 3).unwrap(), [1.0, 5.0, 3.0]);
        // The owner of the memory did not allow replacing it.
        assert!(guard.set_data_ptr(&borrowed, DataPtr::null(DeviceType::CPU.into()), 0).is_err());
        drop(guard);
        assert_eq!(RELEASED.load(Ordering::SeqCst), 0);
        drop(borrowed);
        assert_eq!(RELEASED.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn opaque_buffers_are_reached_through_their_context() {
    struct GpuBuffer(u32);
    let device = Device::from(DeviceType::MPS);
    let data_ptr = DataPtr::opaque(Box::new(GpuBuffer(7)), device);
    assert!(!data_ptr.is_null());
    let storage = Storage::new(1 << 20, data_ptr, None, false).unwrap();
    assert_eq!((storage.device(), storage.nbytes()), (device, 1 << 20));
    let guard = lock_storages([(&storage, Write)]).unwrap();
    let data_ptr = guard.data_ptr(&storage).unwrap();
    assert_eq!(data_ptr.context::<GpuBuffer>().unwrap().0, 7);
    assert!(data_ptr.context::<String>().is_none());
    assert!(guard.slice::<u8>(&storage, 0, 1).is_err(), "a GPU buffer has no CPU address");
}

#[test]
fn storages_cannot_be_larger_than_their_memory() {
    let data_ptr = get_cpu_allocator().allocate(64).unwrap();
    assert!(Storage::new(1 << 20, data_ptr, None, false).is_err());
    let data_ptr = get_cpu_allocator().allocate(64).unwrap();
    assert!(Storage::new(64, data_ptr, None, true).is_err(), "resizing needs an allocator");
}

#[test]
fn a_storage_is_released_with_its_last_owner() {
    let released = Arc::new(());
    let data_ptr = DataPtr::opaque(Box::new(released.clone()), DeviceType::MPS.into());
    let storage = Storage::new(0, data_ptr, None, false).unwrap();
    let other = storage.clone();
    assert!(storage.is_alias_of(&other) && !storage.unique());
    assert_eq!(storage.use_count(), 2);
    drop(storage);
    assert_eq!(Arc::strong_count(&released), 2);
    drop(other);
    assert_eq!(Arc::strong_count(&released), 1);
}

#[test]
fn warnings_wait_for_the_last_lock_in_any_order() {
    use torch2rust_c10::warnings::set_thread_warning_handler;
    let (a, b) = ordered_pair();
    let seen = Arc::new(AtomicBool::new(false));
    let notified = seen.clone();
    let (left, right) = (a.clone(), b.clone());
    set_thread_warning_handler(Some(Arc::new(move |_| {
        let _guard = lock_storages([(&left, Write), (&right, Write)]).unwrap();
        notified.store(true, Ordering::Relaxed);
    })));
    let first = lock_storages([(&a, Write)]).unwrap();
    let second = lock_storages([(&b, Read)]).unwrap();
    torch2rust_c10::torch_warn!("under two locks");
    drop(first);
    assert!(!seen.load(Ordering::Relaxed));
    drop(second);
    assert!(seen.load(Ordering::Relaxed));
    set_thread_warning_handler(None);
}
