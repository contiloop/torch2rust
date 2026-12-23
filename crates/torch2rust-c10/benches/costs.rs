// SPDX-License-Identifier: BSD-3-Clause

//! What the parts of an operation that are not computation cost. Run it on an idle machine with
//! `cargo bench -p torch2rust-c10`.

use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::time::Instant;
use torch2rust_c10::{
    Access, Allocator, DispatchKey, RawAllocator, ScalarType, Storage, SystemAllocator, TensorImpl,
    TensorMeta, get_cpu_allocator, get_default_cpu_allocator, lock_storages,
};

/// Prints the median over several rounds of the time that one call takes.
fn measure(name: &str, calls: u32, mut body: impl FnMut()) {
    let mut rounds: Vec<f64> = (0..15)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..calls {
                body();
            }
            start.elapsed().as_nanos() as f64 / f64::from(calls)
        })
        .collect();
    rounds.sort_by(f64::total_cmp);
    println!("{name:<58} {:>10.1} ns  (fastest {:.1})", rounds[rounds.len() / 2], rounds[0]);
}

/// Like [`measure`], with eight threads that call `body` at the same time. Prints the time that one
/// call takes on one of the threads.
fn measure_on_threads(name: &str, calls: u32, body: impl Fn() + Sync) {
    let barrier = Barrier::new(8);
    let run = || {
        barrier.wait();
        let start = Instant::now();
        (0..calls).for_each(|_| body());
        start.elapsed().as_nanos() as f64 / f64::from(calls)
    };
    let mut times: Vec<f64> = (0..15)
        .flat_map(|_| {
            std::thread::scope(|scope| {
                let threads: Vec<_> = (0..8).map(|_| scope.spawn(run)).collect();
                threads.into_iter().map(|thread| thread.join().unwrap()).collect::<Vec<_>>()
            })
        })
        .collect();
    times.sort_by(f64::total_cmp);
    println!("{name:<58} {:>10.1} ns  (fastest {:.1})", times[times.len() / 2], times[0]);
}

fn storage(nbytes: usize) -> Storage {
    Storage::allocate(nbytes, get_cpu_allocator(), true).unwrap()
}

fn tensor(storage: Storage, sizes: &[i64]) -> Arc<TensorImpl> {
    let mut tensor = TensorImpl::new(storage, DispatchKey::CPU.into(), ScalarType::Float);
    tensor.get_mut().set_sizes_contiguous(sizes).unwrap();
    Arc::new(tensor)
}

fn main() {
    const MANY: u32 = 200_000;
    let (a, b, c) = (storage(64), storage(64), storage(64));
    println!("locks, nobody else wants them");
    measure("lock_storages: 1 read", MANY, || {
        black_box(lock_storages([(&a, Access::Read)]).unwrap());
    });
    measure("lock_storages: 2 reads and 1 write", MANY, || {
        let uses = [(&a, Access::Read), (&b, Access::Read), (&c, Access::Write)];
        black_box(lock_storages(uses).unwrap());
    });
    measure("lock_storages: a.add_(a)", MANY, || {
        let uses = [(&a, Access::Read), (&a, Access::Read), (&a, Access::Write)];
        black_box(lock_storages(uses).unwrap());
    });

    println!("tensors");
    measure("TensorImpl of an existing storage, 2 dimensions", MANY, || {
        black_box(tensor(a.clone(), &[4, 4]));
    });
    measure("TensorImpl of an existing storage, 4 dimensions", MANY, || {
        black_box(tensor(a.clone(), &[2, 2, 2, 2]));
    });
    measure("TensorImpl with a new storage of 64 bytes", MANY, || {
        black_box(tensor(storage(64), &[4, 4]));
    });
    let x = tensor(a.clone(), &[4, 4]);
    measure("TensorImpl::meta (a copy)", MANY, || {
        black_box(x.meta());
    });
    measure("TensorImpl::key_set", MANY, || {
        black_box(black_box(&x).key_set());
    });
    measure("TensorImpl::with_meta, numel", MANY, || {
        black_box(black_box(&x).with_meta(TensorMeta::numel));
    });

    println!("memory, allocated and freed");
    let cache = get_default_cpu_allocator();
    for (nbytes, calls) in [(64, MANY), (4096, MANY), (1 << 20, 2_000), (4_000_000, 200)] {
        let touch = |data: *mut u8| {
            // SAFETY: the callers pass a new block of `nbytes` bytes that nothing else uses.
            unsafe { data.write_bytes(1, nbytes) };
            black_box(data);
        };
        measure(&format!("{nbytes} bytes from the cache"), calls, || {
            black_box(cache.allocate(nbytes).unwrap());
        });
        measure(&format!("{nbytes} bytes from the system"), calls, || {
            let data = SystemAllocator.allocate(nbytes).unwrap();
            // SAFETY: the block is new and has this size.
            unsafe { SystemAllocator.deallocate(black_box(data), nbytes) };
        });
        measure(&format!("{nbytes} bytes from the cache, written once"), calls, || {
            touch(cache.allocate(nbytes).unwrap().mutable_get());
        });
        measure(&format!("{nbytes} bytes from the system, written once"), calls, || {
            let data = SystemAllocator.allocate(nbytes).unwrap();
            touch(data.as_ptr());
            // SAFETY: the block is new and has this size.
            unsafe { SystemAllocator.deallocate(data, nbytes) };
        });
    }

    println!("eight threads at the same time");
    measure_on_threads("lock_storages: 1 read of the same storage", MANY / 10, || {
        black_box(lock_storages([(&a, Access::Read)]).unwrap());
    });
    measure_on_threads("lock_storages: 1 write of a storage per call", MANY / 10, || {
        let own = storage(64);
        black_box(lock_storages([(&own, Access::Write)]).unwrap());
    });
    measure_on_threads("4096 bytes from the cache", MANY / 10, || {
        black_box(cache.allocate(4096).unwrap());
    });
    measure_on_threads("4096 bytes from the system", MANY / 10, || {
        let data = SystemAllocator.allocate(4096).unwrap();
        // SAFETY: the block is new and has this size.
        unsafe { SystemAllocator.deallocate(black_box(data), 4096) };
    });
}
