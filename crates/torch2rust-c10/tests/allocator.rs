// SPDX-License-Identifier: BSD-3-Clause

//! The caching CPU allocator.

mod common;

use common::within;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use torch2rust_c10::alignment::ALIGNMENT;
use torch2rust_c10::cpu_caching_allocator::{
    CPUCachingAllocator, DEFAULT_MAX_CACHED_BYTES, size_class,
};
use torch2rust_c10::{
    Allocator, DataPtr, DeviceType, ErrorKind, RawAllocator, SystemAllocator, get_allocator,
    get_cpu_allocator, get_default_cpu_allocator, set_allocator,
};

const LIMIT: Duration = Duration::from_secs(30);

/// Counts what the system gives out and fails on demand.
#[derive(Default)]
struct TestAllocator {
    live: AtomicUsize,
    calls: AtomicUsize,
    /// How many of the next calls fail.
    failures: AtomicUsize,
    /// Fails while more than this many blocks are out, as a full memory does.
    capacity: AtomicUsize,
}

// SAFETY: every block comes from `SystemAllocator`.
unsafe impl RawAllocator for &'static TestAllocator {
    fn allocate(&self, nbytes: usize) -> Option<NonNull<u8>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let fail = self
            .failures
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok();
        let capacity = self.capacity.load(Ordering::SeqCst);
        if fail || (capacity != 0 && self.live.load(Ordering::SeqCst) >= capacity) {
            return None;
        }
        self.live.fetch_add(1, Ordering::SeqCst);
        SystemAllocator.allocate(nbytes)
    }

    unsafe fn deallocate(&self, data: NonNull<u8>, nbytes: usize) {
        self.live.fetch_sub(1, Ordering::SeqCst);
        // SAFETY: the caller passes on what `allocate` returned for `nbytes`.
        unsafe { SystemAllocator.deallocate(data, nbytes) }
    }
}

type TestCache = CPUCachingAllocator<&'static TestAllocator>;

/// Allocators live as long as the program, so a test leaks its own.
fn cache(max_cached_bytes: usize) -> (&'static TestAllocator, &'static TestCache) {
    let raw: &'static TestAllocator = Box::leak(Box::default());
    (raw, Box::leak(Box::new(CPUCachingAllocator::new(raw, max_cached_bytes))))
}

fn address(data: &DataPtr) -> usize {
    data.get().addr()
}

#[test]
fn freed_memory_is_used_again() {
    let (raw, cache) = cache(1 << 20);
    let first = cache.allocate(1000).unwrap();
    let old = address(&first);
    drop(first);
    assert_eq!(cache.stats().cached_blocks, 1);
    // Another size of the same class fits as well.
    let second = cache.allocate(900).unwrap();
    assert_eq!(address(&second), old);
    let third = cache.allocate(1000).unwrap();
    assert_ne!(address(&third), old);
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses), (1, 2));
    assert_eq!((stats.cached_blocks, stats.cached_bytes), (0, 0));
    assert_eq!(stats.allocated_bytes, 2 * size_class(1000));
    assert_eq!(raw.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn addresses_are_aligned() {
    let (_, cache) = cache(1 << 20);
    for nbytes in (1..300).chain([4095, 4096, 4097, 1 << 20, (1 << 20) + 1]) {
        for _ in 0..2 {
            let data = cache.allocate(nbytes).unwrap();
            assert_eq!(address(&data) % ALIGNMENT, 0, "{nbytes} bytes");
            assert!(data.nbytes() >= nbytes);
            assert_eq!(data.device().device_type(), DeviceType::CPU);
        }
    }
}

#[test]
fn size_classes_are_tight_and_ordered() {
    let mut previous = 0;
    for nbytes in
        (1..20_000).chain((15..40).flat_map(|bit| [(1 << bit) - 1, 1 << bit, (1 << bit) + 1]))
    {
        let class = size_class(nbytes);
        assert!(class >= nbytes && class.is_multiple_of(ALIGNMENT), "{nbytes} -> {class}");
        assert_eq!(size_class(class), class, "{nbytes}");
        assert!(class <= ALIGNMENT.max(nbytes + nbytes / 4 + ALIGNMENT), "{nbytes} -> {class}");
        assert!(class >= previous, "{nbytes}");
        previous = class;
    }
}

#[test]
fn an_empty_allocation_has_a_device_but_no_address() {
    let (raw, cache) = cache(1 << 20);
    let data = cache.allocate(0).unwrap();
    assert!(data.is_null() && data.get().is_null());
    assert_eq!(data.device().device_type(), DeviceType::CPU);
    drop(data);
    assert_eq!(raw.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn the_cache_stays_within_its_bound() {
    let bound = 10 * size_class(4096);
    let (raw, cache) = cache(bound);
    let blocks: Vec<_> = (0..40).map(|_| cache.allocate(4096).unwrap()).collect();
    for block in blocks {
        drop(block);
        assert!(cache.stats().cached_bytes <= bound);
    }
    let kept = cache.stats().cached_blocks;
    assert_eq!(kept, 10);
    assert_eq!(raw.live.load(Ordering::SeqCst), kept);
    // Larger than the whole cache: goes back at once and evicts nothing.
    drop(cache.allocate(2 * bound).unwrap());
    assert_eq!(cache.stats().cached_blocks, kept);
}

#[test]
fn a_new_size_replaces_the_oldest_blocks() {
    let bound = 4 * size_class(4096);
    let (_, cache) = cache(bound);
    let old: Vec<_> = (0..4).map(|_| cache.allocate(4096).unwrap()).collect();
    drop(old);
    drop(cache.allocate(8192).unwrap());
    let stats = cache.stats();
    assert_eq!((stats.cached_bytes, stats.cached_blocks), (bound, 3));
    // The new size is served from the cache from now on.
    drop(cache.allocate(8192).unwrap());
    assert_eq!(cache.stats().hits, 1);
}

#[test]
fn the_bound_can_change() {
    let (raw, cache) = cache(1 << 20);
    let blocks: Vec<_> = (0..8).map(|_| cache.allocate(4096).unwrap()).collect();
    drop(blocks);
    cache.set_max_cached_bytes(2 * size_class(4096));
    assert_eq!(cache.stats().cached_blocks, 2);
    cache.set_max_cached_bytes(0);
    assert_eq!(raw.live.load(Ordering::SeqCst), 0);
    drop(cache.allocate(4096).unwrap());
    assert_eq!(cache.stats().cached_blocks, 0);
}

#[test]
fn empty_cache_returns_everything_that_is_unused() {
    let (raw, cache) = cache(1 << 20);
    let kept = cache.allocate(64).unwrap();
    drop((cache.allocate(64).unwrap(), cache.allocate(5000).unwrap()));
    assert_eq!(raw.live.load(Ordering::SeqCst), 3);
    cache.empty_cache();
    assert_eq!(raw.live.load(Ordering::SeqCst), 1);
    assert_eq!((cache.stats().cached_bytes, cache.stats().cached_blocks), (0, 0));
    drop(kept);
    assert_eq!(cache.stats().allocated_bytes, 0);
}

#[test]
fn a_failed_allocation_empties_the_cache_and_tries_again() {
    let (raw, cache) = cache(1 << 20);
    let blocks: Vec<_> = (0..3).map(|_| cache.allocate(4096).unwrap()).collect();
    drop(blocks);
    // The memory is full as long as the cache keeps its three blocks.
    raw.capacity.store(3, Ordering::SeqCst);
    let data = cache.allocate(1 << 16).unwrap();
    assert!(!data.is_null());
    assert_eq!(raw.live.load(Ordering::SeqCst), 1);
    assert_eq!(cache.stats().cached_blocks, 0);
}

#[test]
fn a_second_failure_is_out_of_memory() {
    let (raw, cache) = cache(1 << 20);
    raw.failures.store(2, Ordering::SeqCst);
    let error = cache.allocate(4096).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);
    assert!(error.message().contains("4096"), "{error}");
    assert_eq!(raw.calls.load(Ordering::SeqCst), 2);
    assert_eq!(cache.stats().allocated_bytes, 0);
    assert!(cache.allocate(4096).is_ok(), "the allocator works on after a failure");
}

#[test]
fn impossible_sizes_are_errors() {
    let huge = get_cpu_allocator().allocate(isize::MAX as usize - 1000).unwrap_err();
    assert_eq!(huge.kind(), ErrorKind::OutOfMemory);
    // The original reports a size that is negative as a signed number as a plain error.
    let negative = get_cpu_allocator().allocate(usize::MAX).unwrap_err();
    assert_eq!(negative.kind(), ErrorKind::Runtime);
}

#[test]
fn many_threads_never_share_a_block() {
    let (raw, cache) = cache(1 << 22);
    within(LIMIT, move || {
        std::thread::scope(|scope| {
            for thread in 0..8u8 {
                scope.spawn(move || {
                    let mut held = Vec::new();
                    for i in 0..4000usize {
                        let nbytes = [64, 100, 4096, 30_000][i % 4];
                        let mut data = cache.allocate(nbytes).unwrap();
                        let bytes = data.mutable_get();
                        // SAFETY: the block has `nbytes` bytes and belongs to this thread alone.
                        unsafe { bytes.write_bytes(thread, nbytes) };
                        held.push((data, nbytes));
                        if held.len() > 16 {
                            let (data, nbytes) = held.swap_remove(i % 16);
                            // SAFETY: as above; the bytes were written when it was allocated.
                            let bytes = unsafe { std::slice::from_raw_parts(data.get(), nbytes) };
                            assert!(bytes.iter().all(|byte| *byte == thread));
                        }
                    }
                });
            }
        });
        let stats = cache.stats();
        assert_eq!(stats.allocated_bytes, 0);
        assert_eq!(stats.hits + stats.misses, 32_000);
        assert!(stats.cached_bytes <= 1 << 22);
        cache.empty_cache();
        assert_eq!(raw.live.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn a_block_can_be_freed_by_another_thread() {
    let (raw, cache) = cache(1 << 20);
    within(LIMIT, move || {
        for _ in 0..100 {
            let data = cache.allocate(4096).unwrap();
            std::thread::spawn(move || drop(data)).join().unwrap();
        }
        // The block is found again although it was freed elsewhere.
        assert_eq!(raw.calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats().allocated_bytes, 0);
    });
}

#[test]
fn fresh_memory_is_zero_and_copies_are_checked() {
    let (_, cache) = cache(0);
    let mut dest = cache.allocate(100).unwrap();
    let mut src = cache.allocate(100).unwrap();
    // SAFETY: the block has 100 bytes and nothing else uses it.
    let bytes = unsafe { std::slice::from_raw_parts_mut(src.mutable_get(), 100) };
    assert!(bytes.iter().all(|byte| *byte == 0));
    bytes.fill(3);
    cache.copy_data(&mut dest, &src, 50).unwrap();
    // SAFETY: as above, for the other block.
    let copied = unsafe { std::slice::from_raw_parts(dest.get(), 100) };
    assert_eq!((copied[49], copied[50]), (3, 0));
    assert!(cache.copy_data(&mut dest, &src, 1 << 20).is_err());
    let opaque = DataPtr::opaque(Box::new(()), DeviceType::MPS.into());
    assert!(cache.copy_data(&mut dest, &opaque, 1).is_err());
    assert!(!cache.clone_data(&src, 100).unwrap().is_null());
}

#[test]
fn a_higher_priority_replaces_the_allocator_of_a_device() {
    let device = DeviceType::PrivateUse1;
    assert_eq!(get_allocator(device).err().unwrap().kind(), ErrorKind::Runtime);
    let (_, first) = cache(0);
    let (_, second) = cache(0);
    let is = |allocator: &'static TestCache| {
        std::ptr::addr_eq(get_allocator(device).unwrap(), allocator)
    };
    set_allocator(device, first, 1);
    assert!(is(first));
    set_allocator(device, second, 0);
    assert!(is(first));
    set_allocator(device, second, 1);
    assert!(is(second));
    assert!(get_allocator(DeviceType::CPU).is_ok(), "the CPU has an allocator from the start");
}

#[test]
fn the_default_allocator_has_the_documented_bound() {
    let allocator = get_default_cpu_allocator();
    assert_eq!(DEFAULT_MAX_CACHED_BYTES, 1 << 30);
    assert_eq!(allocator.max_cached_bytes(), DEFAULT_MAX_CACHED_BYTES);
    assert!(std::ptr::addr_eq(get_cpu_allocator(), allocator));
}
