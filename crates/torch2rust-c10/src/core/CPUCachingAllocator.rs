// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced c10/mobile/CPUCachingAllocator.h
//   replaced c10/mobile/CPUCachingAllocator.cpp

//! A CPU allocator that keeps freed memory for the next tensor of about the same size.
//!
//! The original has a cache only for mobile builds, without a bound and with one global lock. This
//! one is new. Freed blocks wait in bins by size class. The bins are split into shards, and each
//! thread uses one of them first, so that threads rarely meet at a lock. When the cache would
//! exceed its bound, the blocks that have waited longest go back to the system.

use crate::alignment::ALIGNMENT;
use crate::allocator::default_copy_data;
use crate::{
    Allocator, DataPtr, Deallocator, DeviceType, RawAllocator, Result, torch_check, torch_error,
};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// How much unused memory [`crate::get_default_cpu_allocator`] keeps: 1 GiB.
pub const DEFAULT_MAX_CACHED_BYTES: usize = 1 << 30;

const NUM_SHARDS: usize = 16;

/// Up to this size, every multiple of the alignment is a class.
const LINEAR_BYTES: usize = 4 * ALIGNMENT;
/// Larger blocks are never cached.
const MAX_CLASS_BYTES: usize = 1 << 40;
/// Above `LINEAR_BYTES`, each doubling has four classes.
const NUM_CLASSES: usize =
    LINEAR_BYTES / ALIGNMENT + 4 * (MAX_CLASS_BYTES.ilog2() - LINEAR_BYTES.ilog2()) as usize;

/// The size of the block for a request of `nbytes` bytes, at most a quarter larger beyond the
/// smallest sizes.
pub const fn size_class(nbytes: usize) -> usize {
    let step = if nbytes <= LINEAR_BYTES || nbytes > MAX_CLASS_BYTES {
        ALIGNMENT
    } else {
        1 << ((nbytes - 1).ilog2() - 2)
    };
    match nbytes {
        0 => ALIGNMENT,
        // A request near the end of the address space stays as it is; the system refuses it.
        _ => match nbytes.checked_next_multiple_of(step) {
            Some(class) => class,
            None => nbytes,
        },
    }
}

/// The bin of a size class, or `None` for a size that is not cached.
fn bin_of(class: usize) -> Option<usize> {
    if class <= LINEAR_BYTES {
        return Some(class / ALIGNMENT - 1);
    }
    if class > MAX_CLASS_BYTES {
        return None;
    }
    let doubling = (class - 1).ilog2();
    let quarter = (class - 1 - (1 << doubling)) >> (doubling - 2);
    Some(LINEAR_BYTES / ALIGNMENT + 4 * (doubling - LINEAR_BYTES.ilog2()) as usize + quarter)
}

/// An unused block.
struct Block {
    data: NonNull<u8>,
    nbytes: usize,
    /// The time of the clock at which it was freed.
    freed_at: u64,
}

// SAFETY: a block in the cache is owned by the cache alone, and the memory is not tied to the
// thread that used it.
unsafe impl Send for Block {}

struct Shard {
    bins: [VecDeque<Block>; NUM_CLASSES],
    cached_bytes: usize,
    /// How much this shard may cache. The shards take their shares from
    /// [`CPUCachingAllocator::available`] and keep them, so that they rarely need it.
    share: usize,
    /// The number of blocks that were freed into this shard.
    frees: u64,
    hits: u64,
    misses: u64,
    /// Bytes given out minus bytes that came back. A block may come back to another shard than the
    /// one that gave it out, so only the sum over all shards has a meaning, and it wraps.
    allocated_bytes: usize,
}

impl Shard {
    /// The most recently freed block, because the processor's caches may still hold it.
    fn pop(&mut self, bin: usize) -> Option<NonNull<u8>> {
        let block = self.bins[bin].pop_back()?;
        self.cached_bytes -= block.nbytes;
        self.hits += 1;
        self.allocated_bytes = self.allocated_bytes.wrapping_add(block.nbytes);
        Some(block.data)
    }
}

/// Keeps the lock of one shard off the cache line of its neighbour.
#[repr(align(128))]
struct Padded<T>(T);

/// What the allocator has done and holds, for tests and memory reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// Bytes in use by tensors, rounded up to size classes.
    pub allocated_bytes: usize,
    pub cached_bytes: usize,
    pub cached_blocks: usize,
    /// Allocations served from the cache.
    pub hits: u64,
    /// Allocations for which the cache had no block.
    pub misses: u64,
}

pub struct CPUCachingAllocator<R> {
    raw: R,
    shards: [Padded<Mutex<Shard>>; NUM_SHARDS],
    /// The part of `max_cached_bytes` that no shard has taken as its share.
    available: Padded<AtomicUsize>,
    /// Changed only under the lock, so that two changes do not mix.
    max_cached_bytes: AtomicUsize,
    changing_max: Mutex<()>,
    /// Advances with every sixteenth block that a shard gets. Together with the count of the shard
    /// it orders the blocks of one shard exactly and those of different shards roughly.
    clock: Padded<AtomicU64>,
}

const FREES_PER_TICK: u64 = 16;

/// The shard that this thread tries first.
fn home_shard() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static HOME: usize = NEXT.fetch_add(1, Ordering::Relaxed) % NUM_SHARDS;
    }
    HOME.with(|home| *home)
}

impl<R: RawAllocator> CPUCachingAllocator<R> {
    pub const fn new(raw: R, max_cached_bytes: usize) -> CPUCachingAllocator<R> {
        CPUCachingAllocator {
            raw,
            shards: [const {
                Padded(Mutex::new(Shard {
                    bins: [const { VecDeque::new() }; NUM_CLASSES],
                    cached_bytes: 0,
                    share: 0,
                    frees: 0,
                    hits: 0,
                    misses: 0,
                    allocated_bytes: 0,
                }))
            }; NUM_SHARDS],
            available: Padded(AtomicUsize::new(max_cached_bytes)),
            max_cached_bytes: AtomicUsize::new(max_cached_bytes),
            changing_max: Mutex::new(()),
            clock: Padded(AtomicU64::new(0)),
        }
    }

    pub fn max_cached_bytes(&self) -> usize {
        self.max_cached_bytes.load(Ordering::Relaxed)
    }

    /// Changes how much unused memory is kept and releases what exceeds it. 0 turns the cache off.
    pub fn set_max_cached_bytes(&self, max_cached_bytes: usize) {
        let _alone = self.changing_max.lock();
        let old = self.max_cached_bytes.swap(max_cached_bytes, Ordering::Relaxed);
        if let Some(surplus) = old.checked_sub(max_cached_bytes) {
            while self.take_available(surplus, surplus).is_none() {
                self.make_room(surplus);
            }
        } else {
            self.available.0.fetch_add(max_cached_bytes - old, Ordering::Relaxed);
        }
    }

    pub fn stats(&self) -> CacheStats {
        let mut stats = CacheStats::default();
        for shard in &self.shards {
            let shard = shard.0.lock();
            stats.hits += shard.hits;
            stats.misses += shard.misses;
            stats.allocated_bytes = stats.allocated_bytes.wrapping_add(shard.allocated_bytes);
            stats.cached_bytes += shard.cached_bytes;
            stats.cached_blocks += shard.bins.iter().map(VecDeque::len).sum::<usize>();
        }
        stats
    }

    /// Takes a block of the size class out of the cache and counts the request.
    fn take(&self, class: usize) -> Option<NonNull<u8>> {
        let home = home_shard();
        if let Some(bin) = bin_of(class) {
            if let Some(data) = self.shards[home].0.lock().pop(bin) {
                return Some(data);
            }
            // The block may have been freed by another thread. A shard that is busy is skipped.
            for i in 1..NUM_SHARDS {
                let shard = self.shards[(home + i) % NUM_SHARDS].0.try_lock();
                if let Some(data) = shard.and_then(|mut shard| shard.pop(bin)) {
                    return Some(data);
                }
            }
        }
        let mut shard = self.shards[home].0.lock();
        shard.misses += 1;
        shard.allocated_bytes = shard.allocated_bytes.wrapping_add(class);
        None
    }

    /// Puts a block that comes back into the shard of this thread. Returns false when the block
    /// should go back to the system instead.
    fn put(&self, data: NonNull<u8>, nbytes: usize) -> bool {
        let Some(bin) = bin_of(nbytes) else { return false };
        // Another thread may take the room that this one made, so do not try forever.
        for _ in 0..4 {
            let max = self.max_cached_bytes();
            if nbytes > max {
                return false;
            }
            let mut shard = self.shards[home_shard()].0.lock();
            let missing = (shard.cached_bytes + nbytes).saturating_sub(shard.share);
            // More than needed, so that the next blocks do not need the shared counter.
            let taken = if missing == 0 {
                Some(0)
            } else {
                self.take_available(missing, missing.max(max / 64))
            };
            if let Some(taken) = taken {
                shard.share += taken;
                shard.cached_bytes += nbytes;
                shard.allocated_bytes = shard.allocated_bytes.wrapping_sub(nbytes);
                let tick = shard.frees % FREES_PER_TICK;
                let freed_at = self.clock.0.load(Ordering::Relaxed) * FREES_PER_TICK + tick;
                shard.frees += 1;
                if tick == FREES_PER_TICK - 1 {
                    self.clock.0.fetch_add(1, Ordering::Relaxed);
                }
                shard.bins[bin].push_back(Block { data, nbytes, freed_at });
                return true;
            }
            drop(shard);
            self.make_room(nbytes);
        }
        false
    }

    /// Takes between `least` and `most` bytes of the room that no shard has.
    fn take_available(&self, least: usize, most: usize) -> Option<usize> {
        let rest = |available: usize| (available >= least).then(|| available - available.min(most));
        let available =
            self.available.0.try_update(Ordering::Relaxed, Ordering::Relaxed, rest).ok()?;
        Some(available.min(most))
    }

    /// Makes `nbytes` available: first from the shares that shards do not use, then by releasing
    /// the blocks that have waited longest.
    fn make_room(&self, nbytes: usize) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let unused = shard.share - shard.cached_bytes;
            shard.share -= unused;
            self.available.0.fetch_add(unused, Ordering::Relaxed);
        }
        let available = || self.available.0.load(Ordering::Relaxed);
        if available() >= nbytes {
            return;
        }
        // Some more than needed, so that a full cache is not searched for every block.
        let wanted = nbytes.max(self.max_cached_bytes() / 16);
        while available() < wanted {
            let oldest = |shard: &Padded<Mutex<Shard>>| {
                let shard = shard.0.lock();
                shard.bins.iter().filter_map(|bin| Some(bin.front()?.freed_at)).min()
            };
            let Some(oldest) = self.shards.iter().filter_map(oldest).min() else { return };
            // One pass per block would be slow, so each pass takes the oldest eighth.
            let now = self.clock.0.load(Ordering::Relaxed) * FREES_PER_TICK;
            let cutoff = oldest + now.saturating_sub(oldest) / 8;
            self.release_blocks(|block| block.freed_at <= cutoff && available() < wanted);
        }
    }

    /// Gives blocks back to the system, in each bin from the oldest up to the first that
    /// `is_released` keeps.
    fn release_blocks(&self, is_released: impl Fn(&Block) -> bool) {
        for shard in &self.shards {
            let mut released = Vec::new();
            {
                let mut shard = shard.0.lock();
                let Shard { bins, cached_bytes, share, .. } = &mut *shard;
                for blocks in bins {
                    while let Some(block) = blocks.pop_front_if(|block| is_released(block)) {
                        *cached_bytes -= block.nbytes;
                        *share -= block.nbytes;
                        self.available.0.fetch_add(block.nbytes, Ordering::Relaxed);
                        released.push(block);
                    }
                }
            }
            for block in released {
                // SAFETY: the block came from `raw` with this size, and it was in the cache, so
                // nothing uses it.
                unsafe { self.raw.deallocate(block.data, block.nbytes) };
            }
        }
    }
}

impl<R: RawAllocator> Allocator for CPUCachingAllocator<R> {
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr> {
        let device = DeviceType::CPU.into();
        if nbytes == 0 {
            return Ok(DataPtr::null(device));
        }
        torch_check!(
            isize::try_from(nbytes).is_ok(),
            "alloc_cpu() seems to have been called with negative number: {nbytes}"
        );
        let class = size_class(nbytes);
        let data = self.take(class).or_else(|| self.raw.allocate(class)).or_else(|| {
            self.empty_cache();
            self.raw.allocate(class)
        });
        let Some(data) = data else {
            let mut shard = self.shards[home_shard()].0.lock();
            shard.allocated_bytes = shard.allocated_bytes.wrapping_sub(class);
            return Err(torch_error!(
                OutOfMemory,
                "DefaultCPUAllocator: not enough memory: you tried to allocate {nbytes} bytes."
            ));
        };
        // SAFETY: the block has `class` bytes, which the system zeroed when it was new, and it is
        // in no list any more, so the caller alone uses it. `deallocate` below takes it back.
        Ok(unsafe { DataPtr::from_allocator(data, class, device, self) })
    }

    fn copy_data(&self, dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()> {
        default_copy_data(dest, src, count)
    }

    fn empty_cache(&self) {
        self.release_blocks(|_| true);
    }
}

impl<R: RawAllocator> Deallocator for CPUCachingAllocator<R> {
    unsafe fn deallocate(&self, data: NonNull<u8>, nbytes: usize) {
        if self.put(data, nbytes) {
            return;
        }
        {
            let mut shard = self.shards[home_shard()].0.lock();
            shard.allocated_bytes = shard.allocated_bytes.wrapping_sub(nbytes);
        }
        // SAFETY: the caller passes on what `allocate` gave out, which came from `raw` with this
        // size, and nothing uses it any more.
        unsafe { self.raw.deallocate(data, nbytes) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_follow_the_size_classes() {
        let mut nbytes = 1;
        for expected in 0..NUM_CLASSES {
            let class = size_class(nbytes);
            assert_eq!(bin_of(class), Some(expected), "{class}");
            nbytes = class + 1;
        }
        assert_eq!(nbytes, MAX_CLASS_BYTES + 1);
        assert_eq!(bin_of(size_class(nbytes)), None);
    }
}
