// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/mps/MPSAllocator.h
//   replaced aten/src/ATen/mps/MPSAllocator.mm
//   replaced aten/src/ATen/mps/MPSAllocatorInterface.h

//! The memory of the GPU, with a cache of freed blocks.
//!
//! Blocks have size classes, those of the cache on the CPU. A freed block goes to the front of the
//! list of its class at once, even if commands that use it have not run yet: the next owner uses it
//! only in later commands, and commands run in order. When the CPU wants to write to memory
//! directly, it needs a block that no command uses ([`MPSAllocator::allocate_unused`]).
//!
//! Small blocks are parts of larger buffers, because a buffer takes at least a page of 16 KiB.
//!
//! The Metal buffers belong to the allocator and not to the tensors. So a buffer outlives the
//! commands that use it, even if the tensor is gone, and only [`MPSAllocator::release_unused`] gives
//! buffers back. Whoever calls that waits for the commands first.

use super::mps_stream::{Buffer, Device};
use crate::memory::{self, Owners};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use torch2rust_c10::cpu_caching_allocator::size_class;
use torch2rust_c10::{Allocator, DataPtr, DeviceType, Result, torch_check, torch_error};

/// Blocks up to this size are cut from slabs.
const MAX_SMALL: usize = 64 << 10;
const SLAB: usize = 4 << 20;
const PAGE: usize = 16 << 10;

/// How much more memory than Metal recommends may be in use, as in the original
/// (`PYTORCH_MPS_HIGH_WATERMARK_RATIO`). Beyond it, the whole machine would start to swap.
static HIGH_WATERMARK_RATIO: AtomicU64 = AtomicU64::new(1.7f64.to_bits());

pub(super) fn set_fraction(fraction: f64) {
    HIGH_WATERMARK_RATIO.store(fraction.to_bits(), Ordering::Relaxed);
}

/// A buffer of Metal, which has one block or many.
#[derive(Debug)]
struct Slab {
    buffer: Buffer,
    /// How many blocks belong to tensors now.
    used_blocks: AtomicUsize,
}

/// A part of a buffer, and which commands use it. The numbers stay with the block when it is freed.
/// Only the stream changes them, under the lock of its queue.
#[derive(Debug)]
pub(super) struct Block {
    slab: Arc<Slab>,
    offset: usize,
    nbytes: usize,
    owners: Owners,
    pub usage: Usage,
}

/// See [`super::mps_stream`] for what the numbers count.
#[derive(Debug, Default)]
pub(super) struct Usage {
    /// The epoch of the last command that wrote to the block, and of the last that read it.
    pub written: AtomicU64,
    pub read: AtomicU64,
    /// The submission of the last command that used the block, and of the last that wrote to it.
    pub submission: AtomicU64,
    pub written_in: AtomicU64,
}

impl Block {
    fn new(slab: Arc<Slab>, offset: usize, nbytes: usize) -> Arc<Block> {
        let (owners, usage) = (Owners::default(), Usage::default());
        Arc::new(Block { slab, offset, nbytes, owners, usage })
    }

    pub fn buffer(&self) -> &Buffer {
        &self.slab.buffer
    }

    /// Where the block starts in its buffer.
    pub fn offset(&self) -> usize {
        self.offset
    }
}

impl memory::Block for Block {
    fn owners(&self) -> &Owners {
        &self.owners
    }

    fn nbytes(&self) -> usize {
        self.nbytes
    }

    fn free(self: Arc<Self>) {
        ALLOCATOR.free(self);
    }
}

/// The block behind the memory of a tensor.
pub(super) fn block_of(memory: &DataPtr) -> Result<&Block> {
    memory::downcast(memory::block_of(memory)?)
}

#[derive(Default)]
struct Pool {
    /// Unused blocks by their size, the most recently freed ones last.
    free: HashMap<usize, Vec<Arc<Block>>>,
    /// The slab from which new small blocks are cut, and how much of it is used up.
    open: Option<(Arc<Slab>, usize)>,
    /// The sizes of all buffers.
    reserved: usize,
    /// The sizes of all blocks that belong to tensors.
    allocated: usize,
    peak_allocated: usize,
    peak_reserved: usize,
    total_allocated: usize,
    total_freed: usize,
}

pub(crate) struct MPSAllocator {
    pool: Mutex<Option<Pool>>,
}

pub(crate) static ALLOCATOR: MPSAllocator = MPSAllocator { pool: Mutex::new(None) };

impl MPSAllocator {
    fn with_pool<R>(&self, body: impl FnOnce(&mut Pool) -> R) -> R {
        body(self.pool.lock().get_or_insert_default())
    }

    /// `None` when there is not enough memory. Takes no other lock.
    fn allocate_where(
        &self,
        device: &Device,
        nbytes: usize,
        fits: impl Fn(&Block) -> bool,
    ) -> Option<DataPtr> {
        let class = size_class(nbytes);
        let block = self.with_pool(|pool| {
            let free = pool.free.get_mut(&class);
            let block = free.and_then(|free| {
                let place = free.iter().rposition(|block| fits(block))?;
                Some(if place + 1 == free.len() { free.pop()? } else { free.remove(place) })
            });
            let block = block.or_else(|| pool.new_block(device, class))?;
            pool.allocated += class;
            pool.total_allocated = pool.total_allocated.saturating_add(class);
            pool.peak_allocated = pool.peak_allocated.max(pool.allocated);
            pool.peak_reserved = pool.peak_reserved.max(pool.reserved);
            block.slab.used_blocks.fetch_add(1, Ordering::Relaxed);
            Some(block)
        })?;
        Some(memory::own(block, torch2rust_c10::Device::new(DeviceType::MPS, 0)))
    }

    /// Memory for a call from inside the queue, which cannot wait for itself.
    pub fn allocate_unused(
        &self,
        device: &Device,
        nbytes: usize,
        completed: u64,
    ) -> Option<DataPtr> {
        self.allocate_where(device, nbytes, |block| {
            block.usage.submission.load(Ordering::Relaxed) <= completed
        })
    }

    fn free(&self, block: Arc<Block>) {
        self.with_pool(|pool| {
            block.slab.used_blocks.fetch_sub(1, Ordering::Relaxed);
            pool.allocated -= block.nbytes;
            pool.total_freed = pool.total_freed.saturating_add(block.nbytes);
            pool.free.entry(block.nbytes).or_default().push(block);
        });
    }

    /// Gives unused buffers back to the system. Call it only while no command is on its way.
    pub fn release_unused(&self) {
        let released = self.with_pool(|pool| {
            let is_used = |slab: &Slab| slab.used_blocks.load(Ordering::Relaxed) > 0;
            if pool.open.as_ref().is_some_and(|(slab, _)| !is_used(slab)) {
                pool.open = None;
            }
            let is_open = |slab: &Arc<Slab>| {
                pool.open.as_ref().is_some_and(|(open, _)| Arc::ptr_eq(open, slab))
            };
            let mut released = Vec::new();
            for free in pool.free.values_mut() {
                released.extend(
                    free.extract_if(.., |block| !is_used(&block.slab) && !is_open(&block.slab)),
                );
            }
            // Many small blocks share a slab, which goes with the last of them.
            let mut slabs: Vec<Arc<Slab>> =
                released.into_iter().map(|block: Arc<Block>| block.slab.clone()).collect();
            slabs.sort_by_key(|slab| Arc::as_ptr(slab).addr());
            slabs.dedup_by(|a, b| Arc::ptr_eq(a, b));
            pool.reserved -= slabs.iter().map(|slab| slab.buffer.nbytes()).sum::<usize>();
            slabs
        });
        // Outside the lock, because this can take long.
        drop(released);
    }

    /// The bytes that tensors use, rounded up to the sizes of their blocks.
    pub fn stats(&self) -> [usize; 6] {
        self.with_pool(|p| {
            [
                p.allocated,
                p.peak_allocated,
                p.reserved,
                p.peak_reserved,
                p.total_allocated,
                p.total_freed,
            ]
        })
    }

    pub fn reset_totals(&self) {
        self.with_pool(|p| {
            p.total_allocated = 0;
            p.total_freed = 0;
        });
    }

    pub fn reset_peaks(&self) {
        self.with_pool(|p| {
            p.peak_allocated = p.allocated;
            p.peak_reserved = p.reserved;
        });
    }

    pub fn current_allocated_memory(&self) -> usize {
        self.with_pool(|pool| pool.allocated)
    }

    /// The bytes of all buffers, in use or not.
    pub fn driver_allocated_memory(&self) -> usize {
        self.with_pool(|pool| pool.reserved)
    }
}

impl Pool {
    fn new_block(&mut self, device: &Device, class: usize) -> Option<Arc<Block>> {
        if class > MAX_SMALL {
            let slab = self.new_slab(device, class.checked_next_multiple_of(PAGE)?)?;
            return Some(Block::new(slab, 0, class));
        }
        let (slab, offset) = match self.open.take() {
            Some((slab, offset)) if offset + class <= slab.buffer.nbytes() => (slab, offset),
            // What is left of the old slab is lost until all its blocks are free.
            _ => (self.new_slab(device, SLAB)?, 0),
        };
        self.open = Some((slab.clone(), offset + class));
        Some(Block::new(slab, offset, class))
    }

    fn new_slab(&mut self, device: &Device, nbytes: usize) -> Option<Arc<Slab>> {
        let ratio = f64::from_bits(HIGH_WATERMARK_RATIO.load(Ordering::Relaxed));
        let limit = device.recommended_max_memory() as f64 * ratio;
        if ratio != 0.0 && (self.reserved.checked_add(nbytes)?) as f64 > limit {
            return None;
        }
        let buffer = device.new_buffer(nbytes)?;
        self.reserved += buffer.nbytes();
        Some(Arc::new(Slab { buffer, used_blocks: AtomicUsize::new(0) }))
    }
}

impl Allocator for MPSAllocator {
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr> {
        let mps = torch2rust_c10::Device::new(DeviceType::MPS, 0);
        if nbytes == 0 {
            return Ok(DataPtr::null(mps));
        }
        let device = super::driver::device()?;
        if let Some(memory) = self.allocate_where(device, nbytes, |_| true) {
            return Ok(memory);
        }
        super::driver::empty_cache();
        self.allocate_where(device, nbytes, |_| true).ok_or_else(|| {
            torch_error!(
                OutOfMemory,
                "MPS backend out of memory: tried to allocate {nbytes} bytes while tensors use {} \
                 bytes",
                self.current_allocated_memory()
            )
        })
    }

    fn copy_data(&self, dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let (to, from) = (memory::block_of(dest)?.nbytes(), memory::block_of(src)?.nbytes());
        torch_check!(
            count <= to && count <= from,
            "cannot copy {count} bytes from {from} bytes to {to} bytes"
        );
        crate::native::copy::copy_bytes(src, dest, count)
    }

    fn empty_cache(&self) {
        super::driver::empty_cache();
    }
}
