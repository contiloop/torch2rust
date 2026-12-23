// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/impl/alloc_cpu.h (missing: mi_malloc_wrapper)
//   partial c10/core/impl/alloc_cpu.cpp (missing: caffe2_cpu_allocator_do_junk_fill, transparent huge pages, NUMAMove)

//! CPU memory from Rust's allocator.

use crate::alignment::ALIGNMENT;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;

/// Where a caching allocator gets its memory. Tests replace it with one that fails.
///
/// # Safety
/// A block from `allocate` has `nbytes` initialized bytes, starts at a multiple of [`ALIGNMENT`],
/// and belongs to the caller alone until it goes back through `deallocate`, on any thread.
pub unsafe trait RawAllocator: Send + Sync + 'static {
    /// Returns `nbytes` zeroed bytes, or `None` when the memory is exhausted. `nbytes` is not zero.
    fn allocate(&self, nbytes: usize) -> Option<NonNull<u8>>;

    /// Gives memory back.
    ///
    /// # Safety
    /// `data` came from [`RawAllocator::allocate`] of the same allocator with the same `nbytes`,
    /// and nothing uses it any more.
    unsafe fn deallocate(&self, data: NonNull<u8>, nbytes: usize);
}

/// Rust's global allocator.
///
/// The memory is zeroed because safe code can read a tensor that nothing was written to, and
/// reading uninitialized memory is undefined in Rust. For large blocks that costs nothing: the
/// operating system hands out zeroed pages, and they stay unused until something touches them.
///
/// This works only through the C function `calloc`, which Rust uses for small alignments and
/// replaces with a write to every page for larger ones. So a block is requested with the small
/// alignment and [`ALIGNMENT`] spare bytes. The byte before the returned address holds the distance
/// to the start of the block.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemAllocator;

/// The alignment that `calloc` guarantees on 64-bit platforms.
const BLOCK_ALIGNMENT: usize = 16;

fn block_layout(nbytes: usize) -> Option<Layout> {
    Layout::from_size_align(nbytes.checked_add(ALIGNMENT)?, BLOCK_ALIGNMENT).ok()
}

// SAFETY: the comments inside explain why the bytes are there and aligned. `alloc_zeroed`
// initializes them, and Rust's allocator accepts a block from any thread.
unsafe impl RawAllocator for SystemAllocator {
    fn allocate(&self, nbytes: usize) -> Option<NonNull<u8>> {
        let layout = block_layout(nbytes)?;
        // SAFETY: the layout has at least `ALIGNMENT` bytes, so its size is not zero.
        let block = NonNull::new(unsafe { alloc_zeroed(layout) })?;
        // Between 16 and 64, because the block is aligned to 16.
        let distance = ALIGNMENT - block.addr().get() % ALIGNMENT;
        // SAFETY: the block has `nbytes + ALIGNMENT` bytes and `distance <= ALIGNMENT`, so `data`
        // and the `nbytes` after it lie inside. `distance` is at least 1, so the byte before
        // `data` lies inside as well, and nobody else knows the block yet.
        unsafe {
            let data = block.add(distance);
            data.sub(1).write(distance as u8);
            Some(data)
        }
    }

    unsafe fn deallocate(&self, data: NonNull<u8>, nbytes: usize) {
        let layout = block_layout(nbytes).expect("allocate accepted the same size");
        // SAFETY: the caller promises that `data` came from `allocate` with this size, which wrote
        // the distance to the start of the block before it. The caller was given only the bytes
        // from `data` on, so the distance is unchanged.
        unsafe {
            let distance = usize::from(data.sub(1).read());
            dealloc(data.sub(distance).as_ptr(), layout);
        }
    }
}
