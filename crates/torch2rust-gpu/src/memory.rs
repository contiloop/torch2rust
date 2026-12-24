// SPDX-License-Identifier: BSD-3-Clause

//! The memory behind a tensor, and who still owns it.
//!
//! A command can wait in the queue while the tensors that it uses are dropped. So it refers to the
//! [`Block`] and not to the tensor, and remembers the owner of that time ([`Hold`]). As soon as this
//! owner is gone, nobody can read what was written for it: a storage has one owner, which all its
//! tensors share, whether they are views, saved for a backward pass or kept by a hook. A block that
//! has a new owner by then is no problem, because the new one never sees old elements on purpose.

use crate::stream::foreign_memory;
use std::any::Any;
use std::fmt::Debug;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use torch2rust_c10::{DataPtr, Device, Result};

/// A block of memory as the stream of its device knows it.
pub(crate) trait Block: Any + Debug + Send + Sync {
    fn owners(&self) -> &Owners;

    fn nbytes(&self) -> usize;

    /// Takes the block back from its owner, who is the last one that could reach the elements.
    fn free(self: Arc<Self>);
}

/// Counts the owners that a block had and lost, and the commands that wrote to it.
#[derive(Debug, Default)]
pub(crate) struct Owners {
    lost: AtomicU64,
    writes: AtomicU64,
}

impl Owners {
    /// The queue calls this for everything that changes the block. Its lock makes sure that no count is lost.
    pub fn count_write(&self) {
        self.writes.store(self.writes.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
    }
}

/// What the `DataPtr` of a tensor on a GPU owns.
#[derive(Debug)]
struct Memory {
    block: Arc<dyn Block>,
    owner: u64,
}

impl Drop for Memory {
    fn drop(&mut self) {
        // Everything that this owner did with the memory happened before whoever sees the new count.
        self.block.owners().lost.fetch_add(1, Ordering::Release);
        self.block.clone().free();
    }
}

/// Gives a block to a new owner. No one else may own it.
pub(crate) fn own(block: Arc<dyn Block>, device: Device) -> DataPtr {
    let owner = block.owners().lost.load(Ordering::Acquire);
    DataPtr::opaque(Box::new(Memory { block, owner }), device)
}

fn memory_of(memory: &DataPtr) -> Result<&Memory> {
    memory.context::<Memory>().ok_or_else(foreign_memory)
}

/// The block behind the memory of a tensor.
pub(crate) fn block_of(memory: &DataPtr) -> Result<&dyn Block> {
    memory_of(memory).map(|memory| &*memory.block)
}

/// A block and one of its owners. It keeps the block but not the owner.
#[derive(Debug, Clone)]
pub(crate) struct Hold {
    pub block: Arc<dyn Block>,
    owner: u64,
}

impl Hold {
    pub fn new(memory: &DataPtr) -> Result<Hold> {
        let memory = memory_of(memory)?;
        Ok(Hold { block: memory.block.clone(), owner: memory.owner })
    }

    /// Whether the owner still exists, so that somebody may read the elements some day. Once this is
    /// false it stays false.
    pub fn is_owned(&self) -> bool {
        self.block.owners().lost.load(Ordering::Acquire) == self.owner
    }

    pub fn is_same_block(&self, other: &Hold) -> bool {
        std::ptr::addr_eq(Arc::as_ptr(&self.block), Arc::as_ptr(&other.block))
    }

    pub fn is_same_owner(&self, other: &Hold) -> bool {
        self.owner == other.owner && self.is_same_block(other)
    }
}

/// Recognizes the memory of a tensor later, as long as the same owner has it and no command has written to
/// it. It keeps nothing alive.
#[derive(Debug)]
pub(crate) struct Mark {
    block: Weak<dyn Block>,
    owner: u64,
    writes: u64,
}

impl Mark {
    pub fn new(memory: &DataPtr) -> Result<Mark> {
        let Memory { block, owner } = memory_of(memory)?;
        let writes = block.owners().writes.load(Ordering::Relaxed);
        Ok(Mark { block: Arc::downgrade(block), owner: *owner, writes })
    }

    /// Whether the owner still has the block as it was.
    pub fn is_current(&self) -> bool {
        self.block.upgrade().is_some_and(|block| {
            let Owners { lost, writes } = block.owners();
            let (lost, writes) = (lost.load(Ordering::Acquire), writes.load(Ordering::Relaxed));
            (lost, writes) == (self.owner, self.writes)
        })
    }

    pub fn is_on(&self, memory: &DataPtr) -> bool {
        // The address belongs to the block until the last mark is gone, so no other one can have it.
        memory_of(memory).is_ok_and(|Memory { block, owner }| {
            std::ptr::addr_eq(self.block.as_ptr(), Arc::as_ptr(block))
                && self.owner == *owner
                && self.writes == block.owners().writes.load(Ordering::Relaxed)
        })
    }
}

/// The block as the type that its stream made.
pub(crate) fn downcast<B: Block>(block: &dyn Block) -> Result<&B> {
    (block as &dyn Any).downcast_ref().ok_or_else(foreign_memory)
}
