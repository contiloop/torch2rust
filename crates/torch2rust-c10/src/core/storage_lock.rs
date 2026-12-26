// SPDX-License-Identifier: BSD-3-Clause

//! Locks the storages of one kernel call. This file has no original: there, using a tensor on
//! several threads while one writes to it is a mistake of the user, but safe Rust must not allow a
//! data race.
//!
//! # Rules for callers
//!
//! - Lock all storages of a kernel with one call, and hold the guard only while the kernel touches
//!   memory. Call no other operation meanwhile; if it uses one of the storages, it fails.
//! - Read the metadata of the tensors first ([`crate::TensorImpl::meta`] returns a copy). After
//!   locking, check it with [`crate::TensorMeta::check_storage_bounds`] or read through
//!   [`StorageGuard::slice`], because another thread may have resized the storage in between.
//!
//! # Why this cannot deadlock
//!
//! Every call takes its locks in the order of the addresses, so calls that hold nothing else cannot
//! wait for each other in a circle. User code can hold a guard, though, because `with_data` runs a
//! closure under it. A call from inside the closure
//!
//! - fails at once when it uses a storage that the thread already holds;
//! - waits as usual for storages with higher addresses than those the thread holds;
//! - looks for a circle while it waits for a lower address, and gives up with an error when it
//!   finds one. Every circle has such a member, because addresses cannot rise all the way around.
//!
//! A closure that waits for another thread in some other way, for example by joining it, is beyond
//! what this can see.

use crate::storage_impl::check_size;
use crate::{
    DataPtr, Element, Error, Result, ScalarType, Storage, StorageImpl, torch_check, torch_error,
    torch_internal_assert,
};
use parking_lot::{Mutex, RwLockReadGuard, RwLockWriteGuard};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::from_ref;
use std::sync::atomic::Ordering;
use std::thread::{self, ThreadId};
use std::time::Duration;

/// How a kernel uses a storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Access {
    Read,
    /// Reading and writing.
    Write,
}

/// An address that the threads of one kernel call share.
///
/// Like a raw pointer, it says nothing about what it points to, and only `unsafe` code can follow
/// it. Unlike a raw pointer, it may move to other threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPtr(*mut u8);

// SAFETY: an address by itself gives access to nothing. Whoever follows it must show that the memory
// is valid and that no other thread uses it in a conflicting way, just as with an address that never
// left its thread. `StorageGuard` keeps the memory in place while the kernel runs.
unsafe impl Send for SharedPtr {}
// SAFETY: as above; a shared reference only gives out the address.
unsafe impl Sync for SharedPtr {}

impl SharedPtr {
    pub const fn new(ptr: *mut u8) -> SharedPtr {
        SharedPtr(ptr)
    }

    #[inline]
    pub const fn get(self) -> *mut u8 {
        self.0
    }

    /// The address `bytes` further on, which need not be inside the same memory.
    #[inline]
    #[must_use]
    pub const fn byte_offset(self, bytes: i64) -> SharedPtr {
        SharedPtr(self.0.wrapping_offset(bytes as isize))
    }
}

/// Holds the locks of a set of storages until it is dropped.
///
/// It stays on the thread that made it. A kernel that runs on several threads passes them the
/// pointers or slices from the guard and waits for them before it drops the guard. A GPU kernel
/// holds the guard while it puts its commands into the queue, which keeps their order afterwards.
pub struct StorageGuard<'a> {
    /// In the order of the addresses.
    entries: SmallVec<[Entry<'a>; 4]>,
    // Fields drop in order. Release every lock before invoking a handler.
    _warnings: crate::warnings::Scope,
    /// Counts this thread as the holder, which another thread could not undo.
    not_send: PhantomData<*const ()>,
}

struct Entry<'a> {
    storage: &'a StorageImpl,
    access: Access,
    lock: Lock<'a>,
}

enum Lock<'a> {
    /// Also for writing to outside memory. The lock then only keeps the pointer in place, and
    /// everybody who uses such a storage shares it.
    Shared(RwLockReadGuard<'a, DataPtr>),
    Exclusive(RwLockWriteGuard<'a, DataPtr>),
}

thread_local! {
    /// The addresses of the storages that this thread holds.
    static HELD: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// A thread that waits for a storage.
struct Blocked {
    thread: ThreadId,
    awaits: usize,
    holds: Vec<usize>,
}

/// Every thread that waits. A thread that gets its locks at once never comes here.
static BLOCKED: Mutex<Vec<Blocked>> = Mutex::new(Vec::new());

/// How long a call that could be part of a circle waits before it looks for one, and how often it
/// must find one before it gives up. A single finding may be a thread that is just waking up.
const DEADLOCK_CHECK: Duration = Duration::from_millis(10);
const DEADLOCK_CHECKS: u32 = 3;

fn address(storage: &StorageImpl) -> usize {
    from_ref(storage).addr()
}

/// Locks storages for one kernel call.
///
/// A storage may appear several times; it is locked once, for writing if any use writes. Readers of
/// a storage run at the same time, a writer runs alone. Outside memory
/// ([`StorageImpl::is_external`]) is not protected: everybody gets it at once.
///
/// Fails with a `Runtime` error, and holds nothing, when this thread already holds one of the
/// storages, or when it would wait forever (see the module documentation).
pub fn lock_storages<'a>(
    uses: impl IntoIterator<Item = (&'a Storage, Access)>,
) -> Result<StorageGuard<'a>> {
    let mut uses: SmallVec<[(&StorageImpl, Access); 4]> =
        uses.into_iter().map(|(storage, access)| (&**storage, access)).collect();
    if uses.len() > 1 {
        uses.sort_unstable_by_key(|(storage, access)| (address(storage), *access));
        // Equal storages are neighbours now, with the strongest access last.
        uses.dedup_by(|later, kept| {
            let is_same = std::ptr::eq(later.0, kept.0);
            if is_same {
                kept.1 = later.1;
            }
            is_same
        });
    }

    let highest_held = HELD.try_with(|held| {
        let held = held.borrow();
        for (storage, _) in &uses {
            torch_check!(
                held.is_empty() || !held.contains(&address(storage)),
                "the memory of this tensor is in use by the same thread; do not use a tensor in an \
                 operation inside its own with_data or with_data_mut"
            );
        }
        Ok(held.iter().copied().max())
    });
    let highest_held = highest_held.map_err(|_| thread_ends())??;

    let mut entries: SmallVec<[Entry; 4]> = SmallVec::new();
    for (storage, access) in uses {
        let may_deadlock = highest_held.is_some_and(|highest| address(storage) < highest);
        let lock = &storage.data_ptr;
        let lock = if access == Access::Write && !storage.is_external() {
            match lock.try_write() {
                Some(guard) => Lock::Exclusive(guard),
                None => Lock::Exclusive(wait_for(
                    storage,
                    &entries,
                    may_deadlock,
                    || lock.write(),
                    || lock.try_write_for(DEADLOCK_CHECK),
                )?),
            }
        } else {
            match lock.try_read() {
                Some(guard) => Lock::Shared(guard),
                None => Lock::Shared(wait_for(
                    storage,
                    &entries,
                    may_deadlock,
                    || lock.read(),
                    || lock.try_read_for(DEADLOCK_CHECK),
                )?),
            }
        };
        entries.push(Entry { storage, access, lock });
    }

    HELD.with_borrow_mut(|held| held.extend(entries.iter().map(|entry| address(entry.storage))));
    Ok(StorageGuard { entries, _warnings: crate::warnings::defer(), not_send: PhantomData })
}

/// For an operator in the destructor of a value that belongs to a thread.
pub(crate) fn thread_ends() -> Error {
    torch_error!(
        Runtime,
        "a thread cannot compute any more while it ends and its values are dropped"
    )
}

/// Waits for a lock that somebody else has.
#[cold]
fn wait_for<G>(
    storage: &StorageImpl,
    acquired: &[Entry],
    may_deadlock: bool,
    wait: impl Fn() -> G,
    wait_briefly: impl Fn() -> Option<G>,
) -> Result<G> {
    let _blocked = BlockedGuard::new(storage, acquired);
    if !may_deadlock {
        return Ok(wait());
    }
    let mut found = 0;
    while found < DEADLOCK_CHECKS {
        if let Some(guard) = wait_briefly() {
            return Ok(guard);
        }
        found = if is_deadlocked() { found + 1 } else { 0 };
    }
    Err(torch_error!(
        Runtime,
        "two threads wait for each other: each uses a tensor inside with_data or with_data_mut of \
         a tensor that the other one needs"
    ))
}

/// Records that this thread waits.
struct BlockedGuard(ThreadId);

impl BlockedGuard {
    fn new(storage: &StorageImpl, acquired: &[Entry]) -> BlockedGuard {
        let thread = thread::current().id();
        let mut holds = HELD.with_borrow(Vec::clone);
        holds.extend(acquired.iter().map(|entry| address(entry.storage)));
        BLOCKED.lock().push(Blocked { thread, awaits: address(storage), holds });
        BlockedGuard(thread)
    }
}

impl Drop for BlockedGuard {
    fn drop(&mut self) {
        BLOCKED.lock().retain(|blocked| blocked.thread != self.0);
    }
}

/// Whether this thread waits for a storage whose holder waits, directly or through others, for one
/// that this thread holds.
fn is_deadlocked() -> bool {
    let blocked = BLOCKED.lock();
    let me = thread::current().id();
    let Some(own) = blocked.iter().find(|other| other.thread == me) else { return false };
    let (mut open, mut seen) = (vec![own.awaits], Vec::new());
    while let Some(storage) = open.pop() {
        if seen.contains(&storage) {
            continue;
        }
        seen.push(storage);
        for holder in blocked.iter().filter(|other| other.holds.contains(&storage)) {
            if own.holds.contains(&holder.awaits) {
                return true;
            }
            open.push(holder.awaits);
        }
    }
    false
}

impl Drop for StorageGuard<'_> {
    fn drop(&mut self) {
        HELD.with_borrow_mut(|held| {
            for entry in &self.entries {
                if let Some(i) = held.iter().rposition(|held| *held == address(entry.storage)) {
                    held.swap_remove(i);
                }
            }
        });
    }
}

impl fmt::Debug for StorageGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = self.entries.iter().map(|entry| (entry.storage, entry.access));
        f.debug_list().entries(entries).finish()
    }
}

impl StorageGuard<'_> {
    fn find(&self, storage: &StorageImpl) -> Result<usize> {
        let found = self.entries.iter().position(|entry| std::ptr::eq(entry.storage, storage));
        found.ok_or_else(|| torch_error!(Runtime, "the storage is not locked by this guard"))
    }

    fn find_writable(&self, storage: &StorageImpl) -> Result<usize> {
        let i = self.find(storage)?;
        torch_internal_assert!(
            self.entries[i].access == Access::Write,
            "the storage is locked for reading only"
        );
        Ok(i)
    }

    /// Whether the storage was locked for writing.
    pub fn is_writable(&self, storage: &StorageImpl) -> bool {
        self.find(storage).is_ok_and(|i| self.entries[i].access == Access::Write)
    }

    fn pointer(&self, i: usize) -> &DataPtr {
        match &self.entries[i].lock {
            Lock::Shared(data_ptr) => data_ptr,
            Lock::Exclusive(data_ptr) => data_ptr,
        }
    }

    /// The memory of a locked storage, from which a backend takes its buffer.
    pub fn data_ptr(&self, storage: &StorageImpl) -> Result<&DataPtr> {
        Ok(self.pointer(self.find(storage)?))
    }

    /// The first byte of a storage, for a kernel that reads. Null for a storage without memory on
    /// the CPU. Valid for `storage.nbytes()` bytes and as long as the guard lives.
    pub fn read_ptr(&self, storage: &StorageImpl) -> Result<*const u8> {
        Ok(self.data_ptr(storage)?.get())
    }

    /// Like [`StorageGuard::read_ptr`], for a storage that was locked for writing.
    pub fn write_ptr(&self, storage: &StorageImpl) -> Result<*mut u8> {
        // The pointer was made from a mutable one, and only its user decides what to do with it.
        Ok(self.pointer(self.find_writable(storage)?).get().cast_mut())
    }

    /// Gives a storage other memory and returns the old one. Needs the write lock and a storage
    /// that is resizable.
    pub fn set_data_ptr(
        &mut self,
        storage: &StorageImpl,
        data_ptr: DataPtr,
        nbytes: usize,
    ) -> Result<DataPtr> {
        let i = self.find_writable(storage)?;
        torch_check!(storage.resizable(), "Trying to resize storage that is not resizable");
        torch_internal_assert!(
            data_ptr.device().device_type() == storage.device().device_type(),
            "a storage stays on its device"
        );
        check_size(nbytes, &data_ptr)?;
        match &mut self.entries[i].lock {
            Lock::Exclusive(old) => {
                storage.nbytes.store(nbytes, Ordering::Relaxed);
                Ok(std::mem::replace(&mut **old, data_ptr))
            }
            Lock::Shared(_) => Err(torch_error!(Runtime, "outside memory cannot be replaced")),
        }
    }

    /// The elements `offset..offset + len` of a storage on the CPU. As `u8`, they are its bytes.
    pub fn slice<T: Element>(
        &self,
        storage: &StorageImpl,
        offset: usize,
        len: usize,
    ) -> Result<&[T]> {
        let data = self.element_ptr::<T>(self.find(storage)?, offset, len)?;
        // SAFETY: `element_ptr` returned a valid pointer to `len` elements of `T`. The guard holds
        // the lock, or the owner of outside memory promised not to write to it meanwhile, and a
        // mutable slice from this guard would borrow it mutably.
        Ok(unsafe { std::slice::from_raw_parts(data, len) })
    }

    /// Like [`StorageGuard::slice`], for a storage that was locked for writing.
    pub fn slice_mut<T: Element>(
        &mut self,
        storage: &StorageImpl,
        offset: usize,
        len: usize,
    ) -> Result<&mut [T]> {
        let data = self.element_ptr::<T>(self.find_writable(storage)?, offset, len)?;
        // SAFETY: `element_ptr` returned a valid pointer to `len` elements of `T`, and it was made
        // from a mutable one. The guard holds the write lock, or the owner of outside memory
        // promised that nobody else uses it meanwhile. This thread cannot get a second guard for
        // the storage, and other slices from this guard end before it is borrowed mutably.
        Ok(unsafe { std::slice::from_raw_parts_mut(data.cast_mut(), len) })
    }

    /// Checks that a storage has the given elements and that they are values of `T`.
    fn element_ptr<T: Element>(&self, i: usize, offset: usize, len: usize) -> Result<*const T> {
        if len == 0 {
            return Ok(std::ptr::NonNull::dangling().as_ptr());
        }
        let nbytes = self.entries[i].storage.nbytes();
        let end = offset.checked_add(len).and_then(|end| end.checked_mul(size_of::<T>()));
        torch_check!(
            end.is_some_and(|end| end <= nbytes),
            "elements {offset} to {} of type {} are outside a storage of {nbytes} bytes",
            offset.saturating_add(len),
            T::SCALAR_TYPE.name()
        );
        let data = self.pointer(i).get();
        torch_check!(!data.is_null(), "the storage has no memory on the CPU");
        // SAFETY: the end lies within the size of the storage, which is at most that of its memory.
        let data = unsafe { data.cast::<T>().add(offset) };
        torch_check!(data.is_aligned(), "the memory is not aligned for {}", T::SCALAR_TYPE.name());
        if T::SCALAR_TYPE == ScalarType::Bool {
            // SAFETY: the bytes are inside the storage and initialized, as above.
            let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len) };
            torch_check!(
                bytes.iter().all(|byte| *byte <= 1),
                "the storage has bytes that are neither true nor false"
            );
        }
        Ok(data)
    }
}
