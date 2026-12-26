// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/Allocator.h (missing: raw_allocate, raw_deallocate, MemoryReportingInfoBase, reportMemoryUsageToProfiler, reportOutOfMemoryToProfiler, CachingAllocator::Stat, DurationStat, format_size)
//   partial c10/core/Allocator.cpp (missing: memoryProfilingEnabled, reportMemoryUsageToProfiler, reportOutOfMemoryToProfiler)
//   replaced c10/util/UniqueVoidPtr.h
//   replaced c10/util/UniqueVoidPtr.cpp

//! The memory of a storage and the interface of the allocators that provide it.

use crate::device_type::COMPILE_TIME_MAX_DEVICE_TYPES;
use crate::{Device, DeviceType, Result, ensure_registered, torch_check, torch_error};
use parking_lot::Mutex;
use std::any::Any;
use std::fmt;
use std::ptr::{NonNull, null, null_mut};
use std::sync::atomic::{AtomicPtr, Ordering};

/// Takes back what an allocator gave out. A [`DataPtr`] keeps a reference to it instead of a boxed
/// context, so that an allocation needs no second one.
pub trait Deallocator: Send + Sync {
    /// # Safety
    /// `data` and `nbytes` are those that the same object passed to
    /// [`DataPtr::from_allocator`], and nothing uses the memory any more.
    unsafe fn deallocate(&self, data: NonNull<u8>, nbytes: usize);
}

/// Sole ownership of some memory on a device.
///
/// It fits three kinds of memory:
///
/// - CPU memory from an [`Allocator`], which gets it back ([`DataPtr::from_allocator`]).
/// - Memory that belongs to somebody else, such as NumPy, with a function that releases it
///   ([`DataPtr::external`]).
/// - A buffer of another library that has no address, such as a GPU buffer. It is the context, and
///   the backend gets it back with [`DataPtr::context`] ([`DataPtr::opaque`]).
///
/// An empty `DataPtr` still has a device, so that allocations of zero bytes need no special case.
pub struct DataPtr {
    data: Option<NonNull<u8>>,
    /// The bytes that can be used from `data` on.
    nbytes: usize,
    device: Device,
    owner: Owner,
}

/// What happens to the memory when the `DataPtr` is dropped.
enum Owner {
    None,
    Allocator(&'static dyn Deallocator),
    /// Dropping the context releases the memory.
    Context(Box<dyn Any + Send + Sync>),
    External(#[allow(dead_code, reason = "it is only dropped")] Release),
}

/// Calls its function when it is dropped. The mutex is never locked; it makes the function `Sync`.
struct Release(Mutex<Option<Box<dyn FnOnce() + Send>>>);

impl Drop for Release {
    fn drop(&mut self) {
        if let Some(release) = self.0.get_mut().take() {
            release();
        }
    }
}

// SAFETY: the pointer is the only field that is not `Send` and `Sync` by itself. `DataPtr` is the
// sole owner of the memory, and it gives out the address without reading or writing through it.
unsafe impl Send for DataPtr {}
// SAFETY: as above; shared references give out only the address.
unsafe impl Sync for DataPtr {}

impl DataPtr {
    /// No memory.
    pub const fn null(device: Device) -> DataPtr {
        DataPtr { data: None, nbytes: 0, device, owner: Owner::None }
    }

    /// Memory that `owner` takes back.
    ///
    /// # Safety
    /// `data` points to `nbytes` initialized bytes that nothing else uses until
    /// `owner.deallocate(data, nbytes)` is called.
    pub unsafe fn from_allocator(
        data: NonNull<u8>,
        nbytes: usize,
        device: Device,
        owner: &'static dyn Deallocator,
    ) -> DataPtr {
        DataPtr { data: Some(data), nbytes, device, owner: Owner::Allocator(owner) }
    }

    /// Memory with an address that belongs to `context` and is released with it.
    ///
    /// # Safety
    /// `data` points to `nbytes` initialized bytes that stay valid as long as `context` lives and
    /// that nothing else uses.
    pub unsafe fn with_context(
        data: NonNull<u8>,
        nbytes: usize,
        device: Device,
        context: Box<dyn Any + Send + Sync>,
    ) -> DataPtr {
        DataPtr { data: Some(data), nbytes, device, owner: Owner::Context(context) }
    }

    /// A buffer that only its library can reach.
    pub fn opaque(context: Box<dyn Any + Send + Sync>, device: Device) -> DataPtr {
        DataPtr { data: None, nbytes: 0, device, owner: Owner::Context(context) }
    }

    /// Memory of somebody else. `release` is called once, when torch2rust no longer needs it, on
    /// whichever thread that happens.
    ///
    /// All tensors using the same storage share its reader-writer lock.
    ///
    /// # Safety
    /// Until `release` is called, `data` points to `nbytes` initialized bytes. While an operation
    /// of torch2rust reads the memory, nothing writes to it, and while one writes to it, nothing
    /// else uses it. The caller must enforce this for direct access and for any other storage
    /// that borrows overlapping bytes, since each storage has its own lock.
    pub unsafe fn external(
        data: *mut u8,
        nbytes: usize,
        device: Device,
        release: impl FnOnce() + Send + 'static,
    ) -> DataPtr {
        let data = NonNull::new(data);
        let nbytes = if data.is_some() { nbytes } else { 0 };
        let owner = Owner::External(Release(Mutex::new(Some(Box::new(release)))));
        DataPtr { data, nbytes, device, owner }
    }

    /// The address on the CPU, or null for an opaque buffer and for no memory.
    #[inline]
    pub fn get(&self) -> *const u8 {
        self.data.map_or(null(), |data| data.as_ptr())
    }

    /// Like [`DataPtr::get`], for writing.
    #[inline]
    pub fn mutable_get(&mut self) -> *mut u8 {
        self.data.map_or(null_mut(), NonNull::as_ptr)
    }

    /// The bytes that can be used from [`DataPtr::get`] on. An allocator may give more than it was
    /// asked for.
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// The context as the type that the backend gave it, or `None` for another type or none.
    pub fn context<T: Any>(&self) -> Option<&T> {
        match &self.owner {
            Owner::Context(context) => context.downcast_ref(),
            _ => None,
        }
    }

    /// Whether there is neither an address nor a buffer.
    pub fn is_null(&self) -> bool {
        self.data.is_none() && matches!(self.owner, Owner::None)
    }

    /// Whether the memory belongs to somebody else.
    #[inline]
    pub fn is_external(&self) -> bool {
        matches!(self.owner, Owner::External(_))
    }

    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }
}

impl Drop for DataPtr {
    fn drop(&mut self) {
        if let (Some(data), Owner::Allocator(owner)) = (self.data, &self.owner) {
            // SAFETY: the values are those given to `from_allocator`, and this was the only owner
            // of the memory.
            unsafe { owner.deallocate(data, self.nbytes) }
        }
    }
}

impl fmt::Debug for DataPtr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let owner = match self.owner {
            Owner::None => "none",
            Owner::Allocator(_) => "allocator",
            Owner::Context(_) => "context",
            Owner::External(_) => "external",
        };
        f.debug_struct("DataPtr")
            .field("data", &self.get())
            .field("nbytes", &self.nbytes)
            .field("device", &self.device)
            .field("owner", &owner)
            .finish()
    }
}

/// Provides the memory of one kind of device. An allocator lives as long as the program, because
/// memory may come back to it at any time.
pub trait Allocator: Send + Sync {
    /// Memory of at least `nbytes` bytes, or [`DataPtr::null`] for zero bytes. Fails with
    /// `OutOfMemory` when there is not enough, after an attempt without the cache.
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr>;

    /// Copies the first `count` bytes. Fails when either side is smaller than that or belongs to
    /// another kind of device.
    fn copy_data(&self, dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()>;

    /// New memory with a copy of the first `nbytes` bytes of `data`, which came from this
    /// allocator (`clone`).
    fn clone_data(&'static self, data: &DataPtr, nbytes: usize) -> Result<DataPtr> {
        let mut copy = self.allocate(nbytes)?;
        self.copy_data(&mut copy, data, nbytes)?;
        Ok(copy)
    }

    /// Gives unused memory back to the system. An allocator without a cache has none.
    fn empty_cache(&self) {}
}

/// The `copy_data` of an allocator whose memory the CPU can reach.
pub fn default_copy_data(dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()> {
    torch_check!(
        count <= src.nbytes() && count <= dest.nbytes(),
        "cannot copy {count} bytes from {} bytes to {} bytes",
        src.nbytes(),
        dest.nbytes()
    );
    if count > 0 {
        // SAFETY: both have at least `count` usable bytes, which are initialized, and `dest` is
        // borrowed mutably. Outside memory may be the same on both sides, which `copy` allows.
        unsafe { std::ptr::copy(src.get(), dest.mutable_get(), count) };
    }
    Ok(())
}

struct Registration {
    allocator: &'static dyn Allocator,
    priority: u8,
}

/// The registered allocators, or null. Every tensor that is created reads one, on any thread, so
/// they are not behind a lock: even its uncontended readers would slow each other down.
static ALLOCATORS: [AtomicPtr<Registration>; COMPILE_TIME_MAX_DEVICE_TYPES] =
    [const { AtomicPtr::new(null_mut()) }; COMPILE_TIME_MAX_DEVICE_TYPES];

fn registered(device_type: DeviceType) -> Option<&'static Registration> {
    let registration = ALLOCATORS[device_type as usize].load(Ordering::Acquire);
    // SAFETY: the pointer is null or was stored by `set_allocator`, which leaks a registration that
    // is complete before the store and never changes or goes away afterwards.
    unsafe { registration.as_ref() }
}

/// Registers the allocator of a kind of device. It replaces an earlier one with the same or a lower
/// priority. Memory of the replaced one still goes back to where it came from.
///
/// Backends call this when the program starts. Each call keeps a few bytes until the program ends.
pub fn set_allocator(device_type: DeviceType, allocator: &'static dyn Allocator, priority: u8) {
    static CHANGING: Mutex<()> = Mutex::new(());
    let _alone = CHANGING.lock();
    if registered(device_type).is_none_or(|old| priority >= old.priority) {
        let registration = Box::into_raw(Box::new(Registration { allocator, priority }));
        ALLOCATORS[device_type as usize].store(registration, Ordering::Release);
    }
}

/// The allocator of a kind of device. The CPU has one from the start; a backend registers its own.
#[inline]
pub fn get_allocator(device_type: DeviceType) -> Result<&'static dyn Allocator> {
    match (registered(device_type), device_type) {
        (Some(registration), _) => Ok(registration.allocator),
        (None, DeviceType::CPU) => Ok(crate::get_default_cpu_allocator()),
        (None, _) => get_allocator_of_backend(device_type),
    }
}

#[cold]
fn get_allocator_of_backend(device_type: DeviceType) -> Result<&'static dyn Allocator> {
    ensure_registered();
    registered(device_type)
        .map(|registration| registration.allocator)
        .ok_or_else(|| torch_error!(Runtime, "Allocator for {device_type} is not set."))
}
