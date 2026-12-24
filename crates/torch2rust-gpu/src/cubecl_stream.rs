// SPDX-License-Identifier: BSD-3-Clause

//! The command stream of CubeCL's own runtimes. CUDA uses it. With the feature `metal-native`, so
//! does the GPU of a Mac, and the tests can check this way there.
//!
//! CubeCL gives every thread a stream of its own and orders them where they share memory. Here all
//! work of a device goes to one stream, because the lock of the [`Queue`] orders the threads already.
//! Memory comes from CubeCL's pools. They keep freed memory, and hand it out again in the order of
//! the stream.

use crate::command::{AnyKernel, Command, Programs, Target};
use crate::stream::{CommandStream, Gpu, Queue, foreign_memory};
use cubecl::client::Client;
use cubecl::ir::attributes::BufferIOAttr;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::{CubeCount, CubeKernel, KernelDefinition, KernelId, KernelMetadata};
use cubecl::server::{Handle, KernelArguments, MetadataBindingInfo, ServerError};
use cubecl_environment::stream::StreamId;
use cubecl_runtime::memory_management::MemoryScope;
use std::sync::{Arc, OnceLock};
use torch2rust_c10::{Access, Allocator, DataPtr, Device, Result, torch_check, torch_error};

/// Allocations from this size on wait for an answer, so that a lack of memory is reported at once.
/// For smaller ones, that would cost more than the allocation. A failure is then reported by the next
/// command that needs the memory.
const CHECKED_NBYTES: usize = 1 << 20;

/// A device that a runtime of CubeCL drives.
pub(crate) struct CubeDevice {
    client: Client,
    device: Device,
    pub gpu: Gpu,
}

/// What the `DataPtr` of a tensor owns. CubeCL takes the memory back when nothing refers to the
/// handle any more, commands included.
#[derive(Debug)]
struct Memory {
    handle: Handle,
}

fn handle_of(memory: &DataPtr) -> Result<&Handle> {
    memory.context::<Memory>().map(|memory| &memory.handle).ok_or_else(foreign_memory)
}

fn describe(error: ServerError) -> torch2rust_c10::Error {
    torch_error!(Runtime, "a command failed on the GPU: {error}")
}

impl CubeDevice {
    pub fn new(device: Device, find: impl FnOnce() -> Option<cubecl::Device>) -> Option<Self> {
        let mut client = find()?.client();
        // SAFETY: a stream only has to be used in an order that makes sense for its memory. The lock
        // of the queue gives all commands one order, and new memory is not in any command yet.
        unsafe { client.set_stream(StreamId::allocate()) };
        let stream = CubeStream {
            target: Target::new(client.properties_shared(), client.target_properties_shared()),
            client: client.clone(),
            device,
            kernels: Programs::default(),
            error: None,
        };
        Some(CubeDevice { client, device, gpu: Gpu::new(Queue::new(Box::new(stream))) })
    }

    /// Lets CubeCL give memory that no tensor uses back to the system. It may keep some.
    pub fn empty_cache(&self) {
        let mut queue = self.gpu.lock();
        queue.finish();
        // It fails only while CubeCL records a graph, which nothing here does.
        let _ = self.client.memory_cleanup();
    }

    fn usage(&self) -> cubecl::MemoryUsage {
        self.client.memory_report(MemoryScope::CurrentStream).usage()
    }

    /// The bytes that tensors use.
    pub fn current_allocated_memory(&self) -> usize {
        self.usage().bytes_in_use as usize
    }

    /// The bytes that were taken from the system.
    pub fn reserved_memory(&self) -> usize {
        self.usage().bytes_reserved as usize
    }
}

fn allocate(client: &Client, device: Device, nbytes: usize) -> Option<DataPtr> {
    let handle = client.empty(nbytes);
    if nbytes >= CHECKED_NBYTES && client.check([&handle]).is_err() {
        return None;
    }
    Some(DataPtr::opaque(Box::new(Memory { handle }), device))
}

/// The allocator for a device that is set up at its first use.
pub(crate) struct CubeAllocator(pub fn() -> Option<&'static CubeDevice>);

impl Allocator for CubeAllocator {
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr> {
        let found = (self.0)().ok_or_else(|| {
            torch_error!(NotImplemented, "this machine has no GPU for torch2rust")
        })?;
        if nbytes == 0 {
            return Ok(DataPtr::null(found.device));
        }
        if let Some(memory) = allocate(&found.client, found.device, nbytes) {
            return Ok(memory);
        }
        found.empty_cache();
        allocate(&found.client, found.device, nbytes).ok_or_else(|| {
            torch_error!(
                OutOfMemory,
                "{} out of memory: tried to allocate {nbytes} bytes while tensors use {} bytes",
                found.device,
                found.current_allocated_memory()
            )
        })
    }

    fn copy_data(&self, dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let size =
            |memory: &DataPtr| handle_of(memory).map(|handle| handle.size_in_used() as usize);
        let (to, from) = (size(dest)?, size(src)?);
        torch_check!(
            count <= to && count <= from,
            "cannot copy {count} bytes from {from} bytes to {to} bytes"
        );
        crate::native::copy::copy_bytes(src, dest, count)
    }

    fn empty_cache(&self) {
        if let Some(found) = (self.0)() {
            found.empty_cache();
        }
    }
}

/// A kernel that was made once and is launched many times. CubeCL finds the compiled program by the
/// identity of the kernel inside.
struct SharedKernel(Arc<dyn CubeKernel>);

impl KernelMetadata for SharedKernel {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn id(&self) -> KernelId {
        self.0.id()
    }

    fn address_type(&self) -> ElemType {
        self.0.address_type()
    }
}

impl CubeKernel for SharedKernel {
    fn define(&self) -> KernelDefinition {
        self.0.define()
    }
}

struct CubeStream {
    client: Client,
    device: Device,
    target: Target,
    kernels: Programs<Arc<dyn CubeKernel>>,
    error: Option<torch2rust_c10::Error>,
}

/// A part of a block of memory. The handle may be a part of a larger buffer already, and the offsets
/// count from there.
fn part(memory: &DataPtr, offset: usize, nbytes: Option<usize>) -> Result<Handle> {
    let handle = handle_of(memory)?;
    let size = handle.size_in_used() as usize;
    let end = nbytes.map_or(Some(size), |nbytes| offset.checked_add(nbytes));
    let end = end.filter(|end| offset <= *end && *end <= size).ok_or_else(|| {
        torch_error!(Runtime, "a tensor reaches outside its memory of {size} bytes")
    })?;
    Ok(handle.clone().offset_start(offset as u64).offset_end((size - end) as u64))
}

impl CommandStream for CubeStream {
    fn encode(&mut self, command: &Command) -> Result<()> {
        let target = &self.target;
        let kernel = self.kernels.get_or_compile(command.kernel, || {
            Ok(Arc::from(AnyKernel::build(command.kernel, target)))
        })?;
        let mut arguments = KernelArguments::new();
        for binding in &command.buffers {
            let io = match binding.access {
                Access::Read => BufferIOAttr::ReadOnly,
                Access::Write => BufferIOAttr::ReadWrite,
            };
            let handle = part(binding.memory, binding.offset, None)?;
            arguments = arguments.with_buffer_io(handle.binding(), io);
        }
        let numbers = command.pack().to_vec();
        let length = numbers.len();
        arguments = arguments.with_info(MetadataBindingInfo::new(numbers, length));
        let [x, y, z] = command.groups;
        self.client.launch(Box::new(SharedKernel(kernel)), CubeCount::Static(x, y, z), arguments);
        Ok(())
    }

    /// CubeCL encodes on a thread of its own and sends when it has enough.
    fn send(&mut self) -> Result<()> {
        Ok(())
    }

    fn is_idle(&mut self) -> bool {
        false
    }

    fn finish(&mut self) {
        let result = cubecl::future::block_on(self.client.sync());
        if let Err(error) = result {
            self.error.get_or_insert(describe(error));
        }
    }

    fn take_error(&mut self) -> Result<()> {
        self.error.take().map_or(Ok(()), Err)
    }

    fn read(&mut self, memory: &DataPtr, offset: usize, to: &mut [u8]) -> Result<()> {
        if to.is_empty() {
            return Ok(());
        }
        let handle = part(memory, offset, Some(to.len()))?;
        to.copy_from_slice(&self.client.read_one(handle).map_err(describe)?);
        Ok(())
    }

    /// The bytes go through the stream like a command, so they never overtake one.
    fn write(&mut self, memory: &DataPtr, offset: usize, from: &[u8]) -> Result<bool> {
        let handle = part(memory, offset, Some(from.len()))?;
        self.client.write(&handle, cubecl::bytes::Bytes::from_bytes_vec(from.to_vec()));
        Ok(true)
    }

    fn unused_memory(&mut self, nbytes: usize) -> Result<DataPtr> {
        allocate(&self.client, self.device, nbytes)
            .ok_or_else(|| torch_error!(OutOfMemory, "{} out of memory", self.device))
    }

    #[cfg(test)]
    fn num_programs(&self) -> usize {
        self.kernels.len()
    }

    fn has_matrix_blocks(&self) -> bool {
        let f32 = ElemType::Float(FloatKind::F32);
        self.client.features().matmul.cmma.iter().any(|config| {
            [config.a_type, config.b_type, config.cd_type].iter().all(|ty| *ty == f32)
                && (config.m, config.n, config.k) == (8, 8, 8)
        })
    }
}

/// Finds a device once.
pub(crate) type Found = OnceLock<Option<CubeDevice>>;
