// SPDX-License-Identifier: BSD-3-Clause

//! The command stream of CubeCL's own runtimes. CUDA uses it. With the feature `metal-native`, so
//! does the GPU of a Mac, and the tests can check this way there.
//!
//! CubeCL gives every thread a stream of its own and orders them where they share memory. Here all
//! work of a device goes to one stream, because the lock of the [`Queue`] orders the threads already.
//! Memory comes from CubeCL's pools. They keep freed memory, and hand it out again in the order of
//! the stream.
//!
//! Commands are joined for `mps` only. For CUDA nobody could test it.
//!
//! # Errors
//!
//! CubeCL reports the failure of a launch to whoever reads the memory that the command should have written,
//! or launches a command that reads it, but not to those who only wait. That is late for a kernel that does
//! not compile, which on CUDA also happens if the CUDA Toolkit is missing. So the first launch of each kernel
//! is checked at once, and an operator returns the error, as for `mps`.

use crate::command::{AnyKernel, MAX_GROUPS, ProgramId, Programs, SharedKernel, Target};
use crate::memory::{self, Block, Owners, downcast};
use crate::stream::{Call, CommandStream, Gpu, Queue};
use cubecl::client::Client;
use cubecl::ir::attributes::BufferIOAttr;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::{CubeCount, CubeKernel, KernelDefinition, KernelId, KernelMetadata};
use cubecl::server::{Handle, KernelArguments, MetadataBindingInfo, ServerError};
use cubecl_environment::stream::StreamId;
use cubecl_runtime::memory_management::MemoryScope;
use smallvec::SmallVec;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use torch2rust_c10::{
    Access, Allocator, DataPtr, Device, DeviceType, Result, torch_check, torch_error,
};

/// Allocations from this size on wait for an answer, so that a lack of memory is reported at once.
/// For smaller ones, that would cost more than the allocation. A failure is then reported by the next
/// command that needs the memory.
const CHECKED_NBYTES: usize = 1 << 20;

/// A device that a runtime of CubeCL drives.
pub(crate) struct CubeDevice {
    client: Client,
    device: Device,
    gpu: Gpu,
    limit: parking_lot::Mutex<usize>,
    memory: Arc<UsedMemory>,
}

/// The bytes of all blocks, now and at most.
#[derive(Debug, Default)]
struct UsedMemory {
    now: AtomicUsize,
    most: AtomicUsize,
    allocated: AtomicUsize,
    freed: AtomicUsize,
}

impl UsedMemory {
    fn add(&self, nbytes: usize) {
        self.allocated.fetch_add(nbytes, Ordering::Relaxed);
        let now = self.now.fetch_add(nbytes, Ordering::Relaxed) + nbytes;
        self.most.fetch_max(now, Ordering::Relaxed);
    }
}

/// Memory from CubeCL, which takes it back when nothing refers to the handle any more, commands
/// included.
#[derive(Debug)]
struct CubeBlock {
    handle: Handle,
    owners: Owners,
    memory: Arc<UsedMemory>,
}

impl CubeBlock {
    fn new(handle: Handle, memory: &Arc<UsedMemory>) -> CubeBlock {
        let block = CubeBlock { handle, owners: Owners::default(), memory: memory.clone() };
        memory.add(block.nbytes());
        block
    }
}

impl Drop for CubeBlock {
    fn drop(&mut self) {
        self.memory.freed.fetch_add(self.nbytes(), Ordering::Relaxed);
        self.memory.now.fetch_sub(self.nbytes(), Ordering::Relaxed);
    }
}

impl Block for CubeBlock {
    fn owners(&self) -> &Owners {
        &self.owners
    }

    fn nbytes(&self) -> usize {
        self.handle.size_in_used() as usize
    }

    fn free(self: Arc<Self>) {}
}

fn handle_of(memory: &DataPtr) -> Result<&Handle> {
    Ok(&downcast::<CubeBlock>(memory::block_of(memory)?)?.handle)
}

fn describe(error: ServerError) -> torch2rust_c10::Error {
    describe_failure(&error.to_string())
}

/// The error for what CubeCL says about a failure.
pub(crate) fn describe_failure(text: &str) -> torch2rust_c10::Error {
    if text.contains(LIBDEVICE) && text.contains("not found") {
        return torch_error!(
            Runtime,
            "a kernel for the NVIDIA GPU needs the file nvvm/libdevice/{LIBDEVICE}, which was not found. It \
             has functions such as exp, log and tanh, and is a part of the CUDA Toolkit. Please install the \
             toolkit from https://developer.nvidia.com/cuda-downloads, and set the environment variable \
             CUDA_PATH to its folder if that is not /usr/local/cuda, /opt/cuda, /usr/lib/cuda or /usr."
        );
    }
    // Without `RUST_BACKTRACE`, these lines say nothing.
    let text = ["\nBacktrace\n", "\nAsked at:\n"].iter().fold(text.to_owned(), |text, title| {
        text.replace(&format!("{title}No backtrace available"), "")
    });
    torch_error!(Runtime, "a command failed on the GPU: {text}")
}

/// NVIDIA's functions of real numbers in the format of LLVM.
const LIBDEVICE: &str = "libdevice.10.bc";

impl CubeDevice {
    /// Starts the runtime of `runtime`, which panics if that does not work.
    pub fn new(device: Device, runtime: &cubecl::Device) -> CubeDevice {
        let mut client = runtime.client();
        // SAFETY: a stream only has to be used in an order that makes sense for its memory. The lock
        // of the queue gives all commands one order, and new memory is not in any command yet.
        unsafe { client.set_stream(StreamId::allocate()) };
        let memory = Arc::new(UsedMemory::default());
        let stream = CubeStream {
            target: Target::new(client.properties_shared(), client.target_properties_shared()),
            client: client.clone(),
            device,
            memory: memory.clone(),
            kernels: Programs::default(),
            launched: HashSet::new(),
            compiled_ahead: VecDeque::new(),
            error: None,
        };
        CubeDevice {
            client,
            device,
            limit: parking_lot::Mutex::new(usize::MAX),
            gpu: Gpu::new(Queue::new(device, Box::new(stream))),
            memory,
        }
    }

    pub fn set_limit(&self, bytes: usize) {
        *self.limit.lock() = bytes;
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Lets CubeCL give memory that no tensor uses back to the system. It may keep some.
    pub fn empty_cache(&self) {
        let mut queue = self.gpu.lock();
        queue.finish();
        // It fails only while CubeCL records a graph, which nothing here does.
        let _ = self.client.memory_cleanup();
    }

    /// The bytes that tensors use.
    pub fn allocated_memory(&self) -> usize {
        // Waiting commands hold on to memory of tensors that are gone.
        self.gpu.lock().encode_waiting();
        self.memory.now.load(Ordering::Relaxed)
    }

    pub fn allocated_totals(&self) -> (usize, usize) {
        (self.memory.allocated.load(Ordering::Relaxed), self.memory.freed.load(Ordering::Relaxed))
    }

    pub fn reset_totals(&self) {
        self.memory.allocated.store(0, Ordering::Relaxed);
        self.memory.freed.store(0, Ordering::Relaxed);
    }

    /// The most bytes that tensors have used at the same time.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn max_allocated_memory(&self) -> usize {
        self.memory.most.load(Ordering::Relaxed)
    }

    /// Forgets what tensors have used until now.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn reset_max_allocated_memory(&self) {
        self.memory.most.store(self.allocated_memory(), Ordering::Relaxed);
    }

    /// The bytes that were taken from the system.
    pub fn reserved_memory(&self) -> usize {
        self.gpu.lock().encode_waiting();
        self.client.memory_report(MemoryScope::CurrentStream).usage().bytes_reserved as usize
    }
}

fn allocate(
    client: &Client,
    device: Device,
    used: &Arc<UsedMemory>,
    nbytes: usize,
) -> Result<DataPtr, ServerError> {
    let handle = client.empty(nbytes);
    if nbytes >= CHECKED_NBYTES {
        client.check([&handle])?;
    }
    Ok(memory::own(Arc::new(CubeBlock::new(handle, used)), device))
}

/// The allocator for a device that is set up at its first use.
pub(crate) struct CubeAllocator(pub fn(usize) -> Result<&'static CubeDevice>, pub usize);

impl Allocator for CubeAllocator {
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr> {
        let found = (self.0)(self.1)?;
        if nbytes == 0 {
            return Ok(DataPtr::null(found.device));
        }
        // Serialize the admission check with the reservation. Never take a
        // queue lock under this mutex: a command may hold the last tensor.
        let allocate = || {
            let limit = found.limit.lock();
            let live = found.memory.now.load(Ordering::Relaxed);
            if nbytes > limit.saturating_sub(live) {
                return Err(torch_error!(
                    OutOfMemory,
                    "{} allocation of {nbytes} bytes exceeds the memory limit",
                    found.device
                ));
            }
            allocate(&found.client, found.device, &found.memory, nbytes).map_err(describe)
        };
        if let Ok(memory) = allocate() {
            return Ok(memory);
        }
        found.empty_cache();
        allocate().map_err(|error| {
            // After a fault, nothing works any more, whatever its size is.
            if error.to_string().contains("poisoned") || error.kind() == torch2rust_c10::ErrorKind::OutOfMemory {
                return error;
            }
            torch_error!(
                OutOfMemory,
                "{} out of memory: tried to allocate {nbytes} bytes while tensors use {} bytes. One tensor \
                 can have {} bytes at most.",
                found.device,
                found.allocated_memory(),
                found.client.properties().memory.max_page_size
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
        if let Ok(found) = (self.0)(self.1) {
            found.empty_cache();
        }
    }
}

/// A kernel that was made once and is launched many times. CubeCL finds the compiled program by the
/// identity of the kernel inside.
struct LaunchedKernel(Arc<dyn CubeKernel>);

impl KernelMetadata for LaunchedKernel {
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

impl CubeKernel for LaunchedKernel {
    fn define(&self) -> KernelDefinition {
        self.0.define()
    }
}

struct CubeStream {
    client: Client,
    device: Device,
    target: Target,
    memory: Arc<UsedMemory>,
    kernels: Programs<Arc<dyn CubeKernel>>,
    /// The kernels that have been launched, and so are compiled.
    launched: HashSet<ProgramId>,
    compiled_ahead: VecDeque<ProgramId>,
    error: Option<torch2rust_c10::Error>,
}

/// A part of a block of memory. The handle may be a part of a larger buffer already, and the offsets
/// count from there.
fn part(handle: &Handle, offset: usize, nbytes: Option<usize>) -> Result<Handle> {
    let size = handle.size_in_used() as usize;
    let end = nbytes.map_or(Some(size), |nbytes| offset.checked_add(nbytes));
    let end = end.filter(|end| offset <= *end && *end <= size).ok_or_else(|| {
        torch_error!(Runtime, "a tensor reaches outside its memory of {size} bytes")
    })?;
    Ok(handle.clone().offset_start(offset as u64).offset_end((size - end) as u64))
}

impl CommandStream for CubeStream {
    fn can_join(&self) -> bool {
        self.device.device_type() == DeviceType::MPS
    }

    /// CubeCL compiles the kernel on its own thread when it is launched for the first time.
    fn program(&mut self, kernel: &dyn AnyKernel) -> Result<ProgramId> {
        let target = &self.target;
        self.kernels.get_or_compile(kernel, || Ok(Arc::from(kernel.build(target))))
    }

    fn kernel(&self, program: ProgramId) -> SharedKernel {
        self.kernels.kernel(program).clone()
    }

    fn compile_ahead(&mut self, kernel: SharedKernel) {
        let built = Arc::from(kernel.build(&self.target));
        self.compiled_ahead.push_back(self.kernels.add(kernel, built));
    }

    fn take_compiled(&mut self) -> Option<Result<ProgramId>> {
        self.compiled_ahead.pop_front().map(Ok)
    }

    fn encode(&mut self, call: &Call) -> Result<()> {
        let [_, y, z] = call.groups;
        torch_check!(
            self.device.device_type() != DeviceType::CUDA || y.max(z) <= MAX_GROUPS,
            "a command has more groups than CUDA can start"
        );
        let mut arguments = KernelArguments::new();
        let mut written = SmallVec::<[Handle; 2]>::new();
        for bound in &call.buffers {
            let handle = part(&downcast::<CubeBlock>(bound.block)?.handle, bound.offset, None)?;
            let io = match bound.access {
                Access::Read => BufferIOAttr::ReadOnly,
                Access::Write => {
                    written.push(handle.clone());
                    BufferIOAttr::ReadWrite
                }
            };
            arguments = arguments.with_buffer_io(handle.binding(), io);
        }
        let numbers = call.numbers.to_vec();
        let length = numbers.len();
        arguments = arguments.with_info(MetadataBindingInfo::new(numbers, length));
        let [x, y, z] = call.groups;
        let kernel = Box::new(LaunchedKernel(self.kernels.program(call.program).clone()));
        self.client.launch(kernel, CubeCount::Static(x, y, z), arguments);
        if !self.launched.contains(&call.program) {
            // Waits until the kernel is compiled, but not for the GPU.
            self.client.check(&written).map_err(describe)?;
            self.launched.insert(call.program);
        }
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
        let handle = part(handle_of(memory)?, offset, Some(to.len()))?;
        to.copy_from_slice(&self.client.read_one(handle).map_err(describe)?);
        Ok(())
    }

    /// The bytes go through the stream like a command, so they never overtake one.
    fn write(&mut self, memory: &DataPtr, offset: usize, from: &[u8]) -> Result<bool> {
        let handle = part(handle_of(memory)?, offset, Some(from.len()))?;
        self.client.write(&handle, cubecl::bytes::Bytes::from_bytes_vec(from.to_vec()));
        Ok(true)
    }

    fn unused_memory(&mut self, nbytes: usize) -> Result<DataPtr> {
        allocate(&self.client, self.device, &self.memory, nbytes)
            .map_err(|_| torch_error!(OutOfMemory, "{} out of memory", self.device))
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

#[cfg(all(test, target_os = "macos", feature = "metal-native"))]
mod tests {
    use crate::command::{Command, Kernel, Target, buffer};
    use cubecl::prelude::*;
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_c10::{Access, DeviceType, ErrorKind};

    #[cube(launch_unchecked)]
    fn ones(out: &mut [f32]) {
        out[UNIT_POS as usize] = 1.0f32;
    }

    /// No device has groups with so many threads.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct TooLarge;

    impl Kernel for TooLarge {
        fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
            let settings = target.settings([1 << 20, 1, 1]);
            let (device, properties) = target.properties();
            Box::new(ones::Ones::new(settings, device, properties, buffer()))
        }
    }

    /// The error belongs to the operator, and not to whoever reads the result some time later.
    #[test]
    fn a_kernel_that_does_not_compile_is_an_error_at_once() {
        crate::register();
        torch2rust_parity::reference::register();
        if !crate::mps::is_available() {
            return println!("skipped, because this machine has no GPU for torch2rust");
        }
        let x = Tensor::from_slice(&[1f32, 2.0], [2]).to(DeviceType::MPS);
        // The second time, the kernel is known already.
        for _ in 0..2 {
            let operands = torch2rust_aten::KernelOperands::new([(&x, Access::Write)]);
            let locked = operands.lock().unwrap();
            let memory = locked.guard().data_ptr(operands.meta(0).storage().unwrap()).unwrap();
            let mut queue = crate::stream::queue(x.device()).unwrap();
            queue.push(Command::new(&TooLarge, [1, 1, 1]).write(memory, 0, 2)).unwrap();
            // On `mps`, commands wait for others before they are encoded.
            let error = queue.synchronize().unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Runtime, "{error}");
            assert!(error.message().starts_with("a command failed on the GPU"), "{error}");
            assert!(!error.message().contains("backtrace"), "{error}");
        }
        // Everything else goes on.
        let y = Tensor::from_slice(&[3f32, 4.0], [2]).to(DeviceType::MPS);
        assert_eq!(ops::neg::call(&y).unwrap().to_vec::<f32>(), [-3.0, -4.0]);
    }
}
