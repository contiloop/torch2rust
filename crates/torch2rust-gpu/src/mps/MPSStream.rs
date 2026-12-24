// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/mps/MPSStream.h
//   replaced aten/src/ATen/mps/MPSStream.mm
//   replaced aten/src/ATen/native/mps/MetalShaderLibrary.h
//   replaced aten/src/ATen/native/mps/OperationUtils.h
//   replaced aten/src/ATen/native/mps/OperationUtils.mm

//! Encodes commands for Metal. All unsafe calls into Metal are in this file.
//!
//! CubeCL translates the kernels into Metal's language, and Metal compiles them. CubeCL also has a
//! runtime that launches kernels, but there a command costs ten times as much
//! (`benches/RESULTS.md`), because it passes through a second thread and several layers of
//! bookkeeping.
//!
//! # Order
//!
//! The commands of one *submission*, a command buffer of Metal, go into one encoder that lets the
//! GPU run them at the same time. Small independent commands thus overlap, which makes them ten
//! times cheaper. A command that uses the result of an earlier one, or overwrites something that an
//! earlier one uses, gets a barrier in front of it. To find these cases, commands between two
//! barriers belong to the same *epoch*, and every block of memory knows the epochs in which it was
//! last written and read. Metal itself keeps the order between submissions, because it tracks the
//! buffers that they have in common.
//!
//! # Memory
//!
//! Command buffers do not keep their buffers alive (`commandBufferWithUnretainedReferences`). The
//! allocator does: it never gives a buffer back while a submission is on its way, whether tensors
//! still use it or not. Compiled programs live as long as the stream, which is never dropped.

use super::mps_allocator::{ALLOCATOR, Block, block_of};
use crate::command::{AnyKernel, ProgramId, Programs, SharedKernel, Target};
use crate::memory::{Block as _, downcast};
use crate::stream::{Call, CommandStream};
use cubecl::Compiler;
use cubecl::ir::features::{AtomicUsage, Plane, TypeUsage};
use cubecl::ir::{
    AddressType, DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties,
    IntKind, MemoryDeviceProperties, TargetProperties, Type, UIntKind,
};
use cubecl_cpp::MslCompiler;
use cubecl_cpp::metal::{arch::MetalArchitecture, supported_cmma_combinations_metal};
use cubecl_cpp::shared::{CompilationOptions, register_wmma_features};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferError, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLDispatchType, MTLLanguageVersion, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, Sender, channel};
use torch2rust_c10::{Access, DataPtr, Error, ErrorKind, Result, torch_check, torch_error};

/// The largest group of threads and the memory that a group shares, on every Apple GPU so far.
const MAX_UNITS: u32 = 1024;
/// How many threads run in lockstep.
const PLANE: u32 = 32;

/// The GPU.
#[derive(Debug)]
pub(crate) struct Device(Retained<ProtocolObject<dyn MTLDevice>>);

// SAFETY: Apple documents devices as safe to use from several threads at once.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

impl Device {
    pub fn find() -> Option<Device> {
        super::mps_device::find_device().map(Device)
    }

    pub fn name(&self) -> String {
        self.0.name().to_string()
    }

    pub fn recommended_max_memory(&self) -> usize {
        self.0.recommendedMaxWorkingSetSize() as usize
    }

    /// Memory that the CPU and the GPU both reach, or `None` when there is not enough.
    pub fn new_buffer(&self, nbytes: usize) -> Option<Buffer> {
        if nbytes > self.0.maxBufferLength() {
            return None;
        }
        self.0
            .newBufferWithLength_options(nbytes, MTLResourceOptions::StorageModeShared)
            .map(Buffer)
    }

    /// Describes the GPU to the compiler of CubeCL.
    fn target(&self) -> Target {
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: PLANE,
            plane_size_max: PLANE,
            // Metal has 31, and one is for the numbers of a kernel.
            max_bindings: 30,
            max_shared_memory_size: self.0.maxThreadgroupMemoryLength(),
            max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
            max_units_per_cube: MAX_UNITS,
            max_cube_dim: (MAX_UNITS, MAX_UNITS, MAX_UNITS),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            last_level_cache_size: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
        };
        let identity =
            DeviceIdentity { fingerprint: self.name(), name: self.name(), physical: None };
        let memory = MemoryDeviceProperties::new(self.0.maxBufferLength() as u64, 256);
        let timing = cubecl::profile::TimingMethod::Device;
        let mut device =
            DeviceProperties::new(Default::default(), memory, hardware, timing, identity);
        device.register_address_type(AddressType::U32);
        for ty in [
            ElemType::UInt(UIntKind::U8),
            ElemType::UInt(UIntKind::U16),
            ElemType::UInt(UIntKind::U32),
            ElemType::UInt(UIntKind::U64),
            ElemType::Int(IntKind::I8),
            ElemType::Int(IntKind::I16),
            ElemType::Int(IntKind::I32),
            ElemType::Int(IntKind::I64),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::F32),
            ElemType::Bool,
        ] {
            device.register_type_usage(ty, TypeUsage::all());
        }
        for ty in [ElemType::Int(IntKind::I32), ElemType::UInt(UIntKind::U32)] {
            device.register_atomic_type_usage(Type::atomic(ty), AtomicUsage::all());
        }
        device.register_atomic_type_usage(
            Type::atomic(ElemType::Float(FloatKind::F32)),
            AtomicUsage::Add | AtomicUsage::LoadStore,
        );
        register_wmma_features(
            supported_cmma_combinations_metal(&MetalArchitecture::Metal3),
            &mut device,
        );
        device.features.alignment = true;
        device.features.device_memory_scope = true;
        for plane in [Plane::Ops, Plane::Sync, Plane::NonUniformControlFlow] {
            device.features.plane.insert(plane);
        }
        Target::new(Arc::new(device), Arc::new(TargetProperties { mma: Default::default() }))
    }

    /// Compiles a kernel. This takes some milliseconds, and much longer for the first kernel of a
    /// process.
    fn compile(&self, kernel: &dyn AnyKernel, target: &Target) -> Result<Program> {
        let failed = |reason: String| {
            torch_error!(Runtime, "the kernel {kernel:?} does not compile for Metal: {reason}")
        };
        let definition = kernel.build(target);
        let name = definition.name();
        let definition = cubecl::define_kernel(&*definition)
            .map_err(|error| failed(format!("{name}: {error:?}")))?;
        let entry = definition.settings.kernel_name.clone();
        let units = definition.settings.cube_dim;
        let mut options = CompilationOptions::default();
        options.supports_features.fast_math = true;
        let source = MslCompiler::default()
            .compile(definition, &options)
            .map_err(|error| failed(format!("{error:?}")))?
            .to_string();
        if std::env::var_os("TORCH2RUST_PRINT_KERNELS").is_some() {
            eprintln!("{source}");
        }
        autoreleasepool(|_| {
            let describe =
                |error: Retained<NSError>| failed(error.localizedDescription().to_string());
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version3_2);
            // Anything else may treat NaN and infinity as impossible.
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
            let library = self
                .0
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(describe)?;
            let function = library
                .newFunctionWithName(&NSString::from_str(&entry))
                .ok_or_else(|| failed(format!("it has no function {entry}")))?;
            let pipeline =
                self.0.newComputePipelineStateWithFunction_error(&function).map_err(describe)?;
            let (max, wanted) = (pipeline.maxTotalThreadsPerThreadgroup(), units.num_elems());
            if wanted as usize > max {
                return Err(failed(format!("it has room for {max} threads, not {wanted}")));
            }
            Ok(Program { pipeline, units: size([units.x, units.y, units.z]) })
        })
    }
}

/// Memory of the GPU that the CPU reaches as well.
#[derive(Debug)]
pub(crate) struct Buffer(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: the object only gives out the address and the length of memory, which never change. Apple
// documents resources as safe to share between threads.
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn nbytes(&self) -> usize {
        self.0.length()
    }

    /// The address of a byte, which is checked to lie in the buffer with those that follow.
    fn address(&self, offset: usize, count: usize) -> NonNull<u8> {
        let fits = offset.checked_add(count).is_some_and(|end| end <= self.nbytes());
        assert!(fits, "bytes {offset} to {offset} + {count} are outside a buffer");
        // SAFETY: the offset lies inside the buffer.
        unsafe { self.0.contents().cast::<u8>().add(offset) }
    }
}

/// A compiled kernel.
#[derive(Debug)]
struct Program {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The threads of a group.
    units: MTLSize,
}

// SAFETY: Apple documents pipelines as safe to use from several threads at once.
unsafe impl Send for Program {}

/// A thread that compiles kernels while commands are encoded.
struct CompilerThread {
    wanted: Sender<SharedKernel>,
    finished: Receiver<(SharedKernel, Result<Program>)>,
}

impl CompilerThread {
    fn start(device: &'static Device, target: Target) -> CompilerThread {
        let (wanted, kernels) = channel::<SharedKernel>();
        let (results, finished) = channel();
        let run = move || {
            for kernel in kernels {
                let program = device.compile(&*kernel, &target);
                if results.send((kernel, program)).is_err() {
                    return;
                }
            }
        };
        // Without a thread, no kernel is ever finished, and the commands stay separate.
        let _ = std::thread::Builder::new().name("torch2rust-kernels".to_owned()).spawn(run);
        CompilerThread { wanted, finished }
    }

    fn compile(&self, kernel: SharedKernel) {
        let _ = self.wanted.send(kernel);
    }

    fn take_finished(&self) -> Option<(SharedKernel, Result<Program>)> {
        self.finished.try_recv().ok()
    }
}

fn size([width, height, depth]: [u32; 3]) -> MTLSize {
    MTLSize { width: width as usize, height: height as usize, depth: depth as usize }
}

/// The submission that takes commands at the moment.
struct Open {
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

/// A submission that was sent.
struct Sent {
    number: u64,
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

pub(super) struct MPSStream {
    device: &'static Device,
    target: Target,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    programs: Programs<Program>,
    /// It starts when it is needed for the first time.
    compiler: Option<CompilerThread>,
    open: Option<Open>,
    /// Counts the submissions, the open one included.
    submission: u64,
    /// All submissions up to this one have finished.
    completed: u64,
    sent: VecDeque<Sent>,
    /// Counts the barriers. A new submission starts a new epoch as well.
    epoch: u64,
    error: Option<Error>,
}

// SAFETY: queues and pipelines may be used from several threads at once, and command buffers and
// encoders from any thread as long as only one uses them at a time. The lock of the queue makes sure
// of that, because the stream is only reached through it.
unsafe impl Send for MPSStream {}

impl MPSStream {
    pub fn new(device: &'static Device) -> Option<MPSStream> {
        Some(MPSStream {
            device,
            target: device.target(),
            queue: device.0.newCommandQueue()?,
            programs: Programs::default(),
            compiler: None,
            open: None,
            submission: 1,
            completed: 0,
            sent: VecDeque::new(),
            epoch: 1,
            error: None,
        })
    }

    fn open(&mut self) -> Result<()> {
        if self.open.is_none() {
            // Metal makes temporary objects, which would pile up on a thread without a pool.
            let open = autoreleasepool(|_| {
                let buffer = self.queue.commandBufferWithUnretainedReferences()?;
                let encoder =
                    buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)?;
                Some(Open { buffer, encoder })
            });
            self.open = open;
        }
        torch_check!(self.open.is_some(), "Metal gave no command buffer");
        Ok(())
    }

    /// Notes that finished submissions no longer use memory, and keeps the first error.
    fn retire(&mut self, wait_for: u64) {
        while let Some(sent) = self.sent.front() {
            if sent.number <= wait_for {
                sent.buffer.waitUntilCompleted();
            } else if sent.buffer.status().0 < MTLCommandBufferStatus::Completed.0 {
                return;
            }
            self.completed = sent.number;
            if sent.buffer.status() == MTLCommandBufferStatus::Error && self.error.is_none() {
                self.error = Some(describe_error(sent.buffer.error()));
            }
            self.sent.pop_front();
        }
    }

    /// Sends the commands up to a submission and waits until they have finished.
    fn wait_for(&mut self, submission: u64) {
        if submission == self.submission {
            self.commit();
        }
        self.retire(submission);
    }

    fn commit(&mut self) {
        let Some(open) = self.open.take() else { return };
        autoreleasepool(|_| {
            open.encoder.endEncoding();
            open.buffer.commit();
        });
        self.sent.push_back(Sent { number: self.submission, buffer: open.buffer });
        self.submission += 1;
        self.epoch += 1;
        self.retire(0);
    }

    /// Whether a command must wait for others of the same epoch.
    fn is_dependent(&self, blocks: &[(&Block, Access)]) -> bool {
        blocks.iter().any(|(block, access)| {
            block.usage.written.load(Relaxed) == self.epoch
                || (*access == Access::Write && block.usage.read.load(Relaxed) == self.epoch)
        })
    }
}

fn describe_error(error: Option<Retained<NSError>>) -> Error {
    let Some(error) = error else {
        return torch_error!(Runtime, "a command failed on the GPU for an unknown reason");
    };
    let is_out_of_memory = error.code() == MTLCommandBufferError::OutOfMemory.0 as isize;
    let kind = if is_out_of_memory { ErrorKind::OutOfMemory } else { ErrorKind::Runtime };
    Error::new(kind, format!("a command failed on the GPU: {}", error.localizedDescription()))
}

impl CommandStream for MPSStream {
    fn program(&mut self, kernel: &dyn AnyKernel) -> Result<ProgramId> {
        let (device, target) = (self.device, &self.target);
        self.programs.get_or_compile(kernel, || device.compile(kernel, target))
    }

    fn kernel(&self, program: ProgramId) -> SharedKernel {
        self.programs.kernel(program).clone()
    }

    fn compile_ahead(&mut self, kernel: SharedKernel) {
        let (device, target) = (self.device, &self.target);
        let start = || CompilerThread::start(device, target.clone());
        self.compiler.get_or_insert_with(start).compile(kernel);
    }

    fn take_compiled(&mut self) -> Option<Result<ProgramId>> {
        let (kernel, program) = self.compiler.as_ref()?.take_finished()?;
        Some(program.map(|program| self.programs.add(kernel, program)))
    }

    fn encode(&mut self, call: &Call) -> Result<()> {
        let mut blocks: smallvec::SmallVec<[(&Block, Access); 6]> = smallvec::SmallVec::new();
        for bound in &call.buffers {
            let block = downcast::<Block>(bound.block)?;
            torch_check!(bound.offset <= block.nbytes(), "a tensor starts outside its memory");
            blocks.push((block, bound.access));
        }
        let needs_barrier = self.is_dependent(&blocks);
        self.epoch += u64::from(needs_barrier);
        for (block, access) in &blocks {
            block.usage.submission.store(self.submission, Relaxed);
            if *access == Access::Write {
                block.usage.written.store(self.epoch, Relaxed);
                block.usage.written_in.store(self.submission, Relaxed);
            } else {
                block.usage.read.store(self.epoch, Relaxed);
            }
        }
        self.open()?;
        let encoder = &self.open.as_ref().expect("it was just opened").encoder;
        let program = self.programs.program(call.program);
        if needs_barrier {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        encoder.setComputePipelineState(&program.pipeline);
        for (index, ((block, _), bound)) in blocks.iter().zip(&call.buffers).enumerate() {
            let offset = block.offset() + bound.offset;
            // SAFETY: the offset lies inside the buffer, which the allocator keeps until all
            // commands have finished. The kernel takes a buffer at this index, and its type is the
            // one that the kernel structure names.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&block.buffer().0), offset, index) };
        }
        let numbers = &call.numbers;
        if !numbers.is_empty() {
            let bytes = NonNull::from(&numbers[..]).cast();
            // SAFETY: Metal copies the numbers during the call. The compiled kernel expects them
            // behind its buffers, and `command::pack` lays them out as it does.
            unsafe {
                encoder.setBytes_length_atIndex(bytes, size_of_val(&numbers[..]), blocks.len());
            }
        }
        // What the kernel does is up to the rules in `crate::command`.
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(call.groups), program.units);
        Ok(())
    }

    fn send(&mut self) -> Result<()> {
        self.commit();
        Ok(())
    }

    fn is_idle(&mut self) -> bool {
        self.retire(0);
        self.sent.is_empty()
    }

    fn finish(&mut self) {
        self.wait_for(self.submission);
    }

    fn take_error(&mut self) -> Result<()> {
        self.error.take().map_or(Ok(()), Err)
    }

    fn read(&mut self, memory: &DataPtr, offset: usize, to: &mut [u8]) -> Result<()> {
        let block = block_of(memory)?;
        self.wait_for(block.usage.written_in.load(Relaxed));
        self.take_error()?;
        let from = block.buffer().address(block.offset() + offset, to.len());
        // SAFETY: `address` checked the range. All commands that write to the block have finished,
        // and new ones cannot be encoded meanwhile, because that needs the lock which the caller of
        // this function holds. The two sides do not overlap: one is a buffer of Metal.
        unsafe { to.as_mut_ptr().copy_from_nonoverlapping(from.as_ptr(), to.len()) };
        Ok(())
    }

    fn write(&mut self, memory: &DataPtr, offset: usize, from: &[u8]) -> Result<bool> {
        let block = block_of(memory)?;
        let last_use = block.usage.submission.load(Relaxed);
        if last_use > self.completed {
            self.retire(0);
            if last_use > self.completed {
                return Ok(false);
            }
        }
        let to = block.buffer().address(block.offset() + offset, from.len());
        // SAFETY: as in `read`, and no command that uses the block is on its way.
        unsafe { to.as_ptr().copy_from_nonoverlapping(from.as_ptr(), from.len()) };
        Ok(true)
    }

    fn unused_memory(&mut self, nbytes: usize) -> Result<DataPtr> {
        self.retire(0);
        if let Some(memory) = ALLOCATOR.allocate_unused(self.device, nbytes, self.completed) {
            return Ok(memory);
        }
        self.finish();
        ALLOCATOR.release_unused();
        ALLOCATOR
            .allocate_unused(self.device, nbytes, self.completed)
            .ok_or_else(|| torch_error!(OutOfMemory, "MPS backend out of memory: {nbytes} bytes"))
    }

    #[cfg(test)]
    fn num_programs(&self) -> usize {
        self.programs.len()
    }

    fn has_matrix_blocks(&self) -> bool {
        // All GPUs of Macs with Apple silicon have them, and macOS 15 runs on no older one with 32
        // threads in a plane.
        self.target.min_plane_size() == 32
    }
}
