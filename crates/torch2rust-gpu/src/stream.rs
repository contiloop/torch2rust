// SPDX-License-Identifier: BSD-3-Clause

//! The commands of a device: one queue, in the order of the calls.
//!
//! Two things happen to a command, and they are kept apart:
//!
//! - [`CommandStream::encode`] puts it behind the commands before it. That costs a fraction of a
//!   microsecond, and the GPU knows nothing of it yet.
//! - [`CommandStream::send`] hands everything that was encoded to the GPU. [`Queue::push`] decides
//!   when, and [`Queue::synchronize`] and reading do it because somebody waits.
//!
//! There are two streams. [`crate::mps`] encodes for Metal directly, which costs a tenth of what the
//! runtime of CubeCL needs. [`crate::cubecl_stream`] goes through that runtime, for CUDA.
//!
//! # Joining commands
//!
//! Commands wait in the queue before they are encoded, so that [`crate::joining`] can make one kernel of
//! several. They are encoded when there are enough, before the CPU reads or writes memory, and before
//! anything is sent. So nothing outside this file notices that they wait.
//!
//! # Errors
//!
//! A command that fails on the GPU, and an index outside a tensor, are reported by the next call
//! that waits. All other tensors stay usable. A kernel that does not compile, and memory that does not
//! belong to the device, are errors of the operator that makes the command.

use crate::command::{AnyKernel, Command, PackedNumbers, ProgramId, SharedKernel, pack};
use crate::joining::{CommandCounts, Joiner, MAX_EXPECTED, MAX_WAITING, Waiting};
use crate::memory::{Block, block_of};
use parking_lot::{Mutex, MutexGuard};
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_aten::tensor_utils::check_same_device;
use torch2rust_c10::{
    Access, DataPtr, Device, DeviceType, Error, ErrorKind, Result, torch_check, torch_error,
};

/// Memory for a buffer of a kernel.
#[derive(Debug)]
pub(crate) struct Bound<'a> {
    pub block: &'a dyn Block,
    /// Where the elements start in the block, in bytes.
    pub offset: usize,
    pub access: Access,
}

/// A command that is ready to be encoded.
#[derive(Debug)]
pub(crate) struct Call<'a> {
    pub program: ProgramId,
    /// The number of groups of threads in each direction.
    pub groups: [u32; 3],
    pub buffers: SmallVec<[Bound<'a>; 6]>,
    pub numbers: PackedNumbers,
}

impl<'a> Call<'a> {
    /// Counts what the command writes, so call it once.
    fn new(command: &Command<'a>, program: ProgramId) -> Result<Call<'a>> {
        let mut buffers = SmallVec::new();
        for binding in &command.buffers {
            let (block, offset) = (block_of(binding.memory)?, binding.offset);
            torch_check!(offset <= block.nbytes(), "a tensor starts outside its memory");
            if binding.access == Access::Write {
                block.owners().count_write();
            }
            buffers.push(Bound { block, offset, access: binding.access });
        }
        let counts = command.buffers.iter().map(|buffer| buffer.count);
        let numbers = pack(&command.floats, &command.longs, &command.words, counts);
        Ok(Call { program, groups: command.groups, buffers, numbers })
    }
}

/// The way to one device.
pub(crate) trait CommandStream: Send {
    /// Whether joined kernels may run on the device.
    fn can_join(&self) -> bool {
        true
    }

    /// The program of a kernel, which is compiled if this is the first time.
    fn program(&mut self, kernel: &dyn AnyKernel) -> Result<ProgramId>;

    /// The kernel of a program.
    fn kernel(&self, program: ProgramId) -> SharedKernel;

    /// Compiles a kernel while the program goes on, if the stream can do that.
    fn compile_ahead(&mut self, kernel: SharedKernel);

    /// The next of the kernels from [`CommandStream::compile_ahead`], in their order. `None` if it is
    /// not ready.
    fn take_compiled(&mut self) -> Option<Result<ProgramId>>;

    /// Puts a command behind those that came before.
    fn encode(&mut self, call: &Call) -> Result<()>;

    /// Hands all encoded commands to the GPU and does not wait.
    fn send(&mut self) -> Result<()>;

    /// Whether the GPU has finished everything that was sent.
    fn is_idle(&mut self) -> bool;

    /// Sends the commands and waits until all have finished. Keeps an error for
    /// [`CommandStream::take_error`].
    fn finish(&mut self);

    /// The first error among the finished commands that nobody took yet.
    fn take_error(&mut self) -> Result<()>;

    /// Copies bytes to the CPU, after the commands that write them have finished.
    fn read(&mut self, memory: &DataPtr, offset: usize, to: &mut [u8]) -> Result<()>;

    /// Copies bytes from the CPU, or returns false if commands still use the memory.
    fn write(&mut self, memory: &DataPtr, offset: usize, from: &[u8]) -> Result<bool>;

    /// New memory that no command uses, not even one from before it was freed.
    fn unused_memory(&mut self, nbytes: usize) -> Result<DataPtr>;

    /// How many programs were compiled.
    #[cfg(test)]
    fn num_programs(&self) -> usize;

    /// Whether kernels can multiply blocks of 8x8 `f32` as one operation.
    fn has_matrix_blocks(&self) -> bool;
}

/// How many commands are sent together at most. Larger groups cost less for each command, but the
/// GPU starts later. A chain of 40 additions that are not joined, with a wait at its end, takes 147 µs
/// with groups of 16, 163 µs with 32 and 176 µs with 64.
const MAX_UNSENT: u32 = 16;

/// How many commands are sent if the GPU has nothing to do. It needs some 80 µs to begin, during
/// which the CPU can encode what follows. Without this, the chain above takes 168 µs.
const FIRST_SENT: u32 = 2;

/// How many commands of one operator are sent together at most ([`Gpu::together`]).
const MAX_TOGETHER: u32 = 256;

/// The commands of one device. It is behind a lock, so that threads take turns.
pub(crate) struct Queue {
    device: Device,
    stream: Box<dyn CommandStream>,
    /// The newest commands. All that came before them are encoded.
    waiting: Vec<Waiting>,
    /// How many of the next commands wait in any case ([`Queue::expect`]).
    expected: usize,
    joiner: Joiner,
    /// How many commands were encoded since the last time that they were sent. Joined ones count too.
    unsent: u32,
    /// The number of the composite operator whose commands come now, or 0.
    composite: u32,
    /// How many composite operators there were, and how many have not ended.
    num_composites: u32,
    open_composites: u32,
    /// How many [`Together`] there are.
    together: u32,
    /// Kernels that find an index outside a tensor write an [`IndexCheck`] here.
    index_errors: Option<Arc<DataPtr>>,
    /// Whether such a kernel ran since the last look.
    may_have_index_error: bool,
    /// Why waiting commands could not be encoded, until the next call that waits.
    error: Option<torch2rust_c10::Error>,
}

impl Queue {
    pub fn new(device: Device, stream: Box<dyn CommandStream>) -> Queue {
        Queue {
            device,
            stream,
            waiting: Vec::with_capacity(MAX_WAITING),
            expected: 0,
            joiner: Joiner::default(),
            unsent: 0,
            composite: 0,
            num_composites: 0,
            open_composites: 0,
            together: 0,
            error: None,
            index_errors: None,
            may_have_index_error: false,
        }
    }

    pub fn push(&mut self, command: Command) -> Result<()> {
        command.check_device(self.device)?;
        // No elements, no work.
        if command.groups.contains(&0) {
            return Ok(());
        }
        let program = self.stream.program(command.kernel)?;
        // The commands of an optimizer have nothing in common.
        if self.together > 0 || !Joiner::is_on() || !self.stream.can_join() {
            self.encode_waiting();
            self.joiner.count_direct();
            self.stream.encode(&Call::new(&command, program)?)?;
            return self.send_if_enough(1);
        }
        let command = Waiting::new(command, program, self.composite)?;
        // The tensors of the commands before may be gone now, those of this one are not.
        if self.expected > 0 {
            self.expected -= 1;
        } else if self.is_full_for(&command) || self.should_start(&command) {
            self.encode_waiting();
        }
        self.waiting.push(command);
        Ok(())
    }

    /// Says that an operator is about to push so many commands, at most [`MAX_EXPECTED`]. They will wait
    /// together with the command after them, even if that makes more than usual. So this one can be joined
    /// with all of them.
    pub fn expect(&mut self, commands: usize) {
        let expected = commands.min(MAX_EXPECTED) + 1;
        if self.waiting.len() + expected > MAX_EXPECTED + 1 {
            self.encode_waiting();
        }
        self.expected = expected;
    }

    /// Whether as many commands wait as may. A command that can become one with the last of them still finds
    /// room.
    fn is_full_for(&self, next: &Waiting) -> bool {
        self.waiting.len() >= MAX_WAITING
            && !(self.waiting.len() <= MAX_EXPECTED
                && self.waiting.last().is_some_and(|last| next.can_join(last)))
    }

    /// Whether the GPU could begin with the waiting commands, because it has nothing to do and the next
    /// one does not go on with their results.
    fn should_start(&mut self, next: &Waiting) -> bool {
        self.waiting.len() >= FIRST_SENT as usize
            && self.unsent == 0
            && !Joiner::is_at_once()
            && !self.waiting.iter().any(|command| next.continues(command))
            && self.stream.is_idle()
    }

    /// Everything until [`Queue::end_composite`] belongs to one operator. With several threads, or if one
    /// such operator calls another, it can be more than that, which only means that some more commands
    /// may be joined.
    pub fn begin_composite(&mut self) {
        if self.open_composites == 0 {
            self.num_composites = self.num_composites.wrapping_add(1).max(1);
            self.composite = self.num_composites;
        }
        self.open_composites += 1;
    }

    pub fn end_composite(&mut self) {
        self.open_composites -= 1;
        if self.open_composites == 0 {
            self.composite = 0;
        }
    }

    /// Encodes the commands that wait. Call it when somebody gets to see their results.
    pub fn encode_waiting(&mut self) {
        self.expected = 0;
        if self.waiting.is_empty() {
            return;
        }
        let count = self.waiting.len() as u32;
        let result = self.joiner.encode(&mut self.waiting, &mut *self.stream);
        self.waiting.clear();
        let result = result.and(self.send_if_enough(count));
        // The operators of these commands have returned already.
        if let Err(error) = result {
            self.error.get_or_insert(error);
        }
    }

    /// Sends the commands if there are enough, after `count` new ones.
    fn send_if_enough(&mut self, count: u32) -> Result<()> {
        let before = self.unsent;
        self.unsent += count;
        let limit = if self.together > 0 { MAX_TOGETHER } else { MAX_UNSENT };
        let is_enough = self.unsent >= limit
            || (before < FIRST_SENT && self.unsent >= FIRST_SENT && self.stream.is_idle());
        if is_enough { self.send() } else { Ok(()) }
    }

    /// Sends what was encoded.
    fn send(&mut self) -> Result<()> {
        self.unsent = 0;
        self.stream.send()
    }

    /// Waits for all commands and reports the first error among them.
    pub fn synchronize(&mut self) -> Result<()> {
        self.finish();
        let result = self.error.take().map_or(Ok(()), Err).and(self.stream.take_error());
        // Look at the flag in any case, or it would be reported much later.
        result.and(self.take_index_error())
    }

    /// Waits for all commands. The next [`Queue::synchronize`] reports their errors.
    pub fn finish(&mut self) {
        self.encode_waiting();
        self.unsent = 0;
        self.stream.finish();
    }

    pub fn read(&mut self, memory: &DataPtr, offset: usize, to: &mut [u8]) -> Result<()> {
        check_same_device(self.device, memory.device())?;
        self.encode_waiting();
        self.unsent = 0;
        if self.may_have_index_error || self.error.is_some() {
            self.synchronize()?;
        }
        self.stream.read(memory, offset, to)
    }

    /// Copies bytes from the CPU. Commands before this one still see the old ones. If they use the
    /// memory, the bytes go to other memory first, and `copy` makes the command that moves them.
    pub fn write(
        &mut self,
        memory: &DataPtr,
        offset: usize,
        from: &[u8],
        copy: impl FnOnce(&mut Queue, &DataPtr) -> Result<()>,
    ) -> Result<()> {
        check_same_device(self.device, memory.device())?;
        block_of(memory)?.owners().count_write();
        // The stream knows only of encoded commands that they use memory.
        self.encode_waiting();
        if from.is_empty() || self.stream.write(memory, offset, from)? {
            return Ok(());
        }
        let staging = self.stream.unused_memory(from.len())?;
        self.stream.write(&staging, 0, from)?;
        copy(self, &staging)
    }

    /// Bind this buffer for writing. Threads that detect invalid indices store their code atomically.
    pub fn index_errors(&mut self) -> Result<Arc<DataPtr>> {
        self.may_have_index_error = true;
        if let Some(memory) = &self.index_errors {
            return Ok(memory.clone());
        }
        self.encode_waiting();
        let memory = Arc::new(self.stream.unused_memory(4)?);
        self.stream.write(&memory, 0, &[0; 4])?;
        self.index_errors = Some(memory.clone());
        Ok(memory)
    }

    /// Call it only when all commands have finished.
    fn take_index_error(&mut self) -> Result<()> {
        let Some(memory) = self.index_errors.clone().filter(|_| self.may_have_index_error) else {
            return Ok(());
        };
        self.may_have_index_error = false;
        let mut code = [0; 4];
        if let Err(error) = self.stream.read(&memory, 0, &mut code) {
            // A command that should have written there failed. The next ones get other memory.
            self.index_errors = None;
            return Err(error);
        }
        let Some(check) = IndexCheck::from_code(u32::from_le_bytes(code)) else { return Ok(()) };
        self.stream.write(&memory, 0, &[0; 4])?;
        Err(check.error(
            memory.device(),
            " It left out the elements at such places. The error is reported when the program next \
             waits for the GPU.",
        ))
    }

    #[cfg(test)]
    pub fn num_programs(&self) -> usize {
        self.stream.num_programs()
    }

    pub fn counts(&self) -> CommandCounts {
        self.joiner.counts
    }

    pub fn has_matrix_blocks(&self) -> bool {
        MATRIX_BLOCKS.load(Ordering::Relaxed) && self.stream.has_matrix_blocks()
    }
}

/// It holds for the whole process, because only tests change it.
static MATRIX_BLOCKS: AtomicBool = AtomicBool::new(true);

/// Decides whether kernels may multiply blocks of numbers as one operation if the GPU can. Those of NVIDIA
/// cannot do it with `f32`, and without this, no test on a Mac would use the kernels that they get.
pub fn set_matrix_blocks(may_be_used: bool) {
    MATRIX_BLOCKS.store(may_be_used, Ordering::Relaxed);
}

/// The operators whose kernels check indices.
macro_rules! index_checks {
    ($($variant:ident = $name:literal,)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub(crate) enum IndexCheck { $($variant,)* }

        impl IndexCheck {
            const ALL: &[IndexCheck] = &[$(IndexCheck::$variant,)*];

            pub fn name(self) -> &'static str {
                match self { $(IndexCheck::$variant => $name,)* }
            }
        }
    };
}

index_checks! {
    Gather = "gather",
    Scatter = "scatter",
    ScatterAdd = "scatter_add",
    IndexAdd = "index_add",
    IndexSelect = "index_select",
    Index = "index",
    IndexPut = "index_put_",
    NllLoss = "nll_loss",
    NllLossBackward = "nll_loss_backward",
}

impl IndexCheck {
    /// What the kernel writes. 0 means that everything was in range.
    pub fn code(self) -> u32 {
        self as u32 + 1
    }

    fn from_code(code: u32) -> Option<IndexCheck> {
        IndexCheck::ALL.get((code as usize).checked_sub(1)?).copied()
    }

    /// The error for a wrong index. In PyTorch, a kernel for CUDA stops at an assertion then.
    pub fn error(self, device: Device, more: &str) -> Error {
        let kind = if device.is_cuda() { ErrorKind::Accelerator } else { ErrorKind::Index };
        let name = self.name();
        Error::new(
            kind,
            format!("aten::{name} on the GPU got an index that is out of range.{more}"),
        )
    }
}

/// A device that is in use.
pub(crate) struct Gpu {
    queue: Mutex<Queue>,
}

impl Gpu {
    pub fn new(queue: Queue) -> Gpu {
        Gpu { queue: Mutex::new(queue) }
    }

    pub fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock()
    }

    /// Until the result is dropped, more commands than usual are sent together. An operator that makes a
    /// command for each of many tensors holds it, because a group costs as much as ten small commands
    /// and the program will not wait for the first of them. The lock of the queue stays free.
    pub fn together(&self) -> Together<'_> {
        self.lock().together += 1;
        Together(self)
    }
}

/// See [`Gpu::together`].
pub(crate) struct Together<'a>(&'a Gpu);

impl Drop for Together<'_> {
    fn drop(&mut self) {
        let mut queue = self.0.lock();
        queue.together -= 1;
        if queue.together == 0 && queue.unsent >= MAX_UNSENT {
            // A failure is reported by the next call that waits, as that of a command.
            let _ = queue.send();
        }
    }
}

/// The device of a kind, which is set up when it is needed for the first time.
pub(crate) fn gpu(device: Device) -> Result<&'static Gpu> {
    let device_type = device.device_type();
    crate::refuse_copies(device_type)?;
    let gpu = match device_type {
        DeviceType::MPS => crate::mps::gpu(),
        DeviceType::CUDA => return crate::cuda::gpu(device),
        _ => None,
    };
    gpu.ok_or_else(|| {
        torch_error!(NotImplemented, "this machine has no device '{device_type}' for torch2rust")
    })
}

/// Takes the queue of a device. Take the locks of storages before it, and allocate memory before it.
pub(crate) fn queue(device: Device) -> Result<MutexGuard<'static, Queue>> {
    Ok(gpu(device)?.lock())
}

/// The error for memory that another allocator made.
#[cold]
pub(crate) fn foreign_memory() -> torch2rust_c10::Error {
    torch2rust_c10::Error::new(
        ErrorKind::Runtime,
        "the memory of a tensor comes from another allocator",
    )
}
