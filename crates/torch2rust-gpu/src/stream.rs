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
//! A later task may join several commands into one kernel as long as nobody can see the results in
//! between. The place for that is [`Queue::push`]: it sees every command before it is encoded, with
//! its kernel as a value that can be inspected ([`crate::command::AnyKernel::as_any`]). A command
//! that waits to be joined must be encoded before `push` takes one that uses its memory in another
//! way, and before anything is sent.
//!
//! # Errors
//!
//! A command that fails on the GPU, and an index outside a tensor, are reported by the next call
//! that waits. All other tensors stay usable.

use crate::command::Command;
use parking_lot::{Mutex, MutexGuard};
use std::sync::Arc;
use torch2rust_c10::{DataPtr, Device, DeviceType, ErrorKind, Result, torch_error};

/// The way to one device.
pub(crate) trait CommandStream: Send {
    /// Puts a command behind those that came before.
    fn encode(&mut self, command: &Command) -> Result<()>;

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
/// GPU starts later. A chain of 40 additions with a wait at its end takes 147 µs with groups of 16,
/// 163 µs with 32 and 176 µs with 64.
const MAX_UNSENT: u32 = 16;

/// How many commands are sent if the GPU has nothing to do. It needs some 80 µs to begin, during
/// which the CPU can encode what follows. Without this, the chain above takes 168 µs.
const FIRST_SENT: u32 = 2;

/// How many commands of one operator are sent together at most ([`Gpu::together`]).
const MAX_TOGETHER: u32 = 256;

/// The commands of one device. It is behind a lock, so that threads take turns.
pub(crate) struct Queue {
    stream: Box<dyn CommandStream>,
    unsent: u32,
    /// How many [`Together`] there are.
    together: u32,
    /// Kernels that find an index outside a tensor write an [`IndexCheck`] here.
    index_errors: Option<Arc<DataPtr>>,
    /// Whether such a kernel ran since the last look.
    may_have_index_error: bool,
}

impl Queue {
    pub fn new(stream: Box<dyn CommandStream>) -> Queue {
        Queue { stream, unsent: 0, together: 0, index_errors: None, may_have_index_error: false }
    }

    pub fn push(&mut self, command: Command) -> Result<()> {
        // No elements, no work.
        if command.groups.contains(&0) {
            return Ok(());
        }
        self.stream.encode(&command)?;
        self.unsent += 1;
        let limit = if self.together > 0 { MAX_TOGETHER } else { MAX_UNSENT };
        let is_enough =
            self.unsent >= limit || (self.unsent == FIRST_SENT && self.stream.is_idle());
        if is_enough { self.send() } else { Ok(()) }
    }

    pub fn send(&mut self) -> Result<()> {
        self.unsent = 0;
        self.stream.send()
    }

    /// Waits for all commands and reports the first error among them.
    pub fn synchronize(&mut self) -> Result<()> {
        self.finish();
        let result = self.stream.take_error();
        // Look at the flag in any case, or it would be reported much later.
        result.and(self.take_index_error())
    }

    /// Waits for all commands. The next [`Queue::synchronize`] reports their errors.
    pub fn finish(&mut self) {
        self.unsent = 0;
        self.stream.finish();
    }

    pub fn read(&mut self, memory: &DataPtr, offset: usize, to: &mut [u8]) -> Result<()> {
        self.unsent = 0;
        if self.may_have_index_error {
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
        if from.is_empty() || self.stream.write(memory, offset, from)? {
            return Ok(());
        }
        let staging = self.stream.unused_memory(from.len())?;
        self.stream.write(&staging, 0, from)?;
        copy(self, &staging)
    }

    /// The buffer for the last argument of a kernel that checks indices. Pass it as if it were only
    /// read: it does not matter which of several commands writes first.
    pub fn index_errors(&mut self) -> Result<Arc<DataPtr>> {
        self.may_have_index_error = true;
        if let Some(memory) = &self.index_errors {
            return Ok(memory.clone());
        }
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
        self.stream.read(&memory, 0, &mut code)?;
        let Some(check) = IndexCheck::from_code(u32::from_le_bytes(code)) else { return Ok(()) };
        self.stream.write(&memory, 0, &[0; 4])?;
        Err(torch_error!(
            Index,
            "aten::{} on the GPU got an index that is out of range. It left out the elements at such \
             places. The error is reported when the program next waits for the GPU.",
            check.name()
        ))
    }

    #[cfg(test)]
    pub fn num_programs(&self) -> usize {
        self.stream.num_programs()
    }

    pub fn has_matrix_blocks(&self) -> bool {
        self.stream.has_matrix_blocks()
    }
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
pub(crate) fn gpu(device_type: DeviceType) -> Result<&'static Gpu> {
    let gpu = match device_type {
        DeviceType::MPS => crate::mps::gpu(),
        #[cfg(feature = "cuda")]
        DeviceType::CUDA => crate::cuda::gpu(),
        _ => None,
    };
    gpu.ok_or_else(|| {
        torch_error!(NotImplemented, "this machine has no device '{device_type}' for torch2rust")
    })
}

/// Takes the queue of a device. Take the locks of storages before it, and allocate memory before it.
pub(crate) fn queue(device: Device) -> Result<MutexGuard<'static, Queue>> {
    Ok(gpu(device.device_type())?.lock())
}

/// The error for memory that another allocator made.
#[cold]
pub(crate) fn foreign_memory() -> torch2rust_c10::Error {
    torch2rust_c10::Error::new(
        ErrorKind::Runtime,
        "the memory of a tensor comes from another allocator",
    )
}
