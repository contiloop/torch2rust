// SPDX-License-Identifier: BSD-3-Clause

//! What a kernel is made from, and what one call of it needs.
//!
//! A kernel is a `#[cube]` function. A small structure that implements [`Kernel`] names the function
//! together with everything that is fixed when it is compiled: types, the number of dimensions, the
//! operation. Equal values share one compiled program. Sizes, strides and numbers are not part of it;
//! they come with each [`Command`], so that a training loop compiles nothing after its first step.
//!
//! ```ignore
//! #[cube(launch_unchecked)]
//! fn double<T: Numeric>(input: &[T], out: &mut [T], count: u32, #[define(T)] _t: ElemType) { … }
//!
//! #[derive(Debug, Clone, PartialEq, Eq, Hash)]
//! struct Double(ElemType);
//!
//! impl Kernel for Double {
//!     fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
//!         let settings = target.settings([256, 1, 1]);
//!         let (device, target) = target.properties();
//!         Box::new(double::Double::new(settings, device, target, buffer(), buffer(), (), self.0))
//!     }
//! }
//!
//! let command = Command::new(&Double(F32), [groups, 1, 1])
//!     .read(input, offset, elements)?
//!     .write(out, offset, elements)?
//!     .u32(count);
//! ```
//!
//! The buffers and the numbers of a command are in the order of the arguments of the function.
//!
//! # Safety of kernels
//!
//! Two threads must never write the same place with ordinary stores. For repeated indices any writer
//! may win, but its entire element must win. Use atomics or serialize writes, including error flags.
//!
//! The kernels run without bounds checks. A kernel must stay inside the elements that the command
//! gives it. For that, the caller has checked the sizes of its tensors, which happens when their
//! storages are locked, and kernels compare every index that comes from a tensor with the size.
//!
//! # Kernels for GPUs of NVIDIA
//!
//! `cuda` gets the same kernels, with limited hardware coverage. So keep to these rules, some of which a
//! Mac does not enforce. The tests in `recorder` look at every kernel and command that the suites cause.
//!
//! - A command has at most [`MAX_GROUPS`] groups in the second and in the third direction.
//! - Combine the numbers of a plane with the functions in `native::planes`.
//! - The compiler takes for granted that the buffers of a command have no element in common, unless all of
//!   them are only read. An output may still be an input as well (`x.add_(1)`) if a thread reads an element
//!   before it writes there, and no thread reads it later or needs what another has written.
//! - A buffer of vectors starts at a multiple of the size of a vector.
//! - A product and a sum may be rounded once instead of twice, as on a Mac.
//! - There are no blocks of `f32` that the hardware multiplies ([`crate::stream::Queue::has_matrix_blocks`]),
//!   so every kernel with them needs another one beside it.

use crate::joining::PairRule;
use crate::native::loops::LoopKernel;
use cubecl::frontend::{BufferCompilationArg, InputScalarCompilationArg, SequenceCompilationArg};
use cubecl::ir::settings::{Dim3, ExecutionMode, KernelSettings};
use cubecl::ir::{AddressType, DeviceProperties, ElemType, TargetProperties};
use cubecl::prelude::CubeKernel;
use smallvec::SmallVec;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::ops::Deref;
use std::sync::Arc;
use torch2rust_aten::tensor_utils::check_same_device;
use torch2rust_c10::{Access, DataPtr, Device, Result};

/// A kernel with everything that is fixed when it is compiled. See the [module](self).
pub(crate) trait Kernel: Debug + Send + Sync + 'static {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel>;

    /// What [`crate::joining`] needs to know, for a kernel that can be joined with others.
    fn loops(&self) -> Option<&dyn LoopKernel> {
        None
    }

    /// Which command before this one a special kernel can be joined with.
    fn pair_rule(&self) -> Option<PairRule> {
        None
    }
}

/// The device for which kernels are compiled.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    device: Arc<DeviceProperties>,
    target: Arc<TargetProperties>,
}

impl Target {
    pub fn new(device: Arc<DeviceProperties>, target: Arc<TargetProperties>) -> Target {
        Target { device, target }
    }

    /// The settings for groups of `units` threads. Addresses have 32 bits.
    pub fn settings(&self, units: [u32; 3]) -> KernelSettings {
        let [x, y, z] = units;
        KernelSettings::new(Dim3 { x, y, z }, ExecutionMode::Unchecked, AddressType::U32)
    }

    /// The least number of threads that run in lockstep, a *plane*.
    pub fn min_plane_size(&self) -> u32 {
        self.device.hardware.plane_size_min
    }

    /// The other two arguments with which the kernels of CubeCL are made.
    pub fn properties(&self) -> (Arc<DeviceProperties>, Arc<TargetProperties>) {
        (self.device.clone(), self.target.clone())
    }
}

/// Describes an argument that is a buffer to the constructor of a kernel.
pub(crate) fn buffer() -> BufferCompilationArg {
    BufferCompilationArg { inplace: None }
}

/// Describes an argument that is an [`cubecl::prelude::InputScalar`]: a number of a type that is
/// chosen when the kernel is made. A [`Command`] has numbers of `f32`, `i64` and `u32`.
pub(crate) fn number(ty: ElemType) -> InputScalarCompilationArg {
    InputScalarCompilationArg::new(ty)
}

/// Describes an argument that is a [`cubecl::prelude::Sequence`] of `count` numbers.
pub(crate) fn numbers<T>(count: usize) -> SequenceCompilationArg<T>
where
    T: cubecl::prelude::LaunchArg<CompilationArg = ()>,
{
    SequenceCompilationArg { values: std::iter::repeat_n((), count).collect() }
}

/// A [`Kernel`] as a key.
pub(crate) trait AnyKernel: Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn key(&self) -> u64;
    fn is_equal(&self, other: &dyn AnyKernel) -> bool;
    fn to_shared(&self) -> SharedKernel;
    fn build(&self, target: &Target) -> Box<dyn CubeKernel>;
    fn loops(&self) -> Option<&dyn LoopKernel>;
    fn pair_rule(&self) -> Option<PairRule>;
    #[cfg(test)]
    fn type_name(&self) -> &'static str;
}

impl<K: Kernel + Hash + Eq + Clone> AnyKernel for K {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn key(&self) -> u64 {
        let mut hasher = KeyHasher::default();
        TypeId::of::<K>().hash(&mut hasher);
        self.hash(&mut hasher);
        hasher.finish()
    }

    fn is_equal(&self, other: &dyn AnyKernel) -> bool {
        other.as_any().downcast_ref::<K>().is_some_and(|other| other == self)
    }

    fn to_shared(&self) -> SharedKernel {
        SharedKernel(Arc::new(self.clone()))
    }

    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        Kernel::build(self, target)
    }

    fn loops(&self) -> Option<&dyn LoopKernel> {
        Kernel::loops(self)
    }

    fn pair_rule(&self) -> Option<PairRule> {
        Kernel::pair_rule(self)
    }

    #[cfg(test)]
    fn type_name(&self) -> &'static str {
        std::any::type_name::<K>()
    }
}

/// A kernel of any type that several places own. Equal kernels are equal here too.
#[derive(Debug, Clone)]
pub(crate) struct SharedKernel(Arc<dyn AnyKernel>);

impl Deref for SharedKernel {
    type Target = dyn AnyKernel;

    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

impl PartialEq for SharedKernel {
    fn eq(&self, other: &SharedKernel) -> bool {
        self.is_equal(&**other)
    }
}

impl Eq for SharedKernel {}

impl Hash for SharedKernel {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.key());
    }
}

/// A fast hash for small keys. Every command looks up its program with it, and nobody chooses the
/// keys to collide.
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl KeyHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.add(value.into());
    }

    fn write_u32(&mut self, value: u32) {
        self.add(value.into());
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }

    fn write_isize(&mut self, value: isize) {
        self.add(value as u64);
    }
}

/// The key is a hash already.
#[derive(Default)]
struct SameHasher(u64);

impl Hasher for SameHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("the keys are numbers")
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// The number of a compiled program on its device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ProgramId(pub u32);

/// The compiled programs of a device.
pub(crate) struct Programs<P> {
    entries: Vec<(SharedKernel, P)>,
    places: HashMap<u64, SmallVec<[ProgramId; 1]>, BuildHasherDefault<SameHasher>>,
}

impl<P> Default for Programs<P> {
    fn default() -> Self {
        Programs { entries: Vec::new(), places: HashMap::default() }
    }
}

impl<P> Programs<P> {
    pub fn get_or_compile(
        &mut self,
        kernel: &dyn AnyKernel,
        compile: impl FnOnce() -> Result<P>,
    ) -> Result<ProgramId> {
        let key = kernel.key();
        let same = self.places.get(&key).into_iter().flatten();
        for id in same {
            if kernel.is_equal(&*self.entries[id.0 as usize].0) {
                return Ok(*id);
            }
        }
        let program = compile()?;
        let id = self.add(kernel.to_shared(), program);
        self.places.entry(key).or_default().push(id);
        Ok(id)
    }

    /// Adds a program that only its number finds.
    pub fn add(&mut self, kernel: SharedKernel, program: P) -> ProgramId {
        self.entries.push((kernel, program));
        ProgramId(self.entries.len() as u32 - 1)
    }

    pub fn program(&self, id: ProgramId) -> &P {
        &self.entries[id.0 as usize].1
    }

    pub fn kernel(&self, id: ProgramId) -> &SharedKernel {
        &self.entries[id.0 as usize].0
    }

    /// How many programs there are.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Memory that a command uses.
#[derive(Debug)]
pub(crate) struct Binding<'a> {
    pub memory: &'a DataPtr,
    /// Where the elements start, in bytes.
    pub offset: usize,
    /// The number of elements, or of vectors if the kernel sees the buffer as such.
    pub count: u32,
    pub access: Access,
}

/// CUDA starts at most so many groups in the second and in the third direction. Metal has no such limit.
pub(crate) const MAX_GROUPS: u32 = 65_535;

/// One call of a kernel.
#[derive(Debug)]
#[must_use = "a command does nothing until it is pushed"]
pub(crate) struct Command<'a> {
    pub kernel: &'a dyn AnyKernel,
    /// The number of groups of threads in each direction.
    pub groups: [u32; 3],
    pub buffers: SmallVec<[Binding<'a>; 6]>,
    pub floats: SmallVec<[f32; 4]>,
    pub longs: SmallVec<[i64; 2]>,
    pub words: SmallVec<[u32; 24]>,
}

impl<'a> Command<'a> {
    pub fn new(kernel: &'a dyn AnyKernel, groups: [u32; 3]) -> Command<'a> {
        Command {
            kernel,
            groups,
            buffers: SmallVec::new(),
            floats: SmallVec::new(),
            longs: SmallVec::new(),
            words: SmallVec::new(),
        }
    }

    /// A foreign binding would panic in CubeCL. Check the whole command before counting writes
    /// or letting it join another kernel, including commands with no work.
    pub fn check_device(&self, device: Device) -> Result<()> {
        for binding in &self.buffers {
            check_same_device(device, binding.memory.device())?;
        }
        Ok(())
    }

    fn bind(mut self, memory: &'a DataPtr, offset: usize, count: u32, access: Access) -> Self {
        self.buffers.push(Binding { memory, offset, count, access });
        self
    }

    /// Adds a buffer that the kernel only reads.
    pub fn read(self, memory: &'a DataPtr, offset: usize, count: u32) -> Self {
        self.bind(memory, offset, count, Access::Read)
    }

    /// Adds a buffer that the kernel writes, and perhaps reads.
    pub fn write(self, memory: &'a DataPtr, offset: usize, count: u32) -> Self {
        self.bind(memory, offset, count, Access::Write)
    }

    pub fn real(self, elem: crate::native::elem::Elem, value: f64) -> Self {
        if elem == crate::native::elem::Elem::F64 {
            self.f64(value)
        } else {
            self.f32(value as f32)
        }
    }

    pub fn f32(mut self, value: f32) -> Self {
        self.floats.push(value);
        self
    }

    /// Float64 and int64 are consecutive in CubeCL's sorted scalar table.
    /// Supply all doubles before any integer of the same width.
    pub fn f64(self, value: f64) -> Self {
        self.i64(value.to_bits() as i64)
    }

    pub fn i64(mut self, value: i64) -> Self {
        self.longs.push(value);
        self
    }

    pub fn u32(mut self, value: u32) -> Self {
        self.words.push(value);
        self
    }

    pub fn u32s(mut self, values: impl IntoIterator<Item = u32>) -> Self {
        self.words.extend(values);
        self
    }
}

pub(crate) type PackedNumbers = SmallVec<[u64; 24]>;

/// The numbers of a call in the memory layout that the compiled kernels expect: the scalars ordered by
/// their type, and then the lengths of the buffers. Each part starts at a multiple of 8 bytes.
pub(crate) fn pack(
    floats: &[f32],
    longs: &[i64],
    words: &[u32],
    counts: impl Iterator<Item = u32>,
) -> PackedNumbers {
    fn add(packed: &mut PackedNumbers, mut values: impl Iterator<Item = u32>) {
        while let Some(low) = values.next() {
            let high = values.next().unwrap_or(0);
            packed.push(u64::from(low) | u64::from(high) << 32);
        }
    }
    let mut packed = SmallVec::new();
    add(&mut packed, floats.iter().map(|value| value.to_bits()));
    packed.extend(longs.iter().map(|value| *value as u64));
    add(&mut packed, words.iter().copied());
    add(&mut packed, counts);
    packed
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::InfoBuilder;
    use torch2rust_c10::DeviceType;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct A(u32);
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct B(u32);

    impl Kernel for A {
        fn build(&self, _: &Target) -> Box<dyn CubeKernel> {
            unreachable!()
        }
    }
    impl Kernel for B {
        fn build(&self, _: &Target) -> Box<dyn CubeKernel> {
            unreachable!()
        }
    }

    #[test]
    fn every_binding_must_belong_to_the_queue_device() {
        use torch2rust_c10::ErrorKind;

        let device = Device::new(DeviceType::CUDA, 1);
        let local = DataPtr::null(device);
        let other = DataPtr::null(crate::cuda::CUDA);
        let command = || Command::new(&A(0), [0, 1, 1]);
        command().read(&local, 0, 0).write(&local, 0, 0).check_device(device).unwrap();
        for invalid in [
            command().write(&local, 0, 0).read(&other, 0, 0),
            command().read(&local, 0, 0).write(&other, 0, 0),
            command().read(&other, 0, 0),
        ] {
            let error = invalid.check_device(device).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Runtime);
            assert!(error.message().contains("cuda:0") && error.message().contains("cuda:1"));
        }
    }

    /// CubeCL packs the numbers itself when its own launcher is used.
    #[test]
    fn numbers_are_packed_as_cubecl_does() {
        let memory = DataPtr::null(DeviceType::MPS.into());
        for (floats, longs, words, buffers) in
            [(0, 0, 0, 1), (1, 0, 0, 3), (2, 1, 3, 2), (3, 2, 4, 5), (0, 1, 1, 4), (0, 0, 7, 0)]
        {
            let mut command = Command::new(&A(0), [1; 3]);
            let mut builder = InfoBuilder::default();
            for i in 0..words {
                command = command.u32(100 + i);
                builder.scalars.push(100 + i);
            }
            for i in 0..floats {
                command = command.f32(i as f32 + 0.5);
                builder.scalars.push(i as f32 + 0.5);
            }
            for value in [1.00000000001_f64, -2.5] {
                command = command.f64(value);
                builder.scalars.push(value);
            }
            for i in 0..longs {
                command = command.i64(-7 - i);
                builder.scalars.push(-7 - i);
            }
            for i in 0..buffers {
                command = command.read(&memory, 0, 10 + i);
                builder.metadata.register_buffer(u64::from(10 + i), AddressType::U32);
            }
            let counts = command.buffers.iter().map(|buffer| buffer.count);
            let packed = pack(&command.floats, &command.longs, &command.words, counts);
            assert_eq!(packed.to_vec(), builder.finish(AddressType::U32).data);
        }
    }

    #[test]
    fn programs_are_compiled_once() {
        let mut programs = Programs::default();
        let mut compiled = 0;
        let kernels: [&dyn AnyKernel; 5] = [&A(1), &A(2), &B(1), &A(1), &B(1)];
        let numbers = kernels.map(|kernel| {
            let compile = || {
                compiled += 1;
                Ok(compiled)
            };
            let id = programs.get_or_compile(kernel, compile).unwrap();
            assert!(kernel.is_equal(&**programs.kernel(id)));
            *programs.program(id)
        });
        assert_eq!(numbers, [1, 2, 3, 1, 3]);
        assert_eq!(programs.len(), 3);
    }
}
