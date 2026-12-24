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
//! The kernels run without bounds checks. A kernel must stay inside the elements that the command
//! gives it. For that, the caller has checked the sizes of its tensors, which happens when their
//! storages are locked, and kernels compare every index that comes from a tensor with the size.

use cubecl::frontend::{BufferCompilationArg, InputScalarCompilationArg, SequenceCompilationArg};
use cubecl::ir::settings::{Dim3, ExecutionMode, KernelSettings};
use cubecl::ir::{AddressType, DeviceProperties, ElemType, TargetProperties};
use cubecl::prelude::CubeKernel;
use smallvec::SmallVec;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::Arc;
use torch2rust_c10::{Access, DataPtr, Result};

/// A kernel with everything that is fixed when it is compiled. See the [module](self).
pub(crate) trait Kernel: Debug + Send + Sync + 'static {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel>;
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
    fn to_owned(&self) -> Box<dyn AnyKernel>;
    fn build(&self, target: &Target) -> Box<dyn CubeKernel>;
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

    fn to_owned(&self) -> Box<dyn AnyKernel> {
        Box::new(self.clone())
    }

    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        Kernel::build(self, target)
    }
}

/// A fast hash for small keys. Every command looks up its program with it, and nobody chooses the
/// keys to collide.
#[derive(Default)]
struct KeyHasher(u64);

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

/// The compiled programs of a device.
pub(crate) struct Programs<P> {
    #[allow(clippy::type_complexity)]
    entries: HashMap<u64, SmallVec<[(Box<dyn AnyKernel>, P); 1]>, BuildHasherDefault<SameHasher>>,
}

impl<P> Default for Programs<P> {
    fn default() -> Self {
        Programs { entries: HashMap::default() }
    }
}

impl<P: Clone> Programs<P> {
    pub fn get_or_compile(
        &mut self,
        kernel: &dyn AnyKernel,
        compile: impl FnOnce() -> Result<P>,
    ) -> Result<P> {
        let same = self.entries.entry(kernel.key()).or_default();
        if let Some((_, program)) = same.iter().find(|(other, _)| kernel.is_equal(&**other)) {
            return Ok(program.clone());
        }
        let program = compile()?;
        same.push((kernel.to_owned(), program.clone()));
        Ok(program)
    }

    /// How many programs there are.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.values().map(|same| same.len()).sum()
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

    pub fn f32(mut self, value: f32) -> Self {
        self.floats.push(value);
        self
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

    /// The numbers in the memory layout that the compiled kernels expect: the scalars ordered by
    /// their type, and then the lengths of the buffers. Each part starts at a multiple of 8 bytes.
    pub fn pack(&self) -> SmallVec<[u64; 24]> {
        fn words(packed: &mut SmallVec<[u64; 24]>, values: impl ExactSizeIterator<Item = u32>) {
            let mut values = values;
            while let Some(low) = values.next() {
                let high = values.next().unwrap_or(0);
                packed.push(u64::from(low) | u64::from(high) << 32);
            }
        }
        let mut packed = SmallVec::new();
        words(&mut packed, self.floats.iter().map(|value| value.to_bits()));
        packed.extend(self.longs.iter().map(|value| *value as u64));
        words(&mut packed, self.words.iter().copied());
        words(&mut packed, self.buffers.iter().map(|buffer| buffer.count));
        packed
    }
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
            for i in 0..longs {
                command = command.i64(-7 - i);
                builder.scalars.push(-7 - i);
            }
            for i in 0..buffers {
                command = command.read(&memory, 0, 10 + i);
                builder.metadata.register_buffer(u64::from(10 + i), AddressType::U32);
            }
            assert_eq!(command.pack().to_vec(), builder.finish(AddressType::U32).data);
        }
    }

    #[test]
    fn programs_are_compiled_once() {
        let mut programs = Programs::default();
        let mut compiled = 0;
        let kernels: [&dyn AnyKernel; 5] = [&A(1), &A(2), &B(1), &A(1), &B(1)];
        let numbers = kernels.map(|kernel| {
            programs
                .get_or_compile(kernel, || {
                    compiled += 1;
                    Ok(compiled)
                })
                .unwrap()
        });
        assert_eq!(numbers, [1, 2, 3, 1, 3]);
        assert_eq!(programs.len(), 3);
    }
}
