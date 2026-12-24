// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/Loops.cuh
//   replaced aten/src/ATen/native/cuda/CUDALoops.cuh
//   replaced aten/src/ATen/native/cuda/CUDAJitLoops.cuh
//   replaced aten/src/ATen/native/cuda/JitLoops.cuh
//   replaced aten/src/ATen/native/cuda/MemoryAccess.cuh
//   replaced aten/src/ATen/cuda/detail/OffsetCalculator.cuh
//   replaced aten/src/ATen/cuda/detail/IntegerDivider.cuh

//! Kernels that compute every element of the output from the elements at the same place of the
//! inputs.
//!
//! An [`Operation`] says what happens to one element. [`elementwise`] takes the operands from a
//! [`TensorIterator`] and chooses the loops: one over memory without gaps, or several with strides.
//! The kernel computes in one type, reads each operand in its own type, and converts. So operands
//! of different types need no temporary tensors ([`torch2rust_aten::Backend::kernels_cast`]).

use super::elem::Elem;
use crate::command::{Command, Kernel, Target, buffer};
use crate::stream::{Queue, queue};
use cubecl::ir::Scope;
use cubecl::ir::settings::KernelSettings;
use cubecl::ir::{DeviceProperties, ElemType, TargetProperties};
use cubecl::prelude::*;
use smallvec::SmallVec;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;
use torch2rust_aten::{LoopNest, TensorIterator};
use torch2rust_c10::type_cast::Cast as _;
use torch2rust_c10::{DataPtr, Result, Scalar};

/// Marks the type in which a kernel computes.
pub(crate) struct Compute;
/// Marks the type of an operand in memory. It is set anew for each operand.
struct Stored;
pub(crate) type T = DynamicScalar<Compute>;
type M = DynamicScalar<Stored>;
/// Elements while a kernel is put together.
pub(crate) type V = NativeExpand<T>;

/// What happens to one element. Equal values are the same program.
pub(crate) trait Operation: Debug + Clone + Eq + Hash + Send + Sync + 'static {
    /// Whether the old elements of the outputs come before the inputs.
    fn reads_outputs(&self) -> bool {
        false
    }

    /// Gets the inputs of the iterator and then the constants of the call, and returns the outputs.
    fn expand(&self, scope: &Scope, values: &[V]) -> SmallVec<[V; 2]>;
}

/// Defines operations with one output. Each is a `#[cube]` function that is generic over the type.
macro_rules! operations {
    ($(#[$attribute:meta])* $name:ident { $($variant:ident => $function:ident($($value:ident),*),)* }) => {
        $(#[$attribute])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub(crate) enum $name { $($variant,)* }

        impl crate::native::loops::Operation for $name {
            fn expand(
                &self,
                scope: &cubecl::ir::Scope,
                values: &[crate::native::loops::V],
            ) -> smallvec::SmallVec<[crate::native::loops::V; 2]> {
                let mut values = values.iter().copied();
                let result = match self {
                    $($name::$variant => {
                        $(let $value = values.next().expect("the call has all values");)*
                        $function::expand::<crate::native::loops::T>(scope, $($value),*)
                    })*
                };
                assert!(values.next().is_none(), "{self:?} got too many values");
                smallvec::smallvec![result]
            }
        }
    };
}
pub(crate) use operations;

/// Where the elements of an operand are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Layout {
    /// One after the other.
    Contiguous,
    /// One element for all places.
    Single,
    /// With a stride for every dimension.
    Strided,
    /// Not in a buffer: a number that comes with the command.
    Number,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Format {
    elem: Elem,
    layout: Layout,
}

/// The kernel for an operation and the layout of its operands.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Elementwise<O> {
    operation: O,
    compute: Elem,
    /// The outputs, the inputs, and then the constants.
    operands: SmallVec<[Format; 5]>,
    outputs: u8,
    rank: u8,
    /// Whether an operand runs backwards, so that its first element is not the lowest.
    has_starts: bool,
}

/// Threads per group. The GPU starts groups at a limited rate, so with 256 threads a sum of a million
/// elements would take twice as long. Handling several elements per thread gains nothing beyond that.
pub(super) const UNITS: u32 = 1024;

impl<O: Operation> Kernel for Elementwise<O> {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]).kernel_name("elementwise");
        Box::new(Built { kernel: self.clone(), settings, device, target: properties })
    }
}

/// CubeCL generates such a structure for a function with fixed arguments. Here their number depends
/// on the operation.
struct Built<O> {
    kernel: Elementwise<O>,
    settings: KernelSettings,
    device: Arc<DeviceProperties>,
    target: Arc<TargetProperties>,
}

impl<O: Operation> KernelMetadata for Built<O> {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(self.settings.cube_dim)
            .mode(self.settings.execution_mode)
            .address_type(self.settings.address_type)
            .info(self.kernel.clone())
    }

    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}

impl<O: Operation> CubeKernel for Built<O> {
    fn define(&self) -> KernelDefinition {
        let kernel = &self.kernel;
        let name = self.id().entrypoint_name(&self.settings.kernel_name);
        let mut builder = KernelBuilder::new(self.settings.clone().kernel_name(name));
        builder.runtime_properties((*self.target).clone());
        builder.device_properties(&self.device);
        builder.register_type::<T>(kernel.compute.ty());

        // The order of the arguments is that of the calls in `push`.
        let mut buffers = Vec::new();
        for operand in &kernel.operands {
            builder.register_type::<M>(operand.elem.ty());
            let is_memory = operand.layout != Layout::Number;
            buffers.push(is_memory.then(|| <[M] as LaunchArg>::expand(&buffer(), &mut builder)));
        }
        let count = <u32 as LaunchArg>::expand(&(), &mut builder);
        let sizes: Vec<NativeExpand<u32>> =
            (1..kernel.rank).map(|_| <u32 as LaunchArg>::expand(&(), &mut builder)).collect();
        let mut strides = Vec::new();
        for operand in &kernel.operands {
            let is_strided = operand.layout == Layout::Strided;
            let count = if is_strided { kernel.rank } else { 0 };
            let start = is_strided && kernel.has_starts;
            let numbers = (0..count + u8::from(start))
                .map(|_| <u32 as LaunchArg>::expand(&(), &mut builder))
                .collect::<Vec<_>>();
            strides.push(numbers);
        }
        let numbers: Vec<Option<V>> = kernel
            .operands
            .iter()
            .map(|operand| {
                let is_number = operand.layout == Layout::Number;
                is_number.then(|| number(&mut builder, kernel.compute))
            })
            .collect();

        let scope = &builder.scope;
        let position = position::expand(scope);
        let is_inside = position.__expand_lt_method(scope, &count);
        if_expand(scope, is_inside, |scope| {
            let index = coordinates(scope, position, &sizes);
            let outputs = usize::from(kernel.outputs);
            let first = if kernel.operation.reads_outputs() { 0 } else { outputs };
            let values: Vec<V> = (first..kernel.operands.len())
                .map(|arg| {
                    let operand = kernel.operands[arg];
                    if let Some(number) = numbers[arg] {
                        return number;
                    }
                    scope.register_type::<M>(operand.elem.ty());
                    let is_bool = operand.elem == Elem::Bool;
                    let buffer = buffers[arg].as_ref().expect("the operand has a buffer");
                    let place = place(scope, operand, position, &index, &strides[arg]);
                    load::expand(scope, buffer, place, is_bool)
                })
                .collect();
            let results = kernel.operation.expand(scope, &values);
            assert_eq!(results.len(), outputs, "{kernel:?} has another number of outputs");
            for (arg, result) in results.into_iter().enumerate() {
                let operand = kernel.operands[arg];
                scope.register_type::<M>(operand.elem.ty());
                let is_bool = operand.elem == Elem::Bool;
                let buffer = buffers[arg].as_mut().expect("the output has a buffer");
                let place = place(scope, operand, position, &index, &strides[arg]);
                let wraps = operand.elem == Elem::U8 && kernel.compute.is_float();
                store::expand(scope, buffer, place, result, is_bool, wraps);
            }
        });
        builder.build()
    }
}

fn number(builder: &mut KernelBuilder, compute: Elem) -> V {
    if compute.is_float() {
        let value = <f32 as LaunchArg>::expand(&(), builder);
        convert::expand::<f32, T>(&builder.scope, value)
    } else {
        let value = <i64 as LaunchArg>::expand(&(), builder);
        convert::expand::<i64, T>(&builder.scope, value)
    }
}

#[cube]
fn convert<A: Numeric, B: Numeric>(value: A) -> B {
    B::cast_from(value)
}

/// The number of this thread. The groups of these kernels have one dimension.
#[cube]
fn position() -> u32 {
    ABSOLUTE_POS_X
}

/// The place in every dimension, the innermost first. `sizes` lacks the outermost.
fn coordinates(
    scope: &Scope,
    position: NativeExpand<u32>,
    sizes: &[NativeExpand<u32>],
) -> Vec<NativeExpand<u32>> {
    let mut rest = position;
    let mut index = Vec::new();
    for size in sizes {
        let next = rest.__expand_div_method(scope, *size);
        let start = next.__expand_mul_method(scope, *size);
        index.push(rest.__expand_sub_method(scope, start));
        rest = next;
    }
    index.push(rest);
    index
}

fn place(
    scope: &Scope,
    operand: Format,
    position: NativeExpand<u32>,
    index: &[NativeExpand<u32>],
    strides: &[NativeExpand<u32>],
) -> NativeExpand<u32> {
    match operand.layout {
        Layout::Contiguous => return position,
        Layout::Single => return 0u32.into(),
        _ => {}
    }
    let products = index.iter().zip(strides);
    let products = products.map(|(index, stride)| index.__expand_mul_method(scope, *stride));
    // A last number without a dimension is where the operand starts.
    products
        .chain(strides.get(index.len()).copied())
        .reduce(|a, b| a.__expand_add_method(scope, b))
        .expect("there is at least one dimension")
}

#[cube]
fn load(buffer: &[M], place: u32, #[comptime] is_bool: bool) -> T {
    let value = buffer[place as usize];
    if is_bool { T::cast_from(value != M::from_int(0)) } else { T::cast_from(value) }
}

#[cube]
fn store(
    buffer: &mut [M],
    place: u32,
    value: T,
    #[comptime] is_bool: bool,
    #[comptime] wraps: bool,
) {
    if is_bool {
        buffer[place as usize] = M::cast_from(value != T::from_int(0));
    } else if wraps {
        // Alone, the conversion would turn negative numbers into 0. On the CPU they wrap around.
        buffer[place as usize] = M::cast_from(i64::cast_from(value));
    } else {
        buffer[place as usize] = M::cast_from(value);
    }
}

/// Where a kernel finds an operand.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Operand<'a> {
    /// The memory. The loops say where in it.
    Memory(&'a DataPtr),
    Number(Scalar),
}

/// Runs an operation on the operands of an iterator, whose loops may have been changed. `compute` is
/// the type to compute in, and `constants` are further inputs.
pub(crate) fn elementwise(
    iter: &TensorIterator,
    compute: Elem,
    operation: impl Operation,
    constants: &[Scalar],
) -> Result<()> {
    let args = 0..iter.ntensors();
    let number = |arg| -> Result<Option<Scalar>> {
        let is_number = arg >= iter.noutputs() && iter.is_cpu_scalar(arg);
        is_number.then(|| iter.cpu_scalar(arg)).transpose()
    };
    let numbers: SmallVec<[Option<Scalar>; 5]> = args.clone().map(number).collect::<Result<_>>()?;
    // A number may have a type that the GPU lacks, as the `f64` in `x + 0.5`.
    let elem = |arg: usize| match numbers[arg] {
        Some(_) => Ok(compute),
        None => Elem::stored(iter.dtype(arg)),
    };
    let elems: SmallVec<[Elem; 5]> = args.clone().map(elem).collect::<Result<_>>()?;
    let locked = iter.lock()?;
    let operand = |arg: usize| match numbers[arg] {
        Some(value) => Ok(Operand::Number(value)),
        None => locked.guard().data_ptr(iter.meta(arg).storage()?).map(Operand::Memory),
    };
    let operands: SmallVec<[Operand; 5]> = args.map(operand).collect::<Result<_>>()?;
    let mut queue = queue(iter.common_device())?;
    run(&mut queue, &locked, &elems, &operands, compute, &operation, constants)
}

/// Runs an operation on the elements that loops describe. Their addresses count from the start of
/// each memory.
pub(crate) fn run(
    queue: &mut Queue,
    nest: &LoopNest,
    elems: &[Elem],
    operands: &[Operand],
    compute: Elem,
    operation: &impl Operation,
    constants: &[Scalar],
) -> Result<()> {
    if nest.numel() == 0 {
        return Ok(());
    }
    if nest.can_use_32bit_indexing() {
        return push(queue, nest, elems, operands, compute, operation, constants);
    }
    nest.with_32bit_indexing(|nest| {
        push(queue, nest, elems, operands, compute, operation, constants)
    })
}

fn push(
    queue: &mut Queue,
    nest: &LoopNest,
    elems: &[Elem],
    operands: &[Operand],
    compute: Elem,
    operation: &impl Operation,
    constants: &[Scalar],
) -> Result<()> {
    let count = nest.numel();
    let shape = if count == 1 { &[1][..] } else { nest.shape() };
    let mut formats: SmallVec<[Format; 5]> = SmallVec::new();
    let mut has_starts = false;
    for (arg, (operand, elem)) in operands.iter().zip(elems).enumerate() {
        let strides = nest.strides(arg);
        let layout = match operand {
            Operand::Number(_) => Layout::Number,
            _ if count == 1 => Layout::Contiguous,
            _ if shape.len() == 1 && strides[0] == elem.nbytes() as i64 => Layout::Contiguous,
            _ if nest.is_scalar(arg) => Layout::Single,
            _ => {
                has_starts |= strides.iter().any(|stride| *stride < 0);
                Layout::Strided
            }
        };
        formats.push(Format { elem: *elem, layout });
    }
    formats.extend(constants.iter().map(|_| Format { elem: compute, layout: Layout::Number }));
    let kernel = Elementwise {
        operation: operation.clone(),
        compute,
        operands: formats,
        outputs: nest.noutputs() as u8,
        rank: shape.len() as u8,
        has_starts,
    };

    let count = count as u32;
    let mut command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1]);
    command = command.u32(count).u32s(shape[..shape.len() - 1].iter().map(|size| *size as u32));
    for (arg, (operand, format)) in operands.iter().zip(&kernel.operands).enumerate() {
        let memory = match operand {
            Operand::Memory(memory) => memory,
            Operand::Number(value) => {
                command = add_number(command, compute, *value);
                continue;
            }
        };
        let mut start = nest.data_ptr(arg).get().addr() as i64;
        if format.layout == Layout::Strided {
            let (strides, nbytes) = (nest.strides(arg), format.elem.nbytes() as i64);
            command = command.u32s(strides.iter().map(|stride| (stride / nbytes) as u32));
            if has_starts {
                // How far the lowest element is from the first.
                let dims = strides.iter().zip(shape);
                let below: i64 = dims.map(|(stride, size)| (-stride * (size - 1)).max(0)).sum();
                command = command.u32((below / nbytes) as u32);
                start -= below;
            }
        }
        command = if arg < nest.noutputs() {
            command.write(memory, start as usize, count)
        } else {
            command.read(memory, start as usize, count)
        };
    }
    for number in constants {
        command = add_number(command, compute, *number);
    }
    queue.push(command)
}

/// A number for a kernel that computes in the type. Integers beyond its range wrap around there.
fn add_number(command: Command<'_>, compute: Elem, value: Scalar) -> Command<'_> {
    match compute {
        Elem::Bool => command.i64(bool::cast(value).into()),
        compute if compute.is_float() => command.f32(f32::cast(value)),
        _ => command.i64(i64::cast(value)),
    }
}
