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
//!
//! [`JoinedLoops`] is the kernel of several commands. It does the same as their kernels one after the
//! other, but keeps in registers what only the next ones need ([`crate::joining`]). A number that
//! would have gone through memory in another type is still converted to it and back. And the compiler of
//! CubeCL must not look from one step into another: it would combine a product and a sum, which rounds
//! once instead of twice, and replace `x - x` by 0, which is wrong for NaN. [`separate`] prevents that.

use super::elem::Elem;
use crate::command::{Command, Kernel, SharedKernel, Target, buffer};
use crate::joining::PairRule;
use crate::stream::{Queue, queue};
use cubecl::ir::Scope;
use cubecl::ir::settings::KernelSettings;
use cubecl::ir::{DeviceProperties, ElemType, TargetProperties};
use cubecl::prelude::*;
use smallvec::SmallVec;
use std::any::Any;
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
    fn joinable(&self) -> bool {
        true
    }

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
pub(crate) enum Layout {
    /// One after the other, in the order of the loops.
    Contiguous,
    /// One element for all places.
    Single,
    /// With a stride for every dimension. If the operand runs backwards somewhere, its first element is
    /// not the lowest, and another number says how far it is from there.
    Strided { has_start: bool },
    /// Not in a buffer: a number that comes with the command.
    Number,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Format {
    pub elem: Elem,
    pub layout: Layout,
}

impl Format {
    /// How many numbers a command has for the strides of the operand.
    pub fn num_strides(self, rank: usize) -> usize {
        match self.layout {
            Layout::Strided { has_start } => rank + usize::from(has_start),
            _ => 0,
        }
    }
}

/// The kernel for an operation and the layout of its operands.
///
/// Its commands have these numbers: the count of all elements, the sizes of the dimensions from the
/// innermost to the last but one, the strides of each operand, and the operands that are numbers.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Elementwise<O> {
    operation: O,
    compute: Elem,
    /// The outputs, the inputs, and then the constants.
    operands: SmallVec<[Format; 5]>,
    outputs: u8,
    /// It is 1 unless an operand is strided.
    rank: u8,
}

/// An [`Elementwise`] of any operation.
pub(crate) trait LoopKernel {
    fn operands(&self) -> &[Format];
    fn outputs(&self) -> usize;
    fn rank(&self) -> usize;
    fn compute(&self) -> Elem;
    fn reads_outputs(&self) -> bool;
    /// The [`Operation`].
    fn operation(&self) -> &dyn Any;
    /// See [`Operation::expand`].
    fn expand(&self, scope: &Scope, values: &[V]) -> SmallVec<[V; 2]>;
}

impl<O: Operation> LoopKernel for Elementwise<O> {
    fn operands(&self) -> &[Format] {
        &self.operands
    }

    fn outputs(&self) -> usize {
        self.outputs.into()
    }

    fn rank(&self) -> usize {
        self.rank.into()
    }

    fn compute(&self) -> Elem {
        self.compute
    }

    fn reads_outputs(&self) -> bool {
        self.operation.reads_outputs()
    }

    fn operation(&self) -> &dyn Any {
        &self.operation
    }

    fn expand(&self, scope: &Scope, values: &[V]) -> SmallVec<[V; 2]> {
        self.operation.expand(scope, values)
    }
}

/// A part of the memory that several steps of a [`JoinedLoops`] may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Place {
    pub format: Format,
    /// Whether the kernel has a buffer for it. It needs none for what it only passes on.
    pub is_in_memory: bool,
    /// Whether the last elements for this place are written there.
    pub is_stored: bool,
}

/// One of the kernels that were joined.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Step {
    pub kernel: SharedKernel,
    /// The number of the place for every operand that is not a number.
    pub places: SmallVec<[u8; 5]>,
}

/// Several kernels in one, for the same number of elements. If two steps use the same memory, they do so
/// at the same place for each element.
///
/// The numbers of its commands are in the same order as those of [`Elementwise`], with the strides of
/// every place in memory once. Its dimensions are finer than those of the steps where these differ.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct JoinedLoops {
    pub steps: Vec<Step>,
    pub places: Vec<Place>,
    pub rank: u8,
}

/// Threads per group. The GPU starts groups at a limited rate, so with 256 threads a sum of a million
/// elements would take twice as long. Handling several elements per thread gains nothing beyond that.
pub(crate) const UNITS: u32 = 1024;

impl<O: Operation> Kernel for Elementwise<O> {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        Box::new(Built::new(self.clone(), "elementwise", target))
    }

    fn loops(&self) -> Option<&dyn LoopKernel> {
        self.operation.joinable().then_some(self)
    }

    fn pair_rule(&self) -> Option<PairRule> {
        super::last_step::rule(&self.operation, &self.operands)
    }
}

impl Kernel for JoinedLoops {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        Box::new(Built::new(self.clone(), "joined", target))
    }
}

/// A kernel that is made of steps.
trait Steps: Debug + Clone + Eq + Hash + Send + Sync + 'static {
    /// The kernels with the places of their operands, all places, and the number of dimensions.
    #[allow(clippy::type_complexity)]
    fn steps(&self) -> (Vec<(&dyn LoopKernel, SmallVec<[u8; 5]>)>, Vec<Place>, usize);
}

impl<O: Operation> Steps for Elementwise<O> {
    fn steps(&self) -> (Vec<(&dyn LoopKernel, SmallVec<[u8; 5]>)>, Vec<Place>, usize) {
        let is_memory = |(_, format): &(usize, &Format)| format.layout != Layout::Number;
        let operands = self.operands.iter().enumerate().filter(is_memory);
        let place = |(arg, format): (usize, &Format)| Place {
            format: *format,
            is_in_memory: true,
            is_stored: arg < self.outputs(),
        };
        let places: Vec<Place> = operands.map(place).collect();
        (vec![(self, (0..places.len() as u8).collect())], places, self.rank())
    }
}

impl Steps for JoinedLoops {
    fn steps(&self) -> (Vec<(&dyn LoopKernel, SmallVec<[u8; 5]>)>, Vec<Place>, usize) {
        let step = |step: &'_ Step| step.places.clone();
        let kernels = self
            .steps
            .iter()
            .map(|step| step.kernel.loops().expect("only such kernels are joined"));
        (kernels.zip(self.steps.iter().map(step)).collect(), self.places.clone(), self.rank.into())
    }
}

/// CubeCL generates such a structure for a function with fixed arguments. Here their number depends
/// on the operation.
struct Built<K> {
    kernel: K,
    settings: KernelSettings,
    device: Arc<DeviceProperties>,
    target: Arc<TargetProperties>,
}

impl<K: Steps> Built<K> {
    fn new(kernel: K, name: &str, target: &Target) -> Built<K> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]).kernel_name(name);
        Built { kernel, settings, device, target: properties }
    }
}

impl<K: Steps> KernelMetadata for Built<K> {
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

impl<K: Steps> CubeKernel for Built<K> {
    fn define(&self) -> KernelDefinition {
        let (steps, places, rank) = self.kernel.steps();
        let name = self.id().entrypoint_name(&self.settings.kernel_name);
        let mut builder = KernelBuilder::new(self.settings.clone().kernel_name(name));
        builder.runtime_properties((*self.target).clone());
        builder.device_properties(&self.device);

        let mut buffers = Vec::new();
        for place in &places {
            builder.register_type::<M>(place.format.elem.ty());
            let expand = |builder| <[M] as LaunchArg>::expand(&buffer(), builder);
            buffers.push(place.is_in_memory.then(|| expand(&mut builder)));
        }
        let mut words = |count: usize| -> Vec<NativeExpand<u32>> {
            (0..count).map(|_| <u32 as LaunchArg>::expand(&(), &mut builder)).collect()
        };
        let count = words(1)[0];
        let sizes = words(rank - 1);
        let strides: Vec<_> = places
            .iter()
            .map(|place| words(if place.is_in_memory { place.format.num_strides(rank) } else { 0 }))
            .collect();
        let mut numbers: Vec<Vec<V>> = Vec::new();
        for (step, _) in &steps {
            builder.register_type::<T>(step.compute().opmath().ty());
            let operands = step.operands().iter();
            let operands = operands.filter(|operand| operand.layout == Layout::Number);
            numbers.push(operands.map(|_| number(&mut builder, step.compute())).collect());
        }

        let scope = &builder.scope;
        let position = position::expand(scope);
        let is_inside = position.__expand_lt_method(scope, &count);
        if_expand(scope, is_inside, |scope| {
            let index = coordinates(scope, position, &sizes);
            let offset = |place: usize| {
                offset(scope, places[place].format.layout, position, &index, &strides[place])
            };
            let mut num_inputs = 0;
            // The newest element for each place, in the type that it has in memory.
            let mut elements: Vec<Option<NativeExpand<M>>> = vec![None; places.len()];
            for ((step, step_places), numbers) in steps.iter().zip(&numbers) {
                scope.register_type::<T>(step.compute().opmath().ty());
                let mut numbers = numbers.iter().copied();
                let first = if step.reads_outputs() { 0 } else { step.outputs() };
                let mut values: Vec<V> = Vec::new();
                for (arg, operand) in step.operands().iter().enumerate().skip(first) {
                    if operand.layout == Layout::Number {
                        values.push(numbers.next().expect("there is one for each"));
                        continue;
                    }
                    // Numbers come after everything that has a place, or are inputs in between.
                    let before = &step.operands()[..arg];
                    let before = before.iter().filter(|other| other.layout != Layout::Number);
                    let place = usize::from(step_places[before.count()]);
                    scope.register_type::<M>(operand.elem.ty());
                    let element = *elements[place].get_or_insert_with(|| {
                        let buffer = buffers[place].as_ref().expect("nothing was computed for it");
                        load::expand(scope, buffer, offset(place))
                    });
                    let mut value = decode::expand(scope, element, operand.elem == Elem::Bool);
                    if steps.len() > 1 && step.compute().is_float() {
                        num_inputs += 1;
                        value = separate::expand(scope, value, is_inside, num_inputs);
                    }
                    values.push(value);
                }
                let results = step.expand(scope, &values);
                assert_eq!(results.len(), step.outputs(), "{:?}: a wrong number", self.kernel);
                for (arg, result) in results.into_iter().enumerate() {
                    let elem = step.operands()[arg].elem;
                    scope.register_type::<M>(elem.ty());
                    // An out tensor can be wider than the operator's result.
                    let result = if elem != step.compute() {
                        round_to_storage::expand(scope, result, step.compute())
                    } else {
                        result
                    };
                    let wraps = elem == Elem::U8 && step.compute().is_float();
                    let element = encode::expand(scope, result, elem == Elem::Bool, wraps);
                    elements[usize::from(step_places[arg])] = Some(element);
                }
            }
            for (number, place) in places.iter().enumerate().filter(|(_, place)| place.is_stored) {
                scope.register_type::<M>(place.format.elem.ty());
                let buffer = buffers[number].as_mut().expect("the place is in memory");
                let element = elements[number].expect("a step writes to the place");
                store::expand(scope, buffer, offset(number), element);
            }
        });
        builder.build()
    }
}

fn number(builder: &mut KernelBuilder, compute: Elem) -> V {
    if compute == Elem::F64 {
        let value = <f64 as LaunchArg>::expand(&(), builder);
        convert::expand::<f64, T>(&builder.scope, value)
    } else if compute.is_float() {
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

fn offset(
    scope: &Scope,
    layout: Layout,
    position: NativeExpand<u32>,
    index: &[NativeExpand<u32>],
    strides: &[NativeExpand<u32>],
) -> NativeExpand<u32> {
    match layout {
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
fn load(buffer: &[M], place: u32) -> M {
    buffer[place as usize]
}

#[cube]
fn store(buffer: &mut [M], place: u32, value: M) {
    buffer[place as usize] = value;
}

#[cube]
fn decode(value: M, #[comptime] is_bool: bool) -> T {
    if is_bool { T::cast_from(value != M::from_int(0)) } else { T::cast_from(value) }
}

/// Returns the value, in a way that the compiler of CubeCL does not see through. The condition is always
/// true where this is called, which only Metal's compiler finds out. It then removes the choice, and does
/// not take the liberties of the other one. The number makes two inputs with the same value different.
#[cube]
fn separate(value: T, is_inside: bool, #[comptime] number: i64) -> T {
    select(is_inside, value, T::from_int(number))
}

#[cube]
pub(super) fn round_to_storage(value: T, #[comptime] elem: Elem) -> T {
    if comptime!(elem == Elem::F16) {
        T::cast_from(torch2rust_c10::f16::cast_from(value))
    } else if comptime!(elem == Elem::BF16) {
        T::cast_from(torch2rust_c10::bf16::cast_from(value))
    } else {
        value
    }
}

#[cube]
fn encode(value: T, #[comptime] is_bool: bool, #[comptime] wraps: bool) -> M {
    if is_bool {
        M::cast_from(value != T::from_int(0))
    } else if wraps {
        // Alone, the conversion would turn negative numbers into 0. On the CPU they wrap around.
        M::cast_from(i64::cast_from(value))
    } else {
        M::cast_from(value)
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
        None => Elem::stored(iter.dtype(arg), format_args!("{operation:?}")),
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
    // Fill and masked_fill accept expanded destinations. Independent commands
    // visit overlapping slices in order. A constant fill visits each slice once.
    for (arg, elem) in elems.iter().enumerate().take(nest.noutputs()) {
        let mut dims: SmallVec<[usize; 6]> =
            (0..nest.ndim()).filter(|&d| nest.shape()[d] > 1).collect();
        dims.sort_unstable_by_key(|&d| nest.strides(arg)[d].unsigned_abs());
        let mut extent = elem.nbytes() as u64;
        for d in dims {
            let stride = nest.strides(arg)[d].unsigned_abs();
            if stride < extent {
                let repeats = if stride == 0 && nest.ntensors() == 1 && !operation.reads_outputs() {
                    1
                } else {
                    nest.shape()[d]
                };
                for i in 0..repeats {
                    let mut slice = nest.clone();
                    slice.narrow(d, i, 1);
                    run(queue, &slice, elems, operands, compute, operation, constants)?;
                }
                return Ok(());
            }
            extent += stride * (nest.shape()[d] - 1) as u64;
        }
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
    let mut formats: SmallVec<[Format; 5]> = SmallVec::new();
    for (arg, (operand, elem)) in operands.iter().zip(elems).enumerate() {
        let layout = match operand {
            Operand::Number(_) => Layout::Number,
            Operand::Memory(_) => layout_of(nest.shape(), nest.strides(arg), elem.nbytes() as i64),
        };
        formats.push(Format { elem: *elem, layout });
    }
    formats.extend(constants.iter().map(|_| Format { elem: compute, layout: Layout::Number }));
    // Without strides, the shape does not matter.
    let is_strided = formats.iter().any(|format| matches!(format.layout, Layout::Strided { .. }));
    let shape = if is_strided { nest.shape() } else { &[count][..] };
    let kernel = Elementwise {
        operation: operation.clone(),
        compute,
        operands: formats,
        outputs: nest.noutputs() as u8,
        rank: shape.len() as u8,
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
        if let Layout::Strided { has_start } = format.layout {
            let (strides, nbytes) = (nest.strides(arg), format.elem.nbytes() as i64);
            command = command.u32s(strides.iter().map(|stride| (stride / nbytes) as u32));
            if has_start {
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

fn layout_of(shape: &[i64], strides: &[i64], element_size: i64) -> Layout {
    let dims = || shape.iter().zip(strides).filter(|(size, _)| **size != 1);
    let mut step = element_size;
    let is_dense = dims().all(|(size, stride)| {
        let is_next = *stride == step;
        step *= size;
        is_next
    });
    if is_dense {
        Layout::Contiguous
    } else if dims().all(|(_, stride)| *stride == 0) {
        Layout::Single
    } else {
        Layout::Strided { has_start: dims().any(|(_, stride)| *stride < 0) }
    }
}

/// A number for a kernel that computes in the type. Integers beyond its range wrap around there.
fn add_number(command: Command<'_>, compute: Elem, value: Scalar) -> Command<'_> {
    match compute {
        Elem::F64 => command.f64(f64::from_scalar(value)),
        Elem::Bool => command.i64(bool::from_scalar(value).into()),
        compute if compute.is_float() => command.f32(f32::from_scalar(value)),
        _ => command.i64(i64::from_scalar(value)),
    }
}
