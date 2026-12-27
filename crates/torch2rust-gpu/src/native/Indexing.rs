// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/mps/IndexKernels.h
//   partial aten/src/ATen/native/mps/operations/Indexing.mm (missing: index_copy, index_fill, masked_scatter_, masked_select, nonzero_static)
//   replaced aten/src/ATen/native/mps/operations/ScatterGather.mm
//   replaced aten/src/ATen/native/mps/kernels/Indexing.h
//   partial aten/src/ATen/native/mps/kernels/Indexing.metal (missing: index_copy, index_fill, put, take)
//   partial aten/src/ATen/native/cuda/IndexKernel.cpp (missing: masked_scatter_, masked_select)
//   partial aten/src/ATen/native/cuda/IndexKernel.cu (missing: index_copy, index_fill, put, take, quantized types)
//   replaced aten/src/ATen/native/cuda/IndexKernel.h
//   partial aten/src/ATen/native/cuda/Indexing.cu (missing: sparse and quantized types)
//   replaced aten/src/ATen/native/cuda/ScatterGatherKernel.cu
//   replaced aten/src/ATen/cuda/Atomic.cuh

//! Elements at places that other tensors name.
//!
//! All operators here are loops over the indices. The place of an element is the sum of a walk
//! through the tensor and, for each index, a stride times the index. [`Take`] reads from such places
//! and [`Put`] writes to them.
//!
//! An index outside its dimension never reaches memory. The kernel leaves the element out and writes
//! a code to a buffer that the queue looks at when somebody waits ([`IndexCheck`]).
//!
//! If several indices name one place, sums have all of them, because threads add atomically. When
//! elements are replaced instead, any of them may win, as in the original.

use super::dims::{Dims, Numbers, Walk, offset_of};
use super::elem::{Elem, load};
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, number, numbers};
use crate::stream::{IndexCheck, queue};
use cubecl::frontend::SequenceCompilationArg;
use cubecl::ir::UIntKind;
use cubecl::prelude::*;
use smallvec::SmallVec;
use torch2rust_aten::{KernelOperands, Tensor, TensorIterator};
use torch2rust_c10::type_cast::Cast as _;
use torch2rust_c10::{
    Access, DataPtr, Device, Result, Scalar, ScalarType, TensorMeta, torch_check,
    torch_check_not_implemented,
};

/// Where the indices of element `position` lead, relative to its place without them, and whether they
/// all are inside their dimensions.
#[cube]
fn locate<I: Numeric>(
    position: u32,
    indices: &Sequence<Box<[I]>>,
    sizes: &Sequence<u32>,
    strides: &Sequence<Sequence<u32>>,
    lengths: &Sequence<u32>,
    steps: &Sequence<u32>,
    #[comptime] wraps: bool,
) -> (bool, u32) {
    let count = indices.len().comptime();
    let mut is_inside = true;
    let mut offset = 0u32;
    #[unroll]
    for k in 0..count {
        let place = offset_of(position, sizes, &strides[k]);
        let index = i64::cast_from(indices[k][place as usize]);
        let length = i64::cast_from(lengths[k]);
        let index = if wraps { select(index < 0i64, index + length, index) } else { index };
        is_inside = is_inside && index >= 0i64 && index < length;
        offset += u32::cast_from(index) * steps[k];
    }
    (is_inside, offset)
}

#[cube(launch_unchecked)]
fn take<E: Numeric, I: Numeric>(
    input: &[E],
    out: &mut [E],
    indices: Sequence<Box<[I]>>,
    errors: &[Atomic<u32>],
    count: u32,
    code: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    index_strides: Sequence<Sequence<u32>>,
    lengths: Sequence<u32>,
    steps: Sequence<u32>,
    #[comptime] wraps: bool,
    #[define(E)] _e: ElemType,
    #[define(I)] _i: ElemType,
) {
    let position = ABSOLUTE_POS_X;
    if position < count {
        let (is_inside, offset) =
            locate::<I>(position, &indices, &sizes, &index_strides, &lengths, &steps, wraps);
        if is_inside {
            let from = offset_of(position, &sizes, &input_strides) + offset;
            let to = offset_of(position, &sizes, &out_strides);
            out[to as usize] = input[from as usize];
        } else {
            errors[0].store(code);
        }
    }
}

/// How a value gets to its place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Method {
    Replace,
    ReplaceInTurn,
    /// Atomic sums of `f32` or `i32`.
    Add,
    /// `i64` in two halves: every thread sees whether its own low half has overflowed, and carries.
    AddLong,
    /// The sum of `bool` is true if one is.
    Or,
    /// One element after the other, by a single thread, for what has no atomic operation.
    AddInTurn,
    MultiplyInTurn,
}

impl Method {
    fn is_in_turn(self) -> bool {
        matches!(self, Method::ReplaceInTurn | Method::AddInTurn | Method::MultiplyInTurn)
    }
}

/// What is fixed when a kernel is compiled, apart from the types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PutKind {
    method: Method,
    /// Whether negative indices count from the end.
    wraps: bool,
    /// Whether there is a buffer with values. If not, `value` goes to every place.
    has_values: bool,
    /// Whether the values are multiplied by `value`.
    is_scaled: bool,
    values_are_bool: bool,
    complex_product: bool,
}

/// The value for an element.
#[cube]
fn new_value<E: Numeric, S: Numeric>(
    values: &[E],
    place: u32,
    value: S,
    #[comptime] kind: PutKind,
) -> S {
    if kind.has_values {
        let new = load::<E, S>(values, place, kind.values_are_bool);
        if kind.is_scaled { new * value } else { new }
    } else {
        value
    }
}

#[cube(launch_unchecked)]
fn put<E: Numeric, S: Numeric, I: Numeric>(
    values: &[E],
    out: &mut [E],
    indices: Sequence<Box<[I]>>,
    errors: &[Atomic<u32>],
    first: u32,
    count: u32,
    code: u32,
    sizes: Sequence<u32>,
    values_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    index_strides: Sequence<Sequence<u32>>,
    lengths: Sequence<u32>,
    steps: Sequence<u32>,
    value: InputScalar,
    #[comptime] kind: PutKind,
    #[define(E)] _e: ElemType,
    #[define(S)] _s: ElemType,
    #[define(I)] _i: ElemType,
) {
    // One thread does everything in turn, or each thread does one element.
    let mut start = ABSOLUTE_POS_X;
    let mut end = clamp_max(start + 1, count);
    if comptime![kind.method.is_in_turn()] {
        start = 0u32;
        end = count;
    }
    for position in start..end {
        let position = first + position;
        let (is_inside, offset) =
            locate::<I>(position, &indices, &sizes, &index_strides, &lengths, &steps, kind.wraps);
        if is_inside {
            let from = offset_of(position, &sizes, &values_strides);
            let to = offset_of(position, &sizes, &out_strides) + offset;
            if comptime![kind.complex_product] {
                let a = S::cast_from(out[(2 * to) as usize]);
                let b = S::cast_from(out[(2 * to + 1) as usize]);
                let c = S::cast_from(values[(2 * from) as usize]);
                let d = S::cast_from(values[(2 * from + 1) as usize]);
                out[(2 * to) as usize] = E::cast_from(a * c - b * d);
                out[(2 * to + 1) as usize] = E::cast_from(a * d + b * c);
            } else {
                let new = new_value::<E, S>(values, from, value.get::<S>(), kind);
                let old = S::cast_from(out[to as usize]);
                if comptime![kind.method == Method::AddInTurn] {
                    out[to as usize] = E::cast_from(old + new);
                } else if comptime![kind.method == Method::MultiplyInTurn] {
                    out[to as usize] = E::cast_from(old * new);
                } else {
                    out[to as usize] = E::cast_from(new);
                }
            }
        } else {
            errors[0].store(code);
        }
    }
}

#[cube(launch_unchecked)]
fn put_atomic<E: Numeric, I: Numeric>(
    values: &[E],
    out: &[Atomic<E>],
    indices: Sequence<Box<[I]>>,
    errors: &[Atomic<u32>],
    first: u32,
    count: u32,
    code: u32,
    sizes: Sequence<u32>,
    values_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    index_strides: Sequence<Sequence<u32>>,
    lengths: Sequence<u32>,
    steps: Sequence<u32>,
    value: InputScalar,
    #[comptime] kind: PutKind,
    #[define(E)] _e: ElemType,
    #[define(I)] _i: ElemType,
) {
    let position = ABSOLUTE_POS_X;
    if position < count {
        let (is_inside, offset) =
            locate::<I>(position, &indices, &sizes, &index_strides, &lengths, &steps, kind.wraps);
        if is_inside {
            let from = offset_of(position, &sizes, &values_strides);
            let to = first + offset_of(position, &sizes, &out_strides) + offset;
            let next = new_value::<E, E>(values, from, value.get::<E>(), kind);
            if comptime![kind.method == Method::Replace] {
                out[to as usize].store(next);
            } else {
                out[to as usize].fetch_add(next);
            }
        } else {
            errors[0].store(code);
        }
    }
}

/// `first` is the number of the first element, counted from the first word.
#[cube(launch_unchecked)]
fn put_words<E: Numeric, I: Numeric>(
    values: &[E],
    out: &[Atomic<u32>],
    indices: Sequence<Box<[I]>>,
    errors: &[Atomic<u32>],
    first: u32,
    count: u32,
    code: u32,
    sizes: Sequence<u32>,
    values_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    index_strides: Sequence<Sequence<u32>>,
    lengths: Sequence<u32>,
    steps: Sequence<u32>,
    value: InputScalar,
    #[comptime] kind: PutKind,
    #[define(E)] _e: ElemType,
    #[define(I)] _i: ElemType,
) {
    let position = ABSOLUTE_POS_X;
    if position < count {
        let (is_inside, offset) =
            locate::<I>(position, &indices, &sizes, &index_strides, &lengths, &steps, kind.wraps);
        if is_inside {
            let from = offset_of(position, &sizes, &values_strides);
            let to = first + offset_of(position, &sizes, &out_strides) + offset;
            let new = new_value::<E, i64>(values, from, value.get::<i64>(), kind);
            if comptime![kind.method == Method::AddLong] {
                let low = u32::cast_from(new);
                let high = u32::cast_from(new >> 32i64);
                let sum = out[(2 * to) as usize].fetch_add(low) + low;
                let carry = select(sum < low, 1u32, 0u32);
                out[(2 * to + 1) as usize].fetch_add(high + carry);
            } else {
                let bit = select(new != 0i64, 1u32, 0u32) << (8 * (to % 4));
                out[(to / 4) as usize].fetch_or(bit);
            }
        } else {
            errors[0].store(code);
        }
    }
}

/// Select one writer per physical element before copying values wider or
/// narrower than an atomic word. Zero means no writer. Positions start at one.
#[cube(launch_unchecked)]
fn replace<E: Numeric, I: Numeric>(
    values: &[E],
    out: &mut [E],
    winners: &[Atomic<u32>],
    indices: Sequence<Box<[I]>>,
    errors: &[Atomic<u32>],
    count: u32,
    code: u32,
    sizes: Sequence<u32>,
    values_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    index_strides: Sequence<Sequence<u32>>,
    lengths: Sequence<u32>,
    steps: Sequence<u32>,
    #[comptime] wraps: bool,
    #[comptime] elect: bool,
    #[define(E)] _e: ElemType,
    #[define(I)] _i: ElemType,
) {
    let position = ABSOLUTE_POS_X;
    if position < count {
        let (inside, offset) =
            locate::<I>(position, &indices, &sizes, &index_strides, &lengths, &steps, wraps);
        if inside {
            let to = offset_of(position, &sizes, &out_strides) + offset;
            if elect {
                winners[to as usize].fetch_max(position + 1);
            } else if winners[to as usize].load() == position + 1 {
                let from = offset_of(position, &sizes, &values_strides);
                out[to as usize] = values[from as usize];
            }
        } else {
            errors[0].store(code);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Replace {
    layout: Take,
    elect: bool,
}

impl Kernel for Replace {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let rank = usize::from(self.layout.rank);
        let (buffers, strides, lengths) = index_arguments(self.layout.indices.into(), rank);
        Box::new(replace::Replace::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            buffers,
            buffer(),
            (),
            (),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            strides,
            lengths.clone(),
            lengths,
            self.layout.wraps,
            self.elect,
            self.layout.elem,
            self.layout.index.ty(),
        ))
    }
}

/// Describes the indices to the constructors of the kernels.
type IndexArguments<I> = (
    SequenceCompilationArg<Box<[I]>>,
    SequenceCompilationArg<Sequence<u32>>,
    SequenceCompilationArg<u32>,
);

fn index_arguments<I: Numeric>(count: usize, rank: usize) -> IndexArguments<I> {
    let buffers = SequenceCompilationArg { values: std::iter::repeat_n(buffer(), count).collect() };
    let strides =
        SequenceCompilationArg { values: std::iter::repeat_n(numbers(rank), count).collect() };
    (buffers, strides, numbers(count))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Take {
    /// How many bytes an element has.
    elem: ElemType,
    index: Elem,
    indices: u8,
    rank: u8,
    wraps: bool,
}

impl Kernel for Take {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let rank = usize::from(self.rank);
        let (buffers, strides, lengths) = index_arguments(self.indices.into(), rank);
        Box::new(take::Take::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffers,
            buffer(),
            (),
            (),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            strides,
            lengths.clone(),
            lengths,
            self.wraps,
            self.elem,
            self.index.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Put {
    kind: PutKind,
    /// The type in memory, and the one in which values pass through the kernel.
    elem: ElemType,
    passing: Elem,
    index: Elem,
    indices: u8,
    rank: u8,
}

impl Kernel for Put {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let rank = usize::from(self.rank);
        let value = number(self.passing.scalar().ty());
        let units = if self.kind.method.is_in_turn() { 1 } else { UNITS };
        let settings = target.settings([units, 1, 1]);
        /// The three kernels have the same arguments except for the types at the end.
        macro_rules! build {
            ($kernel:path, $($ty:expr),*) => {{
                let (buffers, strides, lengths) = index_arguments(self.indices.into(), rank);
                Box::new($kernel(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffers,
                    buffer(),
                    (),
                    (),
                    (),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    strides,
                    lengths.clone(),
                    lengths,
                    value,
                    self.kind,
                    $($ty),*
                ))
            }};
        }
        match self.kind.method {
            Method::Replace | Method::Add => {
                build!(put_atomic::PutAtomic::new, self.elem, self.index.ty())
            }
            Method::AddLong | Method::Or => {
                build!(put_words::PutWords::new, self.elem, self.index.ty())
            }
            _ => build!(put::Put::new, self.elem, self.passing.ty(), self.index.ty()),
        }
    }
}

/// Elements of one size are copied by the same kernel, whatever they mean.
fn raw_type(elem: Elem) -> ElemType {
    ElemType::UInt(match elem.nbytes() {
        1 => UIntKind::U8,
        2 => UIntKind::U16,
        4 => UIntKind::U32,
        _ => UIntKind::U64,
    })
}

/// A tensor whose elements are named by indices, the tensor on the other side, and the indices.
#[derive(Clone)]
pub(crate) struct Places<'a> {
    pub check: IndexCheck,
    complex: bool,
    component: bool,
    pub elem: Elem,
    pub index: Elem,
    /// Whether negative indices count from the end.
    pub wraps: bool,
    /// The operands are the indexed tensor, the other tensor, and the indices.
    pub dims: Dims,
    pub memory: SmallVec<[&'a DataPtr; 4]>,
    /// Whether there is another tensor. If not, the indexed one stands in its place.
    pub has_other: bool,
    /// The size of each indexed dimension, and the distance between its elements.
    pub lengths: Numbers,
    pub steps: Numbers,
}

/// What happens to the elements that indices name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Update {
    Replace,
    Add,
    Multiply,
}

/// How many elements a thread handles in turn before the next command, which keeps every command
/// short.
const IN_TURN: i64 = 1 << 16;

impl<'a> Places<'a> {
    /// Both passes use identical index order. Replacement either elects the
    /// same position twice or processes positions in order in a single thread.
    fn part(&self, imag: bool) -> Self {
        let mut p = self.clone();
        p.complex = false;
        p.component = true;
        for walk in &mut p.dims.walks[..2] {
            if imag {
                walk.start += p.elem.nbytes();
            }
            for stride in &mut walk.strides {
                *stride *= 2;
            }
        }
        for step in &mut p.steps {
            *step *= 2;
        }
        p
    }

    fn check_size(&self) -> Result<()> {
        torch_check!(
            self.dims.fits_32_bits()
                && self.lengths.iter().all(|length| *length <= u32::MAX.into()),
            "a tensor is too large to be indexed on the GPU"
        );
        Ok(())
    }

    /// The numbers that all kernels have at the end.
    fn add_numbers<'b>(&self, command: Command<'b>, other: usize, indexed: usize) -> Command<'b> {
        let walks = &self.dims.walks;
        let mut command = command
            .dims(&self.dims.sizes)
            .dims(&walks[other].strides)
            .dims(&walks[indexed].strides);
        for walk in &walks[2..] {
            command = command.dims(&walk.strides);
        }
        command.dims(&self.lengths).dims(&self.steps)
    }

    /// Copies the named elements of the first tensor to the second.
    pub fn take(&self, device: Device) -> Result<()> {
        if self.complex {
            self.part(false).take(device)?;
            return self.part(true).take(device);
        }
        self.check_size()?;
        let kernel = Take {
            elem: raw_type(self.elem),
            index: self.index,
            indices: self.lengths.len() as u8,
            rank: self.dims.rank() as u8,
            wraps: self.wraps,
        };
        let count = self.dims.numel() as u32;
        let mut queue = queue(device)?;
        let errors = queue.index_errors()?;
        let walks = &self.dims.walks;
        let mut command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
            .read(self.memory[0], walks[0].start, u32::MAX)
            .write(self.memory[1], walks[1].start, u32::MAX);
        for (memory, walk) in self.memory[2..].iter().zip(&walks[2..]) {
            command = command.read(memory, walk.start, u32::MAX);
        }
        let command = command.write(&errors, 0, 1).u32(count).u32(self.check.code());
        queue.push(self.add_numbers(command, 0, 1))
    }

    fn replace(&self, device: Device, slots: usize) -> Result<()> {
        let winners = crate::allocator_for(device)?.allocate(slots * 4)?;
        let mut queue = queue(device)?;
        super::copy::fill_zero(&mut queue, (&winners, 0), slots * 4)?;
        let errors = queue.index_errors()?;
        let walks = &self.dims.walks;
        let count = self.dims.numel() as u32;
        for elect in [true, false] {
            let kernel = Replace {
                layout: Take {
                    elem: raw_type(self.elem),
                    index: self.index,
                    indices: self.lengths.len() as u8,
                    rank: self.dims.rank() as u8,
                    wraps: self.wraps,
                },
                elect,
            };
            let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
                .read(self.memory[1], walks[1].start, u32::MAX)
                .write(self.memory[0], walks[0].start, u32::MAX);
            let mut command = if elect {
                command.write(&winners, 0, slots as u32)
            } else {
                command.read(&winners, 0, slots as u32)
            };
            for (memory, walk) in self.memory[2..].iter().zip(&walks[2..]) {
                command = command.read(memory, walk.start, u32::MAX);
            }
            let command = command.write(&errors, 0, 1).u32(count).u32(self.check.code());
            queue.push(self.add_numbers(command, 1, 0))?;
        }
        Ok(())
    }

    /// Changes the named elements of the first tensor. The values come from the second one, times
    /// `value`, or are `value` if there is no second one.
    pub fn put(&self, device: Device, update: Update, value: Option<Scalar>) -> Result<()> {
        self.check_size()?;
        if self.complex && update != Update::Multiply {
            let (real, imag) = if self.has_other {
                (value, value)
            } else {
                match value {
                    Some(Scalar::ComplexDouble(z)) => {
                        (Some(Scalar::Double(z.re)), Some(Scalar::Double(z.im)))
                    }
                    other => (other, Some(Scalar::Long(0))),
                }
            };
            self.part(false).put(device, update, real)?;
            return self.part(true).put(device, update, imag);
        }
        let has_values = self.has_other;
        let method = match (update, self.elem) {
            (Update::Replace, Elem::F32 | Elem::I32 | Elem::U32) if !self.component => {
                Method::Replace
            }
            (Update::Replace, _) => Method::ReplaceInTurn,
            (Update::Multiply, _) => Method::MultiplyInTurn,
            (Update::Add, Elem::F32 | Elem::I32) => Method::Add,
            (Update::Add, Elem::I64) => Method::AddLong,
            (Update::Add, Elem::Bool) => Method::Or,
            (Update::Add, _) => Method::AddInTurn,
        };
        // Avoid a large auxiliary allocation for sparse writes into a large view.
        if method == Method::ReplaceInTurn && has_values && self.dims.numel() >= 256 {
            let slots = (crate::memory::block_of(self.memory[0])?.nbytes()
                - self.dims.walks[0].start)
                / self.elem.nbytes();
            if slots <= (self.dims.numel() as usize * 4).min(u32::MAX as usize) {
                return self.replace(device, slots);
            }
        }
        let is_moved = update == Update::Replace && has_values;
        let kernel = Put {
            kind: PutKind {
                method,
                complex_product: self.complex,
                wraps: self.wraps,
                has_values,
                is_scaled: has_values && value.is_some(),
                values_are_bool: self.elem == Elem::Bool && !is_moved,
            },
            elem: if is_moved { raw_type(self.elem) } else { self.elem.ty() },
            passing: if method == Method::Replace {
                if is_moved { Elem::U32 } else { self.elem }
            } else {
                super::copy::passing_type(if is_moved { Elem::I64 } else { self.elem })
            },
            index: self.index,
            indices: self.lengths.len() as u8,
            rank: self.dims.rank() as u8,
        };
        let walks = &self.dims.walks;
        let (mut start, mut first) = (walks[0].start, 0);
        if method == Method::Or {
            // The kernel sees words.
            first = (start % 4) as u32;
            start -= start % 4;
        }
        let count = self.dims.numel();
        let step = if method.is_in_turn() { IN_TURN } else { count };
        let mut queue = queue(device)?;
        let errors = queue.index_errors()?;
        for begin in (0..count).step_by(step as usize) {
            let count = step.min(count - begin) as u32;
            let groups = if method.is_in_turn() { 1 } else { count.div_ceil(UNITS) };
            let mut command = Command::new(&kernel, [groups, 1, 1])
                .read(self.memory[1], walks[1].start, u32::MAX)
                .write(self.memory[0], start, u32::MAX);
            for (memory, walk) in self.memory[2..].iter().zip(&walks[2..]) {
                command = command.read(memory, walk.start, u32::MAX);
            }
            let first = if method.is_in_turn() { begin as u32 } else { first };
            let command = command.write(&errors, 0, 1).u32(first).u32(count).u32(self.check.code());
            let command = self.add_numbers(command, 1, 0);
            let value = value.unwrap_or(Scalar::Long(1));
            queue.push(match kernel.passing {
                Elem::F64 => command.f64(f64::from_scalar(value)),
                Elem::F32 => command.f32(f32::from_scalar(value)),
                Elem::Bool => command.i64(bool::from_scalar(value).into()),
                _ => command.i64(i64::from_scalar(value)),
            })?;
        }
        Ok(())
    }
}

/// The place of the first element in bytes, and the strides, with 0 for missing dimensions.
fn walk(meta: &TensorMeta, dims: &[usize]) -> Walk {
    Walk {
        start: meta.storage_offset() as usize * meta.itemsize(),
        strides: dims.iter().map(|dim| meta.strides().get(*dim).copied().unwrap_or(0)).collect(),
    }
}

/// How an index belongs to the other dimensions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexShape {
    /// It has all dimensions, and the loops go over it (`gather`).
    Full,
    /// It has one, along the indexed dimension (`index_select`).
    Line,
}

/// Runs `body` with the places that an index names along one dimension of a tensor.
fn along_dim(
    (tensor, access): (&Tensor, Access),
    dim: i64,
    (index, shape): (&Tensor, IndexShape),
    other: Option<(&Tensor, Access)>,
    check: IndexCheck,
    body: impl FnOnce(&Places) -> Result<()>,
) -> Result<()> {
    let mut tensors: SmallVec<[(&Tensor, Access); 3]> = SmallVec::new();
    tensors.push((tensor, access));
    tensors.push((index, Access::Read));
    tensors.extend(other);
    let operands = KernelOperands::new(tensors);
    let locked = operands.lock()?;
    let (indexed, index) = (operands.meta(0), operands.meta(1));
    let other = other.map(|_| operands.meta(2));
    let dim = dim as usize;
    let sizes = match (shape, other) {
        (IndexShape::Line, Some(other)) => other.sizes(),
        _ => index.sizes(),
    };
    let dims: Vec<usize> = (0..sizes.len()).rev().collect();
    let mut target = walk(indexed, &dims);
    let own = |d: &usize| *d == dim;
    let place = dims.iter().position(own);
    let step = indexed.strides().get(dim).copied().unwrap_or(1);
    if let Some(place) = place {
        target.strides[place] = 0;
    }
    let mut index_walk = walk(index, &dims);
    if shape == IndexShape::Line {
        index_walk.strides.fill(0);
        if let Some(place) = place {
            index_walk.strides[place] = index.strides().first().copied().unwrap_or(0);
        }
    }
    let other_walk = match other {
        Some(other) => walk(other, &dims),
        None => Walk { start: target.start, strides: Numbers::from_elem(0, dims.len()) },
    };
    let memory = |meta: &TensorMeta| locked.guard().data_ptr(meta.storage()?);
    let places = Places {
        check,
        complex: indexed.dtype().is_complex_type(),
        component: false,
        elem: Elem::stored(indexed.dtype().to_real_value_type(), check.name())?,
        index: Elem::stored(index.dtype(), check.name())?,
        wraps: false,
        dims: Dims {
            sizes: dims.iter().map(|dim| sizes[*dim]).collect(),
            walks: [target, other_walk, index_walk].into_iter().collect(),
        }
        .simplify(),
        memory: [memory(indexed)?, memory(other.unwrap_or(indexed))?, memory(index)?]
            .into_iter()
            .collect(),
        has_other: other.is_some(),
        lengths: Numbers::from_elem(indexed.sizes().get(dim).copied().unwrap_or(1), 1),
        steps: Numbers::from_elem(step, 1),
    };
    if places.dims.numel() == 0 {
        return Ok(());
    }
    if indexed.numel() == 0 {
        // No index can be right, and there is no memory to give to a kernel.
        return Err(check.error(tensor.device(), ""));
    }
    body(&places)
}

pub(crate) fn gather_kernel(input: &Tensor, dim: i64, index: &Tensor, out: &Tensor) -> Result<()> {
    along_dim(
        (input, Access::Read),
        dim,
        (index, IndexShape::Full),
        Some((out, Access::Write)),
        IndexCheck::Gather,
        |places| places.take(out.device()),
    )
}

pub(crate) fn index_select_kernel(
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    out: &Tensor,
) -> Result<()> {
    along_dim(
        (input, Access::Read),
        dim,
        (index, IndexShape::Line),
        Some((out, Access::Write)),
        IndexCheck::IndexSelect,
        |places| places.take(out.device()),
    )
}

/// All forms of `scatter`: with a source, or with a number.
pub(crate) fn scatter_kernel(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    source: Result<&Tensor, Scalar>,
    update: Update,
) -> Result<()> {
    if out.device().is_cuda() && update == Update::Multiply {
        torch_check_not_implemented!(
            !out.is_complex() && out.dtype() != ScalarType::Bool,
            "cuda_scatter_gather_base_kernel_func not implemented for {}",
            out.dtype()
        );
    }
    if out.is_complex()
        && update == Update::Multiply
        && let Err(value) = source
    {
        use torch2rust_aten::ops;
        let x = ops::empty::call(
            &index.sizes(),
            Some(out.dtype()),
            None,
            Some(out.device()),
            None,
            None,
        )?;
        ops::fill__scalar::call(&x, value)?;
        return scatter_kernel(out, dim, index, Ok(&x), update);
    }
    let check =
        if update == Update::Replace { IndexCheck::Scatter } else { IndexCheck::ScatterAdd };
    along_dim(
        (out, Access::Write),
        dim,
        (index, IndexShape::Full),
        source.ok().map(|source| (source, Access::Read)),
        check,
        |places| places.put(out.device(), update, source.err()),
    )
}

pub(crate) fn index_add_kernel(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
    alpha: Scalar,
) -> Result<()> {
    if out.is_complex() && alpha.is_complex() {
        let scaled = torch2rust_aten::ops::mul_scalar::call(source, alpha)?;
        return index_add_kernel(out, dim, index, &scaled, Scalar::Long(1));
    }
    along_dim(
        (out, Access::Write),
        dim,
        (index, IndexShape::Line),
        Some((source, Access::Read)),
        IndexCheck::IndexAdd,
        |places| places.put(out.device(), Update::Add, (!alpha.equal(1.0)).then_some(alpha)),
    )
}

/// `index` and `index_put_`: the indices are the last operands of the iterator. `indexed` is the
/// operand whose elements they name.
fn with_indices(
    iter: &TensorIterator,
    indexed: usize,
    sizes: &[i64],
    strides: &[i64],
    check: IndexCheck,
    body: impl FnOnce(&Places) -> Result<()>,
) -> Result<()> {
    if iter.numel() == 0 {
        return Ok(());
    }
    let elem = Elem::stored(iter.dtype(0).to_real_value_type(), check.name())?;
    let locked = iter.lock()?;
    let mut memory = SmallVec::new();
    for arg in 0..iter.ntensors() {
        memory.push(locked.guard().data_ptr(iter.meta(arg).storage()?)?);
    }
    let mut dims = Dims::from_nest(&locked);
    memory.swap(0, indexed);
    dims.walks.swap(0, indexed);
    body(&Places {
        complex: iter.dtype(0).is_complex_type(),
        component: false,
        check,
        elem,
        index: Elem::I64,
        wraps: true,
        dims: dims.simplify(),
        memory,
        has_other: true,
        lengths: sizes.iter().copied().collect(),
        steps: strides.iter().map(|stride| stride / iter.dtype(0).element_size() as i64).collect(),
    })
}

pub(crate) fn index_kernel(iter: &TensorIterator, sizes: &[i64], strides: &[i64]) -> Result<()> {
    with_indices(iter, 1, sizes, strides, IndexCheck::Index, |places| {
        places.take(iter.common_device())
    })
}

pub(crate) fn index_put_kernel(
    iter: &TensorIterator,
    sizes: &[i64],
    strides: &[i64],
    accumulate: bool,
) -> Result<()> {
    let update = if accumulate { Update::Add } else { Update::Replace };
    with_indices(iter, 0, sizes, strides, IndexCheck::IndexPut, |places| {
        places.put(iter.common_device(), update, None)
    })
}
