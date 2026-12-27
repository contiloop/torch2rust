// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/TensorCompare.mm (missing: isin, nan_to_num)
//   replaced aten/src/ATen/native/mps/kernels/TensorCompare.h
//   replaced aten/src/ATen/native/mps/kernels/TensorCompare.metal
//   replaced aten/src/ATen/native/cuda/ReduceArgMaxKernel.cu
//   replaced aten/src/ATen/native/cuda/ReduceArgMinKernel.cu
//   partial aten/src/ATen/native/cuda/TensorCompare.cpp (missing: isin)
//   replaced aten/src/ATen/native/cuda/TensorCompare.cu

//! Limits, choices, and the largest and smallest elements.

use super::copy::passing_type;
use super::dims::{Dims, Walk, offset_of};
use super::elem::{Elem, is_nan, load};
use super::loops::{UNITS, elementwise, operations};
use super::reduce_ops::{CHUNK, FAN, use_groups};
use crate::command::{Command, Kernel, Target, buffer, number, numbers};
use crate::stream::{Queue, queue};
use cubecl::prelude::*;
use torch2rust_aten::{KernelOperands, Tensor, TensorIterator, at_dispatch_stored_types};
use torch2rust_c10::type_cast::Cast as _;
use torch2rust_c10::{Access, DataPtr, Device, Result, Scalar, torch_check};

// === Clamp and where ===

operations! {
    Compare {
        Clamp => clamp_both(x, low, high),
        ClampMin => at_least(x, low),
        ClampMax => at_most(x, high),
        Where => choose(condition, a, b),
    }
}

/// NaN stays NaN, and `high` wins if it is lower than `low`.
#[cube]
fn clamp_both<E: Numeric>(x: E, low: E, high: E) -> E {
    at_most::<E>(at_least::<E>(x, low), high)
}

#[cube]
pub(super) fn at_least<E: Numeric>(x: E, low: E) -> E {
    select(x < low, low, x)
}

#[cube]
fn at_most<E: Numeric>(x: E, high: E) -> E {
    select(high < x, high, x)
}

#[cube]
pub(crate) fn choose<E: Numeric>(condition: E, a: E, b: E) -> E {
    select(condition != E::from_int(0), a, b)
}

/// `clamp` with limits that are numbers, or else further inputs of the iterator.
pub(crate) fn clamp_kernel(
    iter: &TensorIterator,
    limits: &[Scalar],
    has_min: bool,
    has_max: bool,
) -> Result<()> {
    if !limits.is_empty() {
        super::elem::Dispatch::ClampScalar.check(iter.device(0), iter.common_dtype())?;
    }
    let compute = Elem::computed(iter.common_dtype(), "clamp")?;
    // On Metal a single select followed by a bfloat store can write the scalar's
    // half bits (0.25 becomes 2^-23). The two comparisons keep the conversion
    // after both selects. An infinite opposite bound leaves NaNs and infinities alone.
    if compute == Elem::BF16 && iter.device(0).is_mps() && let &[limit] = limits {
        let bounds = if has_min {
            [limit, Scalar::Double(f64::INFINITY)]
        } else {
            [Scalar::Double(f64::NEG_INFINITY), limit]
        };
        return elementwise(iter, compute, Compare::Clamp, &bounds);
    }
    let op = match (has_min, has_max) {
        (true, true) => Compare::Clamp,
        (true, false) => Compare::ClampMin,
        _ => Compare::ClampMax,
    };
    elementwise(iter, compute, op, limits)
}

pub(crate) fn where_kernel(iter: &TensorIterator) -> Result<()> {
    use super::complex::{Op, pointwise};
    if iter.dtype(0).is_complex_type() {
        return pointwise(iter, Op::Where, None);
    }
    let elem = Elem::stored(iter.dtype(0), "where")?;
    elementwise(iter, passing_type(elem), Compare::Where, &[])
}

/// What the original does with a limit before it compares: numbers wrap around into the type.
pub(crate) fn in_type(value: Scalar, iter: &TensorIterator) -> Result<Scalar> {
    at_dispatch_stored_types!(iter.dtype(0), "clamp", E => Ok(E::from_scalar(value).into()))
}

// === The largest or smallest element along a dimension, and its place ===
//
// Of equal elements the first one counts, and the first NaN wins over all numbers, as on the CPU.
// The two ways to compute are those of [`super::reduce_ops`]: a thread for each line, or groups of
// threads for long lines, whose results are combined in a second round.

/// What is fixed when the kernel is compiled, apart from the types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    is_max: bool,
    is_bool: bool,
    in_groups: bool,
    /// Whether the elements are results of the round before, whose places are in a buffer.
    has_places: bool,
    writes_values: bool,
}

/// Whether the first of two elements is the better one.
#[cube]
fn is_better<S: Numeric>(a: S, a_place: u32, b: S, b_place: u32, #[comptime] is_max: bool) -> bool {
    let is_first = a_place < b_place;
    let (a_is_nan, b_is_nan) = (is_nan::<S>(a), is_nan::<S>(b));
    let wins = if is_max { a > b } else { a < b };
    let is_tied = a == b || (a_is_nan && b_is_nan);
    wins || (is_tied && is_first) || (a_is_nan && !b_is_nan)
}

/// `values` and `places` get the results. The first group of dimensions are the lines, of which
/// `count` exist, and an element of a line is `stride` behind the one before it.
#[cube(launch_unchecked)]
fn arg_reduce<E: Numeric, S: Numeric, P: Numeric>(
    input: &[E],
    input_places: &[u32],
    values: &mut [E],
    places: &mut [P],
    count: u32,
    chunks: u32,
    length: u32,
    stride: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    values_strides: Sequence<u32>,
    places_strides: Sequence<u32>,
    worst: InputScalar,
    #[comptime] kind: Kind,
    #[define(E)] _e: ElemType,
    #[define(S)] _s: ElemType,
    #[define(P)] _p: ElemType,
) {
    let mut line = ABSOLUTE_POS_X;
    let mut chunk = 0u32;
    let mut k = 0u32;
    let mut k_step = 1u32;
    let mut end = length;
    if kind.in_groups {
        line = CUBE_POS_X / chunks;
        chunk = CUBE_POS_X - line * chunks;
        k = chunk * CHUNK + UNIT_POS;
        k_step = UNITS;
        end = clamp_max(length, (chunk + 1) * CHUNK);
    }
    // A place that no element has.
    let mut best = worst.get::<S>();
    let mut best_place = u32::MAX.runtime();
    if line < count {
        let start = offset_of(line, &sizes, &input_strides);
        while k < end {
            let place = start + k * stride;
            let value = load::<E, S>(input, place, kind.is_bool);
            let value_place = if kind.has_places { input_places[place as usize] } else { k };
            if is_better::<S>(value, value_place, best, best_place, kind.is_max) {
                best = value;
                best_place = value_place;
            }
            k += k_step;
        }
    }
    if kind.in_groups {
        let mut shared = Shared::<[S]>::new_slice(UNITS as usize);
        let mut shared_places = Shared::<[u32]>::new_slice(UNITS as usize);
        shared[UNIT_POS as usize] = best;
        shared_places[UNIT_POS as usize] = best_place;
        sync_cube();
        if UNIT_POS < FAN {
            for i in 1..FAN {
                let other = (UNIT_POS * FAN + i) as usize;
                if i == 1 {
                    best = shared[(UNIT_POS * FAN) as usize];
                    best_place = shared_places[(UNIT_POS * FAN) as usize];
                }
                let (value, place) = (shared[other], shared_places[other]);
                if is_better::<S>(value, place, best, best_place, kind.is_max) {
                    best = value;
                    best_place = place;
                }
            }
            shared[(UNIT_POS * FAN) as usize] = best;
            shared_places[(UNIT_POS * FAN) as usize] = best_place;
        }
        sync_cube();
        if UNIT_POS == 0 {
            for i in 0..FAN {
                let other = (i * FAN) as usize;
                let (value, place) = (shared[other], shared_places[other]);
                if is_better::<S>(value, place, best, best_place, kind.is_max) {
                    best = value;
                    best_place = place;
                }
            }
        }
    }
    let writes = if kind.in_groups { UNIT_POS == 0 } else { line < count };
    if writes {
        let place = offset_of(line, &sizes, &places_strides) + chunk;
        places[place as usize] = P::cast_from(best_place);
        if kind.writes_values {
            let place = offset_of(line, &sizes, &values_strides) + chunk;
            values[place as usize] = E::cast_from(best);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ArgReduce {
    kind: Kind,
    elem: Elem,
    /// The type of the places: `int64` in the result, and 32 bits between the rounds.
    places_are_long: bool,
    rank: u8,
}

impl Kernel for ArgReduce {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let rank = usize::from(self.rank);
        let u32_type = ElemType::UInt(cubecl::ir::UIntKind::U32);
        let worst = number(self.elem.scalar().ty());
        Box::new(arg_reduce::ArgReduce::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            worst,
            self.kind,
            self.elem.ty(),
            self.elem.ty(),
            if self.places_are_long { Elem::I64.ty() } else { u32_type },
        ))
    }
}

/// Memory with the start and the strides of the lines in it.
type Place<'a> = (&'a DataPtr, &'a Walk);

/// One round over the lines of a tensor.
struct Round<'a> {
    elem: Elem,
    is_max: bool,
    /// The number of elements of a line and the distance between them.
    length: i64,
    stride: i64,
    /// The dimensions that number the lines.
    sizes: &'a [i64],
    input: Place<'a>,
    /// The places that belong to the elements, if they are not their numbers.
    input_places: Option<&'a DataPtr>,
    values: Option<Place<'a>>,
    places: Place<'a>,
    /// Into how many chunks a line is divided. Each has a result of its own.
    chunks: i64,
}

impl Round<'_> {
    fn push(self, queue: &mut Queue) -> Result<()> {
        let count: i64 = self.sizes.iter().product();
        let in_groups = self.chunks > 1 || use_groups(self.length, count);
        let is_last = self.chunks == 1;
        let kernel = ArgReduce {
            kind: Kind {
                is_max: self.is_max,
                is_bool: self.elem == Elem::Bool,
                in_groups,
                has_places: self.input_places.is_some(),
                writes_values: self.values.is_some(),
            },
            elem: self.elem,
            places_are_long: is_last,
            rank: self.sizes.len() as u8,
        };
        let groups = if in_groups {
            count * self.chunks
        } else {
            (count as u64).div_ceil(UNITS.into()) as i64
        };
        // An argument that the kernel does not use still needs some buffer.
        let values = self.values.unwrap_or(self.places);
        let command = Command::new(&kernel, [groups as u32, 1, 1])
            .read(self.input.0, self.input.1.start, u32::MAX)
            .read(self.input_places.unwrap_or(self.input.0), 0, u32::MAX)
            .write(values.0, values.1.start, u32::MAX)
            .write(self.places.0, self.places.1.start, u32::MAX)
            .dims(&[count, self.chunks, self.length, self.stride])
            .dims(self.sizes)
            .dims(&self.input.1.strides)
            .dims(&values.1.strides)
            .dims(&self.places.1.strides);
        queue.push(match (self.elem.opmath(), self.is_max) {
            (Elem::U16, false) => command.i64(u16::MAX.into()),
            (Elem::U32, false) => command.i64(u32::MAX.into()),
            (Elem::U64, false) => command.i64(-1),
            (Elem::I8, true) => command.i64(i8::MIN.into()),
            (Elem::I8, false) => command.i64(i8::MAX.into()),
            (Elem::I16, true) => command.i64(i16::MIN.into()),
            (Elem::I16, false) => command.i64(i16::MAX.into()),
            (Elem::F64, true) => command.f64(f64::NEG_INFINITY),
            (Elem::F64, false) => command.f64(f64::INFINITY),
            (Elem::F32, true) => command.f32(f32::NEG_INFINITY),
            (Elem::F32, false) => command.f32(f32::INFINITY),
            (Elem::I64, true) => command.i64(i64::MIN),
            (Elem::I64, false) => command.i64(i64::MAX),
            (Elem::I32, true) => command.i64(i32::MIN.into()),
            (Elem::I32, false) => command.i64(i32::MAX.into()),
            (_, is_max) => command.i64(if is_max { 0 } else { 255 }),
        })
    }
}

/// Finds the best element of every line. `lines` has the other dimensions, with the input, the
/// places and the values as operands. The values are optional.
fn run(
    device: Device,
    (elem, is_max): (Elem, bool),
    (length, stride): (i64, i64),
    lines: &Dims,
    memory: &[&DataPtr],
) -> Result<()> {
    let count = lines.numel();
    let max = i64::from(CHUNK) * i64::from(CHUNK);
    torch_check!(
        lines.fits_32_bits() && length * count <= u32::MAX.into() && length <= max,
        "a reduction of {} elements is too large for the GPU",
        length * count
    );
    let is_divided = use_groups(length, count) && length > CHUNK.into();
    let chunks = if is_divided { (length as u64).div_ceil(CHUNK.into()) as i64 } else { 1 };
    let temporary = if is_divided {
        let (allocator, len) = (crate::allocator_for(device)?, (count * chunks) as usize);
        Some((allocator.allocate(len * elem.nbytes())?, allocator.allocate(len * 4)?))
    } else {
        None
    };
    let operand = |arg: usize| (memory[arg], &lines.walks[arg]);
    let first = Round {
        elem,
        is_max,
        length,
        stride,
        sizes: &lines.sizes,
        input: operand(0),
        input_places: None,
        values: (memory.len() > 2).then(|| operand(2)),
        places: operand(1),
        chunks,
    };
    let mut queue = queue(device)?;
    let Some((some_values, some_places)) = &temporary else { return first.push(&mut queue) };
    let mut dense = lines.clone();
    dense.push_dense();
    let mut between = dense.walks.pop().expect("it was just added");
    between.strides.iter_mut().for_each(|stride| *stride *= chunks);
    let second = Round {
        length: chunks,
        stride: 1,
        input: (some_values, &between),
        input_places: Some(some_places),
        chunks: 1,
        ..first
    };
    let first = Round {
        values: Some((some_values, &between)),
        places: (some_places, &between),
        input: operand(0),
        input_places: None,
        length,
        stride,
        chunks,
        ..second
    };
    first.push(&mut queue)?;
    second.push(&mut queue)
}

/// `argmax` and `argmin`. The iterator has one reduced dimension.
pub(crate) fn arg_kernel(iter: &TensorIterator, is_max: bool) -> Result<()> {
    let elem = Elem::reduction(
        iter.common_device(),
        iter.dtype(1),
        if is_max { "argmax" } else { "argmin" },
    )?;
    let locked = iter.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(iter.meta(arg).storage()?);
    let memory = [memory(1)?, memory(0)?];
    let mut dims = Dims::from_nest(&locked);
    dims.walks.swap(0, 1);
    let count = dims.walks[1].strides.iter().take_while(|stride| **stride == 0).count();
    let lines = dims.split_off(count).simplify();
    let line = dims.simplify();
    let strides = (line.numel(), line.walks[0].strides[0]);
    run(iter.common_device(), (elem, is_max), strides, &lines, &memory)
}

/// `max.dim` and `min.dim`.
pub(crate) fn extremum_dim_kernel(
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
    values: &Tensor,
    indices: &Tensor,
    is_max: bool,
) -> Result<()> {
    let elem = Elem::reduction(self_.device(), self_.dtype(), if is_max { "max" } else { "min" })?;
    let operands = KernelOperands::new([
        (self_, Access::Read),
        (indices, Access::Write),
        (values, Access::Write),
    ]);
    let locked = operands.lock()?;
    let input = operands.meta(0);
    let dim = dim as usize;
    // The other dimensions, the innermost first. The results may lack the one in between.
    let others: Vec<usize> = (0..input.sizes().len()).rev().filter(|other| *other != dim).collect();
    let mut lines = Dims::select(&[input], input.sizes(), &others);
    let mut memory = vec![locked.guard().data_ptr(input.storage()?)?];
    for arg in [1, 2] {
        let meta = operands.meta(arg);
        let place = |other: &usize| if keepdim || *other < dim { *other } else { other - 1 };
        let own: Vec<usize> = others.iter().map(place).collect();
        let walk = Dims::select(&[meta], meta.sizes(), &own).walks.remove(0);
        lines.walks.push(walk);
        memory.push(locked.guard().data_ptr(meta.storage()?)?);
    }
    let line = (input.sizes()[dim], input.strides()[dim]);
    run(self_.device(), (elem, is_max), line, &lines.simplify(), &memory)
}
