// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/ReduceOps.mm (missing: _cdist_forward, aminmax, count_nonzero, median, nanmedian, nansum, trace)
//   replaced aten/src/ATen/native/mps/kernels/ReduceOps.h
//   replaced aten/src/ATen/native/mps/kernels/ReduceOps.metal
//   replaced aten/src/ATen/native/mps/operations/Equal.cpp
//   replaced aten/src/ATen/native/cuda/Equal.cpp
//   replaced aten/src/ATen/native/cuda/Reduce.cu
//   replaced aten/src/ATen/native/cuda/Reduce.cuh
//   replaced aten/src/ATen/native/cuda/ReduceAMinMaxKernel.cu
//   replaced aten/src/ATen/native/cuda/ReduceLogicKernel.cu
//   replaced aten/src/ATen/native/cuda/ReduceMaxValuesKernel.cu
//   replaced aten/src/ATen/native/cuda/ReduceMinValuesKernel.cu
//   replaced aten/src/ATen/native/cuda/ReduceMomentKernel.cu
//   replaced aten/src/ATen/native/cuda/ReduceNormKernel.cu
//   partial aten/src/ATen/native/cuda/ReduceOps.cpp (missing: aminmax)
//   replaced aten/src/ATen/native/cuda/ReduceOps.h
//   partial aten/src/ATen/native/cuda/ReduceSumProdKernel.cu (missing: nansum, xor_sum)
//   replaced aten/src/ATen/native/cuda/CumsumKernel.cu
//   replaced aten/src/ATen/native/cuda/CumprodKernel.cu

//! Kernels that combine many elements into one.
//!
//! There are four ways, and [`Reduction::push`] chooses by the sizes and the strides:
//!
//! - *Each*: a thread computes one element of the output. Good for many outputs with few elements
//!   each. Sums of real numbers are compensated for rounding (Kahan). A thread waits long for an element
//!   from memory, so it asks for [`AT_ONCE`] of them before it adds the first.
//! - *Group*: a group of threads combines a chunk of [`CHUNK`] elements, in three steps with a tree
//!   of width 32. If there is more than one chunk for an output, the results go to temporary memory,
//!   which is then reduced in the same way. A rounding error so grows with the depth of the tree and
//!   not with the number of elements.
//! - *Rows* and *columns*: a group combines up to [`LINE_CHUNK`] elements for each of 32 outputs, each plane
//!   for one of them, or each thread of a plane. The threads of a plane always load neighbours in memory,
//!   which are elements for the same output or for neighbouring ones.

use super::dims::{Dims, Numbers, Walk, offset_of};
use super::elem::{Elem, is_nan, load};
use super::loops::UNITS;
use super::planes::sum_typed;
use crate::command::{Command, Kernel, Target, buffer, number, numbers};
use crate::stream::{Queue, queue};
use cubecl::prelude::*;
use smallvec::SmallVec;
use torch2rust_aten::native::reduce_ops;
use torch2rust_aten::{KernelOperands, Tensor, TensorIterator, ops};
use torch2rust_c10::{
    Access, DataPtr, Device, Result, Scalar, TensorMeta, torch_check, torch_check_not_implemented,
};

/// How many threads combine the results of the others, and how many results each takes.
pub(super) const FAN: u32 = 32;
/// How many elements a thread takes from a chunk.
pub(super) const STEPS: u32 = 32;
pub(super) const CHUNK: u32 = UNITS * STEPS;
/// The planes of a group. A plane has 32 threads that run in lockstep, on all GPUs of Apple and NVIDIA.
pub(super) const PLANES: u32 = UNITS / 32;
/// How many elements a thread loads at the same time, if it combines many.
pub(super) const AT_ONCE: u32 = 8;
/// The rows or columns of a group. As many threads combine the elements of each, up to 128 for each thread.
const LINES: u32 = UNITS / PLANES;
const LINE_CHUNK: u32 = PLANES * 128;

/// What happens to an element, or to one of each input, before it is combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Map {
    Identity,
    Abs,
    Square,
    /// `|x| ^ power`
    AbsPower,
    IsNonzero,
    /// `(a - b)²`
    SquaredDifference,
    Product,
    IsDifferent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Combine {
    Sum,
    Product,
    /// NaN if one is NaN.
    Max,
    Min,
}

impl Combine {
    fn name(self) -> &'static str {
        match self {
            Combine::Sum => "sum",
            Combine::Product => "prod",
            Combine::Max => "max",
            Combine::Min => "min",
        }
    }
}

/// What happens to the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Finish {
    Nothing,
    /// Divides by `divisor`.
    Mean,
    /// The square root, after a division.
    RootMean,
    /// `x ^ (1 / power)`
    Root,
}

/// What is fixed when a kernel is compiled, apart from the types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    map: Map,
    combine: Combine,
    finish: Finish,
    a_is_bool: bool,
    b_is_bool: bool,
    is_compensated: bool,
}

#[cube]
fn map<S: Numeric, F: Float>(a: S, b: S, power: F, #[comptime] map: Map) -> S {
    if comptime![map == Map::Abs] {
        a.abs()
    } else if comptime![map == Map::Square] {
        a * a
    } else if comptime![map == Map::AbsPower] {
        S::cast_from(F::cast_from(a.abs()).powf(power))
    } else if comptime![map == Map::IsNonzero] {
        S::cast_from(a != S::from_int(0))
    } else if comptime![map == Map::SquaredDifference] {
        (a - b) * (a - b)
    } else if comptime![map == Map::Product] {
        a * b
    } else if comptime![map == Map::IsDifferent] {
        S::cast_from(a != b)
    } else {
        a
    }
}

#[cube]
fn combine<S: Numeric>(a: S, b: S, #[comptime] combine: Combine) -> S {
    if comptime![combine == Combine::Sum] {
        a + b
    } else if comptime![combine == Combine::Product] {
        a * b
    } else if comptime![combine == Combine::Max] {
        select(a > b || is_nan::<S>(a), a, b)
    } else {
        select(a < b || is_nan::<S>(a), a, b)
    }
}

#[cube]
fn finish<S: Numeric, F: Float>(x: S, divisor: F, power: F, #[comptime] finish: Finish) -> S {
    if comptime![finish == Finish::Mean] {
        S::cast_from(F::cast_from(x) / divisor)
    } else if comptime![finish == Finish::RootMean] {
        S::cast_from((F::cast_from(x) / divisor).sqrt())
    } else if comptime![finish == Finish::Root] {
        S::cast_from(F::cast_from(x).powf(power.recip()))
    } else {
        x
    }
}

/// One element of each input, as it goes into the result.
#[cube]
fn element<A: Numeric, B: Numeric, S: Numeric, F: Float>(
    a: &[A],
    b: &[B],
    a_place: u32,
    b_place: u32,
    power: F,
    #[comptime] kind: Kind,
) -> S {
    map::<S, F>(
        load::<A, S>(a, a_place, kind.a_is_bool),
        load::<B, S>(b, b_place, kind.b_is_bool),
        power,
        kind.map,
    )
}

#[cube]
fn add_element<S: Numeric>(result: &mut S, lost: &mut S, x: S, #[comptime] kind: Kind) {
    if kind.is_compensated {
        let y = x - *lost;
        let sum = *result + y;
        let error = (sum - *result) - y;
        // An infinite sum has no error. A comparison finds that out, which is false for NaN, because
        // CubeCL replaces `error * 0` by 0.
        *lost = select(error.abs() <= S::max_value(), error, S::from_int(0));
        *result = sum;
    } else {
        *result = combine::<S>(*result, x, kind.combine);
    }
}

#[cube(launch_unchecked)]
fn reduce_each<A: Numeric, B: Numeric, S: Numeric, O: Numeric, F: Float>(
    a: &[A],
    b: &[B],
    out: &mut [O],
    count: u32,
    length: u32,
    kept_sizes: Sequence<u32>,
    a_kept: Sequence<u32>,
    b_kept: Sequence<u32>,
    out_kept: Sequence<u32>,
    reduced_sizes: Sequence<u32>,
    a_reduced: Sequence<u32>,
    b_reduced: Sequence<u32>,
    identity: InputScalar,
    divisor: InputScalar,
    power: InputScalar,
    #[comptime] kind: Kind,
    #[define(A)] _in_a: ElemType,
    #[define(B)] _in_b: ElemType,
    #[define(S)] _s: ElemType,
    #[define(O)] _o: ElemType,
    #[define(F)] _f: ElemType,
) {
    let divisor = divisor.get::<F>();
    let power = power.get::<F>();
    let m = ABSOLUTE_POS_X;
    if m < count {
        let a_start = offset_of(m, &kept_sizes, &a_kept);
        let b_start = offset_of(m, &kept_sizes, &b_kept);
        let mut result = identity.get::<S>();
        // What rounding has lost so far.
        let mut lost = S::from_int(0);
        let mut k = 0u32;
        while k + AT_ONCE <= length {
            let mut elements = Sequence::<S>::new();
            #[unroll]
            for i in 0..AT_ONCE {
                let a_place = a_start + offset_of(k + i, &reduced_sizes, &a_reduced);
                let b_place = b_start + offset_of(k + i, &reduced_sizes, &b_reduced);
                elements.push(element::<A, B, S, F>(a, b, a_place, b_place, power, kind));
            }
            #[unroll]
            for i in 0..AT_ONCE {
                let x = elements[i as usize];
                add_element::<S>(&mut result, &mut lost, x, kind);
            }
            k += AT_ONCE;
        }
        while k < length {
            let a_place = a_start + offset_of(k, &reduced_sizes, &a_reduced);
            let b_place = b_start + offset_of(k, &reduced_sizes, &b_reduced);
            let x = element::<A, B, S, F>(a, b, a_place, b_place, power, kind);
            add_element::<S>(&mut result, &mut lost, x, kind);
            k += 1;
        }
        let place = offset_of(m, &kept_sizes, &out_kept);
        out[place as usize] = O::cast_from(finish::<S, F>(result, divisor, power, kind.finish));
    }
}

/// Adds up a number of each thread of a group with [`UNITS`] threads.
#[cube]
pub(super) fn sum_of_group<F: Float>(value: F, sums: &mut Shared<[F]>) -> F {
    let sum = sum_typed::<F>(value);
    if UNIT_POS_PLANE == 0 {
        sums[PLANE_POS as usize] = sum;
    }
    sync_cube();
    // There are as many planes in a group as threads in a plane.
    sum_typed::<F>(sums[UNIT_POS_PLANE as usize])
}

/// Several groups may belong to one output. Each writes `chunk_stride` behind the one before it.
#[cube(launch_unchecked)]
fn reduce_group<A: Numeric, B: Numeric, S: Numeric, O: Numeric, F: Float>(
    a: &[A],
    b: &[B],
    out: &mut [O],
    chunks: u32,
    length: u32,
    chunk_stride: u32,
    kept_sizes: Sequence<u32>,
    a_kept: Sequence<u32>,
    b_kept: Sequence<u32>,
    out_kept: Sequence<u32>,
    reduced_sizes: Sequence<u32>,
    a_reduced: Sequence<u32>,
    b_reduced: Sequence<u32>,
    identity: InputScalar,
    divisor: InputScalar,
    power: InputScalar,
    #[comptime] kind: Kind,
    #[define(A)] _in_a: ElemType,
    #[define(B)] _in_b: ElemType,
    #[define(S)] _s: ElemType,
    #[define(O)] _o: ElemType,
    #[define(F)] _f: ElemType,
) {
    let divisor = divisor.get::<F>();
    let power = power.get::<F>();
    let mut shared = Shared::<[S]>::new_slice(UNITS as usize);
    let m = CUBE_POS_X / chunks;
    let chunk = CUBE_POS_X - m * chunks;
    let a_start = offset_of(m, &kept_sizes, &a_kept);
    let b_start = offset_of(m, &kept_sizes, &b_kept);
    let first = chunk * CHUNK + UNIT_POS;

    let mut result = identity.get::<S>();
    // The distance between the elements of a thread lets neighbours read neighbouring elements.
    let mut k = first;
    let mut step = 0u32;
    while step < STEPS && k < length {
        let a_place = a_start + offset_of(k, &reduced_sizes, &a_reduced);
        let b_place = b_start + offset_of(k, &reduced_sizes, &b_reduced);
        let x = map::<S, F>(
            load::<A, S>(a, a_place, kind.a_is_bool),
            load::<B, S>(b, b_place, kind.b_is_bool),
            power,
            kind.map,
        );
        result = combine::<S>(result, x, kind.combine);
        k += UNITS;
        step += 1;
    }
    shared[UNIT_POS as usize] = result;
    sync_cube();
    if UNIT_POS < FAN {
        let mut result = identity.get::<S>();
        for i in 0..FAN {
            result = combine::<S>(result, shared[(UNIT_POS * FAN + i) as usize], kind.combine);
        }
        shared[(UNIT_POS * FAN) as usize] = result;
    }
    sync_cube();
    if UNIT_POS == 0 {
        let mut result = identity.get::<S>();
        for i in 0..FAN {
            result = combine::<S>(result, shared[(i * FAN) as usize], kind.combine);
        }
        let place = offset_of(m, &kept_sizes, &out_kept) + chunk * chunk_stride;
        out[place as usize] = O::cast_from(finish::<S, F>(result, divisor, power, kind.finish));
    }
}

/// Like [`reduce_group`], but each group works on [`LINES`] outputs.
#[cube(launch_unchecked)]
fn reduce_lines<A: Numeric, B: Numeric, S: Numeric, O: Numeric, F: Float>(
    a: &[A],
    b: &[B],
    out: &mut [O],
    chunks: u32,
    length: u32,
    count: u32,
    kept_sizes: Sequence<u32>,
    a_kept: Sequence<u32>,
    b_kept: Sequence<u32>,
    out_kept: Sequence<u32>,
    reduced_sizes: Sequence<u32>,
    a_reduced: Sequence<u32>,
    b_reduced: Sequence<u32>,
    identity: InputScalar,
    divisor: InputScalar,
    power: InputScalar,
    #[comptime] kind: Kind,
    #[comptime] are_columns: bool,
    #[define(A)] _in_a: ElemType,
    #[define(B)] _in_b: ElemType,
    #[define(S)] _s: ElemType,
    #[define(O)] _o: ElemType,
    #[define(F)] _f: ElemType,
) {
    let divisor = divisor.get::<F>();
    let power = power.get::<F>();
    let mut shared = Shared::<[S]>::new_slice(UNITS as usize);
    let chunk = CUBE_POS_X % chunks;
    // The line of this thread, and its place among the threads for that line.
    let mut line = PLANE_POS;
    let mut lane = UNIT_POS_PLANE;
    if are_columns {
        line = UNIT_POS_PLANE;
        lane = PLANE_POS;
    }
    let m = CUBE_POS_X / chunks * LINES + line;
    let is_there = m < count;
    let a_start = offset_of(m, &kept_sizes, &a_kept);
    let b_start = offset_of(m, &kept_sizes, &b_kept);

    let mut result = identity.get::<S>();
    let mut k = chunk * LINE_CHUNK + lane;
    let end = clamp_max((chunk + 1) * LINE_CHUNK, length);
    if is_there {
        while k + (AT_ONCE - 1) * PLANES < end {
            let mut elements = Sequence::<S>::new();
            #[unroll]
            for i in 0..AT_ONCE {
                let k = k + i * PLANES;
                let a_place = a_start + offset_of(k, &reduced_sizes, &a_reduced);
                let b_place = b_start + offset_of(k, &reduced_sizes, &b_reduced);
                elements.push(element::<A, B, S, F>(a, b, a_place, b_place, power, kind));
            }
            #[unroll]
            for i in 0..AT_ONCE {
                result = combine::<S>(result, elements[i as usize], kind.combine);
            }
            k += AT_ONCE * PLANES;
        }
        while k < end {
            let a_place = a_start + offset_of(k, &reduced_sizes, &a_reduced);
            let b_place = b_start + offset_of(k, &reduced_sizes, &b_reduced);
            let x = element::<A, B, S, F>(a, b, a_place, b_place, power, kind);
            result = combine::<S>(result, x, kind.combine);
            k += PLANES;
        }
    }
    shared[(lane * LINES + line) as usize] = result;
    sync_cube();
    if lane == 0 && is_there {
        let mut result = identity.get::<S>();
        for lane in 0..PLANES {
            let value = shared[(lane * LINES + line) as usize];
            result = combine::<S>(result, value, kind.combine);
        }
        let place = offset_of(m, &kept_sizes, &out_kept) + chunk;
        out[place as usize] = O::cast_from(finish::<S, F>(result, divisor, power, kind.finish));
    }
}

/// How the threads divide the work, as the [module](self) describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Way {
    Each,
    Group,
    Rows,
    Columns,
}

impl Way {
    /// The way for elements that are neighbours if they belong to the same output.
    fn for_rows(length: i64, count: i64) -> Way {
        // Rows of a few elements give the threads of a plane too little to do, unless few of them would leave
        // the GPU idle.
        let min = if count <= MAX_GROUP_OUTPUTS { MIN_ROW_LENGTH } else { 2 * MIN_ROW_LENGTH };
        if (min..=MAX_ROW_LENGTH).contains(&length) && count >= MIN_ROWS {
            Way::Rows
        } else if use_groups(length, count) {
            Way::Group
        } else {
            Way::Each
        }
    }

    /// How many elements for an output a group combines, if several groups can work on the same output.
    fn chunk(self) -> Option<i64> {
        match self {
            Way::Each => None,
            Way::Group => Some(CHUNK.into()),
            Way::Rows | Way::Columns => Some(LINE_CHUNK.into()),
        }
    }
}

/// A kernel that reduces.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Reduce {
    kind: Kind,
    way: Way,
    /// The types of the inputs, of the computation, and of the output.
    types: [Elem; 4],
    kept_rank: u8,
    reduced_rank: u8,
}

impl Kernel for Reduce {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let [a, b, s, o] = self.types.map(Elem::ty);
        let (kept, reduced) = (usize::from(self.kept_rank), usize::from(self.reduced_rank));
        let identity = number(self.types[2].scalar().ty());
        let float = if self.types[2] == Elem::F64 { Elem::F64 } else { Elem::F32 };
        let settings = target.settings([UNITS, 1, 1]);
        // The three kernels have nearly the same arguments.
        macro_rules! build {
            ($kernel:path, [$($count:expr),*] $(, $more:expr)*) => {
                Box::new($kernel(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    $($count,)*
                    numbers(kept),
                    numbers(kept),
                    numbers(kept),
                    numbers(kept),
                    numbers(reduced),
                    numbers(reduced),
                    numbers(reduced),
                    identity,
                    number(float.ty()),
                    number(float.ty()),
                    self.kind,
                    $($more,)*
                    a,
                    b,
                    s,
                    o,
                    float.ty(),
                ))
            };
        }
        match self.way {
            Way::Each => build!(reduce_each::ReduceEach::new, [(), ()]),
            Way::Group => build!(reduce_group::ReduceGroup::new, [(), (), ()]),
            Way::Rows | Way::Columns => {
                let are_columns = self.way == Way::Columns;
                build!(reduce_lines::ReduceLines::new, [(), (), ()], are_columns)
            }
        }
    }
}

/// Memory and the type of its elements.
#[derive(Debug, Clone, Copy)]
struct Operand<'a> {
    memory: &'a DataPtr,
    elem: Elem,
}

/// A reduction with its operands.
#[derive(Debug, Clone)]
struct Reduction<'a> {
    map: Map,
    combine: Combine,
    finish: Finish,
    /// The type in which to compute.
    state: Elem,
    a: Operand<'a>,
    /// The second input, or the first one again if there is only one.
    b: Operand<'a>,
    out: Operand<'a>,
    /// The dimensions that disappear, and those that stay. The operands are `a`, `b` and the output.
    reduced: Dims,
    kept: Dims,
    divisor: f64,
    power: f64,
}

/// The number of elements for each output, and of outputs, from which on groups work together.
const MIN_GROUP_LENGTH: i64 = 512;
const MAX_GROUP_OUTPUTS: i64 = 4096;

/// The lengths and the number of the rows on each of which a plane works.
const MIN_ROW_LENGTH: i64 = 64;
const MAX_ROW_LENGTH: i64 = 4 * LINE_CHUNK as i64;
const MIN_ROWS: i64 = 2 * LINES as i64;

/// Whether groups of threads should share an output, given how many elements it combines and how many
/// outputs there are.
pub(super) fn use_groups(length: i64, count: i64) -> bool {
    length >= MIN_GROUP_LENGTH && count <= MAX_GROUP_OUTPUTS
}

impl<'a> Reduction<'a> {
    /// A reduction to the dimensions in which the output, the last of the three operands, moves. The
    /// others must be the innermost ones.
    fn new(
        operands: [Operand<'a>; 3],
        mut dims: Dims,
        map: Map,
        combine: Combine,
        finish: Finish,
    ) -> Reduction<'a> {
        let count = dims.walks[2].strides.iter().take_while(|stride| **stride == 0).count();
        let kept = dims.split_off(count);
        let [a, b, out] = operands;
        Reduction {
            map,
            combine,
            finish,
            state: a.elem.opmath(),
            a,
            b,
            out,
            reduced: dims.simplify(),
            kept: kept.simplify(),
            divisor: 1.0,
            power: 1.0,
        }
    }

    /// Makes the commands, after it has made room for what they pass on.
    fn run(self, device: Device) -> Result<()> {
        torch_check!(
            self.reduced.fits_32_bits() && self.kept.fits_32_bits(),
            "a reduction of {} elements is too large for the GPU",
            self.reduced.numel() * self.kept.numel()
        );
        let mut temporaries: SmallVec<[DataPtr; 1]> = SmallVec::new();
        let (mut length, count) = (self.reduced.numel(), self.kept.numel());
        let mut way = self.way();
        while let Some(chunk) = way.chunk().filter(|chunk| length > *chunk) {
            length = (length as u64).div_ceil(chunk as u64) as i64;
            let nbytes = (length * count) as usize * self.state.nbytes();
            temporaries.push(crate::allocator_for(device)?.allocate(nbytes)?);
            // The results for an output are neighbours.
            way = Way::for_rows(length, count);
        }
        self.push(&mut *queue(device)?, &temporaries)
    }

    fn way(&self) -> Way {
        let (length, count) = (self.reduced.numel(), self.kept.numel());
        // For two inputs, those of the first one decide.
        let has_neighbours = |dims: &Dims| dims.walks[0].strides[0] == 1;
        if has_neighbours(&self.reduced) {
            return Way::for_rows(length, count);
        }
        let is_wide = self.kept.sizes[0] >= LINES.into();
        match use_groups(length, count) {
            true if is_wide && has_neighbours(&self.kept) => Way::Columns,
            true => Way::Group,
            false => Way::Each,
        }
    }

    /// The number that changes nothing.
    fn identity(&self) -> Scalar {
        match (self.combine, self.state) {
            (Combine::Sum, _) => Scalar::Long(0),
            (Combine::Product, _) => Scalar::Long(1),
            (Combine::Max, Elem::F32 | Elem::F64) => f64::NEG_INFINITY.into(),
            (Combine::Min, Elem::F32 | Elem::F64) => f64::INFINITY.into(),
            (Combine::Max, Elem::I64) => i64::MIN.into(),
            (Combine::Min, Elem::I64) => i64::MAX.into(),
            (Combine::Min, Elem::U16) => u16::MAX.into(),
            (Combine::Min, Elem::U32) => u32::MAX.into(),
            (Combine::Min, Elem::U64) => Scalar::Long(-1),
            (Combine::Max, Elem::I8) => i64::from(i8::MIN).into(),
            (Combine::Min, Elem::I8) => i64::from(i8::MAX).into(),
            (Combine::Max, Elem::I16) => i64::from(i16::MIN).into(),
            (Combine::Min, Elem::I16) => i64::from(i16::MAX).into(),
            (Combine::Max, Elem::I32) => i32::MIN.into(),
            (Combine::Min, Elem::I32) => i32::MAX.into(),
            (Combine::Max, _) => Scalar::Long(0),
            (Combine::Min, _) => Scalar::Long(255),
        }
    }

    /// `temporaries` has room for the results of every round but the last.
    fn push(self, queue: &mut Queue, temporaries: &[DataPtr]) -> Result<()> {
        let (length, count) = (self.reduced.numel(), self.kept.numel());
        let way = self.way();
        let chunks = way.chunk().map_or(1, |chunk| (length as u64).div_ceil(chunk as u64) as i64);
        let is_last = chunks == 1;
        let kernel = Reduce {
            kind: Kind {
                map: self.map,
                combine: self.combine,
                finish: if is_last { self.finish } else { Finish::Nothing },
                a_is_bool: self.a.elem == Elem::Bool,
                b_is_bool: self.b.elem == Elem::Bool,
                is_compensated: way == Way::Each
                    && length > 8
                    && self.combine == Combine::Sum
                    && self.state.is_float(),
            },
            way,
            types: [
                self.a.elem,
                self.b.elem,
                self.state,
                if is_last { self.out.elem } else { self.state },
            ],
            kept_rank: self.kept.rank() as u8,
            reduced_rank: self.reduced.rank() as u8,
        };
        // The chunks of one output are next to each other in temporary memory.
        let mut next = self.kept.clone();
        next.push_dense();
        let dense = next.walks.pop().expect("it was just added");
        let scaled: Numbers = dense.strides.iter().map(|stride| stride * chunks).collect();
        let (out, start, out_strides) = if is_last {
            (self.out.memory, self.kept.walks[2].start, &self.kept.walks[2].strides)
        } else {
            (&temporaries[0], 0, &scaled)
        };

        let groups = match way {
            Way::Each => (count as u32).div_ceil(UNITS),
            Way::Group => (count * chunks) as u32,
            Way::Rows | Way::Columns => (count as u32).div_ceil(LINES) * chunks as u32,
        };
        let mut command = Command::new(&kernel, [groups, 1, 1])
            .read(self.a.memory, self.reduced.walks[0].start, u32::MAX)
            .read(self.b.memory, self.reduced.walks[1].start, u32::MAX)
            .write(out, start, u32::MAX);
        command = match way {
            Way::Each => command.u32(count as u32).u32(length as u32),
            Way::Group => command.u32(chunks as u32).u32(length as u32).u32(1),
            Way::Rows | Way::Columns => {
                command.u32(chunks as u32).u32(length as u32).u32(count as u32)
            }
        };
        command = command
            .dims(&self.kept.sizes)
            .dims(&self.kept.walks[0].strides)
            .dims(&self.kept.walks[1].strides)
            .dims(out_strides)
            .dims(&self.reduced.sizes)
            .dims(&self.reduced.walks[0].strides)
            .dims(&self.reduced.walks[1].strides);
        command = if self.state == Elem::F64 {
            command.f64(self.identity().to()?).f64(self.divisor).f64(self.power)
        } else {
            let command = match (self.state.is_float(), self.identity()) {
                (true, identity) => command.f32(identity.to::<f64>()? as f32),
                (false, identity) => command.i64(identity.to()?),
            };
            command.f32(self.divisor as f32).f32(self.power as f32)
        };
        queue.push(command)?;
        if is_last {
            return Ok(());
        }

        // The rest is the same without the first step.
        let from = Operand { memory: &temporaries[0], elem: self.state };
        let walk = |stride: i64| Walk { start: 0, strides: Numbers::from_elem(stride, 1) };
        let mut kept = self.kept;
        for arg in 0..2 {
            kept.walks[arg] = Walk { start: 0, strides: scaled.clone() };
        }
        let reduced = Dims {
            sizes: Numbers::from_elem(chunks, 1),
            walks: [walk(1), walk(1), walk(0)].into_iter().collect(),
        };
        let rest = Reduction { map: Map::Identity, a: from, b: from, reduced, kept, ..self };
        rest.push(queue, &temporaries[1..])
    }
}

/// Runs a reduction of the input of an iterator.
fn reduce(
    iter: &TensorIterator,
    steps: (Map, Combine, Finish),
    change: impl Fn(&mut Reduction),
) -> Result<()> {
    let (map, combine, finish) = steps;
    if iter.dtype(1).is_complex_type()
        && iter.dtype(0).is_complex_type()
        && map == Map::Identity
        && combine == Combine::Sum
    {
        let input = Elem::stored(iter.dtype(1).to_real_value_type(), "sum")?;
        let output = Elem::stored(iter.dtype(0).to_real_value_type(), "sum")?;
        let locked = iter.lock()?;
        let memory = |arg| locked.guard().data_ptr(iter.meta(arg).storage()?);
        let a = Operand { memory: memory(1)?, elem: input };
        let out = Operand { memory: memory(0)?, elem: output };
        for part in 0..2 {
            let mut dims = Dims::from_nest(&locked);
            for (walk, elem) in dims.walks.iter_mut().zip([output, input]) {
                walk.start += part * elem.nbytes();
                for stride in &mut walk.strides {
                    *stride *= 2;
                }
            }
            dims.walks.insert(0, dims.walks[1].clone());
            dims.walks.swap(1, 2);
            let mut reduction = Reduction::new([a, a, out], dims, map, combine, finish);
            change(&mut reduction);
            reduction.run(iter.common_device())?;
        }
        return Ok(());
    }
    let input = Elem::reduction(iter.common_device(), iter.dtype(1), combine.name())?;
    let out = Elem::reduction(iter.common_device(), iter.dtype(0), combine.name())?;
    let locked = iter.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(iter.meta(arg).storage()?);
    let a = Operand { memory: memory(1)?, elem: input };
    let out = Operand { memory: memory(0)?, elem: out };
    let mut dims = Dims::from_nest(&locked);
    let input = dims.walks[1].clone();
    dims.walks.insert(0, input);
    dims.walks.swap(1, 2);
    let mut reduction = Reduction::new([a, a, out], dims, map, combine, finish);
    change(&mut reduction);
    reduction.run(iter.common_device())
}

pub(crate) fn sum_kernel(iter: &TensorIterator) -> Result<()> {
    reduce(iter, (Map::Identity, Combine::Sum, Finish::Nothing), |_| {})
}

pub(crate) fn mean_out(
    self_: &Tensor,
    dim: Option<&[i64]>,
    keepdim: bool,
    out: &Tensor,
) -> Result<()> {
    if out.device().is_cuda() && !out.is_floating_point() && !out.is_complex() {
        return reduce_ops::mean_out_with(self_, dim, keepdim, out, |iter| {
            // Reduction iterators permit overlapping operands. Check the original
            // tensors before writing, even if conversion made a temporary input.
            torch2rust_aten::memory_overlap::assert_no_internal_overlap(&out.meta())?;
            torch2rust_aten::memory_overlap::assert_no_partial_overlap(&out.meta(), &self_.meta())?;
            torch_check_not_implemented!(
                out.dtype() != torch2rust_c10::ScalarType::Bool,
                "mean_cuda not implemented for Bool"
            );
            // ReduceMomentKernel.cu computes output_count / input_count in
            // the output type. Only a one-element row has a nonzero factor.
            if self_.numel() == out.numel() {
                sum_kernel(iter)
            } else {
                ops::zero_::call(out).map(drop)
            }
        });
    }
    torch_check!(
        out.is_floating_point() || out.is_complex(),
        "result type Float can't be cast to the desired output type {}",
        out.dtype()
    );
    reduce_ops::mean_out_with(self_, dim, keepdim, out, |iter| mean_kernel(iter))
}

fn mean_kernel(iter: &TensorIterator) -> Result<()> {
    torch_check_not_implemented!(
        !(iter.device(0).is_cuda() && iter.dtype(0) == torch2rust_c10::ScalarType::ComplexHalf),
        "mean is not implemented for complex32 on {}",
        iter.device(0)
    );
    reduce(iter, (Map::Identity, Combine::Sum, Finish::Mean), |reduction| {
        reduction.divisor = reduction.reduced.numel() as f64;
    })
}

/// `amax` and `amin`. For `bool`, these are `any` and `all`.
pub(crate) fn extremum_kernel(iter: &TensorIterator, is_max: bool) -> Result<()> {
    let combine = if is_max { Combine::Max } else { Combine::Min };
    reduce(iter, (Map::Identity, combine, Finish::Nothing), |_| {})
}

pub(crate) fn norm_kernel(iter: &TensorIterator, order: f64) -> Result<()> {
    torch_check_not_implemented!(
        iter.dtype(0).is_floating_type(),
        "\"norm\" not implemented for '{}' on the GPU",
        iter.dtype(0)
    );
    let steps = match order {
        0.0 => (Map::IsNonzero, Combine::Sum, Finish::Nothing),
        1.0 => (Map::Abs, Combine::Sum, Finish::Nothing),
        2.0 => (Map::Square, Combine::Sum, Finish::RootMean),
        f64::INFINITY => (Map::Abs, Combine::Max, Finish::Nothing),
        f64::NEG_INFINITY => (Map::Abs, Combine::Min, Finish::Nothing),
        _ => (Map::AbsPower, Combine::Sum, Finish::Root),
    };
    reduce(iter, steps, |reduction| reduction.power = order)
}

/// The variance, or its square root: the mean first, and then the squared distances from it.
pub(crate) fn variance_kernel(iter: &TensorIterator, correction: f64, is_std: bool) -> Result<()> {
    let elem = Elem::real(iter.common_dtype(), "std")?;
    let device = iter.common_device();
    let locked = iter.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(iter.meta(arg).storage()?);
    let input = Operand { memory: memory(1)?, elem };
    let out = Operand { memory: memory(0)?, elem };
    let dims = Dims::from_nest(&locked);
    let [out_walk, input_walk] = [0, 1].map(|arg| dims.walks[arg].clone());

    let is_reduced = |dim: usize| out_walk.strides[dim] == 0;
    let count: i64 =
        (0..dims.rank()).filter(|dim| !is_reduced(*dim)).map(|dim| dims.sizes[dim]).product();
    let elem = elem.opmath();
    let mean = crate::allocator_for(device)?.allocate(count as usize * elem.nbytes())?;
    let mean = Operand { memory: &mean, elem };
    let mut step = 1;
    let strides = (0..dims.rank()).map(|dim| {
        let stride = if is_reduced(dim) { 0 } else { step };
        step *= if is_reduced(dim) { 1 } else { dims.sizes[dim] };
        stride
    });
    let mean_walk = Walk { start: 0, strides: strides.collect() };

    let with = |walks: [&Walk; 3]| Dims {
        sizes: dims.sizes.clone(),
        walks: walks.into_iter().cloned().collect(),
    };
    let mut first = Reduction::new(
        [input, input, mean],
        with([&input_walk, &input_walk, &mean_walk]),
        Map::Identity,
        Combine::Sum,
        Finish::Mean,
    );
    let length = first.reduced.numel() as f64;
    first.divisor = length;
    first.run(device)?;
    let mut second = Reduction::new(
        [input, mean, out],
        with([&input_walk, &mean_walk, &out_walk]),
        Map::SquaredDifference,
        Combine::Sum,
        if is_std { Finish::RootMean } else { Finish::Mean },
    );
    // Without a degree of freedom the result is infinite, or NaN if all elements are equal.
    second.divisor = (length - correction).max(0.0);
    second.run(device)
}

/// Reduces two vectors to one element.
fn reduce_pair(
    name: &str,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
    map: Map,
    combine: Combine,
) -> Result<()> {
    let operands =
        KernelOperands::new([(a, Access::Read), (b, Access::Read), (out, Access::Write)]);
    let locked = operands.lock()?;
    let [a, b, out] = [0, 1, 2].map(|arg| operands.meta(arg));
    let operand = |meta: &TensorMeta| -> Result<Operand> {
        let memory = locked.guard().data_ptr(meta.storage()?)?;
        Ok(Operand { memory, elem: Elem::reduction(meta.device(), meta.dtype(), name)? })
    };
    let mut dims = Dims::select(&[a, b], a.sizes(), &[0]);
    let start = out.storage_offset() as usize * out.itemsize();
    dims.walks.push(Walk { start, strides: Numbers::from_elem(0, 1) });
    let state = Elem::reduction(a.device(), a.dtype(), name)?;
    let mut reduction = Reduction::new(
        [operand(a)?, operand(b)?, operand(out)?],
        dims,
        map,
        combine,
        Finish::Nothing,
    );
    reduction.state = state.opmath();
    reduction.run(a.device())
}

pub(crate) fn dot_kernel(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    if a.is_complex() {
        torch_check_not_implemented!(
            !(a.device().is_cuda() && a.dtype() == torch2rust_c10::ScalarType::ComplexHalf),
            "dot is not implemented for complex32 on {}",
            a.device()
        );
        let product = ops::mul::call(a, b)?;
        ops::sum_intlist_out::call(&product, None, false, None, out)?;
        return Ok(());
    }
    super::elem::Dispatch::Product("dot").check(a.device(), a.dtype())?;
    if a.numel() == 0 {
        ops::zero_::call(out)?;
        return Ok(());
    }
    reduce_pair("dot", a, b, out, Map::Product, Combine::Sum)
}

/// `max` and `min` over all elements of a contiguous tensor.
pub(crate) fn extremum_all_kernel(input: &Tensor, out: &Tensor, is_max: bool) -> Result<()> {
    let flat = ops::view::call(input, &[-1])?;
    let combine = if is_max { Combine::Max } else { Combine::Min };
    reduce_pair(combine.name(), &flat, &flat, out, Map::Identity, combine)
}

/// Whether two tensors have equal elements everywhere. Waits for the answer.
pub(crate) fn equal_kernel(iter: &TensorIterator) -> Result<bool> {
    let elems = [0, 1].map(|arg| Elem::stored(iter.dtype(arg), "equal"));
    let [a, b] = elems;
    let (a, b) = (a?, b?);
    let device = iter.common_device();
    let result = crate::allocator_for(device)?.allocate(1)?;
    {
        let locked = iter.lock()?;
        let memory = |arg: usize| locked.guard().data_ptr(iter.meta(arg).storage()?);
        let mut dims = Dims::from_nest(&locked);
        let strides = Numbers::from_elem(0, dims.rank());
        dims.walks.push(Walk { start: 0, strides });
        let operands = [
            Operand { memory: memory(0)?, elem: a },
            Operand { memory: memory(1)?, elem: b },
            Operand { memory: &result, elem: Elem::Bool },
        ];
        let mut reduction =
            Reduction::new(operands, dims, Map::IsDifferent, Combine::Max, Finish::Nothing);
        reduction.state = Elem::stored(iter.common_dtype(), "equal")?.opmath();
        reduction.run(device)?;
    }
    let mut is_different = [0];
    queue(device)?.read(&result, 0, &mut is_different)?;
    Ok(is_different[0] == 0)
}

pub(crate) fn prod_kernel(iter: &mut TensorIterator) -> Result<()> {
    if !iter.dtype(1).is_complex_type() {
        Elem::computed(iter.dtype(1), "prod")?;
        return reduce(iter, (Map::Identity, Combine::Product, Finish::Nothing), |_| {});
    }
    // A complex product couples the two components. Combine pairs with
    // the complex multiplication kernel, keeping an unpaired tail.
    use torch2rust_c10::ScalarType;
    let input = iter.input(0);
    let out = iter.output(0);
    let mut x = if input.dtype() == ScalarType::ComplexHalf {
        ops::to_dtype::call(input, ScalarType::ComplexFloat, false, false, None)?
    } else {
        input.shallow_clone()
    };
    for (dim, &length) in out.sizes().iter().enumerate() {
        if length != 1 {
            continue;
        }
        let dim = dim as i64;
        let mut n = x.try_size(dim)?;
        while n > 1 {
            let a = ops::slice::call(&x, dim, Some(0), Some(n - 1), 2)?;
            let b = ops::slice::call(&x, dim, Some(1), Some(n), 2)?;
            let pairs = ops::mul::call(&a, &b)?;
            x = if n % 2 == 0 {
                pairs
            } else {
                ops::cat::call(&[pairs, ops::narrow::call(&x, dim, n - 1, 1)?], dim)?
            };
            n = (n + 1) / 2;
        }
    }
    ops::copy_::call(out, &x, false)?;
    Ok(())
}

/// Inclusive tree scan. Pair neighbours in parallel and scan the pairs. That
/// supplies every odd prefix. Each remaining prefix extends one of these by
/// one element. The two sweeps do linear work in logarithmically many launches.
pub(crate) fn scan(input: &Tensor, dim: i64, out: &Tensor, product: bool) -> Result<()> {
    use torch2rust_c10::ScalarType;
    let dtype = input.dtype();
    let name = if product { "cumprod" } else { "cumsum" };
    torch_check_not_implemented!(
        !matches!(dtype, ScalarType::Bool | ScalarType::ComplexHalf)
            && !dtype.is_barebones_unsigned_type(),
        "{name} not implemented for {dtype} on {}",
        input.device()
    );
    let input = if dtype.is_reduced_floating_type() {
        ops::to_dtype::call(input, ScalarType::Float, false, false, None)?
    } else {
        input.shallow_clone()
    };
    let result = scan_pairs(&input, dim, product)?;
    ops::copy_::call(out, &result, false)?;
    Ok(())
}

fn scan_pairs(input: &Tensor, dim: i64, product: bool) -> Result<Tensor> {
    let n = input.try_size(dim)?;
    if n <= 1 {
        return Ok(input.shallow_clone());
    }
    let combine = |a: &Tensor, b: &Tensor| {
        if product { ops::mul::call(a, b) } else { ops::add::call(a, b, Scalar::Long(1)) }
    };
    let every_other = |x: &Tensor, start, end| ops::slice::call(x, dim, Some(start), Some(end), 2);
    let pairs = combine(&every_other(input, 0, n - 1)?, &every_other(input, 1, n)?)?;
    let odd = scan_pairs(&pairs, dim, product)?;
    let result = ops::empty_like::call(input, None, None, None, None, None)?;
    ops::copy_::call(
        &ops::narrow::call(&result, dim, 0, 1)?,
        &ops::narrow::call(input, dim, 0, 1)?,
        false,
    )?;
    ops::copy_::call(&every_other(&result, 1, n)?, &odd, false)?;
    if n > 2 {
        let before = ops::narrow::call(&odd, dim, 0, (n - 1) / 2)?;
        let even = combine(&before, &every_other(input, 2, n)?)?;
        ops::copy_::call(&every_other(&result, 2, n)?, &even, false)?;
    }
    Ok(result)
}
