// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/Loops.h (missing: cpu_kernel_multiple_outputs)
//   merged  aten/src/ATen/native/cpu/IsContiguous.h

//! The loops of elementwise kernels.
//!
//! There are two kinds of functions to run on the elements:
//!
//! - One on vectors of `f32` or `f64` ([`VecOp`], defined with [`crate::vec_op`] and run by
//!   [`cpu_kernel_vec`]). It is compiled for each kind of vector instructions.
//! - One on single elements of any types ([`unary_kernel`] to [`ternary_kernel`]). Its loops are so
//!   simple that the compiler makes vectors of them. That suits integers, comparisons and
//!   conversions.
//!
//! The original has a loop for contiguous operands, further ones in which an operand is a single
//! number, and a slow one for everything else. Here there is only the first. An operand with gaps
//! passes through a small buffer, and a single number is repeated in one. So every element goes
//! through the same instructions, whatever the layout and the number of threads, and the result does
//! not depend on them.

use super::transpose::transpose_2d;
use super::vec::functional::{from_fn, inlined};
use super::vec::{Isa, Kernel, MAX_SIZE, Real, Vectorized, with_isa};
use crate::engine::parallel::available_threads;
use crate::engine::parallel_for_balanced;
use std::mem::MaybeUninit;
use torch2rust_aten::{KernelOperands, LoopNest, TensorIterator};
use torch2rust_c10::{Element, Result, TensorMeta, bf16, f16};

/// How many elements are worth a thread. The original has one number, 32768, because opening a
/// parallel region takes it 30 µs. Here that takes less than 1 µs. On an M4 Pro, two threads were
/// faster than one at twice each of these sizes, by a quarter or more.
pub mod grain {
    /// Arithmetic, comparison, conversion and copying.
    pub const SIMPLE: usize = 16384;
    /// Divisions and square roots.
    pub const DIVISION: usize = 8192;
    /// Elementary functions.
    pub const FUNCTION: usize = 2048;
    /// Powers with any exponent, which take six times as long.
    pub const POWER: usize = 512;
    /// Elements whose places come from an index.
    pub const INDEX: usize = 4096;
}

/// The body of a kernel for two loops, with the arguments of [`LoopNest::serial_for_each`].
pub type Loop2d<'a> = dyn Fn(&[*mut u8], &[i64], i64, i64) + Sync + 'a;

/// Each stride must start a new block beyond the span of all faster dimensions.
/// A layout that fails this sufficient test may still be valid. Run it on one thread.
/// Reduction axes have one result shared by the whole axis, handled by its owning worker.
fn separate(sizes: &[i64], strides: &[i64], width: i64, reduction: bool) -> bool {
    if let [size] = sizes {
        return *size <= 1 || strides[0].abs() >= width || (reduction && strides[0] == 0);
    }
    let mut span = width;
    let mut previous = 0;
    let mut remaining =
        sizes.iter().zip(strides).filter(|(n, s)| **n > 1 && (!reduction || **s != 0)).count();
    while remaining > 0 {
        let next = sizes
            .iter()
            .zip(strides)
            .filter(|(n, s)| **n > 1 && s.abs() > previous)
            .min_by_key(|(_, s)| s.abs());
        let Some((&size, &stride)) = next else { return false };
        previous = stride.abs();
        if previous < span {
            return false;
        }
        span += (size - 1) * previous;
        remaining -= 1;
    }
    true
}

pub fn separate_elements(out: &TensorMeta) -> bool {
    out.is_non_overlapping_and_dense() || separate(out.sizes(), out.strides(), 1, false)
}

/// Outputs are the first operands in a line kernel. Each line must own all its writes.
pub fn independent(operands: &KernelOperands, outputs: usize) -> bool {
    (0..outputs).all(|i| {
        let out = operands.meta(i);
        separate_elements(out)
            && (i + 1..operands.len()).all(|j| !may_overlap(out, operands.meta(j)))
    })
}

pub fn independent_results(nest: &LoopNest) -> bool {
    !is_entangled(nest)
        && (0..nest.noutputs())
            .all(|i| separate(nest.shape(), nest.strides(i), nest.element_size(i), true))
}

/// Whether an output may share places with another operand in any other way than being the same. The
/// checks of the iterator let such operands pass if one of them has gaps, as in the original. Then only
/// one thread may work, because another one could read a place while it is written.
fn is_entangled(nest: &LoopNest) -> bool {
    let range = |arg: usize| {
        let start = nest.data_ptr(arg).get().addr() as i64;
        let steps = nest.shape().iter().zip(nest.strides(arg));
        let extents = steps.map(|(size, stride)| (size - 1) * stride);
        let (low, high) =
            extents.fold((0, 0), |(low, high), extent| (low + extent.min(0), high + extent.max(0)));
        (start + low, start + high + nest.element_size(arg))
    };
    let is_same = |a: usize, b: usize| {
        nest.data_ptr(a) == nest.data_ptr(b)
            && nest.strides(a) == nest.strides(b)
            && nest.element_size(a) == nest.element_size(b)
    };
    (0..nest.noutputs()).any(|out| {
        let own = range(out);
        (0..nest.ntensors()).filter(|other| *other != out).any(|other| {
            let other_range = range(other);
            own.0 < other_range.1 && other_range.0 < own.1 && !is_same(out, other)
        })
    })
}

/// `is_entangled` for two operands of a kernel without an iterator.
pub fn may_overlap(a: &TensorMeta, b: &TensorMeta) -> bool {
    let range = |meta: &TensorMeta| {
        let steps = meta.sizes().iter().zip(meta.strides());
        let extent: i64 = steps.map(|(size, stride)| (size - 1) * stride).sum();
        let size = meta.itemsize() as i64;
        (meta.storage_offset() * size, (meta.storage_offset() + extent + 1) * size)
    };
    let is_alias = match (a.storage(), b.storage()) {
        (Ok(a), Ok(b)) => a.is_alias_of(b),
        _ => false,
    };
    let (own, other) = (range(a), range(b));
    is_alias && own.0 < other.1 && other.0 < own.1
}

/// Runs the loops of a kernel, on several threads if there are more than `grain_size` elements.
pub fn for_each(nest: &LoopNest, grain_size: usize, body: &Loop2d) {
    for_each_in_steps(nest, grain_size, |_| 1, body);
}

/// [`for_each`] for a body that reads several elements before it writes the first. If an output is
/// [entangled](is_entangled) with an input, the result depends on how many these are. `step` says how
/// many the original reads for an inner loop with these strides.
fn for_each_in_steps(
    nest: &LoopNest,
    grain_size: usize,
    step: impl Fn(&[i64]) -> i64,
    body: &Loop2d,
) {
    let numel = nest.numel();
    if is_entangled(nest) {
        let mut places: Vec<*mut u8> = Vec::new();
        return nest.serial_for_each(0..numel, |ptrs, strides, size0, size1| {
            let step = step(&strides[..ptrs.len()]);
            for j in 0..size1 {
                let mut i = 0;
                while i < size0 {
                    let count = if i + step <= size0 { step } else { 1 };
                    let place = |(arg, ptr): (usize, &*mut u8)| {
                        let offset = i * strides[arg] + j * strides[ptrs.len() + arg];
                        ptr.wrapping_offset(offset as isize)
                    };
                    places.clear();
                    places.extend(ptrs.iter().enumerate().map(place));
                    body(&places, strides, count, 1);
                    i += count;
                }
            }
        });
    }
    if numel as usize <= grain_size
        || available_threads() == 1
        || (0..nest.noutputs())
            .any(|i| !separate(nest.shape(), nest.strides(i), nest.element_size(i), false))
    {
        return nest.serial_for_each(0..numel, body);
    }
    parallel_for_balanced(0..numel as usize, grain_size, |range| {
        nest.serial_for_each(range.start as i64..range.end as i64, body);
    });
}

/// A function of `N` vectors. Define it with [`crate::vec_op`].
pub trait VecOp<T: Real, const N: usize>: Copy + Send + Sync {
    /// Whether the function has so many instructions that the processor finds enough to do at the same
    /// time in one vector.
    const IS_LONG: bool = false;

    /// Override when the original rounds intermediate results outside its vector loop.
    fn reduced_tail(
        self,
        _inputs: &[[T; 128]; N],
        _out: &mut [T],
        _bfloat: bool,
        _contiguous: bool,
    ) {
    }

    /// Mark it `#[inline(always)]`.
    fn call<V: Vectorized<Element = T>>(self, x: [V; N]) -> V;
}

/// Defines functions of vectors for [`cpu_kernel_vec`]. `V` is the type of the vectors, and `long`
/// marks what calls an elementary function ([`VecOp::IS_LONG`]).
///
/// ```
/// use torch2rust_cpu::native::cpu::vec::Vectorized;
///
/// torch2rust_cpu::vec_op! {
///     /// `|a - b|`
///     Distance: |[a, b]| (a - b).abs();
///     /// `factor * x`
///     Scale { factor }: |self, [x]| V::splat(self.factor) * x;
///     Exp: long |[x]| x.exp();
/// }
/// let _scale = Scale { factor: 2f32 };
/// ```
#[macro_export]
macro_rules! vec_op {
    () => {};
    (
        $(#[$doc:meta])*
        $name:ident: $($long:ident)? |[$($x:ident),*]| $body:expr;
        $($rest:tt)*
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(crate) struct $name;

        impl<T: $crate::native::cpu::vec::Real>
            $crate::native::cpu::loops::VecOp<T, { [$(stringify!($x)),*].len() }> for $name
        {
            const IS_LONG: bool = <[&str]>::len(&[$(stringify!($long))?]) > 0;

            #[inline(always)]
            fn call<V: $crate::native::cpu::vec::Vectorized<Element = T>>(
                self,
                [$($x),*]: [V; { [$(stringify!($x)),*].len() }],
            ) -> V {
                $body
            }
        }

        $crate::vec_op! { $($rest)* }
    };
    (
        $(#[$doc:meta])*
        $name:ident { $($field:ident),* }: $($long:ident)? |$self:ident, [$($x:ident),*]| $body:expr;
        $($rest:tt)*
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(crate) struct $name<T> {
            $(pub(crate) $field: T),*
        }

        impl<T: $crate::native::cpu::vec::Real>
            $crate::native::cpu::loops::VecOp<T, { [$(stringify!($x)),*].len() }> for $name<T>
        {
            const IS_LONG: bool = <[&str]>::len(&[$(stringify!($long))?]) > 0;

            #[inline(always)]
            fn call<V: $crate::native::cpu::vec::Vectorized<Element = T>>(
                $self,
                [$($x),*]: [V; { [$(stringify!($x)),*].len() }],
            ) -> V {
                $body
            }
        }

        $crate::vec_op! { $($rest)* }
    };
}

/// Vectors that the loop computes before it stores them. That many additions can be under way in the
/// units of a processor at least.
const UNROLL: usize = 4;

/// Elements that pass through a buffer at a time.
const CHUNK: usize = 128;

/// The length of a repeated number, for the loop that reads the most of it at once: four vectors with
/// eight lanes, or one with [`MAX_SIZE`].
const REPEATED: usize = 32;

type Buffer<T, const LEN: usize> = [MaybeUninit<T>; LEN];

const fn buffer<T, const LEN: usize>() -> Buffer<T, LEN> {
    [const { MaybeUninit::uninit() }; LEN]
}

/// Copies elements that are `stride` bytes apart to neighbouring places.
///
/// # Safety
/// The elements can be read, and `to` has room for them.
unsafe fn gather<T: Copy>(from: *const T, stride: i64, len: usize, to: *mut T) {
    for i in 0..len {
        // SAFETY: the caller vouches for both places.
        unsafe { *to.add(i) = *from.byte_offset(i as isize * stride as isize) };
    }
}

/// The opposite of [`gather`].
///
/// # Safety
/// The elements can be read, and nobody else uses the places that are written.
unsafe fn scatter<T: Copy>(from: *const T, len: usize, to: *mut T, stride: i64) {
    for i in 0..len {
        // SAFETY: the caller vouches for both places.
        unsafe { *to.byte_offset(i as isize * stride as isize) = *from.add(i) };
    }
}

/// Runs a function on contiguous operands. The place of an input moves on by `steps` elements for
/// each result: by 1, or by 0 for a number that is repeated [`REPEATED`] times.
///
/// # Safety
/// All `len` elements of the inputs can be read, and nobody else uses those of `out`. An input either
/// is `out` or does not overlap it.
#[inline(always)]
unsafe fn vectorized_loop<T: Real, const N: usize, I: Isa>(
    op: impl VecOp<T, N>,
    mut out: *mut T,
    mut from: [*const T; N],
    steps: [usize; N],
    len: usize,
) {
    /// Whether the function is long, as a constant that the compiler knows.
    #[inline(always)]
    const fn is_long<T: Real, const N: usize, Op: VecOp<T, N>>(_: &Op) -> bool {
        Op::IS_LONG
    }
    let size = T::Vec::<I>::SIZE;
    const { assert!(UNROLL * T::Vec::<I>::SIZE <= REPEATED && MAX_SIZE <= REPEATED) };
    let mut left = len;
    // SAFETY: the loops stay below `len`, for which the caller vouches. A repeated number is at
    // least as long as what is read of it at once.
    unsafe {
        if is_long(&op) {
            let size = T::LongVec::<I>::SIZE;
            while left >= size {
                let x = from_fn(inlined!(|arg| T::LongVec::<I>::loadu(from[arg])));
                op.call(x).storeu(out);
                out = out.add(size);
                from = from_fn(|arg| from[arg].add(steps[arg] * size));
                left -= size;
            }
        } else if left >= UNROLL * size {
            // A number as the last input stays in a register.
            let is_last_repeated = steps == from_fn(|arg| usize::from(arg + 1 < N));
            let number = T::Vec::<I>::splat(if is_last_repeated { *from[N - 1] } else { T::ZERO });
            while left >= UNROLL * size {
                let results: [T::Vec<I>; UNROLL] = if is_last_repeated {
                    from_fn(inlined!(|i| {
                        op.call(from_fn(inlined!(|arg| {
                            if arg + 1 == N {
                                number
                            } else {
                                T::Vec::<I>::loadu(from[arg].add(i * size))
                            }
                        })))
                    }))
                } else {
                    from_fn(inlined!(|i| {
                        op.call(from_fn(inlined!(|arg| T::Vec::<I>::loadu(
                            from[arg].add(i * size)
                        ))))
                    }))
                };
                for (i, result) in results.iter().enumerate() {
                    result.storeu(out.add(i * size));
                }
                out = out.add(UNROLL * size);
                from = from_fn(|arg| from[arg].add(steps[arg] * UNROLL * size));
                left -= UNROLL * size;
            }
        }
        while left >= size {
            let x = from_fn(inlined!(|arg| T::Vec::<I>::loadu(from[arg])));
            op.call(x).storeu(out);
            out = out.add(size);
            from = from_fn(|arg| from[arg].add(steps[arg] * size));
            left -= size;
        }
        if left > 0 {
            let x = from_fn(inlined!(|arg| T::Vec::<I>::loadu_first(from[arg], left)));
            op.call(x).storeu_first(out, left);
        }
    }
}

/// Runs a function on operands with any strides, which are in bytes.
///
/// # Safety
/// All `len` elements of the inputs can be read, and nobody else uses those of `out`. An input either
/// has the same places as `out` or none of them.
#[inline(always)]
unsafe fn vectorized_row<T: Real, const N: usize, I: Isa>(
    op: impl VecOp<T, N>,
    out: *mut T,
    out_stride: i64,
    from: [*const T; N],
    strides: [i64; N],
    len: usize,
) {
    let size = size_of::<T>() as i64;
    let mut repeated: [Buffer<T, REPEATED>; N] = [const { buffer() }; N];
    let steps = strides.map(|stride| usize::from(stride != 0));
    let mut places = from;
    for arg in 0..N {
        if strides[arg] == 0 && len > 1 {
            let count = len.min(REPEATED);
            // SAFETY: the input is one number, which can be read.
            repeated[arg][..count].fill(MaybeUninit::new(unsafe { *from[arg] }));
            places[arg] = repeated[arg].as_ptr().cast();
        }
    }
    let has_no_gaps = strides.iter().all(|stride| *stride == size || *stride == 0);
    if (has_no_gaps && out_stride == size) || len == 1 {
        // SAFETY: passed on.
        return unsafe { vectorized_loop::<T, N, I>(op, out, places, steps, len) };
    }
    let mut buffers: [Buffer<T, CHUNK>; N] = [const { buffer() }; N];
    let mut results: Buffer<T, CHUNK> = buffer();
    for start in (0..len).step_by(CHUNK) {
        let len = CHUNK.min(len - start);
        let offset = |stride: i64| start as isize * stride as isize;
        // SAFETY: the chunk is a part of the operands, and the buffers have room for it.
        unsafe {
            for arg in 0..N {
                if strides[arg] == 0 {
                    continue;
                }
                let place = from[arg].byte_offset(offset(strides[arg]));
                places[arg] = place;
                if strides[arg] != size {
                    let to = buffers[arg].as_mut_ptr().cast();
                    gather(place, strides[arg], len, to);
                    places[arg] = to;
                }
            }
            let place = out.byte_offset(offset(out_stride));
            let to = if out_stride == size { place } else { results.as_mut_ptr().cast() };
            vectorized_loop::<T, N, I>(op, to, places, steps, len);
            if out_stride != size {
                scatter(to, len, place, out_stride);
            }
        }
    }
}

struct VectorizedLoop2d<'a, T, Op, const N: usize> {
    op: Op,
    ptrs: &'a [*mut u8],
    strides: &'a [i64],
    size0: i64,
    size1: i64,
    element: std::marker::PhantomData<T>,
}

impl<T: Real, Op: VecOp<T, N>, const N: usize> Kernel for VectorizedLoop2d<'_, T, Op, N> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let (inner, outer) = self.strides.split_at(N + 1);
        let size = size_of::<T>() as i64;
        let is_turned = |arg: usize| ![0, size].contains(&inner[arg]) && outer[arg] == size;
        if inner[0] == size && self.size1 > 1 && (1..=N).any(is_turned) {
            return self.run_turned::<I>(from_fn(|arg| is_turned(arg + 1)));
        }
        for j in 0..self.size1 {
            let place = |arg: usize| self.ptrs[arg].wrapping_offset((j * outer[arg]) as isize);
            // SAFETY: `cpu_kernel_vec` holds the locks of the operands, whose elements are of this
            // type, and the iterator has checked how they overlap.
            unsafe {
                vectorized_row::<T, N, I>(
                    self.op,
                    place(0).cast(),
                    inner[0],
                    from_fn(|arg| place(arg + 1).cast_const().cast()),
                    from_fn(|arg| inner[arg + 1]),
                    self.size0 as usize,
                );
            }
        }
    }
}

impl<T: Real, Op: VecOp<T, N>, const N: usize> VectorizedLoop2d<'_, T, Op, N> {
    /// For inputs like a transposed matrix, whose neighbours in the outer loop are neighbours in memory.
    /// They are turned around in blocks, so that a cache line is not loaded for each of its elements.
    #[inline(always)]
    fn run_turned<I: Isa>(self, is_turned: [bool; N]) {
        const ROWS: usize = 16;
        let (inner, outer) = self.strides.split_at(N + 1);
        let size = size_of::<T>();
        let mut buffers: [Buffer<T, { ROWS * CHUNK }>; N] = [const { buffer() }; N];
        let (num_rows, num_columns) = (self.size1 as usize, self.size0 as usize);
        for row in (0..num_rows).step_by(ROWS) {
            let rows = ROWS.min(num_rows - row);
            for column in (0..num_columns).step_by(CHUNK) {
                let columns = CHUNK.min(num_columns - column);
                let place = |arg: usize, row: usize| {
                    let offset = row as i64 * outer[arg] + column as i64 * inner[arg];
                    self.ptrs[arg].wrapping_offset(offset as isize).cast::<T>()
                };
                // SAFETY: as in `run`. The block is a part of the operands, and the buffers have room for
                // it.
                unsafe {
                    for arg in (0..N).filter(|arg| is_turned[*arg]) {
                        let from = place(arg + 1, row).cast_const();
                        let to = buffers[arg].as_mut_ptr().cast::<T>();
                        let step = inner[arg + 1] as isize;
                        transpose_2d(from, step, to, (CHUNK * size) as isize, rows, columns);
                    }
                    for j in 0..rows {
                        let from = from_fn(|arg| match is_turned[arg] {
                            true => buffers[arg].as_ptr().cast::<T>().add(j * CHUNK),
                            false => place(arg + 1, row + j).cast_const(),
                        });
                        let strides =
                            from_fn(
                                |arg| if is_turned[arg] { size as i64 } else { inner[arg + 1] },
                            );
                        let out = place(0, row + j);
                        vectorized_row::<T, N, I>(self.op, out, inner[0], from, strides, columns);
                    }
                }
            }
        }
    }
}

/// Runs an elementwise kernel whose operands all have the type `T`.
pub fn cpu_kernel_vec<T: Real, const N: usize>(
    iter: &TensorIterator,
    grain_size: usize,
    op: impl VecOp<T, N>,
) -> Result<()> {
    let locked = iter.lock()?;
    if iter.dtype(0).is_reduced_floating_type() {
        assert!((0..iter.ntensors()).all(|arg| iter.dtype(arg) == iter.dtype(0)));
        reduced_for_each::<T, N>(
            &locked,
            grain_size,
            op,
            iter.dtype(0) == torch2rust_c10::ScalarType::BFloat16,
        );
        return Ok(());
    }
    debug_assert!((0..iter.ntensors()).all(|arg| iter.dtype(arg) == T::SCALAR_TYPE));
    vectorized_for_each::<T, N>(&locked, grain_size, op);
    Ok(())
}

struct ReducedTile<'a, T, Op, const N: usize> {
    op: Op,
    inputs: &'a [[T; 128]; N],
    output: &'a mut [T; 128],
    len: usize,
}

impl<T: Real, Op: VecOp<T, N>, const N: usize> Kernel for ReducedTile<'_, T, Op, N> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self) {
        let from = from_fn(|i| self.inputs[i].as_ptr());
        // SAFETY: the disjoint tile arrays hold at least len elements.
        unsafe {
            vectorized_loop::<T, N, I>(self.op, self.output.as_mut_ptr(), from, [1; N], self.len)
        }
    }
}

/// Keep one tile per input in the arithmetic type. Read all inputs before
/// writing a tile so in-place operations work with the same code.
pub(super) fn reduced_for_each<T: Real, const N: usize>(
    nest: &LoopNest,
    grain_size: usize,
    op: impl VecOp<T, N>,
    bfloat: bool,
) {
    use super::vec::reduced::{narrow, widen};
    assert_eq!(T::SCALAR_TYPE, torch2rust_c10::ScalarType::Float);
    assert_eq!(nest.ntensors(), N + 1);
    for_each(nest, grain_size, &|ptrs, strides, width, height| {
        const BLOCK: usize = 128;
        let mut words = [0u16; BLOCK];
        let mut values = [0f32; BLOCK];
        let mut inputs = [[T::ZERO; BLOCK]; N];
        let mut output = [T::ZERO; BLOCK];
        for j in 0..height {
            let place = |arg: usize, i: usize| {
                let bytes = j * strides[N + 1 + arg] + i as i64 * strides[arg];
                ptrs[arg].wrapping_byte_offset(bytes as isize).cast::<u16>()
            };
            for start in (0..width as usize).step_by(BLOCK) {
                let n = BLOCK.min(width as usize - start);
                for (arg, input) in inputs.iter_mut().enumerate() {
                    for (i, word) in words[..n].iter_mut().enumerate() {
                        // SAFETY: the input is a locked 16-bit row, and start+i is in it.
                        *word = unsafe { place(arg + 1, start + i).read() };
                    }
                    widen(&words[..n], &mut values[..n], bfloat);
                    for i in 0..n {
                        input[i] = T::from_f64(values[i].into());
                    }
                }
                with_isa(ReducedTile { op, inputs: &inputs, output: &mut output, len: n });
                op.reduced_tail(
                    &inputs,
                    &mut output[..n],
                    bfloat,
                    strides[..=N].iter().all(|&s| s == 2 || s == 0),
                );
                for i in 0..n {
                    values[i] = output[i].to_f64() as f32;
                }
                narrow(&values[..n], &mut words[..n], bfloat);
                for (i, word) in words[..n].iter().enumerate() {
                    // SAFETY: the locked output has these elements, and overlapping rows run serially.
                    unsafe { place(0, start + i).write(*word) };
                }
            }
        }
    });
}

/// [`cpu_kernel_vec`] for loops whose memory is locked already.
///
/// The first operand is the output and the others are the `N` inputs. All have the type `T`.
pub fn vectorized_for_each<T: Real, const N: usize>(
    nest: &LoopNest,
    grain_size: usize,
    op: impl VecOp<T, N>,
) {
    assert_eq!(nest.ntensors(), N + 1);
    // The original reads two vectors of 128 bits at a time from contiguous operands, of which one may
    // be a single number, and otherwise single elements.
    let size = size_of::<T>() as i64;
    let step = |strides: &[i64]| {
        let is_simple = strides[0] == size
            && strides[1..].iter().all(|stride| *stride == size || *stride == 0)
            && strides[1..].iter().filter(|stride| **stride == 0).count() <= 1;
        if is_simple { 32 / size } else { 1 }
    };
    for_each_in_steps(nest, grain_size, step, &|ptrs, strides, size0, size1| {
        let element = std::marker::PhantomData;
        with_isa(VectorizedLoop2d::<T, _, N> { op, ptrs, strides, size0, size1, element });
    });
}

/// An element type in the way it is read from memory. A `bool` is read as a byte, because memory that
/// was never written can hold any.
pub trait Stored: Element {
    type Memory: Copy + Send + Sync + 'static;
    fn read(memory: Self::Memory) -> Self;
}

macro_rules! stored {
    ($($T:ty)*) => { $(
        impl Stored for $T {
            type Memory = $T;

            #[inline(always)]
            fn read(memory: $T) -> $T {
                memory
            }
        }
    )* };
}

stored!(u8 i8 i16 u16 u32 u64 i32 i64 f16 bf16 f32 f64
    torch2rust_c10::Complex<f16> torch2rust_c10::Complex<f32> torch2rust_c10::Complex<f64>);

impl Stored for bool {
    type Memory = u8;

    #[inline(always)]
    fn read(memory: u8) -> bool {
        memory != 0
    }
}

/// Select a word of the element size. A borrowed pair is aligned only for its components.
/// For example a complex64 view may start four bytes into an array of float32.
#[macro_export]
macro_rules! dispatch_by_size {
    ($size:expr, $T:ident => $body:expr) => {
        match $size {
            1 => {
                type $T = u8;
                $body
            }
            2 => {
                type $T = u16;
                $body
            }
            4 => {
                type $T = ::torch2rust_c10::Complex<::torch2rust_c10::f16>;
                $body
            }
            8 => {
                type $T = ::torch2rust_c10::Complex<f32>;
                $body
            }
            // Borrowed complex128 needs only eight-byte alignment.
            16 => {
                type $T = ::torch2rust_c10::Complex<f64>;
                $body
            }
            other => unreachable!("no element has {other} bytes"),
        }
    };
}

/// The first error that a thread of a kernel meets. The loops of the others may go on.
#[derive(Default)]
pub struct Failure(std::sync::OnceLock<torch2rust_c10::Error>);

impl Failure {
    #[cold]
    pub fn set(&self, error: torch2rust_c10::Error) {
        // Only the first one counts.
        let _ = self.0.set(error);
    }

    pub fn into_result(self) -> Result<()> {
        self.0.into_inner().map_or(Ok(()), Err)
    }
}

/// Where a row of one input is, for a loop over neighbours that do not overlap the output.
struct Row<T: Stored> {
    from: *const T::Memory,
    stride: i64,
    needs_buffer: bool,
    buffer: Buffer<T::Memory, CHUNK>,
}

impl<T: Stored> Row<T> {
    /// # Safety
    /// The `len` elements can be read while the row exists.
    #[inline(always)]
    unsafe fn new(from: *const u8, stride: i64, out: *const u8, len: usize) -> Row<T> {
        let is_contiguous = stride == size_of::<T>() as i64;
        let mut row = Row {
            from: from.cast(),
            stride,
            // Without the last condition, the compiler could not use vectors.
            needs_buffer: !is_contiguous || from == out,
            buffer: buffer(),
        };
        if stride == 0 {
            // SAFETY: the caller vouches for the number.
            row.buffer[..len.min(CHUNK)].fill(MaybeUninit::new(unsafe { *row.from }));
        }
        row
    }

    /// The elements from `start` on as neighbours. At most `CHUNK` of them, if `needs_buffer`.
    ///
    /// # Safety
    /// As for [`Row::new`].
    #[inline(always)]
    unsafe fn chunk(&mut self, start: usize, len: usize) -> *const T::Memory {
        // SAFETY: the elements belong to the row, and the buffer has room for a chunk.
        unsafe {
            let place = self.from.byte_offset(start as isize * self.stride as isize);
            if !self.needs_buffer {
                return place;
            }
            let to = self.buffer.as_mut_ptr().cast();
            if self.stride == size_of::<T>() as i64 {
                std::ptr::copy_nonoverlapping(place, to, len);
            } else if self.stride != 0 {
                gather(place, self.stride, len, to);
            }
            to
        }
    }
}

macro_rules! kernels {
    ($($kernel:ident, $for_each:ident, $Loop:ident($($X:ident $x:ident $arg:literal),*), $count:literal;)*) => { $(
        struct $Loop<'a, $($X,)* Out, F> {
            f: &'a F,
            ptrs: &'a [*mut u8],
            strides: &'a [i64],
            size0: i64,
            size1: i64,
            types: std::marker::PhantomData<($($X,)* Out)>,
        }

        impl<$($X: Stored,)* Out: Element, F: Fn($($X),*) -> Out> Kernel
            for $Loop<'_, $($X,)* Out, F>
        {
            type Output = ();

            #[inline(always)]
            fn run<I: Isa>(self) {
                let (inner, outer) = self.strides.split_at($count + 1);
                let len = self.size0 as usize;
                for j in 0..self.size1 {
                    let place =
                        |arg: usize| self.ptrs[arg].wrapping_offset((j * outer[arg]) as isize);
                    let out = place(0);
                    // SAFETY: the function below holds the locks of the operands, whose elements are
                    // of these types, and the iterator has checked how they overlap.
                    unsafe {
                        $(let mut $x = Row::<$X>::new(place($arg), inner[$arg], out, len);)*
                        let is_contiguous = inner[0] == size_of::<Out>() as i64;
                        let needs_chunks = !is_contiguous $(|| $x.needs_buffer)*;
                        let size = if needs_chunks { CHUNK } else { len };
                        let mut results: Buffer<Out, CHUNK> = buffer();
                        for start in (0..len).step_by(size.max(1)) {
                            let len = size.min(len - start);
                            $(let $x = $x.chunk(start, len);)*
                            let place = out.offset(start as isize * inner[0] as isize).cast::<Out>();
                            let to =
                                if is_contiguous { place } else { results.as_mut_ptr().cast() };
                            for i in 0..len {
                                to.add(i).write((self.f)($($X::read(*$x.add(i))),*));
                            }
                            if !is_contiguous {
                                scatter(to, len, place, inner[0]);
                            }
                        }
                    }
                }
            }
        }

        /// Runs an elementwise kernel. The arguments of the function have the types of the inputs,
        /// and its result has that of the output.
        pub fn $kernel<$($X: Stored,)* Out: Element>(
            iter: &TensorIterator,
            grain_size: usize,
            f: impl Fn($($X),*) -> Out + Sync,
        ) -> Result<()> {
            debug_assert_eq!(iter.dtype(0), Out::SCALAR_TYPE);
            $(debug_assert_eq!(iter.dtype($arg), $X::SCALAR_TYPE);)*
            let locked = iter.lock()?;
            $for_each(&locked, grain_size, f);
            Ok(())
        }

        /// The same for loops whose memory is locked already.
        pub fn $for_each<$($X: Stored,)* Out: Element>(
            nest: &LoopNest,
            grain_size: usize,
            f: impl Fn($($X),*) -> Out + Sync,
        ) {
            assert_eq!(nest.ntensors(), $count + 1);
            for_each(nest, grain_size, &|ptrs, strides, size0, size1| {
                let types = std::marker::PhantomData;
                with_isa($Loop { f: &f, ptrs, strides, size0, size1, types });
            });
        }
    )* };
}

kernels! {
    unary_kernel, unary_for_each, UnaryLoop(A a 1), 1;
    binary_kernel, binary_for_each, BinaryLoop(A a 1, B b 2), 2;
    ternary_kernel, ternary_for_each, TernaryLoop(A a 1, B b 2, C c 3), 3;
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    #[test]
    fn only_disjoint_output_blocks_can_run_in_parallel() {
        assert!(!separate(&[100_000], &[0], 4, false));
        assert!(!separate(&[257, 129], &[4, 4], 4, false));
        assert!(!separate(&[257, 129], &[8, 12], 4, false));
        assert!(separate(&[257, 129], &[-4, 1028], 4, false));
        assert!(separate(&[257, 129], &[0, 4], 4, true));
        assert!(!separate(&[257, 129, 3], &[0, 4, 4], 4, true));
    }
}
