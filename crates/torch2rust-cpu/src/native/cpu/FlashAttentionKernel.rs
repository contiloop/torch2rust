// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/FlashAttentionKernel.cpp (missing: packing for reduced matrix products)

//! Attention without the matrix of all scores.
//!
//! A thread computes a block of the scores at a time, for `QUERY_BLOCK` places of the query and
//! `KEY_BLOCK` of the key. Of each row it keeps the largest score and the sum of the exponentials so
//! far, relative to that score. When a later block has a larger one, the sum and the output are scaled.

use super::vec::functional::{inlined, map, map_reduce, reduce_all};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::parallel_for_balanced;
use crate::gemm::{self, MatMut, MatRef, Numeric};
use std::ops::Range;
use torch2rust_aten::native::transformers::attention::{
    AttentionBackwardInputs, AttentionGrads, AttentionInputs,
};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_opmath};
use torch2rust_c10::{Access, Result};

/// The most places of the query and of the key in a block of scores.
const QUERY_BLOCK: usize = 64;
const KEY_BLOCK: usize = 512;

/// A tensor with the dimensions batch, head, place and element, or without the last.
#[derive(Clone, Copy)]
struct View<T> {
    start: *mut T,
    strides: [isize; 4],
}

// SAFETY: an address by itself gives access to nothing.
unsafe impl<T> Send for View<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for View<T> {}

impl<T: Copy> View<T> {
    fn new(locked: &crate::native::cpu::opmath::MathOperands, arg: usize) -> View<T> {
        let mut strides = [1; 4];
        for (to, from) in strides.iter_mut().zip(locked.meta(arg).strides()) {
            *to = *from as isize;
        }
        View { start: locked.ptr(arg).get().cast(), strides }
    }

    /// The first element of a place.
    fn at(&self, batch: usize, head: usize, place: usize) -> *mut T {
        let [b, h, p, _] = self.strides;
        self.start.wrapping_offset(batch as isize * b + head as isize * h + place as isize * p)
    }

    /// Some places of a head as the rows of a matrix.
    ///
    /// # Safety
    /// The elements can be read during `'a`, and nobody writes them.
    unsafe fn matrix<'a>(
        &self,
        (batch, head): (usize, usize),
        places: &Range<usize>,
        width: usize,
    ) -> MatRef<'a, T> {
        let start = self.at(batch, head, places.start);
        // SAFETY: passed on.
        unsafe { MatRef::from_raw(start, places.len(), width, self.strides[2], self.strides[3]) }
    }

    /// Like [`View::matrix`], to write.
    ///
    /// # Safety
    /// The elements can be read and written during `'a`, by nobody else.
    unsafe fn matrix_mut<'a>(
        &self,
        (batch, head): (usize, usize),
        places: &Range<usize>,
        width: usize,
    ) -> MatMut<'a, T> {
        let start = self.at(batch, head, places.start);
        // SAFETY: passed on.
        unsafe { MatMut::from_raw(start, places.len(), width, self.strides[2], self.strides[3]) }
    }
}

/// A buffer of rows without gaps, as a matrix.
///
/// # Safety
/// As for [`View::matrix`] or [`View::matrix_mut`].
unsafe fn dense<'a, T>(start: *const T, rows: usize, columns: usize) -> MatRef<'a, T> {
    // SAFETY: passed on.
    unsafe { MatRef::from_raw(start, rows, columns, columns as isize, 1) }
}

/// See [`dense`].
///
/// # Safety
/// As there.
unsafe fn dense_mut<'a, T>(start: *mut T, rows: usize, columns: usize) -> MatMut<'a, T> {
    // SAFETY: passed on.
    unsafe { MatMut::from_raw(start, rows, columns, columns as isize, 1) }
}

fn zero<T: Real>() -> T {
    T::ZERO
}

fn one<T: Real>() -> T {
    T::ONE
}

/// `c = alpha * a @ b + beta * c` for matrices that fit.
fn multiply<T: Numeric>(alpha: T, a: MatRef<T>, b: MatRef<T>, beta: T, c: MatMut<T>) {
    gemm::gemm(alpha, a, b, beta, c).expect("the sizes of the matrices fit");
}

/// What both kernels know.
struct Attention<T> {
    dtype: torch2rust_c10::ScalarType,
    query: View<T>,
    key: View<T>,
    value: View<T>,
    mask: Option<View<T>>,
    is_causal: bool,
    scale: T,
    batch: usize,
    heads: usize,
    /// How many heads of the query share one of the key.
    repeats: usize,
    query_len: usize,
    key_len: usize,
    width: usize,
}

/// A block of scores: some places of the query in one head, and some of the key.
struct Block {
    batch: usize,
    head: usize,
    rows: Range<usize>,
    keys: Range<usize>,
}

impl<T: Real + Numeric> Attention<T> {
    /// The operands from `first` on are the query, the key, the value and the mask.
    fn new(
        inputs: &AttentionInputs,
        locked: &crate::native::cpu::opmath::MathOperands,
        first: usize,
    ) -> Attention<T> {
        let [query, key] = [0, 1].map(|i| locked.meta(first + i).sizes());
        let size = |sizes: &[i64], dim: usize| sizes[dim] as usize;
        let [query_view, key_view, value_view] = [0, 1, 2].map(|i| View::new(locked, first + i));
        Attention {
            dtype: locked.meta(first).dtype(),
            query: query_view,
            key: key_view,
            value: value_view,
            mask: inputs.mask.map(|_| View::new(locked, first + 3)),
            is_causal: inputs.is_causal,
            scale: T::from_f64(inputs.scale),
            batch: size(query, 0),
            heads: size(query, 1),
            repeats: size(query, 1) / size(key, 1),
            query_len: size(query, 2),
            key_len: size(key, 2),
            width: size(query, 3),
        }
    }

    /// The places of the key that some places of the query see, in blocks.
    fn key_blocks(&self, rows: &Range<usize>) -> impl Iterator<Item = Range<usize>> + use<T> {
        let end = if self.is_causal { self.key_len.min(rows.end) } else { self.key_len };
        (0..end).step_by(KEY_BLOCK).map(move |start| start..end.min(start + KEY_BLOCK))
    }

    /// How many blocks the query of a head has.
    fn query_blocks(&self) -> usize {
        self.query_len.div_ceil(QUERY_BLOCK)
    }

    /// Writes `query @ key^T * scale` for a block, before the mask.
    ///
    /// # Safety
    /// The operands are locked, and `scores` has room for the block.
    unsafe fn scores(&self, block: &Block, scores: *mut T) {
        let Block { batch, head, rows, keys } = block;
        // SAFETY: passed on.
        unsafe {
            let query = self.query.matrix((*batch, *head), rows, self.width);
            let key = self.key.matrix((*batch, head / self.repeats), keys, self.width);
            let scores = dense_mut(scores, rows.len(), keys.len());
            multiply(self.scale, query, key.t(), zero(), scores);
        }
    }

    /// Adds the mask to a row of a block of scores. Returns how many of its first scores can be seen if
    /// `is_causal` is set, and all otherwise. The others are left as they are.
    ///
    /// # Safety
    /// As for [`Attention::scores`].
    #[inline(always)]
    unsafe fn add_mask<V: Vectorized<Element = T>>(
        &self,
        block: &Block,
        row: usize,
        scores: *mut T,
    ) -> usize {
        let (place, mut len) = (block.rows.start + row, block.keys.len());
        if self.is_causal {
            len = (place + 1).saturating_sub(block.keys.start).min(len);
        }
        // SAFETY: passed on. The mask has an element for each score.
        unsafe {
            if let Some(mask) = &self.mask {
                let step = mask.strides[3];
                let from = mask.at(block.batch, block.head, place);
                let from = from.wrapping_offset(block.keys.start as isize * step).cast_const();
                match step {
                    1 => map(
                        scores,
                        [scores.cast_const(), from],
                        len,
                        inlined!(|[a, b]: [V; 2]| a + b),
                    ),
                    0 => {
                        let mask = V::splat(*from);
                        map(scores, [scores.cast_const()], len, inlined!(|[a]: [V; 1]| a + mask));
                    }
                    _ => {
                        for i in 0..len {
                            let own = scores.add(i);
                            own.write(*own + *from.offset(i as isize * step));
                        }
                    }
                }
            }
        }
        len
    }
}

#[inline(always)]
fn add<V: Vectorized>(a: V, b: V) -> V {
    a + b
}

/// The largest number, or NaN if there is one.
///
/// # Safety
/// There are `len` numbers.
#[inline(always)]
unsafe fn largest<V: Vectorized>(x: *const V::Element, len: usize) -> V::Element {
    let lowest = V::splat(-V::Element::INFINITY);
    // SAFETY: passed on.
    let max =
        unsafe { reduce_all([x], len, lowest, inlined!(|max, [x]| x.maximum(max)), V::maximum) };
    max.largest()
}

/// Turns the scores of a block into exponentials, relative to the largest score of each row so far.
struct Exponentials<'a, T> {
    attention: &'a Attention<T>,
    block: &'a Block,
    scores: *mut T,
    /// The largest score and the sum of the exponentials of each row.
    max: &'a mut [T],
    sum: &'a mut [T],
    /// The output so far, before the division by the sums.
    out: *mut T,
}

impl<T: Real + Numeric> Kernel for Exponentials<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Exponentials { attention, block, scores, max, sum, out } = self;
        let width = attention.width;
        let is_first = block.keys.start == 0;
        for row in 0..block.rows.len() {
            let scores = scores.wrapping_add(row * block.keys.len());
            // SAFETY: the operands are locked, and the buffers of this thread have room for the block.
            unsafe {
                let len = attention.add_mask::<T::LongVec<I>>(block, row, scores);
                scores.add(len).write_bytes(0, block.keys.len() - len);
                let own = largest::<T::LongVec<I>>(scores, len);
                let new = if max[row] > own { max[row] } else { own };
                if new == -T::INFINITY {
                    // Nothing is visible yet. The exponential of a difference of infinities is no number.
                    scores.write_bytes(0, len);
                    continue;
                }
                let own = if attention.dtype.is_reduced_floating_type()
                {
                    let lanes = exp_lanes();
                    let mut sums = [0.0f32; 16];
                    let mut rest = 0.0;
                    for i in 0..len {
                        let x = (*scores.add(i) - new).to_f64() as f32;
                        let y = if i < len / lanes * lanes {
                            let y = fast_exp(x);
                            sums[i % lanes] += y;
                            y
                        } else {
                            let y = x.exp();
                            rest += y;
                            y
                        };
                        *scores.add(i) = T::from_f64(f64::from(y));
                    }
                    T::from_f64(f64::from(sums.into_iter().sum::<f32>() + rest))
                } else {
                    let shift = T::LongVec::<I>::splat(new);
                    let zero = T::LongVec::<I>::zero();
                    let own = map_reduce(
                        scores,
                        [scores.cast_const()],
                        len,
                        zero,
                        inlined!(|[x], sum| {
                            let y = (x - shift).exp();
                            (y, sum + y)
                        }),
                        add,
                    );
                    own.sum()
                };
                if is_first {
                    sum[row] = own;
                } else {
                    let factor = T::LongVec::<I>::splat(max[row] - new).exp();
                    sum[row] = own + sum[row] * factor.first();
                    let out = out.wrapping_add(row * width);
                    map(
                        out,
                        [out.cast_const()],
                        width,
                        inlined!(|[x]: [T::LongVec<I>; 1]| x * factor),
                    );
                }
                max[row] = new;
            }
        }
    }
}

/// Divides the output of some rows by the sums, and stores the logarithms of these.
struct Finish<'a, T> {
    from: *const T,
    out: View<T>,
    logsumexp: View<T>,
    max: &'a [T],
    sum: &'a [T],
    batch: usize,
    head: usize,
    rows: Range<usize>,
    width: usize,
}

impl<T: Real> Kernel for Finish<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Finish { from, out, logsumexp, max, sum, batch, head, rows, width } = self;
        for (row, place) in rows.enumerate() {
            // Where nothing is visible, the output is 0.
            let is_blind = max[row] == -T::INFINITY;
            let (max, sum) = if is_blind { (T::ZERO, T::ONE) } else { (max[row], sum[row]) };
            let from = from.wrapping_add(row * width);
            let (to, step) = (out.at(batch, head, place), out.strides[3]);
            // SAFETY: the operands are locked, and this place belongs to one thread.
            unsafe {
                if step == 1 {
                    let factor = T::Vec::<I>::splat(T::ONE / sum);
                    map(to, [from], width, inlined!(|[x]: [T::Vec<I>; 1]| x * factor));
                } else {
                    for i in 0..width {
                        to.offset(i as isize * step).write(*from.add(i) * (T::ONE / sum));
                    }
                }
                let log = T::Vec::<I>::splat(sum).log().first();
                logsumexp.at(batch, head, place).write(max + log);
            }
        }
    }
}

fn operands<'t>(
    inputs: &AttentionInputs<'t>,
    more: impl IntoIterator<Item = (&'t Tensor, Access)>,
) -> KernelOperands {
    let own = [Some(inputs.query), Some(inputs.key), Some(inputs.value), inputs.mask];
    let own = own.into_iter().flatten().map(|tensor| (tensor, Access::Read));
    KernelOperands::new(own.chain(more))
}

/// `_scaled_dot_product_flash_attention_for_cpu`.
pub fn flash_attention_kernel(
    inputs: &AttentionInputs,
    out: &Tensor,
    logsumexp: &Tensor,
) -> Result<()> {
    let operands = operands(inputs, [(out, Access::Write), (logsumexp, Access::Write)]);
    let next = 3 + usize::from(inputs.mask.is_some());
    at_dispatch_opmath!(inputs.query.dtype(), "flash_attention", T => {
        let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
        let attention = Attention::<T>::new(inputs, &locked, 0);
        let [out, logsumexp] = [0, 1].map(|i| View::<T>::new(&locked, next + i));
        let forward = Forward { attention: &attention, out, logsumexp };
        let tasks = attention.batch * attention.heads * attention.query_blocks();
        parallel_for_balanced(0..tasks, 1, |tasks| {
            // SAFETY: the operands are locked, and each task belongs to one thread.
            unsafe { forward.run(tasks) };
        });
        Ok(())
    })
}

struct Forward<'a, T> {
    attention: &'a Attention<T>,
    out: View<T>,
    logsumexp: View<T>,
}

impl<T: Real + Numeric> Forward<'_, T> {
    /// Computes the output for some blocks of the query, which are counted through all heads.
    ///
    /// # Safety
    /// The operands are locked, and nobody else writes the results of these blocks.
    unsafe fn run(&self, tasks: Range<usize>) {
        let Forward { attention, out, logsumexp } = *self;
        let Attention { heads, query_len, key_len, width, .. } = *attention;
        let blocks = attention.query_blocks();
        let mut scores = vec![zero::<T>(); QUERY_BLOCK.min(query_len) * KEY_BLOCK.min(key_len)];
        let mut sums = vec![zero::<T>(); QUERY_BLOCK.min(query_len) * width];
        for task in tasks {
            let (unit, start) = (task / blocks, task % blocks * QUERY_BLOCK);
            let (batch, head) = (unit / heads, unit % heads);
            let rows = start..query_len.min(start + QUERY_BLOCK);
            let mut max = [-T::INFINITY; QUERY_BLOCK];
            let mut sum = [zero::<T>(); QUERY_BLOCK];
            for keys in attention.key_blocks(&rows) {
                let is_added = if keys.start == 0 { zero() } else { one() };
                let block = Block { batch, head, rows: rows.clone(), keys };
                // SAFETY: passed on. The buffers have room for a block.
                unsafe {
                    attention.scores(&block, scores.as_mut_ptr());
                    with_isa(Exponentials {
                        attention,
                        block: &block,
                        scores: scores.as_mut_ptr(),
                        max: &mut max,
                        sum: &mut sum,
                        out: sums.as_mut_ptr(),
                    });
                    // The exponential sum stays wide, but the right product reads
                    // its left operand from the reduced block in FlashAttentionKernel.
                    if attention.dtype.is_reduced_floating_type() {
                        for x in &mut scores[..block.rows.len() * block.keys.len()] {
                            *x = super::opmath::round(*x, attention.dtype);
                        }
                    }
                    let scores = dense(scores.as_ptr(), block.rows.len(), block.keys.len());
                    let head = (batch, head / attention.repeats);
                    let value = attention.value.matrix(head, &block.keys, width);
                    let sums = dense_mut(sums.as_mut_ptr(), block.rows.len(), width);
                    multiply(one(), scores, value, is_added, sums);
                }
            }
            let (from, max, sum) = (sums.as_ptr(), &max[..], &sum[..]);
            with_isa(Finish { from, out, logsumexp, max, sum, batch, head, rows, width });
        }
    }
}

/// Turns the scores of a block into probabilities with the logarithms of their sums, and the gradients
/// of the probabilities into those of the scores.
struct Slopes<'a, T> {
    attention: &'a Attention<T>,
    block: &'a Block,
    logsumexp: View<T>,
    scores: *mut T,
}

impl<T: Real + Numeric> Kernel for Slopes<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Slopes { attention, block, logsumexp, scores } = self;
        for (row, place) in block.rows.clone().enumerate() {
            let scores = scores.wrapping_add(row * block.keys.len());
            // SAFETY: the operands are locked, and the buffer of this thread has room for the block.
            unsafe {
                let len = attention.add_mask::<T::LongVec<I>>(block, row, scores);
                scores.add(len).write_bytes(0, block.keys.len() - len);
                let sum = T::LongVec::<I>::splat(*logsumexp.at(block.batch, block.head, place));
                map(
                    scores,
                    [scores.cast_const()],
                    len,
                    inlined!(|[x]: [T::LongVec<I>; 1]| (x - sum).exp()),
                );
            }
        }
    }
}

/// `scores * (slopes - mean)` for each row, in the place of the slopes.
struct Centered<'a, T> {
    scores: *const T,
    slopes: *mut T,
    means: &'a [T],
    len: usize,
}

impl<T: Real> Kernel for Centered<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Centered { scores, slopes, means, len } = self;
        for (row, mean) in means.iter().enumerate() {
            let slopes = slopes.wrapping_add(row * len);
            let mean = T::Vec::<I>::splat(*mean);
            let from = [scores.wrapping_add(row * len), slopes.cast_const()];
            // SAFETY: both buffers belong to this thread and have so many rows.
            unsafe {
                map(
                    slopes,
                    from,
                    len,
                    inlined!(|[score, slope]: [T::Vec<I>; 2]| score * (slope - mean)),
                )
            };
        }
    }
}

/// The sum of the products of two rows, for some places.
struct Means<'a, T> {
    a: View<T>,
    b: View<T>,
    batch: usize,
    head: usize,
    first: usize,
    width: usize,
    means: &'a mut [T],
}

impl<T: Real> Kernel for Means<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Means { a, b, batch, head, first, width, means } = self;
        for (row, mean) in means.iter_mut().enumerate() {
            let [from_a, from_b] = [a, b].map(|x| x.at(batch, head, first + row).cast_const());
            let steps = [a.strides[3], b.strides[3]];
            // SAFETY: the operands are locked and have such rows.
            *mean = unsafe {
                if steps == [1, 1] {
                    let zero = T::Vec::<I>::zero();
                    let sum = reduce_all(
                        [from_a, from_b],
                        width,
                        zero,
                        inlined!(|sum, [a, b]| a.mul_add(b, sum)),
                        add,
                    );
                    sum.sum()
                } else {
                    (0..width as isize).fold(T::ZERO, |sum, i| {
                        sum + *from_a.offset(i * steps[0]) * *from_b.offset(i * steps[1])
                    })
                }
            };
        }
    }
}

/// `_scaled_dot_product_flash_attention_for_cpu_backward`.
pub fn flash_attention_backward_kernel(
    inputs: &AttentionBackwardInputs,
    grads: &AttentionGrads,
) -> Result<()> {
    let AttentionBackwardInputs { inputs, grad_out, out, logsumexp } = inputs;
    let more = [grad_out, out, logsumexp].map(|tensor| (*tensor, Access::Read));
    let results = [&grads.query, &grads.key, &grads.value].map(|grad| (grad, Access::Write));
    let operands = operands(inputs, more.into_iter().chain(results));
    let next = 3 + usize::from(inputs.mask.is_some());
    at_dispatch_opmath!(inputs.query.dtype(), "flash_attention_backward", T => {
        let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
        let attention = Attention::<T>::new(inputs, &locked, 0);
        let [grad_out, out, logsumexp] = [0, 1, 2].map(|i| View::<T>::new(&locked, next + i));
        let grads = [3, 4, 5].map(|i| View::<T>::new(&locked, next + i));
        let backward = Backward { attention: &attention, grad_out, out, logsumexp, grads };
        // A head of the key gets sums over the whole query, so it belongs to one thread.
        parallel_for_balanced(0..attention.batch * attention.heads / attention.repeats, 1, |units| {
            // SAFETY: the operands are locked, and each head belongs to one thread.
            unsafe { backward.run(units) };
        });
        Ok(())
    })
}

struct Backward<'a, T> {
    attention: &'a Attention<T>,
    grad_out: View<T>,
    out: View<T>,
    logsumexp: View<T>,
    /// For the query, the key and the value.
    grads: [View<T>; 3],
}

impl<T: Real + Numeric> Backward<'_, T> {
    /// Computes the gradients for some heads of the key and the heads of the query that use them.
    ///
    /// # Safety
    /// The operands are locked, and nobody else writes the gradients of these heads.
    unsafe fn run(&self, units: Range<usize>) {
        let Backward { attention, grad_out, out, logsumexp, grads } = *self;
        let Attention { heads, repeats, query_len, key_len, width, .. } = *attention;
        let size = QUERY_BLOCK.min(query_len) * KEY_BLOCK.min(key_len);
        let (mut scores, mut slopes) = (vec![zero::<T>(); size], vec![zero::<T>(); size]);
        let key_heads = heads / repeats;
        for unit in units {
            let (batch, key_head) = (unit / key_heads, unit % key_heads);
            let from_key = (batch, key_head);
            let tasks = (0..repeats).flat_map(|i| {
                (0..query_len)
                    .step_by(QUERY_BLOCK)
                    .map(move |start| (key_head * repeats + i, start))
            });
            // Places that nobody saw yet hold no sum, but whatever the memory held before.
            let mut seen = 0;
            for (head, start) in tasks {
                let rows = start..query_len.min(start + QUERY_BLOCK);
                let mut means = [zero::<T>(); QUERY_BLOCK];
                let means = &mut means[..rows.len()];
                let (a, b) = (grad_out, out);
                with_isa(Means { a, b, batch, head, first: rows.start, width, means: &mut *means });
                for keys in attention.key_blocks(&rows) {
                    let block = Block { batch, head, rows: rows.clone(), keys: keys.clone() };
                    // SAFETY: passed on. The buffers have room for a block.
                    unsafe {
                        // Clears what comes for the first time.
                        if keys.end > seen {
                            let new = seen..keys.end;
                            for grad in &grads[1..] {
                                clear(grad, from_key, &new, width);
                            }
                            seen = keys.end;
                        }
                        if keys.start == 0 {
                            clear(&grads[0], (batch, head), &rows, width);
                        }
                        attention.scores(&block, scores.as_mut_ptr());
                        with_isa(Slopes {
                            attention,
                            block: &block,
                            logsumexp,
                            scores: scores.as_mut_ptr(),
                        });
                        let (n, m) = (rows.len(), keys.len());
                        let grad = grad_out.matrix((batch, head), &rows, width);
                        // The gradient of V uses reduced probabilities. The
                        // derivative of softmax still needs the float values.
                        let probabilities = if attention.dtype.is_reduced_floating_type() {
                            for (dst, &src) in slopes[..n * m].iter_mut().zip(&scores) {
                                *dst = super::opmath::round(src, attention.dtype);
                            }
                            dense(slopes.as_ptr(), n, m)
                        } else {
                            dense(scores.as_ptr(), n, m)
                        };
                        let to = grads[2].matrix_mut(from_key, &keys, width);
                        multiply(one(), probabilities.t(), grad, one(), to);
                        let value = attention.value.matrix(from_key, &keys, width);
                        let to = dense_mut(slopes.as_mut_ptr(), n, m);
                        multiply(one(), grad, value.t(), zero(), to);
                        let slopes_ptr = slopes.as_mut_ptr();
                        with_isa(Centered {
                            scores: scores.as_ptr(),
                            slopes: slopes_ptr,
                            means: &*means,
                            len: m,
                        });
                        if attention.dtype.is_reduced_floating_type() {
                            for x in &mut slopes[..n * m] {
                                *x = super::opmath::round(*x, attention.dtype);
                            }
                        }
                        let own = dense(slopes.as_ptr(), n, m);
                        let key = attention.key.matrix(from_key, &keys, width);
                        let to = grads[0].matrix_mut((batch, head), &rows, width);
                        multiply(attention.scale, own, key, one(), to);
                        let query = attention.query.matrix((batch, head), &rows, width);
                        let to = grads[1].matrix_mut(from_key, &keys, width);
                        multiply(attention.scale, own.t(), query, one(), to);
                    }
                }
            }
            // SAFETY: passed on.
            unsafe {
                for grad in &grads[1..] {
                    clear(grad, from_key, &(seen..key_len), width);
                }
            }
        }
    }
}

/// Fills some places of a head with zeros.
///
/// # Safety
/// The operand is locked, and nobody else uses these places.
unsafe fn clear<T: Real>(
    x: &View<T>,
    (batch, head): (usize, usize),
    places: &Range<usize>,
    width: usize,
) {
    for place in places.clone() {
        let start = x.at(batch, head, place);
        // SAFETY: passed on. A number whose bytes are 0 is 0.
        unsafe {
            if x.strides[3] == 1 {
                start.write_bytes(0, width);
            } else {
                (0..width as isize).for_each(|i| start.offset(i * x.strides[3]).write(T::ZERO));
            }
        }
    }
}

// The reference selects the approximation by hardware even when the port
// runs with a lower instruction limit. A scalar tail uses the ordinary exp.
fn exp_lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") { return 16; }
        if is_x86_feature_detected!("avx2") { return 8; }
        usize::MAX
    }
    #[cfg(not(target_arch = "x86_64"))]
    { 4 }
}

/// vec256_float.h and vec512_float.h form the exponent bits directly
/// after correcting the fraction of x * log2(e) by a cubic polynomial.
#[cfg(target_arch = "x86_64")]
fn fast_exp(x: f32) -> f32 {
    if x < f32::from_bits(0xc2aeac50) { return 0.0; }
    if x > f32::from_bits(0x42b17218) { return f32::INFINITY; }
    let y = x * std::f32::consts::LOG2_E;
    let f = y - y.floor();
    let q = f.mul_add(-0.07920424, -0.22433837);
    let p = f.mul_add(f.mul_add(q, 0.3035426), 0.00010703435);
    f32::from_bits((y - p).mul_add(8388608.0, 1065353216.0) as u32)
}

#[cfg(not(target_arch = "x86_64"))]
/// The cubic used by vec128_float_neon.h::fexp_u20 for complete groups
/// of four scores. Its approximation affects the reduced matrix product.
fn fast_exp(x: f32) -> f32 {
    if x < f32::from_bits(0xc2af5dc1) {
        return 0.0;
    }
    let n = (x * std::f32::consts::LOG2_E).round();
    let r = (-n).mul_add(std::f32::consts::LN_2, x);
    let q = r.mul_add(f32::from_bits(0x3e2ac976), f32::from_bits(0x3f00be9a));
    let p = q.mul_add(r * r, 1.0 + r);
    f32::from_bits(p.to_bits().wrapping_add((n as i32 as u32) << 23))
}
