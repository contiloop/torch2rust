// SPDX-License-Identifier: BSD-3-Clause

//! Divides a matrix product into blocks and the blocks among the threads.
//!
//! The loops are those of GotoBLAS and BLIS: over parts of `n`, of `k` and of `m`, such that the
//! packed parts of `A` and `B` stay in the cache. Inside, the part of `C` is a grid of tasks that
//! any thread may take. Each task needs one chunk of `A` and one of `B`. If they have to be packed,
//! the first thread that needs a chunk packs it, and the others wait for it or use it. So packing
//! is shared without a point where all threads wait, and a thread that starts late or runs on a
//! slow core takes fewer tasks.

use super::kernel::{Block, Kernel, Pack, padded_k};
use super::tuning::{ELEMENTS_PER_THREAD, MAX_VECTORS, MIN_CONFLICTING_COLUMNS, Shape, Tuning};
use super::vector::{Vector, VectorMut, multiply_vector};
use super::{BatchMut, BatchRef, Float, MatMut, MatRef, Numeric};
use crate::engine::capability::{CpuCapability, is_on_efficiency_core};
use crate::engine::parallel::{available_threads, divup, parallel_for, run_tasks};
use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use torch2rust_c10::{Allocator, DataPtr, Result, get_default_cpu_allocator, torch_check};

/// The most chunks into which an operand is divided.
const MAX_CHUNKS: usize = 64;

const EMPTY: u8 = 0;
const BUSY: u8 = 1;
const READY: u8 = 2;

/// Memory for packed panels.
///
/// Each thread keeps the last buffer for its next product, because taking a block from the
/// allocator would cost as much as a small product. Larger ones go back to the allocator, which
/// keeps them for all threads.
pub struct Buffer<T> {
    data: ManuallyDrop<DataPtr>,
    element: PhantomData<T>,
}

/// Bytes of the largest buffer that a thread keeps.
const MAX_KEPT_BYTES: usize = 1 << 20;

thread_local! {
    static KEPT: Cell<Option<DataPtr>> = const { Cell::new(None) };
}

impl<T: Float> Buffer<T> {
    pub fn new(len: usize) -> Result<Buffer<T>> {
        let nbytes = len * size_of::<T>();
        let kept = if nbytes <= MAX_KEPT_BYTES { KEPT.take() } else { None };
        let data = match kept {
            Some(data) if data.nbytes() >= nbytes => data,
            _ => get_default_cpu_allocator().allocate(nbytes)?,
        };
        Ok(Buffer { data: ManuallyDrop::new(data), element: PhantomData })
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data.mutable_get().cast()
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        // SAFETY: nothing uses the field after this.
        let data = unsafe { ManuallyDrop::take(&mut self.data) };
        if data.nbytes() <= MAX_KEPT_BYTES {
            // Fails only while the thread ends. Then the buffer goes back to the allocator.
            let _ = KEPT.try_with(|kept| kept.set(Some(data)));
        }
    }
}

/// A part of `A` or `B`, read in place or packed when it is needed.
struct Operand<'a, T: 'static> {
    /// Lane 0 for `k = 0`.
    src: *const T,
    lane_stride: isize,
    k_stride: isize,
    lanes: usize,
    k: usize,
    /// Lanes of a panel.
    width: usize,
    /// Lanes of a chunk, a multiple of `width` unless the operand is packed.
    chunk: usize,
    /// Null when the operand is read in place.
    packed: *mut T,
    pack: unsafe fn(&Pack<T>),
    states: [AtomicU8; MAX_CHUNKS],
    lifetime: PhantomData<&'a mut [T]>,
}

// SAFETY: the threads read `src`. They write to a chunk of `packed` only after they alone changed
// its state from `EMPTY` to `BUSY`, and read it only when the state is `READY`.
unsafe impl<T: Float> Sync for Operand<'_, T> {}

/// Where a kernel finds a chunk.
struct Panels<T> {
    data: *const T,
    lane: isize,
    k: isize,
    panel: isize,
}

impl<T: Float> Operand<'_, T> {
    /// The panels of a chunk, packed if necessary.
    fn chunk(&self, index: usize) -> Panels<T> {
        let first = index * self.chunk;
        if self.packed.is_null() {
            return Panels {
                // SAFETY: the chunk begins inside the operand.
                data: unsafe { self.src.offset(first as isize * self.lane_stride) },
                lane: self.lane_stride,
                k: self.k_stride,
                panel: self.width as isize * self.lane_stride,
            };
        }
        // SAFETY: the buffer has room for all panels.
        let dst = unsafe {
            self.packed.add(index * self.chunk.next_multiple_of(self.width) * padded_k(self.k))
        };
        let state = &self.states[index];
        if state.load(Ordering::Acquire) != READY {
            if state.compare_exchange(EMPTY, BUSY, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                // SAFETY: the lanes lie in the operand, and the chunk of the buffer belongs to this
                // thread until the state changes.
                unsafe {
                    (self.pack)(&Pack {
                        src: self.src.offset(first as isize * self.lane_stride),
                        src_lane: self.lane_stride,
                        src_k: self.k_stride,
                        lanes: self.chunk.min(self.lanes - first),
                        k: self.k,
                        dst,
                    });
                }
                state.store(READY, Ordering::Release);
            } else {
                // The thread that packs is running, so this does not last, unless the system has
                // stopped that thread to run another one.
                let mut num_looks = 0u32;
                while state.load(Ordering::Acquire) != READY {
                    num_looks += 1;
                    if num_looks.is_multiple_of(1 << 14) {
                        std::thread::yield_now();
                    }
                    std::hint::spin_loop();
                }
            }
        }
        Panels {
            data: dst,
            lane: 1,
            k: self.width as isize,
            panel: (self.width * padded_k(self.k)) as isize,
        }
    }
}

/// `C = alpha * A * B + beta * C` for any sizes and strides. As in BLAS, `A` and `B` are not read if
/// `alpha` is 0, and `C` is not read if `beta` is 0.
pub fn product<T: Float>(
    capability: CpuCapability,
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    mut c: MatMut<'_, T>,
) -> Result<()> {
    let (m, n, k) = (a.rows(), b.columns(), a.columns());
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == T::ZERO || k == 0 {
        scale(beta, c);
        return Ok(());
    }
    if n == 1 || m == 1 {
        let (a, x, y) = if n == 1 { (a, b, c) } else { (b.t(), a.t(), c.t()) };
        let x = Vector { data: x.as_ptr(), stride: x.row_stride() };
        let stride = y.row_stride();
        let y = VectorMut { data: { y }.as_mut_ptr(), stride };
        let kernel = T::vector_kernel(capability);
        let unit = T::matrix_unit(capability, a.rows().saturating_mul(a.columns()));
        // SAFETY: the sizes match, and `c` is borrowed for this call alone.
        return unsafe { multiply_vector(kernel, unit, alpha, a, x, beta, y) };
    }
    if c.column_stride() != 1 && c.row_stride() == 1 {
        return product(capability, alpha, b.t(), a.t(), beta, c.t());
    }
    if m.min(n) <= MAX_VECTORS
        && let unit @ Some(_) = T::matrix_unit(capability, m.max(n).saturating_mul(k))
    {
        let kernel = T::vector_kernel(capability);
        let (a, b, mut c) = if n <= m { (a, b, c) } else { (b.t(), a.t(), c.t()) };
        for j in 0..n.min(m) {
            let x = Vector { data: b.column(j), stride: b.row_stride() };
            let y = VectorMut { data: c.column(j), stride: c.row_stride() };
            // SAFETY: the sizes match, and `c` is borrowed for this call alone.
            unsafe { multiply_vector(kernel, unit, alpha, a, x, beta, y)? };
        }
        return Ok(());
    }
    let kernel = T::kernel(capability, Some(&Shape::of(a, b)));
    if c.column_stride() != 1 {
        // The kernels write whole vectors, so the result goes through a buffer.
        let mut buffer = Buffer::new(m * n)?;
        // SAFETY: the buffer has `m * n` elements and is not used otherwise in the meantime.
        let mut result = unsafe { MatMut::from_raw(buffer.as_mut_ptr(), m, n, n as isize, 1) };
        multiply(kernel, alpha, a, b, false, result.reborrow())?;
        update_elements(c, |i, j, old| {
            // SAFETY: the element lies in the buffer.
            let new = unsafe { *buffer.data.get().cast::<T>().add(i * n + j) };
            if beta == T::ZERO { new } else { beta * old + new }
        });
        return Ok(());
    }
    if beta != T::ZERO && beta != T::ONE {
        scale(beta, c.reborrow());
    }
    multiply(kernel, alpha, a, b, beta != T::ZERO, c)
}

/// `C = beta * C`. If `beta` is 0, the old values do not matter, even NaN.
fn scale<T: Float>(beta: T, c: MatMut<'_, T>) {
    if beta == T::ZERO {
        update_elements(c, |_, _, _| T::ZERO);
    } else if beta != T::ONE {
        update_elements(c, |_, _, old| beta * old);
    }
}

/// Replaces every element. The function gets its row, its column and its old value.
fn update_elements<T: Float>(mut c: MatMut<'_, T>, new: impl Fn(usize, usize, T) -> T + Sync) {
    let (m, n) = (c.rows(), c.columns());
    let (row_stride, column_stride) = (c.row_stride(), c.column_stride());
    let first = VectorMut { data: c.as_mut_ptr(), stride: row_stride };
    parallel_for(0..m, rows_per_thread(n), |rows| {
        for i in rows {
            for j in 0..n {
                // SAFETY: the element lies in the matrix, and its row belongs to this thread.
                unsafe {
                    let element = first.at(i).offset(j as isize * column_stride);
                    *element = new(i, j, *element);
                }
            }
        }
    });
}

/// `C = alpha * A * B + beta * C`, where the columns of `C` are adjacent. `beta` is 0 or 1. No size
/// is 0.
pub fn multiply<T: Float>(
    kernel: &Kernel<T>,
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    is_added: bool,
    mut c: MatMut<'_, T>,
) -> Result<()> {
    let (m, n, k) = (a.rows(), b.columns(), a.columns());
    let tuning = &kernel.tuning;
    let threads = threads_for(tuning, total_work(tuning, &Shape::of(a, b)));

    // Packing pays off when the lanes of an operand lie far apart, and when several panels of the other
    // operand use the copy.
    let is_far =
        |k_stride: isize| tuning.is_far(k_stride.unsigned_abs() * size_of::<T>(), k, threads > 1);
    let is_in_conflict = (a.row_stride().unsigned_abs() * size_of::<T>())
        .is_multiple_of(tuning.conflicting_rows)
        && a.row_stride() != 0
        && m > kernel.rows
        && n >= MIN_CONFLICTING_COLUMNS;
    let is_a_direct = (kernel.reads_any_rows || a.row_stride() == 1 || m == 1)
        && (n < tuning.min_uses * kernel.columns || !(is_in_conflict || is_far(a.column_stride())));
    let is_b_direct = (b.column_stride() == 1 || n == 1)
        && (m < tuning.min_uses * kernel.rows || !is_far(b.row_stride()));

    let (m_block, n_block) = (tuning.m_block.min(m), tuning.n_block.min(n));
    // Equal blocks, because a short one at the end would update `C` for a few products.
    let k_block = k.div_ceil(k.div_ceil(tuning.k_block));
    if threads == 1 && is_a_direct && is_b_direct && (m_block, n_block, k_block) == (m, n, k) {
        // A small product is a single block. Dividing it would take longer than some of them last.
        let block = Block {
            m,
            n,
            k,
            a: a.as_ptr(),
            a_k: a.column_stride(),
            a_panel: kernel.rows as isize * a.row_stride(),
            b: b.as_ptr(),
            b_k: b.row_stride(),
            b_panel: kernel.columns as isize,
            c: c.as_mut_ptr(),
            c_row: c.row_stride(),
            accumulate: is_added.into(),
            scale: (alpha != T::ONE).into(),
            alpha,
            a_lane: a.row_stride(),
            prefetch: 0,
        };
        // SAFETY: the operands have the layout that the kernel reads in place, and `c` is borrowed
        // for this call. The processor has the instructions, because `Float::kernel` returned the
        // kernel.
        unsafe { (kernel.block)(&block) };
        return Ok(());
    }
    // Each thread has some rows or some columns of its own. If the columns are what has to be packed, or are
    // more, it has columns: a packed chunk that another core needs takes longer to get there than to be
    // packed.
    let is_by_columns = !is_b_direct && (is_a_direct || n_block > m_block);
    // One buffer holds the panels of `A` and behind them those of `B`, where the last panel of each
    // chunk may be smaller.
    let packed_len = |is_direct, lanes: usize, width, small_panels: usize| {
        let lanes = lanes.next_multiple_of(width) + small_panels * width;
        if is_direct { 0 } else { lanes * padded_k(k_block) }
    };
    let a_len = packed_len(is_a_direct, m_block, kernel.rows, 0);
    let small_panels = if is_by_columns { threads } else { 0 };
    let b_len = packed_len(is_b_direct, n_block, kernel.columns, small_panels);
    let mut buffer = None;
    let (mut a_packed, mut b_packed) = (std::ptr::null_mut(), std::ptr::null_mut());
    if a_len + b_len > 0 {
        let start: *mut T = buffer.insert(Buffer::new(a_len + b_len)?).as_mut_ptr();
        if !is_a_direct {
            a_packed = start;
        }
        if !is_b_direct {
            // SAFETY: the buffer has `a_len + b_len` elements.
            b_packed = unsafe { start.add(a_len) };
        }
    }

    for first_column in (0..n).step_by(n_block) {
        let columns = n_block.min(n - first_column);
        for first_k in (0..k).step_by(k_block) {
            let depth = k_block.min(k - first_k);
            let grid = Grid::new(kernel, (m_block, columns, depth), threads, is_by_columns);
            let b_part = Operand {
                // SAFETY: the part begins inside the matrix.
                src: unsafe {
                    b.as_ptr().offset(
                        first_k as isize * b.row_stride()
                            + first_column as isize * b.column_stride(),
                    )
                },
                lane_stride: b.column_stride(),
                k_stride: b.row_stride(),
                lanes: columns,
                k: depth,
                width: kernel.columns,
                chunk: grid.n_chunk,
                packed: b_packed,
                pack: kernel.pack_b,
                states: [const { AtomicU8::new(EMPTY) }; MAX_CHUNKS],
                lifetime: PhantomData,
            };
            for first_row in (0..m).step_by(m_block) {
                let rows = m_block.min(m - first_row);
                let a_part = Operand {
                    // SAFETY: the part begins inside the matrix.
                    src: unsafe {
                        a.as_ptr().offset(
                            first_row as isize * a.row_stride()
                                + first_k as isize * a.column_stride(),
                        )
                    },
                    lane_stride: a.row_stride(),
                    k_stride: a.column_stride(),
                    lanes: rows,
                    k: depth,
                    width: kernel.rows,
                    chunk: grid.m_chunk,
                    packed: a_packed,
                    pack: kernel.pack_a,
                    states: [const { AtomicU8::new(EMPTY) }; MAX_CHUNKS],
                    lifetime: PhantomData,
                };
                let part = Part {
                    kernel,
                    alpha,
                    a: &a_part,
                    b: &b_part,
                    // SAFETY: the part begins inside the matrix.
                    c: unsafe {
                        c.as_mut_ptr().offset(first_row as isize * c.row_stride()).add(first_column)
                    },
                    c_row: c.row_stride(),
                    is_by_columns,
                    is_added: is_added || first_k > 0,
                    is_prefetched: depth >= tuning.min_prefetch_k
                        && m * n * size_of::<T>() > tuning.max_cached_bytes,
                };
                part.compute(threads);
            }
        }
    }
    Ok(())
}

/// The work of a product, counting what it writes and copies.
fn total_work(tuning: &Tuning, shape: &Shape) -> usize {
    let &Shape { m, n, k, copies_a, copies_b } = shape;
    let copied = usize::from(copies_a) * m + usize::from(copies_b) * n;
    let elements = m.saturating_mul(n).saturating_add(copied.saturating_mul(k));
    shape.work().saturating_add(elements.saturating_mul(tuning.element_work))
}

/// The number of threads for this much work.
pub fn threads_for(tuning: &Tuning, work: usize) -> usize {
    if work < tuning.parallel_work {
        1
    } else {
        available_threads().min((work / tuning.work_per_thread).max(2))
    }
}

/// How many rows of a loop are worth a thread, when a row has this much work.
pub fn rows_per_thread(work: usize) -> usize {
    divup(ELEMENTS_PER_THREAD, work.max(1))
}

/// How the threads share a batch of products.
pub struct BatchPlan {
    /// How many threads the whole batch is worth.
    threads: usize,
    /// Whether each product is worth all threads, one after the other.
    is_large: bool,
    needs_performance_core: bool,
}

impl BatchPlan {
    pub fn new(tuning: &Tuning, count: usize, shape: &Shape) -> BatchPlan {
        let work = total_work(tuning, shape);
        BatchPlan {
            threads: threads_for(tuning, work.saturating_mul(count)),
            // Where even two threads would gain little within a product, sharing the batch is
            // better.
            is_large: work >= 8 * tuning.parallel_work,
            needs_performance_core: tuning.needs_performance_core,
        }
    }
}

/// See [`super::bmm`].
pub fn batch<T: Numeric>(
    capability: CpuCapability,
    alpha: T,
    a: BatchRef<'_, T>,
    b: BatchRef<'_, T>,
    beta: T,
    c: BatchMut<'_, T>,
) -> Result<()> {
    let count = a.count();
    let (first_a, first_b, first_c) = (a.first(), b.first(), c.first());
    let (m, n, k) = (first_a.rows(), first_b.columns(), first_a.columns());
    torch_check!(
        k == first_b.rows() && m == first_c.rows() && n == first_c.columns(),
        "batch1 and batch2 shapes cannot be multiplied ({m}x{k} and {}x{n} into {}x{})",
        first_b.rows(),
        first_c.rows(),
        first_c.columns()
    );
    if count == 0 {
        return Ok(());
    }
    let is_stacked = |stride: isize, row_stride: isize| stride == m as isize * row_stride;
    if b.stride() == 0
        && is_stacked(a.stride(), first_a.row_stride())
        && is_stacked(c.stride(), first_c.row_stride())
    {
        let rows = count * m;
        // SAFETY: the matrices follow each other with the same strides, so together they are one
        // matrix, and `c` is borrowed for this call alone.
        unsafe {
            let a = MatRef::from_raw(
                first_a.as_ptr(),
                rows,
                k,
                first_a.row_stride(),
                first_a.column_stride(),
            );
            let c = MatMut::from_raw(
                first_c.as_ptr().cast_mut(),
                rows,
                n,
                first_c.row_stride(),
                first_c.column_stride(),
            );
            return T::product(capability, alpha, a, first_b, beta, c);
        }
    }
    let one = |i: usize| {
        // SAFETY: every index is used once.
        let c = unsafe { c.get(i) };
        T::product(capability, alpha, a.get(i), b.get(i), beta, c)
    };
    let shape = Shape::of(first_a, first_b);
    let plan = T::plan_batch(capability, count, &shape);
    let threads = plan.threads;
    if threads == 1 || plan.is_large || count == 1 {
        return (0..count).try_for_each(one);
    }
    // Several parts per thread, because some threads start late or run on slow cores.
    let part = divup(count, 4 * threads);
    let next = AtomicUsize::new(0);
    let failure = Mutex::new(None);
    run_tasks(threads.min(count), |index| {
        if index > 0 && plan.needs_performance_core && is_on_efficiency_core() {
            return;
        }
        loop {
            let first = next.fetch_add(part, Ordering::Relaxed);
            if first >= count {
                break;
            }
            if let Err(error) = (first..count.min(first + part)).try_for_each(one) {
                *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
            }
        }
    });
    failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
}

/// The sizes of the chunks.
struct Grid {
    m_chunk: usize,
    n_chunk: usize,
}

impl Grid {
    fn new<T>(
        kernel: &Kernel<T>,
        (m, n, k): (usize, usize, usize),
        threads: usize,
        is_by_columns: bool,
    ) -> Grid {
        let (rows, columns) = (kernel.rows, kernel.columns);
        if threads == 1 {
            return Grid {
                m_chunk: m.next_multiple_of(rows),
                n_chunk: n.next_multiple_of(columns),
            };
        }
        let tuning = &kernel.tuning;
        // The work for each element of `C`.
        let k = k + tuning.element_work;
        // Several tasks per thread, so that the threads finish at about the same time.
        let work = (m * n * k / (4 * threads)).clamp(tuning.min_task_work, tuning.max_task_work);
        // As close to a square as whole panels allow.
        let side = (work / k).isqrt().max(1);
        let chunk = |size: usize, ideal: usize, panel: usize| {
            let least = size.div_ceil(MAX_CHUNKS);
            ideal.max(least).next_multiple_of(panel).min(size.next_multiple_of(panel))
        };
        let other = |own: usize| (work / k / own).max(1);
        if is_by_columns {
            let mut n_chunk = chunk(n, side, columns);
            if n.div_ceil(n_chunk) < 2 * threads {
                // With so few chunks, some threads would have more to do than others.
                n_chunk = chunk(n, n.div_ceil(threads), kernel.vector);
            }
            return Grid { m_chunk: chunk(m, other(n_chunk.min(n)), rows), n_chunk };
        }
        let mut m_chunk = chunk(m, side, rows);
        if m.div_ceil(m_chunk) < 2 * threads {
            m_chunk = chunk(m, m.div_ceil(threads), rows);
        }
        Grid { m_chunk, n_chunk: chunk(n, other(m_chunk.min(m)), columns) }
    }
}

/// The product of one part of `A` and one part of `B`.
struct Part<'a, T: 'static> {
    kernel: &'a Kernel<T>,
    alpha: T,
    a: &'a Operand<'a, T>,
    b: &'a Operand<'a, T>,
    c: *mut T,
    c_row: isize,
    is_by_columns: bool,
    is_added: bool,
    is_prefetched: bool,
}

// SAFETY: every task writes to its own rectangle of `C`, and each task is computed once.
unsafe impl<T: Float> Sync for Part<'_, T> {}

impl<T: Float> Part<'_, T> {
    fn compute(&self, threads: usize) {
        let m_chunks = self.a.lanes.div_ceil(self.a.chunk);
        let n_chunks = self.b.lanes.div_ceil(self.b.chunk);
        let num_tasks = m_chunks * n_chunks;
        if threads.min(num_tasks) == 1 {
            for i in 0..m_chunks {
                for j in 0..n_chunks {
                    self.compute_task(i, j);
                }
            }
            return;
        }
        // Each thread begins with a chunk of its own and computes all tasks that need it, so the chunk
        // stays in the cache that is close to the thread. Then it helps with the others.
        let (own_chunks, other_chunks) =
            if self.is_by_columns { (n_chunks, m_chunks) } else { (m_chunks, n_chunks) };
        let next = [const { AtomicUsize::new(0) }; MAX_CHUNKS];
        let threads = threads.min(num_tasks);
        run_tasks(threads, |index| {
            if index > 0 && self.kernel.tuning.needs_performance_core && is_on_efficiency_core() {
                return;
            }
            let first = index * own_chunks / threads;
            for own in (first..own_chunks).chain(0..first) {
                loop {
                    let other = next[own].fetch_add(1, Ordering::Relaxed);
                    if other >= other_chunks {
                        break;
                    }
                    // A different start for each chunk, so that the threads do not wait for each other
                    // to pack the same part of the other operand.
                    let other = (other + own * other_chunks / own_chunks) % other_chunks;
                    if self.is_by_columns {
                        self.compute_task(other, own);
                    } else {
                        self.compute_task(own, other);
                    }
                }
            }
        });
    }

    fn compute_task(&self, i: usize, j: usize) {
        let a = self.a.chunk(i);
        let b = self.b.chunk(j);
        let (first_row, first_column) = (i * self.a.chunk, j * self.b.chunk);
        let block = Block {
            m: self.a.chunk.min(self.a.lanes - first_row),
            n: self.b.chunk.min(self.b.lanes - first_column),
            k: self.a.k,
            a: a.data,
            a_k: a.k,
            a_panel: a.panel,
            b: b.data,
            b_k: b.k,
            b_panel: b.panel,
            // SAFETY: the task begins inside the part.
            c: unsafe { self.c.offset(first_row as isize * self.c_row).add(first_column) },
            c_row: self.c_row,
            accumulate: self.is_added.into(),
            scale: (self.alpha != T::ONE).into(),
            alpha: self.alpha,
            a_lane: a.lane,
            prefetch: self.is_prefetched.into(),
        };
        // SAFETY: the sizes are those of the chunks, whose panels have the layout of the kernel, and
        // no other task has these elements of `C`. The processor has the instructions, because
        // `Float::kernel` returned the kernel.
        unsafe { (self.kernel.block)(&block) };
    }
}
