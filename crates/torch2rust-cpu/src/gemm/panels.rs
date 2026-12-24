// SPDX-License-Identifier: BSD-3-Clause

//! Products of operands that are no matrices in memory, such as the patches of an image.
//!
//! The caller writes the panels that the kernels read ([`super::kernel`]) and divides the work itself.
//! [`PanelKernel::for_each_task`] shares it among the threads.

use super::driver::threads_for;
use super::kernel::{Block, Kernel, padded_k};
use super::tuning::Shape;
use super::{Float, MatRef};
use crate::engine::capability::{get_cpu_capability, is_on_efficiency_core};
use crate::engine::parallel::run_tasks;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use torch2rust_c10::Result;

/// The kernels for products of some shape.
pub(crate) struct PanelKernel<T: 'static>(&'static Kernel<T>);

/// An operand in panels: the lanes of a panel are neighbours, `k` apart lie the next values.
#[derive(Clone, Copy)]
pub(crate) struct Panels<T> {
    pub data: *const T,
    /// The distance between successive values of `k`.
    pub k: isize,
    /// The distance between panels.
    pub panel: isize,
}

impl<T: Float> PanelKernel<T> {
    /// The kernels for `m` rows, `n` columns and sums of `k` products.
    pub fn new(m: usize, n: usize, k: usize) -> PanelKernel<T> {
        let shape = Shape { m, n, k, copies_a: false, copies_b: false };
        PanelKernel(T::kernel(get_cpu_capability(), Some(&shape)))
    }

    /// The rows of `A` in a panel.
    pub fn rows(&self) -> usize {
        self.0.rows
    }

    /// The columns of `B` in a panel.
    pub fn columns(&self) -> usize {
        self.0.columns
    }

    /// How many values of `k` the panels of one product should have at most.
    pub fn k_block(&self) -> usize {
        self.0.tuning.k_block
    }

    /// How many elements of an operand should be packed at a time, so that they stay in a cache that is
    /// close to the thread.
    pub fn packed_elements(&self) -> usize {
        self.0.tuning.packed_elements
    }

    /// The threads for so many multiplications.
    pub fn threads(&self, work: usize) -> usize {
        threads_for(&self.0.tuning, work)
    }

    /// The panels of a matrix that is `lanes` wide, in a buffer where each has room for `k` values.
    pub fn packed(data: *const T, width: usize, k: usize) -> Panels<T> {
        Panels { data, k: width as isize, panel: (width * padded_k(k)) as isize }
    }

    /// The elements that [`PanelKernel::packed`] needs for so many lanes.
    pub fn packed_len(lanes: usize, width: usize, k: usize) -> usize {
        lanes.next_multiple_of(width) * padded_k(k)
    }

    /// Writes the rows of `A` into panels.
    ///
    /// # Safety
    /// `to` has room for [`PanelKernel::packed_len`] elements, which nobody else uses.
    pub unsafe fn pack_a(&self, a: MatRef<'_, T>, to: *mut T) {
        let pack = super::kernel::Pack {
            src: a.as_ptr(),
            src_lane: a.row_stride(),
            src_k: a.column_stride(),
            lanes: a.rows(),
            k: a.columns(),
            dst: to,
        };
        // SAFETY: a `MatRef` can be read, and the caller vouches for the buffer.
        unsafe { (self.0.pack_a)(&pack) };
    }

    /// Writes the columns of `B` into panels.
    ///
    /// # Safety
    /// As for [`PanelKernel::pack_a`].
    pub unsafe fn pack_b(&self, b: MatRef<'_, T>, to: *mut T) {
        let pack = super::kernel::Pack {
            src: b.as_ptr(),
            src_lane: b.column_stride(),
            src_k: b.row_stride(),
            lanes: b.columns(),
            k: b.rows(),
            dst: to,
        };
        // SAFETY: as there.
        unsafe { (self.0.pack_b)(&pack) };
    }

    /// Whether an operand whose values for successive `k` are `stride` elements apart is faster to read
    /// when it is packed.
    pub fn is_far(&self, stride: usize, k: usize) -> bool {
        self.0.tuning.is_far(stride * size_of::<T>(), k, false)
    }

    /// `C = A * B`, or `C += A * B`, with `m` rows, `n` columns and `k` products, none of them 0. The
    /// columns of `C` are neighbours and its rows `c_row` apart.
    ///
    /// # Safety
    /// The operands have the panels that [`PanelKernel::rows`] and [`PanelKernel::columns`] describe.
    /// Nobody else uses `C`.
    pub unsafe fn multiply(
        &self,
        [m, n, k]: [usize; 3],
        a: Panels<T>,
        b: Panels<T>,
        is_added: bool,
        c: *mut T,
        c_row: usize,
    ) {
        let block = Block {
            m,
            n,
            k,
            a: a.data,
            a_k: a.k,
            a_panel: a.panel,
            b: b.data,
            b_k: b.k,
            b_panel: b.panel,
            c,
            c_row: c_row as isize,
            accumulate: is_added.into(),
            scale: 0,
            alpha: T::ONE,
            a_lane: 1,
            prefetch: 0,
        };
        // SAFETY: the caller vouches for the operands, and `Float::kernel` returned the kernel, so the
        // processor has the instructions.
        unsafe { (self.0.block)(&block) };
    }

    /// Calls `f` with every number below `count`, on as many threads as `work` multiplications are
    /// worth. Returns one of the errors, if there are any.
    pub fn for_each_task(
        &self,
        work: usize,
        count: usize,
        f: impl Fn(usize) -> Result<()> + Sync,
    ) -> Result<()> {
        let threads = self.threads(work).min(count);
        if threads <= 1 {
            return (0..count).try_for_each(f);
        }
        let next = AtomicUsize::new(0);
        let failure = Mutex::new(None);
        run_tasks(threads, |index| {
            let needs_other_core =
                || index > 0 && self.0.tuning.needs_performance_core && is_on_efficiency_core();
            loop {
                // A thread that left would fall asleep and wake up on the same kind of core again.
                while needs_other_core() && next.load(Ordering::Relaxed) < count {
                    std::hint::spin_loop();
                }
                let task = next.fetch_add(1, Ordering::Relaxed);
                if task >= count {
                    break;
                }
                if let Err(error) = f(task) {
                    *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                }
            }
        });
        failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }
}
