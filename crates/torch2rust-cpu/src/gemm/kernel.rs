// SPDX-License-Identifier: BSD-3-Clause

//! What a set of kernels provides, and the memory layouts that the kernels and the driver share.
//!
//! The driver divides a product into blocks as in GotoBLAS and BLIS. In a block, `A` is a row of
//! panels and `B` is another, and both are read along `k`:
//!
//! - A panel of `A` holds [`Kernel::rows`] neighbouring rows, a panel of `B` [`Kernel::columns`]
//!   neighbouring columns. The last panel may hold fewer. These rows or columns are the *lanes*
//!   of the panel.
//! - For one `k`, the lanes of a panel are adjacent in memory. A panel of `A` is exempt when the
//!   kernel says so in [`Kernel::reads_any_rows`].
//!
//! A packed operand has this layout by construction, with the values of successive `k` next to each
//! other. An operand whose lanes are adjacent already is read where it is.

use super::Float;
use crate::native::cpu::transpose::transpose_rows;
use std::mem::offset_of;

/// One block: `C = alpha * A * B`, or `C += alpha * A * B` if `accumulate` is not 0.
///
/// The kernels in assembly read the fields by their offset. Strides count elements.
///
/// # Safety
/// A kernel may be called with a block when
/// - `m`, `n` and `k` are not 0,
/// - row `i` of panel `p` of `A` for `k = l` can be read at `a + p * a_panel + l * a_k + i * a_lane`,
/// - column `j` of panel `p` of `B` for `k = l` can be read at `b + p * b_panel + l * b_k + j`,
/// - element `(i, j)` of `C` is at `c + i * c_row + j`, and can be read and written while nobody else
///   uses it, and
/// - `scale` is 0 only if `alpha` is 1.
#[repr(C)]
pub struct Block<T> {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: *const T,
    pub a_k: isize,
    pub a_panel: isize,
    pub b: *const T,
    pub b_k: isize,
    pub b_panel: isize,
    pub c: *mut T,
    pub c_row: isize,
    pub accumulate: usize,
    pub scale: usize,
    pub alpha: T,
    pub a_lane: isize,
    /// Whether `C` is too large to be in a cache already. A kernel may then fetch it ahead.
    pub prefetch: usize,
}

/// The offsets that the assembly in `sme2` reads. The first eleven fields are eight bytes each.
const _: () = {
    assert!(offset_of!(Block<f32>, accumulate) == 88 && offset_of!(Block<f64>, accumulate) == 88);
    assert!(offset_of!(Block<f32>, scale) == 96 && offset_of!(Block<f64>, scale) == 96);
    assert!(offset_of!(Block<f32>, alpha) == 104 && offset_of!(Block<f64>, alpha) == 104);
    assert!(offset_of!(Block<f32>, prefetch) == 120 && offset_of!(Block<f64>, prefetch) == 120);
};

/// Copies lanes into panels. Strides count elements.
///
/// The value of lane `i` for `k = l` goes from `src + i * src_lane + l * src_k` to panel
/// `i / width`, which starts at a multiple of `width * padded_k(k)` from `dst`, and there to
/// `l * width + i % width`. `width` belongs to the function.
///
/// # Safety
/// A packing function may be called when all those places can be read or written, and `dst` has
/// room for whole panels. It may write anything to the unused places of its panels.
#[repr(C)]
pub struct Pack<T> {
    pub src: *const T,
    pub src_lane: isize,
    pub src_k: isize,
    pub lanes: usize,
    pub k: usize,
    pub dst: *mut T,
}

/// The number of values of `k` for which a packed panel has room. The packing functions write four
/// at a time.
pub const fn padded_k(k: usize) -> usize {
    k.next_multiple_of(4)
}

/// The kernels of one processor level for one type, and the sizes at which they work best.
pub struct Kernel<T: 'static> {
    /// Rows of a panel of `A`.
    pub rows: usize,
    /// Columns of a panel of `B`.
    pub columns: usize,
    /// Columns of a vector. A panel of `B` with fewer columns is as fast if it has whole vectors.
    pub vector: usize,
    /// Whether the rows of a panel of `A` may be apart in memory, so that `A` needs no packing.
    pub reads_any_rows: bool,
    /// Computes a block.
    pub block: unsafe extern "C" fn(&Block<T>),
    /// Packs `A`, in panels of `rows` lanes.
    pub pack_a: unsafe fn(&Pack<T>),
    /// Packs `B`, in panels of `columns` lanes.
    pub pack_b: unsafe fn(&Pack<T>),
    pub tuning: super::tuning::Tuning,
}

/// The most lanes of a panel that [`pack`] writes.
const MAX_LANES: usize = 48;

/// Bytes that a processor of x86 fetches together.
const CACHE_LINE: usize = 64;

/// How many values of `k` before their use lanes are fetched that are copied one row at a time.
const ROWS_AHEAD: usize = 8;

/// Asks for the cache line of a number, which will be needed soon. It does nothing on processors for
/// which that was not measured.
///
/// # Safety
/// The number can be read.
#[inline(always)]
pub unsafe fn prefetch<T>(from: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every processor of this target has the instruction, and it changes nothing.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(from.cast());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = from;
}

/// Packs lanes with any strides. Those that are contiguous in memory in one of the two directions, as in
/// nearly every tensor, are copied or transposed by whole vectors.
///
/// # Safety
/// The requirements of [`Pack`] hold for panels of `width` lanes, of which there are at most
/// [`MAX_LANES`].
#[inline(always)]
pub unsafe fn pack<T: Float>(pack: &Pack<T>, width: usize) {
    let &Pack { src, src_lane, src_k, lanes, k, dst } = pack;
    if src_k != 1 && src_lane != 1 {
        // SAFETY: passed on.
        return unsafe { pack_any(pack, width) };
    }
    for first in (0..lanes).step_by(width) {
        let lanes = width.min(lanes - first);
        let lane = |i: usize| src.wrapping_offset((first + i) as isize * src_lane);
        // SAFETY: the offsets are those that the caller vouches for.
        unsafe {
            let dst = dst.add(first * padded_k(k));
            if src_k == 1 {
                let mut rows = [src; MAX_LANES];
                rows[..lanes].iter_mut().enumerate().for_each(|(i, row)| *row = lane(i));
                transpose_rows(&rows[..lanes], k, dst, width);
            } else if lanes == width {
                for l in 0..k {
                    let src = lane(0).offset(l as isize * src_k);
                    // Rows that lie far apart are not expected by the processor.
                    if l + ROWS_AHEAD < k {
                        let ahead = src.offset(ROWS_AHEAD as isize * src_k);
                        for i in (0..width).step_by(CACHE_LINE / size_of::<T>()) {
                            prefetch(ahead.add(i));
                        }
                    }
                    // The compiler knows the width and makes a few moves of this.
                    std::ptr::copy_nonoverlapping(src, dst.add(l * width), width);
                }
            } else {
                for l in 0..k {
                    let src = lane(0).offset(l as isize * src_k);
                    (0..lanes).for_each(|i| *dst.add(l * width + i) = *src.add(i));
                }
            }
        }
    }
}

/// Packs lanes with any strides, one element at a time.
///
/// # Safety
/// The requirements of [`Pack`] hold for panels of `width` lanes.
pub unsafe fn pack_any<T: Float>(pack: &Pack<T>, width: usize) {
    for first in (0..pack.lanes).step_by(width) {
        let lanes = width.min(pack.lanes - first);
        // SAFETY: the offsets are those that the caller vouches for.
        unsafe {
            let src = pack.src.offset(first as isize * pack.src_lane);
            let dst = pack.dst.add(first * padded_k(pack.k));
            for l in 0..pack.k {
                let src = src.offset(l as isize * pack.src_k);
                let dst = dst.add(l * width);
                for i in 0..lanes {
                    *dst.add(i) = *src.offset(i as isize * pack.src_lane);
                }
            }
        }
    }
}
