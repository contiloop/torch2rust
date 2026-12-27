// SPDX-License-Identifier: BSD-3-Clause

//! Plane rotations, collected over many sweeps of a QR iteration and applied together.
//!
//! A sweep changes all columns of the matrix of vectors. Many sweeps at once can stay in a few rows that
//! fit into the cache, and the threads share the rows (F. G. Van Zee, R. A. van de Geijn and
//! G. Quintana-Ortí, Restructuring the tridiagonal and bidiagonal QR algorithms for performance, ACM Trans.
//! Math. Softw. 40, 2014).

use super::field::{Field, Real};
use super::matrix::Mat;
use crate::engine::parallel_for;
use crate::native::cpu::vec::{Isa, Kernel, with_isa};
use torch2rust_c10::SharedPtr;

/// `[c, s; -s, c] [f, g] = [r, 0]`
pub(super) fn rotation<R: Real>(f: R, g: R) -> (R, R, R) {
    if g == R::ZERO {
        return (R::ONE, R::ZERO, f);
    }
    if f == R::ZERO {
        return (R::ZERO, R::ONE.copysign(g), g.abs());
    }
    let square = f * f + g * g;
    let small = R::SAFE_MIN / R::EPSILON;
    let length = if square > small && square < R::ONE / small { square.sqrt() } else { f.hypot(g) };
    let r = length.copysign(f);
    (f.abs() / length, g / r, r)
}

/// Rotations of neighbouring columns: `x' = c x + s y` and `y' = c y - s x` for the columns `x` and `y`
/// at `first + i` and `first + i + 1`.
struct Sweep {
    first: usize,
    /// Where the rotations are in the list. The first one belongs to the first pair of columns.
    start: usize,
    len: usize,
    /// Whether they are applied from the last pair to the first.
    backward: bool,
}

/// Rotations that wait.
pub(super) struct Sweeps<R> {
    rotations: Vec<(R, R)>,
    sweeps: Vec<Sweep>,
}

/// So many wait at most, for each column of the matrix.
const PER_COLUMN: usize = 32;

/// The rows that a thread changes at the same time have this many bytes in each column.
const SLAB_BYTES: usize = 64;

impl<R: Real> Sweeps<R> {
    pub fn new() -> Sweeps<R> {
        Sweeps { rotations: Vec::new(), sweeps: Vec::new() }
    }

    /// Adds a sweep whose rotations are listed from the first pair of columns to the last.
    pub fn push(&mut self, first: usize, rotations: &[(R, R)], backward: bool) {
        let start = self.rotations.len();
        self.rotations.extend_from_slice(rotations);
        self.sweeps.push(Sweep { first, start, len: rotations.len(), backward });
    }

    /// Applies the rotations if there are enough of them.
    pub fn apply_some<T: Field<Real = R>>(&mut self, z: Mat<'_, T>) {
        if self.rotations.len() >= PER_COLUMN * z.columns() {
            self.apply(z);
        }
    }

    pub fn apply<T: Field<Real = R>>(&mut self, mut z: Mat<'_, T>) {
        if self.rotations.is_empty() || z.rows() == 0 {
            return;
        }
        let (columns, stride) = (z.columns(), z.stride());
        let parts = size_of::<T>() / size_of::<R>();
        let (rows, stride) = (z.rows() * parts, stride * parts);
        let slab = SLAB_BYTES / size_of::<R>();
        let data = SharedPtr::new(z.as_mut_ptr().cast());
        let work = self.rotations.len() * slab * 6;
        parallel_for(0..rows.div_ceil(slab), (1 << 16) / work.max(1), |slabs| {
            let mut buffer = vec![R::ZERO; columns * slab];
            for index in slabs {
                let start = index * slab;
                let len = slab.min(rows - start);
                let first = data.get().cast::<R>().wrapping_add(start);
                for (j, to) in buffer.chunks_exact_mut(slab).enumerate() {
                    // SAFETY: each thread has rows of its own.
                    let from = unsafe { std::slice::from_raw_parts(first.add(j * stride), len) };
                    to[..len].copy_from_slice(from);
                }
                rotate_slab(&mut buffer, slab, self);
                for (j, from) in buffer.chunks_exact(slab).enumerate() {
                    // SAFETY: as above.
                    let to = unsafe { std::slice::from_raw_parts_mut(first.add(j * stride), len) };
                    to.copy_from_slice(&from[..len]);
                }
            }
        });
        self.rotations.clear();
        self.sweeps.clear();
    }
}

struct Rotate<'a, R, const N: usize> {
    buffer: &'a mut [R],
    sweeps: &'a Sweeps<R>,
}

impl<R: Real, const N: usize> Kernel for Rotate<'_, R, N> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let columns = self.buffer.len() / N;
        let data = self.buffer.as_mut_ptr().cast::<[R; N]>();
        for sweep in &self.sweeps.sweeps {
            assert!(sweep.first + sweep.len < columns);
            let rotations = &self.sweeps.rotations[sweep.start..sweep.start + sweep.len];
            // SAFETY: checked above that the columns exist.
            unsafe {
                // The column that belongs to two rotations stays in registers.
                if sweep.backward {
                    let mut y = *data.add(sweep.first + sweep.len);
                    for (i, (c, s)) in rotations.iter().enumerate().rev() {
                        let x = *data.add(sweep.first + i);
                        let (mut new_x, mut new_y) = (x, y);
                        let mut k = 0;
                        while k < N {
                            new_x[k] = *c * x[k] + *s * y[k];
                            new_y[k] = *c * y[k] - *s * x[k];
                            k += 1;
                        }
                        *data.add(sweep.first + i + 1) = new_y;
                        y = new_x;
                    }
                    *data.add(sweep.first) = y;
                } else {
                    let mut x = *data.add(sweep.first);
                    for (i, (c, s)) in rotations.iter().enumerate() {
                        let y = *data.add(sweep.first + i + 1);
                        let (mut new_x, mut new_y) = (x, y);
                        let mut k = 0;
                        while k < N {
                            new_x[k] = *c * x[k] + *s * y[k];
                            new_y[k] = *c * y[k] - *s * x[k];
                            k += 1;
                        }
                        *data.add(sweep.first + i) = new_x;
                        x = new_y;
                    }
                    *data.add(sweep.first + sweep.len) = x;
                }
            }
        }
    }
}

/// Applies all sweeps to a buffer whose columns have `rows` elements, 8 or 16.
fn rotate_slab<R: Real>(buffer: &mut [R], rows: usize, sweeps: &Sweeps<R>) {
    match rows {
        8 => with_isa(Rotate::<R, 8> { buffer, sweeps }),
        16 => with_isa(Rotate::<R, 16> { buffer, sweeps }),
        _ => unreachable!("a slab has {SLAB_BYTES} bytes"),
    }
}
