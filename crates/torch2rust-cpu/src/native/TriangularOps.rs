// SPDX-License-Identifier: BSD-3-Clause

//! The kernels of `tril` and `triu`. The other half of `aten/src/ATen/native/TriangularOps.cpp` is in
//! `torch2rust-aten`.

use super::cpu::lines::Lines;
use super::cpu::loops::{grain, may_overlap, separate_elements};
use crate::dispatch_by_size;
use crate::engine::parallel_for_balanced;
use torch2rust_aten::{Tensor, TensorIteratorConfig};
use torch2rust_c10::{DimVector, Result};

/// Copies the triangle of each matrix that lies on one side of a diagonal, which belongs to it, and
/// sets the rest to zero (`compute_triu_tril`).
pub fn triu_tril_cpu(self_: &Tensor, diagonal: i64, out: &Tensor, is_upper: bool) -> Result<()> {
    if self_.numel() == 0 {
        return Ok(());
    }
    if self_.dtype().is_barebones_unsigned_type() {
        let name = if is_upper { "triu" } else { "tril" };
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(name, self_.dtype()));
    }
    // The original accepts expanded outputs. Lock them through the iterator,
    // and give all overlapping rows to the same worker.
    let operands = TensorIteratorConfig::new()
        .check_mem_overlap(false)
        .resize_outputs(false)
        .add_output(out)
        .add_const_input(self_)
        .build()?;
    let locked = operands.lock()?;
    let (to, from) = (operands.meta(0), operands.meta(1));
    let batch = to.sizes().len() - 2;
    let (rows, columns) = (to.sizes()[batch], to.sizes()[batch + 1]);
    let diagonal = diagonal.clamp(-rows, columns);
    // The matrices are the lines along a dimension that both of theirs are joined to.
    let batches =
        |list: &[i64]| -> DimVector { list[..batch].iter().copied().chain([1]).collect() };
    let [sizes, to_batch, from_batch] = [to.sizes(), to.strides(), from.strides()].map(batches);
    let lines = Lines::new(&sizes, batch, [&to_batch, &from_batch]);
    let step = |strides: &[i64]| [strides[batch] as isize, strides[batch + 1] as isize];
    let (to_steps, from_steps) = (step(to.strides()), step(from.strides()));
    let is_same = locked.data_ptr(0) == locked.data_ptr(1) && to.strides() == from.strides();
    let ptrs = (locked.data_ptr(0), locked.data_ptr(1));
    dispatch_by_size!(to.itemsize(), T => {
        // The rows of all matrices are divided among the threads.
        let height = rows as usize;
        let grain_size = if separate_elements(to) && (is_same || !may_overlap(to, from)) {
            grain::SIMPLE.div_ceil(columns as usize)
        } else { usize::MAX };
        parallel_for_balanced(0..lines.count() * height, grain_size, |range| {
            for matrix in range.start / height..range.end.div_ceil(height) {
                let first = matrix * height;
                let rows = range.start.max(first) - first..range.end.min(first + height) - first;
                lines.for_each(matrix..matrix + 1, |run| {
                    let [to_start, from_start] = run.offsets;
                    for row in rows.start as i64..rows.end as i64 {
                        let to = ptrs.0.get().cast::<T>();
                        let to = to.wrapping_offset(to_start + row as isize * to_steps[0]);
                        let from = ptrs.1.get().cast_const().cast::<T>();
                        let from = from.wrapping_offset(from_start + row as isize * from_steps[0]);
                        // The columns from `cut` on belong to the upper side.
                        let cut = (row + diagonal + i64::from(!is_upper)).clamp(0, columns) as isize;
                        let all = columns as isize;
                        let (kept, cleared) = if is_upper { (cut..all, 0..cut) } else { (0..cut, cut..all) };
                        // SAFETY: the operands are locked, and the loops stay inside them. If they
                        // are the same, nothing is copied.
                        unsafe {
                            if to_steps[1] == 1 && from_steps[1] == 1 && !is_same {
                                std::ptr::copy(
                                    from.wrapping_offset(kept.start),
                                    to.wrapping_offset(kept.start),
                                    kept.len(),
                                );
                            } else if !is_same {
                                for column in kept {
                                    *to.wrapping_offset(column * to_steps[1]) =
                                        *from.wrapping_offset(column * from_steps[1]);
                                }
                            }
                            if to_steps[1] == 1 {
                                let start = to.wrapping_offset(cleared.start);
                                std::slice::from_raw_parts_mut(start, cleared.len()).fill(T::default());
                            } else {
                                for column in cleared {
                                    *to.wrapping_offset(column * to_steps[1]) = T::default();
                                }
                            }
                        }
                    }
                });
            }
        });
    });
    Ok(())
}
