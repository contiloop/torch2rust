// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/AvgPoolKernel.cpp (missing: 3d pooling, half precision and integers, loops for channels last)
//   partial aten/src/ATen/native/cpu/AdaptiveAvgPoolKernel.cpp (missing: 3d pooling, half precision, loops for channels last)

//! The mean of each window of an image. `avg_pool2d` and `adaptive_avg_pool2d` only differ in their
//! windows.

use super::loops::grain;
use super::max_pool_kernel::images;
use super::vec::Real;
use crate::engine::parallel_for;
use torch2rust_aten::native::pool::{Averages, Window};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_floating_types};
use torch2rust_c10::{Access, Result};

/// The windows of all elements of an image of the output.
struct Windows {
    rows: Vec<Window>,
    columns: Vec<Window>,
    divisor: Option<i64>,
}

impl Windows {
    fn new(averages: &Averages, image: [usize; 2], output: [usize; 2]) -> Windows {
        let along = |dim: usize| averages.windows(dim, image[dim] as i64, output[dim] as i64);
        let divisor = match averages {
            Averages::Fixed { divisor, .. } => *divisor,
            Averages::Adaptive => None,
        };
        Windows { rows: along(0), columns: along(1), divisor }
    }

    /// Elements that all windows together have.
    fn work(&self) -> usize {
        let sum = |windows: &[Window]| windows.iter().map(|w| (w.end - w.start) as usize).sum();
        let [rows, columns]: [usize; 2] = [sum(&self.rows), sum(&self.columns)];
        (rows * columns).max(1)
    }

    /// Calls `f` with the place of each element of the output, its window and the divisor.
    #[inline(always)]
    fn for_each<T: Real>(&self, mut f: impl FnMut(usize, &Window, &Window, T)) {
        for (y, row) in self.rows.iter().enumerate() {
            for (x, column) in self.columns.iter().enumerate() {
                let divisor = self.divisor.unwrap_or(row.count * column.count);
                f(y * self.columns.len() + x, row, column, T::from_f64(divisor as f64));
            }
        }
    }
}

/// `avg_pool2d` and `adaptive_avg_pool2d`.
pub fn avg_pool2d_kernel_impl(averages: &Averages, input: &Tensor, out: &Tensor) -> Result<()> {
    let operands = KernelOperands::new([(input, Access::Read), (out, Access::Write)]);
    let locked = operands.lock()?;
    let (_, image) = images(operands.meta(0));
    let (count, output) = images(operands.meta(1));
    let windows = Windows::new(averages, image, output);
    let (area, out_area) = (image[0] * image[1], output[0] * output[1]);
    let ptrs = [0, 1].map(|arg| locked.ptr(arg));
    at_dispatch_floating_types!(operands.meta(0).dtype(), "avg_pool2d", T => {
        parallel_for(0..count, grain::SIMPLE.div_ceil(windows.work()), |range| {
            for index in range {
                // SAFETY: the operands are locked and contiguous, and this image belongs to this thread.
                let (input, out) = unsafe {
                    (
                        std::slice::from_raw_parts(ptrs[0].get().cast::<T>().add(index * area), area),
                        std::slice::from_raw_parts_mut(
                            ptrs[1].get().cast::<T>().add(index * out_area),
                            out_area,
                        ),
                    )
                };
                windows.for_each(|place, row, column, divisor: T| {
                    let mut sum = T::ZERO;
                    for y in row.start as usize..row.end as usize {
                        let line = &input[y * image[1]..][column.start as usize..column.end as usize];
                        line.iter().for_each(|value| sum += *value);
                    }
                    let is_empty = row.start == row.end || column.start == column.end;
                    out[place] = if is_empty { T::ZERO } else { sum / divisor };
                });
            }
        });
        Ok(())
    })
}

/// The gradients of both. Each element of the output shares its gradient among its window.
pub fn avg_pool2d_backward_kernel_impl(
    averages: &Averages,
    grad_output: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let operands = KernelOperands::new([(grad_output, Access::Read), (grad_input, Access::Write)]);
    let locked = operands.lock()?;
    let (_, output) = images(operands.meta(0));
    let (count, image) = images(operands.meta(1));
    let windows = Windows::new(averages, image, output);
    let (area, out_area) = (image[0] * image[1], output[0] * output[1]);
    let ptrs = [0, 1].map(|arg| locked.ptr(arg));
    at_dispatch_floating_types!(operands.meta(0).dtype(), "avg_pool2d_backward", T => {
        parallel_for(0..count, grain::SIMPLE.div_ceil(windows.work()), |range| {
            for index in range {
                // SAFETY: as in `avg_pool2d_kernel_impl`.
                let (grad, out) = unsafe {
                    (
                        std::slice::from_raw_parts(
                            ptrs[0].get().cast::<T>().add(index * out_area),
                            out_area,
                        ),
                        std::slice::from_raw_parts_mut(ptrs[1].get().cast::<T>().add(index * area), area),
                    )
                };
                out.fill(T::ZERO);
                windows.for_each(|place, row, column, divisor: T| {
                    let share = grad[place] / divisor;
                    for y in row.start as usize..row.end as usize {
                        let line = &mut out[y * image[1]..][column.start as usize..column.end as usize];
                        line.iter_mut().for_each(|value| *value += share);
                    }
                });
            }
        });
        Ok(())
    })
}
