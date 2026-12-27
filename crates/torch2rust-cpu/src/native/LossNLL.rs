// SPDX-License-Identifier: BSD-3-Clause

//! The kernels of the negative log likelihood. The other half of
//! `aten/src/ATen/native/LossNLL.cpp` and `LossNLL2d.cpp` is in `torch2rust-aten`.
//!
//! One function computes the loss of rows and that of images: a row is an image with one place. Half
//! and bfloat16 follow the original cascade summation. Float and double accumulate in f64.

use super::cpu::loops::{Failure, grain};
use super::cpu::vec::Real;
use crate::engine::parallel_for_balanced;
use torch2rust_aten::native::loss_nll::NllLossInputs;
use torch2rust_aten::{KernelOperands, Reduction, Tensor, at_dispatch, at_dispatch_opmath};
use torch2rust_c10::{Access, Error, Result, SharedPtr, TensorMeta, torch_error};

/// The operands and how to find a place in them.
struct Places<'a> {
    inputs: &'a NllLossInputs<'a>,
    /// The input, or its gradient, with a row for each batch.
    input: SharedPtr,
    /// The distances between neighbouring batches, classes, rows and columns.
    input_strides: [isize; 4],
    target: SharedPtr,
    target_strides: [isize; 3],
    weight: Option<SharedPtr>,
    batches: usize,
    classes: i64,
    /// Rows and columns of an image.
    size: [usize; 2],
}

fn stride(meta: &TensorMeta, dim: usize) -> isize {
    meta.strides().get(dim).map_or(0, |stride| *stride as isize)
}

impl<'a> Places<'a> {
    /// `input` is the operand that has the classes. The target and the weight follow the operands of
    /// the caller.
    fn new(
        inputs: &'a NllLossInputs<'a>,
        locked: &crate::native::cpu::opmath::MathOperands<'_>,
        [input, target]: [usize; 2],
    ) -> Places<'a> {
        let (meta, target_meta) = (locked.meta(input), locked.meta(target));
        let sizes = meta.sizes();
        let (batches, classes, size, input_strides) = match *sizes {
            [classes] => (1, classes, [1, 1], [0, stride(meta, 0), 0, 0]),
            [batches, classes] => {
                (batches as usize, classes, [1, 1], [stride(meta, 0), stride(meta, 1), 0, 0])
            }
            [batches, classes, rows, columns] => (
                batches as usize,
                classes,
                [rows as usize, columns as usize],
                [0, 1, 2, 3].map(|dim| stride(meta, dim)),
            ),
            _ => unreachable!("the shape function has checked the number of dimensions"),
        };
        Places {
            inputs,
            input: locked.ptr(input),
            input_strides,
            target: locked.ptr(target),
            target_strides: [0, 1, 2].map(|dim| stride(target_meta, dim)),
            weight: inputs.weight.as_ref().map(|_| locked.ptr(target + 1)),
            batches,
            classes,
            size,
        }
    }

    /// Calls `f(batch, row, column, class, weight)` for every target of a batch that counts, and
    /// `ignored(batch, row, column)` for the others.
    #[inline(always)]
    fn for_each<T: Real, Target: Copy + Into<i64>>(
        &self,
        batch: usize,
        mut f: impl FnMut(isize, isize, isize, isize, T),
        mut ignored: impl FnMut(isize, isize, isize),
    ) -> std::result::Result<(), i64> {
        let batch = batch as isize;
        for row in 0..self.size[0] as isize {
            for column in 0..self.size[1] as isize {
                let [a, b, c] = self.target_strides;
                let target = self.target.get().cast_const().cast::<Target>();
                // SAFETY: the operands are locked, and the loops stay inside them.
                let class: i64 =
                    unsafe { *target.wrapping_offset(batch * a + row * b + column * c) }.into();
                if class == self.inputs.ignore_index {
                    ignored(batch, row, column);
                    continue;
                }
                if class < 0 || class >= self.classes {
                    return Err(class);
                }
                // SAFETY: the weight is contiguous and has a number for each class.
                let weight = self.weight.map_or(T::ONE, |weight| unsafe {
                    *weight.get().cast_const().cast::<T>().offset(class as isize)
                });
                f(batch, row, column, class as isize, weight);
            }
        }
        Ok(())
    }

    /// The place of a class in the input.
    #[inline(always)]
    fn place<T>(&self, batch: isize, row: isize, column: isize, class: isize) -> *mut T {
        let [a, b, c, d] = self.input_strides;
        let offset = batch * a + class * b + row * c + column * d;
        self.input.get().cast::<T>().wrapping_offset(offset)
    }

    fn places_of_batch(&self) -> usize {
        self.size[0] * self.size[1]
    }
}

#[cold]
fn out_of_bounds(class: i64) -> Error {
    torch_error!(Index, "Target {class} is out of bounds.")
}

/// Runs code for the types of the input and of the target.
macro_rules! with_types {
    ($inputs:expr, $name:literal, $T:ident, $Target:ident => $body:expr) => {
        at_dispatch_opmath!($inputs.input.dtype(), $name, $T => {
            at_dispatch!($inputs.target.dtype(), $name, [Long: i64, Byte: u8], $Target => $body)
        })
    };
}

/// PyTorch rounds the product and each partial sum to the input type.
fn cascade_sum<T: Real, Target: Copy + Into<i64>>(places: &Places<'_>) -> Result<(T, T)> {
    const LEVELS: usize = 8;
    let dtype = places.inputs.input.dtype();
    let round = |x: T| super::cpu::opmath::round(x, dtype);
    let width = places.size[1];
    let map_size = places.places_of_batch();
    let count = places.batches * map_size;
    let bits = usize::BITS - count.saturating_sub(1).leading_zeros();
    let power = (bits as usize / LEVELS).max(4);
    let mask = (1usize << power) - 1;
    let mut losses = [T::ZERO; LEVELS];
    let mut weights = [T::ZERO; LEVELS];
    let mut ignored = 0usize;
    for batch in 0..places.batches {
        let add = |batch, row, column, class, weight: T| {
            // SAFETY: the operands are locked and for_each checked the class.
            let x = unsafe { *places.place::<T>(batch, row, column, class) };
            losses[0] = round(losses[0] - round(x * weight));
            if places.weight.is_some() {
                weights[0] = round(weights[0] + weight);
            }
            // Carry after index zero and each boundary, unless that target was ignored.
            let mut index = batch as usize * map_size + row as usize * width + column as usize;
            for level in 1..LEVELS {
                if index & mask != 0 {
                    break;
                }
                for sums in [&mut losses, &mut weights] {
                    sums[level] = round(sums[level] + sums[level - 1]);
                    sums[level - 1] = T::ZERO;
                }
                index >>= power;
            }
        };
        places.for_each::<T, Target>(batch, add, |_, _, _| ignored += 1).map_err(out_of_bounds)?;
    }
    let sum = |values: [T; LEVELS]| values.into_iter().fold(T::ZERO, |a, b| round(a + b));
    let total = if places.weight.is_some() {
        sum(weights)
    } else {
        round(T::from_f64((count - ignored) as f64))
    };
    Ok((sum(losses), total))
}

pub fn nll_loss_out_frame(
    inputs: &NllLossInputs,
    output: &Tensor,
    total_weight: &Tensor,
) -> Result<()> {
    let tensors = [
        (output, Access::Write),
        (total_weight, Access::Write),
        (&inputs.input, Access::Read),
        (inputs.target, Access::Read),
    ];
    let weight = inputs.weight.as_ref().map(|weight| (weight, Access::Read));
    let operands = KernelOperands::new(tensors.into_iter().chain(weight));
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let places = Places::new(inputs, &locked, [2, 3]);
    // The strides of the losses, which have no classes. A row without a batch has one loss.
    let output_strides = [0, 1, 2].map(|dim| stride(operands.meta(0), dim));
    let (output, total) = (locked.ptr(0), locked.ptr(1));
    let is_per_place = inputs.reduction == Reduction::None && operands.meta(0).dim() > 0;
    with_types!(inputs, "nll_loss_out_frame", T, Target => {
        // SAFETY: the operands are locked, and these are their places.
        let write = |place: *mut u8, value: T| unsafe { place.cast::<T>().write(value) };
        if is_per_place {
            let failure = Failure::default();
            let grain_size = grain::SIMPLE.div_ceil(places.places_of_batch().max(1));
            parallel_for_balanced(0..places.batches, grain_size, |batches| {
                for batch in batches {
                    let loss = |batch: isize, row: isize, column: isize, value: T| {
                        let [a, b, c] = output_strides;
                        let offset = batch * a + row * b + column * c;
                        write(output.get().cast::<T>().wrapping_offset(offset).cast(), value);
                    };
                    let result = places.for_each::<T, Target>(
                        batch,
                        |batch, row, column, class, weight| {
                            // SAFETY: the class was checked.
                            let x = unsafe { *places.place::<T>(batch, row, column, class) };
                            loss(batch, row, column, -x * weight);
                        },
                        |batch, row, column| loss(batch, row, column, T::ZERO),
                    );
                    if let Err(class) = result {
                        return failure.set(out_of_bounds(class));
                    }
                }
            });
            write(total.get(), T::ZERO);
            return failure.into_result();
        }
        let is_mean = inputs.reduction == Reduction::Mean;
        if inputs.input.dtype().is_reduced_floating_type() {
            let (sum, weights) = cascade_sum::<T, Target>(&places)?;
            write(output.get(), if is_mean { sum / weights } else { sum });
            write(total.get(), weights);
            return Ok(());
        }
        let (mut sum, mut weights) = (0.0, 0.0);
        for batch in 0..places.batches {
            let add = |batch, row, column, class, weight: T| {
                // SAFETY: the class was checked.
                let x: T = unsafe { *places.place::<T>(batch, row, column, class) };
                sum -= x.to_f64() * weight.to_f64();
                weights += weight.to_f64();
            };
            places.for_each::<T, Target>(batch, add, |_, _, _| {}).map_err(out_of_bounds)?;
        }
        write(output.get(), T::from_f64(if is_mean { sum / weights } else { sum }));
        // Also without a reduction, for a single row without a batch.
        write(total.get(), T::from_f64(weights));
        Ok(())
    })
}

/// The gradient of the input is zero already.
pub fn nll_loss_backward_out_frame(
    inputs: &NllLossInputs,
    grad_output: &Tensor,
    total_weight: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let tensors = [
        (grad_input, Access::Write),
        (grad_output, Access::Read),
        (total_weight, Access::Read),
        (inputs.target, Access::Read),
    ];
    let weight = inputs.weight.as_ref().map(|weight| (weight, Access::Read));
    let operands = KernelOperands::new(tensors.into_iter().chain(weight));
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let places = Places::new(inputs, &locked, [0, 3]);
    let grad_strides = [0, 1, 2].map(|dim| stride(operands.meta(1), dim));
    let is_per_place = inputs.reduction == Reduction::None && operands.meta(0).dim() > 1;
    let (grad, total) = (locked.ptr(1), locked.ptr(2));
    with_types!(inputs, "nll_loss_backward_out_frame", T, Target => {
        // SAFETY: the operands are locked, and these are their places.
        let read = |ptr: SharedPtr, offset: isize| unsafe {
            *ptr.get().cast_const().cast::<T>().wrapping_offset(offset)
        };
        let shared = match inputs.reduction {
            Reduction::Mean => read(grad, 0) / read(total, 0),
            _ if is_per_place => T::ZERO,
            _ => read(grad, 0),
        };
        let failure = Failure::default();
        let grain_size = grain::SIMPLE.div_ceil(places.places_of_batch().max(1));
        parallel_for_balanced(0..places.batches, grain_size, |batches| {
            for batch in batches {
                let set = |batch, row, column, class, weight: T| {
                    let [a, b, c] = grad_strides;
                    let offset = batch * a + row * b + column * c;
                    let grad = if is_per_place { read(grad, offset) } else { shared };
                    // SAFETY: the class was checked, and each batch has its own places.
                    unsafe { places.place::<T>(batch, row, column, class).write(-weight * grad) };
                };
                if let Err(class) = places.for_each::<T, Target>(batch, set, |_, _, _| {}) {
                    return failure.set(out_of_bounds(class));
                }
            }
        });
        failure.into_result()
    })
}
