// SPDX-License-Identifier: BSD-3-Clause

//! The kernel of `embedding_dense_backward`. The other half of `aten/src/ATen/native/Embedding.cpp` is
//! in `torch2rust-aten`.

use super::cpu::loops::grain;
use super::cpu::vec::functional::{inlined, map};
use super::cpu::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::{get_num_threads, parallel_for};
use std::ops::Range;
use torch2rust_aten::native::embedding::EmbeddingGrads;
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_opmath};
use torch2rust_c10::{Access, Result, ScalarType, SharedPtr};

/// Adds a part of the rows of a matrix to the rows of a table that `places` names.
struct AddRows<'a, T> {
    dtype: ScalarType,
    from: SharedPtr,
    to: SharedPtr,
    width: usize,
    /// Where each row goes, or nothing.
    places: &'a [Option<usize>],
    /// The factor of each row of the table.
    scales: Option<&'a [T]>,
    /// The rows of the table and the columns that belong to this thread.
    rows: Range<usize>,
    columns: Range<usize>,
}

impl<T: Real> Kernel for AddRows<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let AddRows { dtype, from, to, width, places, scales, rows, columns } = self;
        let at = |start: SharedPtr, row: usize| {
            start.get().cast::<T>().wrapping_add(row * width + columns.start)
        };
        for (i, place) in places.iter().enumerate() {
            let Some(row) = place.filter(|row| rows.contains(row)) else { continue };
            let (from, to) = (at(from, i).cast_const(), at(to, row));
            // SAFETY: the kernel holds the locks of both matrices, which have so many columns and at least
            // so many rows. No other thread writes these columns of these rows.
            unsafe {
                let both = [to.cast_const(), from];
                match scales {
                    Some(scales) => {
                        let scale = T::Vec::<I>::splat(scales[row]);
                        map(
                            to,
                            both,
                            columns.len(),
                            inlined!(|[sum, x]: [T::Vec<I>; 2]| x.mul_add(scale, sum)),
                        );
                    }
                    None => {
                        map(to, both, columns.len(), inlined!(|[sum, x]: [T::Vec<I>; 2]| sum + x))
                    }
                }
                if dtype.is_reduced_floating_type() {
                    for i in 0..columns.len() {
                        *to.add(i) = super::cpu::opmath::round(*to.add(i), dtype);
                    }
                }
            }
        }
    }
}

/// The row of the table for each row of the gradient. The original also ignores those that the table
/// does not have, unless it counts them, in which case it writes to memory that is not its own.
///
/// # Safety
/// `indices` has `count` numbers of the type.
unsafe fn read_places(
    indices: SharedPtr,
    dtype: ScalarType,
    count: usize,
    rows: usize,
    padding_idx: i64,
) -> Vec<Option<usize>> {
    let place = |i: usize| {
        // SAFETY: passed on.
        let index = unsafe {
            match dtype {
                ScalarType::Int => i64::from(*indices.get().cast::<i32>().add(i)),
                _ => *indices.get().cast::<i64>().add(i),
            }
        };
        usize::try_from(index).ok().filter(|row| *row < rows && index != padding_idx)
    };
    (0..count).map(place).collect()
}

pub fn embedding_dense_backward_cpu(inputs: &EmbeddingGrads, out: &Tensor) -> Result<()> {
    let EmbeddingGrads { grad, indices, padding_idx, scale_grad_by_freq } = *inputs;
    let tensors = [(out, Access::Write), (grad, Access::Read), (indices, Access::Read)];
    let operands = KernelOperands::new(tensors);
    let (rows, width) = (out.try_size(0)? as usize, out.try_size(1)? as usize);
    let count = indices.numel() as usize;
    if !grad.dtype().is_floating_type() {
        use torch2rust_c10::Scalar;
        use torch2rust_c10::type_cast::Cast;
        let dtype = grad.dtype();
        let mut locked = operands.lock()?;
        // SAFETY: the checked indices are contiguous and locked for the whole read.
        let places =
            unsafe { read_places(locked.ptr(2), indices.dtype(), count, rows, padding_idx) };
        if places.iter().all(Option::is_none) {
            return Ok(());
        }
        if dtype.is_complex_type() {
            use torch2rust_c10::{Complex, convert, f16};
            return torch2rust_aten::at_dispatch!(dtype,"add_stub",[ComplexHalf:Complex<f16>,ComplexFloat:Complex<f32>,ComplexDouble:Complex<f64>],T => {
                let values=locked.to_vec::<T>(1)?;
                let result=locked.slice_mut::<T>(0)?;
                let mut counts=vec![0usize;rows];
                if scale_grad_by_freq { places.iter().flatten().for_each(|&r| counts[r]+=1); }
                for (source, row) in places.into_iter().enumerate() {
                    let Some(row)=row else {continue};
                    let scale=1.0/counts[row].max(1) as f64;
                    for j in 0..width {
                        let dst=&mut result[row*width+j];
                        let z:Complex<f64>=convert(values[source*width+j]);
                        *dst=convert(convert::<Complex<f64>,_>(*dst)+Complex::new(z.re*scale,z.im*scale));
                    }
                }
                Ok(())
            });
        }
        return torch2rust_aten::at_dispatch_integral_types!(dtype, "add_stub", [Bool: bool], T => {
            let values = locked.to_vec::<T>(1)?;
            let result = locked.slice_mut::<T>(0)?;
            let mut counts = vec![0usize; rows];
            if scale_grad_by_freq {
                places.iter().flatten().for_each(|&row| counts[row] += 1);
            }
            for (i, place) in places.into_iter().enumerate() {
                let Some(row) = place else { continue };
                // The original casts 1 / frequency to the table dtype.
                if counts[row] > 1 && dtype != ScalarType::Bool { continue; }
                for j in 0..width {
                    let dst = &mut result[row * width + j];
                    let a = i64::from_scalar((*dst).into());
                    let b = i64::from_scalar(values[i * width + j].into());
                    *dst = T::from_scalar(Scalar::Long(a.wrapping_add(b)));
                }
            }
            Ok(())
        });
    }
    at_dispatch_opmath!(grad.dtype(), "embedding_dense_backward_cpu", T => {
        let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
        let (to, from) = (locked.ptr(0), locked.ptr(1));
        // SAFETY: the operand is locked and contiguous, and has this type and so many elements.
        let places =
            unsafe { read_places(locked.ptr(2), indices.dtype(), count, rows, padding_idx) };
        let scales = scale_grad_by_freq.then(|| {
            let mut counts = vec![0u32; rows];
            places.iter().flatten().for_each(|row| counts[*row] += 1);
            let scale = |count: u32| T::from_f64(1.0 / f64::from(count.max(1)));
            counts.into_iter().map(scale).collect::<Vec<T>>()
        });
        let (places, scales) = (&places[..], scales.as_deref());
        let add = |rows, columns| {
            with_isa(AddRows::<T> { dtype: operands.meta(1).dtype(), from, to, width, places, scales, rows, columns });
        };
        // Some rows occur much more often than others, so the columns are divided if there are enough. No
        // cache line should belong to two threads. It has 128 bytes on Apple's processors.
        const BLOCK: usize = 32;
        let numel = count * width;
        if numel <= grain::SIMPLE {
            add(0..rows, 0..width);
        } else if width >= 4 * BLOCK || width >= BLOCK * get_num_threads() {
            let grain = (grain::SIMPLE / count).div_ceil(BLOCK).max(1);
            parallel_for(0..width.div_ceil(BLOCK), grain, |blocks| {
                add(0..rows, blocks.start * BLOCK..width.min(blocks.end * BLOCK));
            });
        } else {
            let grain = (rows * grain::SIMPLE).div_ceil(numel);
            parallel_for(0..rows, grain, |rows| add(rows, 0..width));
        }
        Ok(())
    })
}
