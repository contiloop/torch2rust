// SPDX-License-Identifier: BSD-3-Clause

//! The kernel of `cat`. The other half of `aten/src/ATen/native/TensorShape.cpp` is in
//! `torch2rust-aten`.

use super::cpu::loops::grain;
use crate::engine::parallel_for_balanced;
use torch2rust_aten::native::tensor_shape::{cat_should_skip_tensor, narrow};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, MemoryFormat, Result};

/// Writes the tensors one after the other along a dimension.
///
/// `is_simple` says that all have the type of the output and are contiguous in the usual order. Then
/// the output is a list of rows, each of which has a part of every tensor (`cat_serial_kernel`).
pub fn cat_out_cpu(tensors: &[Tensor], dim: i64, is_simple: bool, out: &Tensor) -> Result<()> {
    if out.numel() == 0 {
        return Ok(());
    }
    let used = || tensors.iter().filter(|tensor| !cat_should_skip_tensor(&tensor.meta()));
    if !is_simple {
        let mut start = 0;
        for tensor in used() {
            let length = tensor.try_size(dim)?;
            ops::copy_::call(&narrow(out, dim, start, length)?, tensor, false)?;
            start += length;
        }
        return Ok(());
    }
    let inputs = used().map(|tensor| (tensor, Access::Read));
    let operands = KernelOperands::new([(out, Access::Write)].into_iter().chain(inputs));
    let locked = operands.lock()?;
    let meta = operands.meta(0);
    let rows = meta.sizes()[..dim as usize].iter().product::<i64>() as usize;
    let bytes = |arg: usize| operands.meta(arg).numel() as usize * meta.itemsize() / rows;
    let row_bytes = bytes(0);
    // The bytes of a row in which each tensor begins, and where it is.
    let mut start = 0;
    let parts: Vec<_> = (1..locked.len())
        .map(|arg| {
            let part = (locked.ptr(arg), start, bytes(arg));
            start += part.2;
            part
        })
        .collect();
    let out = locked.ptr(0);
    // Copies some bytes of the output, wherever they come from.
    let copy = |range: std::ops::Range<usize>| {
        let mut place = range.start;
        let mut row = place / row_bytes;
        let mut part = parts.partition_point(|(_, start, len)| start + len <= place % row_bytes);
        while place < range.end {
            let (from, start, len) = parts[part];
            let skipped = place % row_bytes - start;
            let count = (len - skipped).min(range.end - place);
            // SAFETY: the operands are locked. The range lies in the output, and the tensors together
            // have as many elements as it.
            unsafe {
                std::ptr::copy(from.get().add(row * len + skipped), out.get().add(place), count);
            }
            place += count;
            // Tensors without elements have no part in the row.
            part += 1;
            while part < parts.len() && parts[part].2 == 0 {
                part += 1;
            }
            if part == parts.len() {
                part = parts.iter().position(|(_, _, len)| *len > 0).unwrap_or(0);
                row += 1;
            }
        }
    };
    parallel_for_balanced(0..rows * row_bytes, grain::SIMPLE * 4, copy);
    Ok(())
}

/// Whether [`cat_out_cpu`] can copy whole rows.
pub fn is_simple(all_contiguous: bool, all_same_dtype: bool, format: MemoryFormat) -> bool {
    all_contiguous && all_same_dtype && format == MemoryFormat::Contiguous
}
