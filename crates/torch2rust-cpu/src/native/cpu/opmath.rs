// SPDX-License-Identifier: BSD-3-Clause

//! Working memory for kernels that revisit their inputs or accumulate into
//! their outputs. Strides stay in elements. Only reduced floating operands
//! get scratch space. A kernel must finish all its work before the lock drops.

use super::vec::reduced::{narrow, widen};
use torch2rust_aten::{KernelOperands, LockedOperands};
use torch2rust_c10::{Access, Result, ScalarType, SharedPtr, TensorMeta};

pub fn dtype(t: ScalarType) -> ScalarType {
    if t.is_reduced_floating_type() { ScalarType::Float } else { t }
}

struct Buffer {
    arg: usize,
    data: Vec<f32>,
    ptr: SharedPtr,
    write: bool,
}

pub(crate) struct MathOperands<'a> {
    storage: LockedOperands<'a>,
    buffers: Vec<Buffer>,
}

impl<'a> MathOperands<'a> {
    pub fn lock(operands: &'a KernelOperands) -> Result<Self> {
        let storage = operands.lock()?;
        let mut buffers = Vec::new();
        for arg in 0..operands.len() {
            let meta = operands.meta(arg);
            if !meta.dtype().is_reduced_floating_type() || meta.is_empty() {
                continue;
            }
            let dims = meta.sizes().iter().zip(meta.strides());
            let span = 1 + dims.map(|(&size, &stride)| (size - 1) * stride).sum::<i64>();
            let mut data = vec![0.0; span as usize];
            transfer::<true>(&storage, arg, &mut data);
            let ptr = SharedPtr::new(data.as_mut_ptr().cast());
            buffers.push(Buffer { arg, data, ptr, write: operands.access(arg) == Access::Write });
        }
        Ok(Self { storage, buffers })
    }

    pub fn meta(&self, arg: usize) -> &'a TensorMeta {
        self.storage.meta(arg)
    }

    pub fn ptr(&self, arg: usize) -> SharedPtr {
        self.buffers.iter().find(|b| b.arg == arg).map_or_else(|| self.storage.ptr(arg), |b| b.ptr)
    }
}

impl Drop for MathOperands<'_> {
    fn drop(&mut self) {
        for b in &mut self.buffers {
            if b.write {
                transfer::<false>(&self.storage, b.arg, &mut b.data);
            }
        }
    }
}

fn transfer<const LOAD: bool>(storage: &LockedOperands, arg: usize, data: &mut [f32]) {
    let meta = storage.meta(arg);
    let bf = meta.dtype() == ScalarType::BFloat16;
    let start = storage.ptr(arg).get().cast::<u16>();
    let mut row = |offset: usize, len: usize| {
        let floats = &mut data[offset..offset + len];
        // SAFETY: only contiguous runs of this locked operand are visited.
        // Writeback is serial and only runs for operands locked for writing.
        unsafe {
            if LOAD {
                widen(std::slice::from_raw_parts(start.add(offset), len), floats, bf);
            } else {
                narrow(floats, std::slice::from_raw_parts_mut(start.add(offset), len), bf);
            }
        }
    };
    if meta.is_non_overlapping_and_dense() {
        return row(0, meta.numel() as usize);
    }
    // Do not copy the gaps in a view. A broadcast dimension needs just one visit.
    let mut dims = meta.sizes().iter().zip(meta.strides()).filter(|&(_, &s)| s != 0).rev();
    let len = if meta.strides().last() == Some(&1) { *dims.next().unwrap().0 } else { 1 };
    let count = dims.clone().map(|(&n, _)| n).product::<i64>();
    for mut i in 0..count {
        let mut offset = 0;
        for (&n, &stride) in dims.clone() {
            offset += i % n * stride;
            i /= n;
        }
        row(offset as usize, len as usize);
    }
}

/// A value stored between iterations by the original kernel, then read again.
pub fn round<T: super::vec::Real>(value: T, dtype: ScalarType) -> T {
    use torch2rust_c10::{bf16, f16};
    match dtype {
        ScalarType::Half => T::from_f64(f16::from_f32(value.to_f64() as f32).to_f32() as f64),
        ScalarType::BFloat16 => T::from_f64(bf16::from_f32(value.to_f64() as f32).to_f32() as f64),
        _ => value,
    }
}
