// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/TensorIteratorInternal.h

//! The loops of an elementwise kernel: lengths, and for every operand an address and a stride per
//! dimension.
//!
//! In the original this is a part of `TensorIterator`. It is separate here because the threads of a
//! kernel share it, while the iterator with its tensors and locks stays on the thread that called the
//! operator.

use smallvec::SmallVec;
use std::ops::Range;
use torch2rust_c10::{DimVector, Result, SharedPtr};

/// Strides in bytes. The iterator splits off no dimension, so few have more than this.
pub type StrideVector = SmallVec<[i64; 6]>;

#[derive(Debug)]
pub(crate) struct LoopOperand {
    /// The address of the first element. Before the memory is locked, it counts from the start of
    /// the storage.
    pub ptr: SharedPtr,
    /// One for each dimension, as `shape`.
    pub strides: StrideVector,
    pub element_size: i64,
}

/// The derived one copies the numbers one by one, which every kernel call would notice.
impl Clone for LoopOperand {
    fn clone(&self) -> LoopOperand {
        LoopOperand { strides: StrideVector::from_slice(&self.strides), ..*self }
    }
}

/// See the [module](self). Dimension 0 is the innermost loop, unlike in a tensor.
///
/// The outputs come first among the operands. The addresses are valid only as long as the value
/// from [`crate::TensorIterator::lock`] lives from which this comes, also in copies.
#[derive(Debug)]
pub struct LoopNest {
    pub(crate) shape: DimVector,
    pub(crate) operands: SmallVec<[LoopOperand; 4]>,
    pub(crate) num_outputs: usize,
    pub(crate) is_reduction: bool,
    /// How far the part that this describes lies from the start of the whole, in each dimension.
    /// `argmax` needs it to report places in the whole.
    pub(crate) view_offsets: DimVector,
    pub(crate) final_output: bool,
    pub(crate) accumulate: bool,
}

/// Written out for the same reason as that of `LoopOperand`.
impl Clone for LoopNest {
    fn clone(&self) -> LoopNest {
        let mut operands = SmallVec::with_capacity(self.operands.len());
        for op in &self.operands {
            operands.push(op.clone());
        }
        LoopNest {
            shape: DimVector::from_slice(&self.shape),
            operands,
            view_offsets: DimVector::from_slice(&self.view_offsets),
            ..*self
        }
    }
}

impl LoopNest {
    /// One loop over operands whose elements lie one after the other. Each operand is the address of
    /// its first element and the size of one.
    pub fn line(
        operands: impl IntoIterator<Item = (SharedPtr, i64)>,
        num_outputs: usize,
        numel: i64,
    ) -> LoopNest {
        let operand = |(ptr, element_size)| LoopOperand {
            ptr,
            strides: StrideVector::from_slice(&[element_size]),
            element_size,
        };
        LoopNest {
            shape: DimVector::from_slice(&[numel]),
            operands: operands.into_iter().map(operand).collect(),
            num_outputs,
            is_reduction: false,
            view_offsets: DimVector::from_slice(&[0]),
            final_output: true,
            accumulate: false,
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// The lengths of the loops, the innermost first.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub fn numel(&self) -> i64 {
        self.shape.iter().product()
    }

    pub fn ntensors(&self) -> usize {
        self.operands.len()
    }

    pub fn noutputs(&self) -> usize {
        self.num_outputs
    }

    pub fn ninputs(&self) -> usize {
        self.ntensors() - self.num_outputs
    }

    /// The distance between neighbours of an operand in each dimension, in bytes. It is 0 where the
    /// operand is broadcast, and for an output where the dimension is reduced.
    pub fn strides(&self, arg: usize) -> &[i64] {
        &self.operands[arg].strides
    }

    /// The address of the first element of an operand.
    pub fn data_ptr(&self, arg: usize) -> SharedPtr {
        self.operands[arg].ptr
    }

    /// Bytes per element of an operand.
    pub fn element_size(&self, arg: usize) -> i64 {
        self.operands[arg].element_size
    }

    pub fn view_offsets(&self) -> &[i64] {
        &self.view_offsets
    }

    /// Whether the kernel writes the final value of a reduction, and not one that another part still
    /// changes.
    pub fn is_final_output(&self) -> bool {
        self.final_output
    }

    /// Whether the output holds the result of another part, to which this one adds.
    pub fn should_accumulate(&self) -> bool {
        self.accumulate
    }

    /// Whether every operand has its elements one after the other, so that one loop is enough.
    pub fn is_contiguous(&self) -> bool {
        self.numel() == 1 || (self.ndim() == 1 && self.has_contiguous_first_dim())
    }

    pub fn is_trivial_1d(&self) -> bool {
        self.ndim() == 1
    }

    pub fn has_contiguous_first_dim(&self) -> bool {
        self.ndim() == 0 || self.operands.iter().all(|op| op.strides[0] == op.element_size)
    }

    /// Whether the operand is one number that is used for every element.
    pub fn is_scalar(&self, arg: usize) -> bool {
        self.strides(arg).iter().zip(&self.shape).all(|(stride, size)| *stride == 0 || *size == 1)
    }

    pub fn is_dim_reduced(&self, dim: usize) -> bool {
        let mut outputs = self.operands[..self.num_outputs].iter();
        self.shape[dim] > 1 && outputs.any(|op| op.strides[dim] == 0)
    }

    /// The number of elements of the first output.
    pub fn num_output_elements(&self) -> i64 {
        let dims = self.shape.iter().zip(self.strides(0));
        dims.filter(|(size, stride)| **stride != 0 || **size == 0).map(|(size, _)| size).product()
    }

    /// The number of dimensions that the first output lacks. They are the innermost ones.
    pub fn num_reduce_dims(&self) -> usize {
        self.strides(0).iter().filter(|stride| **stride == 0).count()
    }

    /// Restricts a dimension to `size` elements from `start` on.
    pub fn narrow(&mut self, dim: usize, start: i64, size: i64) {
        debug_assert!(dim < self.ndim() && size >= 1);
        self.shape[dim] = size;
        self.view_offsets[dim] += start;
        for op in &mut self.operands {
            op.ptr = op.ptr.byte_offset(op.strides[dim] * start);
        }
        if size == 1 && !self.is_reduction {
            self.coalesce_dimensions();
        }
    }

    /// Restricts every dimension from `start_dim` on to one element.
    pub fn select_all_keeping_dim(&mut self, start_dim: usize, indices: &[i64]) {
        for (dim, index) in (start_dim..self.ndim()).zip(indices) {
            for op in &mut self.operands {
                op.ptr = op.ptr.byte_offset(op.strides[dim] * index);
            }
            self.shape[dim] = 1;
        }
    }

    /// Splits off the first half of a dimension and keeps the second one. When the dimension is
    /// reduced, the first half must run before, and the second adds to its result.
    #[must_use]
    pub fn split(&mut self, dim: usize) -> LoopNest {
        debug_assert!(self.shape[dim] >= 2);
        let mut first = self.clone();
        let overlaps = self.is_dim_reduced(dim);
        let first_size = self.shape[dim] / 2;
        let second_size = self.shape[dim] - first_size;
        first.narrow(dim, 0, first_size);
        first.final_output &= !overlaps;
        self.narrow(dim, first_size, second_size);
        self.accumulate |= overlaps;
        first
    }

    /// The dimension with the largest extent in memory.
    pub fn get_dim_to_split(&self) -> usize {
        let extent = |dim: usize| {
            let extents =
                self.operands.iter().map(|op| (self.shape[dim] - 1) * op.strides[dim].abs());
            extents.max().unwrap_or(0)
        };
        let candidates = (0..self.ndim()).filter(|dim| self.shape[*dim] > 0);
        candidates.max_by_key(|dim| extent(*dim)).unwrap_or(0)
    }

    pub fn can_use_32bit_indexing(&self) -> bool {
        let max = i64::from(i32::MAX);
        let extent = |op: &LoopOperand| {
            let dims = self.shape.iter().zip(&op.strides);
            1 + dims.map(|(size, stride)| (size - 1) * stride).sum::<i64>()
        };
        self.numel() <= max && self.operands.iter().all(|op| extent(op) <= max)
    }

    /// Calls `run` for parts that each can be indexed with 32 bits, in the order that reductions
    /// need.
    pub fn with_32bit_indexing(&self, mut run: impl FnMut(&LoopNest) -> Result<()>) -> Result<()> {
        let mut open = vec![self.clone()];
        while let Some(mut part) = open.pop() {
            if part.can_use_32bit_indexing() {
                run(&part)?;
                continue;
            }
            let first = part.split(part.get_dim_to_split());
            open.push(part);
            open.push(first);
        }
        Ok(())
    }

    /// Replace an interleaved pair by its two components, keeping the byte strides.
    /// The caller supplies the component size because a staging buffer may have a
    /// different dtype from the original iterator operand.
    pub fn split_components(&mut self, arg: usize, size: i64) {
        self.operands[arg].element_size = size;
        let mut imag = self.operands[arg].clone();
        imag.ptr = imag.ptr.byte_offset(size);
        self.operands.insert(arg + 1, imag);
        self.num_outputs += usize::from(arg < self.num_outputs);
    }

    /// Takes an operand out of the loops.
    pub fn remove_operand(&mut self, arg: usize) {
        self.operands.remove(arg);
        self.num_outputs -= usize::from(arg < self.num_outputs);
    }

    /// Gives an operand another address and other strides, for kernels that walk through a tensor in
    /// an unusual way.
    pub fn set_operand(&mut self, arg: usize, ptr: SharedPtr, strides: &[i64]) {
        self.operands[arg].ptr = ptr;
        self.operands[arg].strides = StrideVector::from_slice(strides);
    }

    /// Joins neighbouring dimensions that every operand passes through without a jump.
    pub(crate) fn coalesce_dimensions(&mut self) {
        if self.ndim() <= 1 {
            return;
        }
        let mut kept = 0;
        for dim in 1..self.ndim() {
            let (inner, outer) = (self.shape[kept], self.shape[dim]);
            let is_joined = inner == 1
                || outer == 1
                || self.operands.iter().all(|op| inner * op.strides[kept] == op.strides[dim]);
            if is_joined {
                if inner == 1 {
                    self.operands.iter_mut().for_each(|op| op.strides[kept] = op.strides[dim]);
                }
                self.shape[kept] *= outer;
            } else {
                kept += 1;
                self.operands.iter_mut().for_each(|op| op.strides[kept] = op.strides[dim]);
                self.shape[kept] = outer;
            }
        }
        self.shape.truncate(kept + 1);
        self.operands.iter_mut().for_each(|op| op.strides.truncate(kept + 1));
    }

    /// Calls `body` until it has seen the elements `range`, numbered from the innermost loop.
    ///
    /// `body(ptrs, strides, size0, size1)` does two loops: `ptrs` has the address of each operand,
    /// and `strides` first the strides of all operands for the inner loop and then those for the
    /// outer one. It is what every CPU kernel consists of:
    ///
    /// ```ignore
    /// let locked = iter.lock()?;
    /// locked.serial_for_each(0..locked.numel(), |ptrs, strides, size0, size1| {
    ///     for j in 0..size1 {
    ///         for i in 0..size0 {
    ///             let at = |arg: usize| ptrs[arg].wrapping_byte_offset((j * strides[n + arg] + i * strides[arg]) as isize);
    ///             // SAFETY: the operands are locked and have this element.
    ///             unsafe { *at(0).cast::<f32>() = f(*at(1).cast::<f32>()) };
    ///         }
    ///     }
    /// });
    /// ```
    ///
    /// Several threads can call it at once with different ranges, unless they would write to the
    /// same element of a reduced output.
    pub fn serial_for_each(
        &self,
        range: Range<i64>,
        body: impl FnMut(&[*mut u8], &[i64], i64, i64),
    ) {
        const INLINE: usize = 4;
        let (count, null) = (self.ntensors(), std::ptr::null_mut());
        if count <= INLINE {
            let (mut ptrs, mut strides) = ([null; INLINE], [0; 2 * INLINE]);
            self.for_each_with(range, &mut ptrs[..count], &mut strides[..2 * count], body);
        } else {
            self.for_each_with(range, &mut vec![null; count], &mut vec![0; 2 * count], body);
        }
    }

    /// [`LoopNest::serial_for_each`] with room for what `body` gets.
    #[inline(always)]
    fn for_each_with(
        &self,
        range: Range<i64>,
        ptrs: &mut [*mut u8],
        strides: &mut [i64],
        mut body: impl FnMut(&[*mut u8], &[i64], i64, i64),
    ) {
        if range.is_empty() {
            return;
        }
        for (arg, op) in self.operands.iter().enumerate() {
            for dim in 0..self.ndim().min(2) {
                strides[dim * self.operands.len() + arg] = op.strides[dim];
            }
        }
        if self.ndim() <= 1 {
            for (arg, op) in self.operands.iter().enumerate() {
                ptrs[arg] = op.ptr.byte_offset(range.start * strides[arg]).get();
            }
            body(ptrs, strides, range.end - range.start, 1);
            return;
        }
        let mut counter = DimCounter::new(&self.shape, range);
        while !counter.is_done() {
            for (arg, op) in self.operands.iter().enumerate() {
                let places = counter.values.iter().zip(&op.strides);
                let offset: i64 = places.map(|(index, stride)| index * stride).sum();
                ptrs[arg] = op.ptr.byte_offset(offset).get();
            }
            let step = counter.max_2d_step();
            body(ptrs, strides, step.0, step.1);
            counter.increment(step);
        }
    }

    /// Calls `body` for every element of the output, with the loops over the elements that are
    /// reduced to it. The outputs must have at least one element.
    pub fn foreach_reduced_elt(&self, mut body: impl FnMut(&LoopNest) -> Result<()>) -> Result<()> {
        let outputs = self.num_output_elements();
        if outputs <= 1 {
            return if outputs == 1 { body(self) } else { Ok(()) };
        }
        let reduce_dims = self.num_reduce_dims();
        let kept = &self.shape[reduce_dims..];
        let mut counter = DimCounter::new(kept, 0..kept.iter().product());
        while !counter.is_done() {
            let mut reduced = self.clone();
            reduced.select_all_keeping_dim(reduce_dims, &counter.values);
            body(&reduced)?;
            counter.increment((1, 1));
        }
        Ok(())
    }
}

/// Counts through the elements of a range, in steps that two loops can do.
struct DimCounter<'a> {
    shape: &'a [i64],
    range: Range<i64>,
    values: DimVector,
    offset: i64,
}

impl<'a> DimCounter<'a> {
    fn new(shape: &'a [i64], range: Range<i64>) -> DimCounter<'a> {
        let mut rest = range.start;
        let place = |size: &i64| {
            let value = rest % size;
            rest /= size;
            value
        };
        let values = shape.iter().map(place).collect();
        DimCounter { shape, offset: range.start, values, range }
    }

    fn is_done(&self) -> bool {
        self.offset >= self.range.end
    }

    fn max_2d_step(&self) -> (i64, i64) {
        let left = self.range.end - self.offset;
        let inner = (self.shape[0] - self.values[0]).min(left);
        let outer = if inner == self.shape[0] {
            (self.shape[1] - self.values[1]).min(left / self.shape[0])
        } else {
            1
        };
        (inner, outer)
    }

    fn increment(&mut self, step: (i64, i64)) {
        self.offset += step.0 * step.1;
        let (first, mut overflow) = if step.1 == 1 { (0, step.0) } else { (1, step.1) };
        for (value, size) in self.values.iter_mut().zip(self.shape).skip(first) {
            if overflow == 0 {
                return;
            }
            *value += overflow;
            overflow = i64::from(*value >= *size);
            *value -= overflow * size;
        }
    }
}
