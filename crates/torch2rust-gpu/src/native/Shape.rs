// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Shape.mm (missing: topk)
//   partial aten/src/ATen/native/mps/operations/TriangularOps.mm (missing: tril_indices, triu_indices)
//   replaced aten/src/ATen/native/mps/kernels/Shape.h
//   replaced aten/src/ATen/native/mps/kernels/Shape.metal
//   replaced aten/src/ATen/native/mps/kernels/TriangularOps.metal
//   replaced aten/src/ATen/native/cuda/Shape.cu
//   partial aten/src/ATen/native/cuda/TriangularOps.cu (missing: trace)

//! Joining tensors, and the triangles of matrices.

use super::dims::{Dims, offset_of};
use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::tensor_shape::{cat_should_skip_tensor, narrow};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, Result, torch_check};

/// `cat.out`: copies one tensor after the other to its part of the output, and converts it.
pub(crate) fn cat_kernel(tensors: &[Tensor], dim: i64, out: &Tensor) -> Result<()> {
    let mut start = 0;
    for tensor in tensors.iter().filter(|tensor| !cat_should_skip_tensor(&tensor.meta())) {
        let length = tensor.try_size(dim)?;
        ops::copy_::call(&narrow(out, dim, start, length)?, tensor, false)?;
        start += length;
    }
    Ok(())
}

/// Copies the elements on one side of a diagonal and sets the others to 0. The first two dimensions
/// are the columns and the rows of a matrix.
#[cube(launch_unchecked)]
fn triangle<E: Numeric>(
    input: &[E],
    out: &mut [E],
    count: u32,
    columns: u32,
    rows: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    diagonal: i64,
    #[comptime] is_upper: bool,
    #[define(E)] _e: ElemType,
) {
    let position = ABSOLUTE_POS_X;
    if position < count {
        let row = position / columns;
        let column = i64::cast_from(position - row * columns);
        let own = column - i64::cast_from(row % rows);
        let is_kept = if is_upper { own >= diagonal } else { own <= diagonal };
        let to = offset_of(position, &sizes, &out_strides);
        if is_kept {
            let from = offset_of(position, &sizes, &input_strides);
            out[to as usize] = input[from as usize];
        } else {
            out[to as usize] = E::from_int(0);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Triangle {
    elem: Elem,
    rank: u8,
    is_upper: bool,
}

impl Kernel for Triangle {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let rank = usize::from(self.rank);
        Box::new(triangle::Triangle::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            (),
            (),
            (),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            (),
            self.is_upper,
            self.elem.ty(),
        ))
    }
}

/// `tril` and `triu`.
pub(crate) fn triangle_kernel(
    self_: &Tensor,
    diagonal: i64,
    out: &Tensor,
    is_upper: bool,
) -> Result<()> {
    if self_.numel() == 0 {
        return Ok(());
    }
    if self_.is_complex() {
        for part in [ops::real::call, ops::imag::call] {
            triangle_kernel(&part(self_)?, diagonal, &part(out)?, is_upper)?;
        }
        return Ok(());
    }
    let operands = KernelOperands::new([(self_, Access::Read), (out, Access::Write)]);
    let locked = operands.lock()?;
    let [input, output] = [0, 1].map(|arg| operands.meta(arg));
    let order: Vec<usize> = (0..input.sizes().len()).rev().collect();
    let dims = Dims::select(&[input, output], input.sizes(), &order);
    let (columns, rows) = (dims.sizes[0], dims.sizes[1]);
    let count = dims.numel();
    // Joins dimensions for the places. The kernel finds the diagonal without them.
    let dims = dims.simplify();
    torch_check!(dims.fits_32_bits(), "a tensor is too large for tril and triu on the GPU");
    let elem = Elem::stored(input.dtype(), if is_upper { "triu" } else { "tril" })?;
    let kernel = Triangle { elem, rank: dims.rank() as u8, is_upper };
    let memory =
        [locked.guard().data_ptr(input.storage()?)?, locked.guard().data_ptr(output.storage()?)?];
    let command = Command::new(&kernel, [(count as u32).div_ceil(UNITS), 1, 1])
        .read(memory[0], dims.walks[0].start, count as u32)
        .write(memory[1], dims.walks[1].start, count as u32)
        .dims(&[count, columns, rows])
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides)
        .i64(diagonal);
    queue(self_.device())?.push(command)
}
