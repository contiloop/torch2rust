// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/PackedSequence.cpp

//! Convert between padded sequences and runs of active batch rows.

use crate::native::rnn::packed_steps;
use crate::{Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check};

fn check_long(t: &Tensor) -> Result<()> {
    torch_check!(
        t.is_cpu() && t.dim() == 1 && t.dtype() == ScalarType::Long,
        "'lengths' argument should be a 1D CPU int64 tensor, but got {}D {} {} tensor",
        t.dim(),
        t.device(),
        t.dtype()
    );
    Ok(())
}

fn transpose(x: &Tensor, first: bool) -> Result<Tensor> {
    if first { ops::transpose::call(x, 0, 1) } else { Ok(x.shallow_clone()) }
}

pub fn _pack_padded_sequence(
    input: &Tensor,
    lengths: &Tensor,
    batch_first: bool,
) -> Result<(Tensor, Tensor)> {
    torch_check!(input.numel() > 0, "Cannot pack empty tensors.");
    let input = transpose(input, batch_first)?;
    check_long(lengths)?;
    let lengths = lengths.try_to_vec::<i64>()?;
    let batch = input.try_size(1)?;
    torch_check!(
        batch > 0 && lengths.len() as i64 == batch,
        "Expected `len(lengths)` to be equal to batch_size, but got {} (batch_size={batch})",
        lengths.len()
    );
    torch_check!(
        lengths[lengths.len() - 1] > 0,
        "Length of all samples has to be greater than 0, but found an element in 'lengths' that is <= 0"
    );
    torch_check!(
        lengths.windows(2).all(|p| p[0] >= p[1]),
        "`lengths` array must be sorted in decreasing order when `enforce_sorted` is True. You can pass `enforce_sorted=False` to pack_padded_sequence and/or pack_sequence to sidestep this requirement if you do not need ONNX exportability."
    );
    torch_check!(lengths[0] <= input.try_size(0)?, "sequence length exceeds padded input");
    let mut sizes = Vec::new();
    let mut blocks = Vec::new();
    let mut shape = input.sizes();
    shape.remove(0);
    shape[0] = -1;
    for (i, &end) in lengths.iter().enumerate().rev() {
        let start = sizes.len() as i64;
        if end == start {
            continue;
        }
        let n = i as i64 + 1;
        let block = ops::narrow::call(&ops::narrow::call(&input, 0, start, end - start)?, 1, 0, n)?;
        blocks.push(ops::reshape::call(&block, &shape)?);
        sizes.resize(end as usize, n);
    }
    Ok((ops::cat::call(&blocks, 0)?, Tensor::try_from_slice(&sizes, [sizes.len() as i64])?))
}

pub fn _pack_padded_sequence_backward(
    grad: &Tensor,
    input_size: &[i64],
    batch_sizes: &Tensor,
    batch_first: bool,
) -> Result<Tensor> {
    check_long(batch_sizes)?;
    torch_check!(input_size.len() >= 2, "input_size must have at least two dimensions");
    let mut shape = input_size.to_vec();
    if batch_first {
        shape.swap(0, 1);
    }
    let output = ops::zeros::call(&shape, Some(grad.dtype()), None, Some(grad.device()), None)?;
    let mut offset = 0;
    for (i, n) in batch_sizes.try_to_vec::<i64>()?.into_iter().enumerate() {
        let row = ops::select::call(&output, 0, i as i64)?;
        let target = ops::narrow::call(&row, 0, 0, n)?;
        let source = ops::narrow::call(grad, 0, offset, n)?;
        ops::copy_::call(&target, &source, false)?;
        offset += n;
    }
    transpose(&output, batch_first)
}

pub fn _pad_packed_sequence(
    data: &Tensor,
    batch_sizes: &Tensor,
    batch_first: bool,
    padding_value: Scalar,
    total_length: i64,
) -> Result<(Tensor, Tensor)> {
    check_long(batch_sizes)?;
    torch_check!(batch_sizes.numel() > 0, "batch_sizes can not be empty");
    let steps = packed_steps(data, batch_sizes)?;
    let count = steps.len() as i64;
    let batch = steps[0].1;
    let total = if total_length > 0 { total_length } else { count };
    torch_check!(
        total >= count,
        "Expected total_length to be at least the length of the longest sequence in input, but got total_length={total_length} and max sequence length being {count}"
    );
    let mut shape = data.sizes();
    shape[0] = batch;
    shape.insert(0, total);
    let output = ops::full::call(
        &shape,
        padding_value,
        Some(data.dtype()),
        None,
        Some(data.device()),
        None,
    )?;
    let mut lengths = vec![0i64; batch as usize];
    let mut start = 0;
    for (i, &(_, n)) in steps.iter().enumerate() {
        let next = steps.get(i + 1).map_or(0, |s| s.1);
        if n == next {
            continue;
        }
        let rows = i + 1 - start;
        let target =
            ops::narrow::call(&ops::narrow::call(&output, 0, start as i64, rows as i64)?, 1, 0, n)?;
        let source = ops::narrow::call(data, 0, steps[start].0, rows as i64 * n)?;
        ops::copy_::call(&target, &ops::view::call(&source, &target.sizes())?, false)?;
        lengths[next as usize..n as usize].fill(i as i64 + 1);
        start = i + 1;
    }
    Ok((transpose(&output, batch_first)?, Tensor::try_from_slice(&lengths, [batch])?))
}

/// Pad only the leading dimension of each sequence, preserving its trailing axes.
pub fn pad_sequence(
    sequences: &[Tensor],
    batch_first: bool,
    padding_value: f64,
    padding_side: &str,
) -> Result<Tensor> {
    torch_check!(!sequences.is_empty(), "received an empty list of sequences");
    torch_check!(
        matches!(padding_side, "left" | "right"),
        "Expected padding_side to be one of left or right, but got {padding_side}."
    );
    let first = &sequences[0];
    let mut longest = 0;
    for seq in sequences {
        longest = longest.max(seq.try_size(0)?);
    }
    let mut shape = first.sizes();
    shape[0] = longest;
    let axis = if batch_first { 0 } else { 1 };
    shape.insert(axis, sequences.len() as i64);
    let output = ops::full::call(
        &shape,
        padding_value.into(),
        Some(first.dtype()),
        None,
        Some(first.device()),
        None,
    )?;
    for (i, seq) in sequences.iter().enumerate() {
        let len = seq.try_size(0)?;
        let start = if padding_side == "left" { longest - len } else { 0 };
        let row = if batch_first {
            ops::narrow::call(&ops::select::call(&output, 0, i as i64)?, 0, start, len)?
        } else {
            ops::select::call(&ops::narrow::call(&output, 0, start, len)?, 1, i as i64)?
        };
        ops::copy_::call(&row, seq, false)?;
    }
    Ok(output)
}
