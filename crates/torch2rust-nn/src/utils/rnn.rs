// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/utils/rnn.py (missing: list helpers, dtype and device conversions)
//   partial aten/src/ATen/native/PackedSequence.cpp (missing: list helpers, explicit backward)

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, torch_check, torch_check_value};

/// Consecutive time steps, each containing just the sequences still active.
#[derive(Debug)]
pub struct PackedSequence {
    pub data: Tensor,
    pub batch_sizes: Tensor,
    pub sorted_indices: Option<Tensor>,
    pub unsorted_indices: Option<Tensor>,
}

impl PackedSequence {
    pub(crate) fn with_data(&self, data: Tensor) -> Self {
        Self {
            data,
            batch_sizes: self.batch_sizes.shallow_clone(),
            sorted_indices: self.sorted_indices.as_ref().map(Tensor::shallow_clone),
            unsorted_indices: self.unsorted_indices.as_ref().map(Tensor::shallow_clone),
        }
    }

    pub(crate) fn steps(&self) -> Result<Vec<(i64, i64)>> {
        torch_check!(
            self.batch_sizes.is_cpu() && self.batch_sizes.dim() == 1,
            "batch_sizes must be a 1D CPU tensor"
        );
        let sizes = self.batch_sizes.try_to_vec::<i64>()?;
        let rows = self.data.try_size(0)?;
        let mut offset = 0;
        let mut previous = rows;
        let mut steps = Vec::new();
        for n in sizes {
            torch_check!(
                n > 0 && n <= previous && n <= rows - offset,
                "invalid packed batch sizes"
            );
            steps.push((offset, n));
            offset += n;
            previous = n;
        }
        torch_check!(offset == rows && !steps.is_empty(), "invalid packed batch sizes");
        Ok(steps)
    }
}

fn indices(values: &[i64]) -> Result<Tensor> {
    Tensor::try_from_slice(values, [values.len() as i64])
}

pub fn try_pack_padded_sequence(
    input: &Tensor,
    lengths: &[i64],
    batch_first: bool,
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    torch_check!(input.numel() > 0, "Cannot pack empty tensors.");
    let mut data =
        if batch_first { ops::transpose::call(input, 0, 1)? } else { input.shallow_clone() };
    let batch = data.try_size(1)?;
    torch_check!(
        lengths.len() as i64 == batch && batch > 0,
        "Expected `len(lengths)` to be equal to batch_size, but got {} (batch_size={batch})",
        lengths.len()
    );
    torch_check!(
        lengths.iter().all(|&n| n > 0),
        "Length of all samples has to be greater than 0, but found an element in 'lengths' that is <= 0"
    );
    let mut lengths = lengths.to_vec();
    let (sorted_indices, unsorted_indices) = if enforce_sorted {
        torch_check!(
            lengths.windows(2).all(|pair| pair[0] >= pair[1]),
            "`lengths` array must be sorted in decreasing order when `enforce_sorted` is True. You can pass `enforce_sorted=False` to pack_padded_sequence and/or pack_sequence to sidestep this requirement if you do not need ONNX exportability."
        );
        (None, None)
    } else {
        let mut order: Vec<_> = (0..batch).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(lengths[i as usize]));
        let mut inverse = vec![0; order.len()];
        for (i, &j) in order.iter().enumerate() {
            inverse[j as usize] = i as i64;
        }
        lengths = order.iter().map(|&i| lengths[i as usize]).collect();
        let sorted = indices(&order)?.try_to(data.device())?;
        let unsorted = indices(&inverse)?.try_to(data.device())?;
        data = ops::index_select::call(&data, 1, &sorted)?;
        (Some(sorted), Some(unsorted))
    };
    torch_check!(lengths[0] <= data.try_size(0)?, "sequence length exceeds padded input");
    let mut sizes = Vec::new();
    let mut parts = Vec::new();
    for time in 0..lengths[0] {
        let n = lengths.partition_point(|&len| len > time) as i64;
        sizes.push(n);
        parts.push(ops::narrow::call(&ops::select::call(&data, 0, time)?, 0, 0, n)?);
    }
    Ok(PackedSequence {
        data: ops::cat::call(&parts, 0)?,
        batch_sizes: indices(&sizes)?,
        sorted_indices,
        unsorted_indices,
    })
}

pub fn pack_padded_sequence(
    input: &Tensor,
    lengths: &[i64],
    batch_first: bool,
    enforce_sorted: bool,
) -> PackedSequence {
    try_pack_padded_sequence(input, lengths, batch_first, enforce_sorted)
        .unwrap_or_else(|e| panic!("{e}"))
}

pub fn try_pad_packed_sequence(
    input: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<i64>,
) -> Result<(Tensor, Tensor)> {
    let steps = input.steps()?;
    let batch = steps[0].1;
    let count = steps.len() as i64;
    let total = total_length.unwrap_or(count);
    torch_check_value!(
        total >= count,
        "Expected total_length to be at least the length of the longest sequence in input, but got total_length={total} and max sequence length being {count}"
    );
    let data = &input.data;
    let mut rows = Vec::new();
    let mut lengths = vec![0; batch as usize];
    for time in 0..total {
        let (offset, n) = steps.get(time as usize).copied().unwrap_or((0, 0));
        for v in &mut lengths[..n as usize] {
            *v += 1;
        }
        let mut row = ops::narrow::call(data, 0, offset, n)?;
        if n < batch {
            let mut shape = data.shape();
            shape[0] = batch - n;
            let pad = ops::full::call(
                &shape,
                padding_value.into(),
                Some(data.dtype()),
                None,
                Some(data.device()),
                None,
            )?;
            row = ops::cat::call(&[row, pad], 0)?;
        }
        rows.push(row);
    }
    let mut output = ops::stack::call(&rows, 0)?;
    if batch_first {
        output = ops::transpose::call(&output, 0, 1)?;
    }
    let mut lengths = indices(&lengths)?;
    if let Some(order) = &input.unsorted_indices {
        output = ops::index_select::call(&output, if batch_first { 0 } else { 1 }, order)?;
        lengths = ops::index_select::call(&lengths, 0, &order.try_to(lengths.device())?)?;
    }
    Ok((output, lengths))
}

pub fn pad_packed_sequence(
    input: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<i64>,
) -> (Tensor, Tensor) {
    try_pad_packed_sequence(input, batch_first, padding_value, total_length)
        .unwrap_or_else(|e| panic!("{e}"))
}
