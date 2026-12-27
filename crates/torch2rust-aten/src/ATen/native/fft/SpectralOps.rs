// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mkl/SpectralOps.cpp (missing: vendor computation)
//   partial aten/src/ATen/native/cuda/SpectralOps.cpp (missing: vendor computation)

//! Strides after collapsing the batch and then restoring the original axes.
//! Only the layout follows the vendor backends. All arithmetic stays in Rust.

use std::cmp::Reverse;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Complex,
    RealInput(bool),
    RealOutput,
}

fn dense(sizes: &[i64], order: impl DoubleEndedIterator<Item = usize>) -> Option<Vec<i64>> {
    let mut strides = vec![0; sizes.len()];
    let mut step = 1i64;
    for d in order.rev() {
        strides[d] = step;
        step = step.checked_mul(sizes[d].max(1))?;
    }
    Some(strides)
}

fn exec_fft(sizes: &[i64], strides: &[i64], axes: &[usize]) -> Option<Vec<i64>> {
    let mut batch: Vec<_> = (0..sizes.len()).filter(|d| !axes.contains(d)).collect();
    batch.sort_by_key(|&d| Reverse(strides[d]));
    dense(sizes, batch.into_iter().chain(axes.iter().copied()))
}

fn complex(sizes: &[i64], mut strides: Vec<i64>, dims: &[usize], cuda: bool) -> Option<Vec<i64>> {
    let mut remaining = dims.to_vec();
    while !remaining.is_empty() {
        remaining.sort_by_key(|&d| Reverse(strides[d]));
        // CUDA executes at most three axes at once, innermost first.
        let split = if cuda { remaining.len().saturating_sub(3) } else { 0 };
        strides = exec_fft(sizes, &strides, &remaining[split..])?;
        remaining.truncate(split);
    }
    Some(strides)
}

pub(super) fn strides(
    input: &[i64],
    layout: &[i64],
    output: &[i64],
    dims: &[usize],
    kind: Kind,
    cuda: bool,
    unaligned: bool,
) -> Option<Vec<i64>> {
    let (&last, rest) = dims.split_last()?;
    let optimized = cuda && dims.len() <= 3 && !dims.starts_with(&[0, 1]);
    match kind {
        Kind::Complex => complex(output, layout.to_vec(), dims, cuda),
        Kind::RealOutput => {
            if optimized {
                // The single-pass inverse starts from a contiguous clone.
                return exec_fft(output, &dense(input, 0..input.len())?, dims);
            }
            let temp = complex(input, layout.to_vec(), rest, cuda)?;
            exec_fft(output, &temp, &[last])
        }
        Kind::RealInput(onesided) => {
            if !cuda {
                let mut axes = rest.to_vec();
                axes.sort_by_key(|&d| Reverse(layout[d]));
                axes.push(last);
                return exec_fft(output, layout, &axes);
            }
            let aligned;
            let layout = if unaligned {
                aligned = dense(input, (0..input.len()).filter(|&d| d != last).chain([last]))?;
                &aligned[..]
            } else {
                layout
            };
            if optimized {
                return exec_fft(output, layout, dims);
            }
            let mut half = input.to_vec();
            half[last] = input[last] / 2 + 1;
            if !onesided && half[last] != output[last] {
                // Expanding the intermediate half-spectrum resizes a contiguous buffer.
                return dense(output, 0..output.len());
            }
            let temp = exec_fft(&half, layout, &[last])?;
            complex(&half, temp, rest, true)
        }
    }
}
