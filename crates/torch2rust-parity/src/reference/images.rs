// SPDX-License-Identifier: BSD-3-Clause

//! Convolution, pooling and batch normalization.

use super::{read, write};
use torch2rust_aten::Tensor;
use torch2rust_aten::native::convolution::{Conv2dParams, ConvolutionGrads};
use torch2rust_aten::native::normalization::{BatchNorm, BatchNormBackward};
use torch2rust_aten::native::pool::{Averages, Pool2dParams};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Result, Scalar, torch_check};

fn numbers(tensor: &Tensor) -> Result<Vec<f64>> {
    Ok(read(tensor)?.into_iter().map(f64::from_scalar).collect())
}

fn write_numbers(tensor: &Tensor, values: &[f64]) -> Result<()> {
    write(tensor, &values.iter().map(|value| Scalar::Double(*value)).collect::<Vec<_>>())
}

fn sizes<const N: usize>(tensor: &Tensor) -> [i64; N] {
    tensor.sizes()[..].try_into().expect("the shared function has checked the dimensions")
}

/// Calls the function with the places of an element of the output, the input and the weight for every
/// product that the convolution adds up.
fn each_product(
    params: &Conv2dParams,
    output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    mut f: impl FnMut(usize, usize, usize),
) {
    let Conv2dParams { stride, padding, dilation, groups } = *params;
    let [batch, channels, height, width] = sizes(output);
    let [_, in_channels, in_height, in_width] = sizes(input);
    let [_, per_group, kernel_height, kernel_width] = sizes(weight);
    let mut place = 0;
    for n in 0..batch {
        for o in 0..channels {
            let first = o / (channels / groups) * per_group;
            for y in 0..height {
                for x in 0..width {
                    for c in 0..per_group {
                        for ky in 0..kernel_height {
                            for kx in 0..kernel_width {
                                let row = y * stride[0] + ky * dilation[0] - padding[0];
                                let column = x * stride[1] + kx * dilation[1] - padding[1];
                                if !(0..in_height).contains(&row)
                                    || !(0..in_width).contains(&column)
                                {
                                    continue;
                                }
                                let plane = n * in_channels + first + c;
                                let from = (plane * in_height + row) * in_width + column;
                                let factor =
                                    ((o * per_group + c) * kernel_height + ky) * kernel_width + kx;
                                f(place, from as usize, factor as usize);
                            }
                        }
                    }
                    place += 1;
                }
            }
        }
    }
}

pub fn convolution(
    params: &Conv2dParams,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    let [_, channels, height, width] = sizes(out);
    let area = (height * width) as usize;
    let bias = bias.map(numbers).transpose()?.unwrap_or(vec![0.0; channels as usize]);
    let count = out.numel() as usize;
    let mut result: Vec<f64> = (0..count).map(|i| bias[i / area % bias.len()]).collect();
    let (x, w) = (numbers(input)?, numbers(weight)?);
    each_product(params, out, input, weight, |i, j, k| result[i] += x[j] * w[k]);
    write_numbers(out, &result)
}

pub fn convolution_backward(
    params: &Conv2dParams,
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    grads: &ConvolutionGrads,
) -> Result<()> {
    let (grad, x, w) = (numbers(grad_output)?, numbers(input)?, numbers(weight)?);
    if let Some(out) = grads.input {
        let mut result = vec![0.0; x.len()];
        if input.dtype().is_reduced_floating_type() {
            // The GEMM stores one value per patch, then col2im folds them
            // in kernel order. Each write rounds to the destination dtype.
            let area = (weight.sizes()[2] * weight.sizes()[3]) as usize;
            let mut patches = vec![0f32; area * x.len()];
            each_product(params, grad_output, input, weight, |i, j, k| {
                patches[j * area + k % area] += grad[i] as f32 * w[k] as f32;
            });
            let round = |x| {
                if input.dtype() == torch2rust_c10::ScalarType::Half {
                    torch2rust_c10::f16::from_f32(x).to_f32()
                } else {
                    torch2rust_c10::bf16::from_f32(x).to_f32()
                }
            };
            for (dst, patch) in result.iter_mut().zip(patches.chunks_exact(area)) {
                *dst = patch.iter().fold(0f32, |sum, &v| round(sum + round(v))) as f64;
            }
        } else {
            each_product(params, grad_output, input, weight, |i, j, k| result[j] += grad[i] * w[k]);
        }
        write_numbers(out, &result)?;
    }
    if let Some(out) = grads.weight {
        let mut result = vec![0.0; w.len()];
        if input.dtype().is_reduced_floating_type() {
            let mut image = 0;
            let size = input.sizes()[1..].iter().product::<i64>() as usize;
            each_product(params, grad_output, input, weight, |i, j, k| {
                if j / size != image {
                    image = j / size;
                    for value in &mut result {
                        *value = if input.dtype() == torch2rust_c10::ScalarType::Half {
                            torch2rust_c10::f16::from_f32(*value as f32).to_f32()
                        } else {
                            torch2rust_c10::bf16::from_f32(*value as f32).to_f32()
                        } as f64;
                    }
                }
                result[k] += grad[i] * x[j];
            });
        } else {
            each_product(params, grad_output, input, weight, |i, j, k| result[k] += grad[i] * x[j]);
        }
        write_numbers(out, &result)?;
    }
    if let Some(out) = grads.bias {
        let [_, channels, height, width] = sizes(grad_output);
        let mut result = vec![0.0; channels as usize];
        for (i, value) in grad.iter().enumerate() {
            result[i / (height * width) as usize % channels as usize] += value;
        }
        write_numbers(out, &result)?;
    }
    Ok(())
}

/// The height and the width of the images, and the number of elements of one.
fn image(tensor: &Tensor) -> (i64, i64, usize) {
    let sizes = tensor.sizes();
    let (height, width) = (sizes[sizes.len() - 2], sizes[sizes.len() - 1]);
    (height, width, (height * width) as usize)
}

pub fn max_pool(
    params: &Pool2dParams,
    input: &Tensor,
    out: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let Pool2dParams { kernel, stride, padding, dilation } = *params;
    let (in_height, in_width, in_area) = image(input);
    let (height, width, _) = image(out);
    let (mut values, mut places) = (Vec::new(), Vec::new());
    for x in read(input)?.chunks(in_area) {
        for (i, j) in (0..height).flat_map(|i| (0..width).map(move |j| (i, j))) {
            let mut best: Option<(Scalar, i64)> = None;
            for (ky, kx) in (0..kernel[0]).flat_map(|ky| (0..kernel[1]).map(move |kx| (ky, kx))) {
                let row = i * stride[0] - padding[0] + ky * dilation[0];
                let column = j * stride[1] - padding[1] + kx * dilation[1];
                if (0..in_height).contains(&row) && (0..in_width).contains(&column) {
                    let place = row * in_width + column;
                    let value = x[place as usize];
                    let number = f64::from_scalar(value);
                    if best
                        .is_none_or(|(best, _)| number > f64::from_scalar(best) || number.is_nan())
                    {
                        best = Some((value, place));
                    }
                }
            }
            let (value, place) = best.expect("the padding is at most half of a window");
            values.push(value);
            places.push(Scalar::Long(place));
        }
    }
    write(out, &values)?;
    write(indices, &places)
}

pub fn max_pool_backward(grad: &Tensor, indices: &Tensor, out: &Tensor) -> Result<()> {
    let (area, in_area) = (image(grad).2, image(out).2);
    let mut result = vec![0.0; out.numel() as usize];
    for (i, (value, place)) in numbers(grad)?.into_iter().zip(read(indices)?).enumerate() {
        let place = i64::from_scalar(place);
        torch_check!((0..in_area as i64).contains(&place), "invalid max index {place}");
        result[i / area * in_area + place as usize] += value;
    }
    write_numbers(out, &result)
}

/// Calls the function with the places of an element of the images and of the output that it belongs to,
/// and the divisor there.
fn each_average(
    averages: &Averages,
    images: &Tensor,
    out: &Tensor,
    mut f: impl FnMut(usize, usize, f64),
) {
    let (in_height, in_width, in_area) = image(images);
    let (height, width, area) = image(out);
    let rows = averages.windows(0, in_height, height);
    let columns = averages.windows(1, in_width, width);
    for plane in 0..out.numel() as usize / area {
        for (i, row) in rows.iter().enumerate() {
            for (j, column) in columns.iter().enumerate() {
                let own = match averages {
                    Averages::Fixed { divisor, .. } => *divisor,
                    Averages::Adaptive => None,
                };
                let divisor = own.unwrap_or(row.count * column.count) as f64;
                for y in row.start..row.end {
                    for x in column.start..column.end {
                        let from = plane * in_area + (y * in_width + x) as usize;
                        f(from, plane * area + i * width as usize + j, divisor);
                    }
                }
            }
        }
    }
}

pub fn average_pool(averages: &Averages, input: &Tensor, out: &Tensor) -> Result<()> {
    let x = numbers(input)?;
    let mut result = vec![0.0; out.numel() as usize];
    each_average(averages, input, out, |from, to, divisor| result[to] += x[from] / divisor);
    write_numbers(out, &result)
}

pub fn average_pool_backward(averages: &Averages, grad: &Tensor, out: &Tensor) -> Result<()> {
    let values = numbers(grad)?;
    let mut result = vec![0.0; out.numel() as usize];
    each_average(averages, out, grad, |from, to, divisor| result[from] += values[to] / divisor);
    write_numbers(out, &result)
}

fn optional(tensor: Option<&Tensor>, default: f64, len: usize) -> Result<Vec<f64>> {
    tensor.map_or(Ok(vec![default; len]), numbers)
}

pub fn batch_norm(args: &BatchNorm) -> Result<()> {
    let [batch, channels, area] = sizes(args.input);
    let (channels, area) = (channels as usize, area as usize);
    let x = numbers(args.input)?;
    let channel = |i: usize| i / area % channels;
    let (mean, invstd): (Vec<f64>, Vec<f64>);
    if let Some(statistics) = &args.training {
        let count = batch as f64 * area as f64;
        let mut sums = vec![0.0; channels];
        x.iter().enumerate().for_each(|(i, x)| sums[channel(i)] += x);
        mean = sums.iter().map(|sum| sum / count).collect();
        let mut squares = vec![0.0; channels];
        x.iter()
            .enumerate()
            .for_each(|(i, x)| squares[channel(i)] += (x - mean[channel(i)]).powi(2));
        let inverse = |square: &f64| {
            let var = square / count + args.eps;
            if var == 0.0 { 0.0 } else { 1.0 / var.sqrt() }
        };
        invstd = squares.iter().map(inverse).collect();
        write_numbers(statistics.mean, &mean)?;
        write_numbers(statistics.invstd, &invstd)?;
        let vars: Vec<f64> = squares.iter().map(|square| square / (count - 1.0)).collect();
        for (running, new) in
            [(args.per_channel.running_mean, &mean), (args.per_channel.running_var, &vars)]
        {
            let Some(running) = running else { continue };
            let old = numbers(running)?.into_iter().zip(new);
            let mix = |(old, new): (f64, &f64)| {
                statistics.momentum * new + (1.0 - statistics.momentum) * old
            };
            write_numbers(running, &old.map(mix).collect::<Vec<_>>())?;
        }
    } else {
        mean = optional(args.per_channel.running_mean, 0.0, channels)?;
        let var = optional(args.per_channel.running_var, 1.0, channels)?;
        invstd = var.iter().map(|var| 1.0 / (var + args.eps).sqrt()).collect();
    }
    let weight = optional(args.per_channel.weight, 1.0, channels)?;
    let bias = optional(args.per_channel.bias, 0.0, channels)?;
    let output = x.iter().enumerate().map(|(i, x)| {
        let c = channel(i);
        (x - mean[c]) * invstd[c] * weight[c] + bias[c]
    });
    write_numbers(args.output, &output.collect::<Vec<_>>())
}

pub fn batch_norm_backward(args: &BatchNormBackward) -> Result<()> {
    let [batch, channels, area] = sizes(args.input);
    let (channels, area) = (channels as usize, area as usize);
    let count = batch as f64 * area as f64;
    let channel = |i: usize| i / area % channels;
    let (x, grad) = (numbers(args.input)?, numbers(args.grad_output)?);
    let weight = optional(args.weight, 1.0, channels)?;
    let (mean, mut invstd) = (numbers(args.statistics[0])?, numbers(args.statistics[1])?);
    if !args.training {
        invstd.iter_mut().for_each(|var| *var = 1.0 / (*var + args.eps).sqrt());
    }
    let (mut sums, mut products) = (vec![0.0; channels], vec![0.0; channels]);
    for (i, (x, grad)) in x.iter().zip(&grad).enumerate() {
        sums[channel(i)] += grad;
        products[channel(i)] += (x - mean[channel(i)]) * grad;
    }
    if let Some(out) = args.grad_input {
        let result = x.iter().zip(&grad).enumerate().map(|(i, (x, grad))| {
            let c = channel(i);
            let mut grad = *grad;
            if args.training {
                let slope = products[c] * invstd[c] * invstd[c];
                grad -= (sums[c] + (x - mean[c]) * slope) / count;
            }
            grad * invstd[c] * weight[c]
        });
        write_numbers(out, &result.collect::<Vec<_>>())?;
    }
    if let Some(out) = args.grad_weight {
        let result = products.iter().zip(&invstd).map(|(product, invstd)| product * invstd);
        write_numbers(out, &result.collect::<Vec<_>>())?;
    }
    args.grad_bias.map_or(Ok(()), |out| write_numbers(out, &sums))
}
