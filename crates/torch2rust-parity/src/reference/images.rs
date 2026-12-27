// SPDX-License-Identifier: BSD-3-Clause

//! Convolution, pooling and batch normalization.

use super::{read, write};
use torch2rust_aten::Tensor;
use torch2rust_aten::dispatch_macros::dtype_not_implemented;
use torch2rust_aten::native::convolution::{Conv2dParams, ConvolutionGrads};
use torch2rust_aten::native::normalization::{BatchNorm, BatchNormBackward};
use torch2rust_aten::native::pool::{Averages, Pool2dParams, Window};
use torch2rust_aten::native::up_sample::{Rules, UpsampleMode, Upsampling, Weights};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{MemoryFormat, Result, Scalar, ScalarType, bf16, f16, torch_check};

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

/// The planes and the last three dimensions of images that have `dims` of these.
fn volume(tensor: &Tensor, dims: usize) -> (usize, [usize; 3]) {
    let sizes = tensor.sizes();
    let (outer, image) = sizes.split_at(sizes.len() - dims);
    let size = |dim: usize| (dim + dims).checked_sub(3).map_or(1, |dim| image[dim] as usize);
    (outer.iter().product::<i64>() as usize, std::array::from_fn(size))
}

/// Calls the function with the places of an element of the images and of the output that it belongs to,
/// and the divisors there.
fn each_average<const N: usize>(
    averages: &Averages<N>,
    images: &Tensor,
    out: &Tensor,
    mut f: impl FnMut(usize, usize, &[i64]),
) {
    let (planes, [depth, height, width]) = volume(images, N);
    let sizes = [depth, height, width];
    let (_, output) = volume(out, N);
    let one = vec![Window { start: 0, end: 1, count: 1 }];
    let windows: [Vec<Window>; 3] = std::array::from_fn(|dim| match (dim + N).checked_sub(3) {
        None => one.clone(),
        Some(own) => averages.windows(own, sizes[dim] as i64, output[dim] as i64),
    });
    let mut to = 0;
    for plane in 0..planes {
        for d in &windows[0] {
            for h in &windows[1] {
                for w in &windows[2] {
                    let counts = [d.count, h.count, w.count];
                    let one = [averages.divisor().unwrap_or(counts.iter().product())];
                    let is_apart = N == 3 && matches!(averages, Averages::Adaptive);
                    let divisors = if is_apart { &counts[..] } else { &one[..] };
                    for z in d.start as usize..d.end as usize {
                        for y in h.start as usize..h.end as usize {
                            for x in w.start as usize..w.end as usize {
                                f(((plane * depth + z) * height + y) * width + x, to, divisors);
                            }
                        }
                    }
                    to += 1;
                }
            }
        }
    }
}

/// Whether the original rounds every step to the type of the tensors.
fn rounds_every_step<const N: usize>(tensor: &Tensor) -> bool {
    N == 3 && tensor.dtype().is_reduced_floating_type()
}

fn round_to(tensor: &Tensor, value: f64) -> f64 {
    match tensor.dtype() {
        ScalarType::Half => f16::from_f32(value as f32).to_f64(),
        ScalarType::BFloat16 => bf16::from_f32(value as f32).to_f64(),
        _ => value,
    }
}

pub fn average_pool<const N: usize>(
    averages: &Averages<N>,
    input: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let x = numbers(input)?;
    let mut result = vec![0.0; out.numel() as usize];
    let round = |value| if rounds_every_step::<N>(out) { round_to(out, value) } else { value };
    let mut divisors = vec![Vec::new(); result.len()];
    each_average(averages, input, out, |from, to, own| {
        result[to] = round(result[to] + x[from]);
        divisors[to] = own.to_vec();
    });
    for (value, divisors) in result.iter_mut().zip(divisors) {
        *value = divisors.iter().fold(*value, |value, divisor| round(value / *divisor as f64));
    }
    write_numbers(out, &result)
}

pub fn average_pool_backward<const N: usize>(
    averages: &Averages<N>,
    grad: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let values = numbers(grad)?;
    let mut result = vec![0.0; out.numel() as usize];
    let round = |value| if rounds_every_step::<N>(out) { round_to(out, value) } else { value };
    each_average(averages, out, grad, |from, to, divisors| {
        let share = divisors.iter().fold(values[to], |value, by| round(value / *by as f64));
        result[from] = round(result[from] + share);
    });
    write_numbers(out, &result)
}

/// Calls the function with the places of an element of the output of an upsampling and of one that it adds
/// up, and its weight.
fn each_weight(
    weights: &[Weights; 3],
    images: &Tensor,
    out: &Tensor,
    mut f: impl FnMut(usize, usize, f64),
) {
    let (planes, [depth, height, width]) = volume(images, images.sizes().len() - 2);
    let (_, output) = volume(out, out.sizes().len() - 2);
    let mut to = 0;
    for plane in 0..planes {
        for z in 0..output[0] {
            for y in 0..output[1] {
                for x in 0..output[2] {
                    for i in weights[0].of(z) {
                        for j in weights[1].of(y) {
                            for k in weights[2].of(x) {
                                let [z, y, x] = [(0, i), (1, j), (2, k)]
                                    .map(|(dim, i)| weights[dim].indices[i]);
                                let from = ((plane * depth + z) * height + y) * width + x;
                                let weight = weights[0].weights[i] * weights[1].weights[j];
                                f(to, from, weight * weights[2].weights[k]);
                            }
                        }
                    }
                    to += 1;
                }
            }
        }
    }
}

fn check_type(own: &Upsampling, name: &str, input: &Tensor, takes_bytes: bool) -> Result<()> {
    let is_known = match input.dtype() {
        ScalarType::Float | ScalarType::Double => true,
        ScalarType::Half | ScalarType::BFloat16 => !own.mode.is_antialiased(),
        ScalarType::Byte => takes_bytes && (own.mode.is_nearest() || input.dim() == 4),
        _ => false,
    };
    if is_known { Ok(()) } else { Err(dtype_not_implemented(name, input.dtype())) }
}

pub fn upsample(own: &Upsampling, name: &str, input: &Tensor, out: &Tensor) -> Result<()> {
    check_type(own, name, input, true)?;
    let dtype = input.dtype();
    let last = |format| input.is_contiguous(format) && input.sizes()[1] > 3;
    let (size, dims) = (out.sizes(), input.dim());
    let by_index = (dims == 4 && (last(MemoryFormat::ChannelsLast) || size[2] + size[3] <= 128))
        || (dims == 5 && last(MemoryFormat::ChannelsLast3d));
    let is_byte = dtype == ScalarType::Byte;
    let keeps_weights = is_byte || (by_index && own.mode == UpsampleMode::Linear);
    let rules = Rules {
        is_double: dtype == ScalarType::Double || (is_byte && !own.mode.is_nearest()),
        stored: if keeps_weights { ScalarType::Double } else { dtype },
        by_index,
        skips_equal: true,
    };
    let mut weights = own.all_weights(&input.sizes(), &size, rules);
    let mut x = numbers(input)?;
    if !is_byte || own.mode.is_nearest() {
        let mut result = vec![0.0; out.numel() as usize];
        each_weight(&weights, input, out, |to, from, weight| result[to] += x[from] * weight);
        return write_numbers(out, &result);
    }
    // First along the rows and then along the columns, each time with integers.
    let (planes, mut image) = volume(input, 2);
    for dim in [2, 1] {
        let own = std::mem::take(&mut weights[dim]);
        if own.len() == image[dim] {
            continue;
        }
        let (own, factors, bits) = own.fixed_point();
        let mut output = image;
        output[dim] = own.len();
        let mut result = Vec::new();
        for place in 0..planes * output[1] * output[2] {
            let at =
                [place / output[2] / output[1], place / output[2] % output[1], place % output[2]];
            let mut sum = 1i64 << (bits - 1);
            for i in own.of(at[dim]) {
                let mut from = at;
                from[dim] = own.indices[i];
                let value = x[(from[0] * image[1] + from[1]) * image[2] + from[2]];
                sum += value as i64 * i64::from(factors[i]);
            }
            result.push((sum >> bits).clamp(0, 255) as f64);
        }
        (x, image) = (result, output);
    }
    write_numbers(out, &x)
}

pub fn upsample_backward(own: &Upsampling, name: &str, grad: &Tensor, out: &Tensor) -> Result<()> {
    check_type(own, name, grad, false)?;
    let values = numbers(grad)?;
    if own.mode == UpsampleMode::Cubic && grad.sizes() == out.sizes() {
        return write_numbers(out, &values);
    }
    let rules = Rules {
        is_double: grad.dtype() == ScalarType::Double,
        stored: ScalarType::Double,
        by_index: true,
        skips_equal: false,
    };
    let weights = own.all_weights(&out.sizes(), &grad.sizes(), rules);
    let mut result = vec![0.0; out.numel() as usize];
    each_weight(&weights, out, grad, |to, from, weight| result[from] += values[to] * weight);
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
