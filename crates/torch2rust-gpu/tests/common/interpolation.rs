// SPDX-License-Identifier: BSD-3-Clause

//! UpSample.metal casts every contribution to the storage type and atomically
//! adds it there. The order is unspecified. Keep the actual MPS result and only
//! resolve a disagreement when integer arithmetic proves which value is closer.

use serde_json::Value;
use torch2rust_aten::Tensor;
use torch2rust_c10::{DeviceType, ScalarType};
use torch2rust_parity::{boxed::Arguments, cpu_tolerance};

/// Numerators of the weights at the rational coordinate p/q. Edge taps
/// stay separate so their contributions are added even if they clamp together.
fn taps(n: usize, m: usize, i: usize, align: bool, cubic: bool) -> (i128, Vec<(usize, i128)>) {
    let (n, m, i) = (n as i128, m as i128, i as i128);
    let (p, q) = if align { (i * (n - 1), (m - 1).max(1)) } else { ((2 * i + 1) * n - m, 2 * m) };
    let left = p.div_euclid(q);
    let span = if cubic { left - 1..=left + 2 } else { left..=left + 1 };
    let denominator = if cubic { 4 * q.pow(3) } else { q };
    let weights = span
        .map(|k| {
            let d = (p - k * q).abs();
            // PyTorch's cubic convolution uses a = -3/4.
            let weight = if !cubic {
                q - d
            } else if d <= q {
                (5 * d - 9 * q) * d * d + 4 * q.pow(3)
            } else {
                -3 * (d - q) * (d - 2 * q).pow(2)
            };
            (k.clamp(0, n - 1) as usize, weight)
        })
        .collect();
    (denominator, weights)
}

fn exact(call: &Value) -> Option<(Vec<i128>, i128)> {
    let cubic = match call["op"].as_str()? {
        "upsample_bicubic2d_backward" => true,
        "upsample_trilinear3d_backward" | "upsample_trilinear3d_backward.grad_input" => false,
        _ => return None,
    };
    let args = &call["args"];
    let align = args["align_corners"].as_bool()?;
    if ["scales_d", "scales_h", "scales_w"].iter().any(|key| !args[key].is_null()) {
        return None;
    }
    let input: Vec<usize> = serde_json::from_value(args["input_size"].clone()).ok()?;
    let output: Vec<usize> = serde_json::from_value(args["output_size"].clone()).ok()?;
    // Bound the integer products. At most 32 positions per axis, two cubic
    // or three linear passes, and gradient numerators at most 512.
    if output.len() != if cubic { 2 } else { 3 }
        || input.len() != output.len() + 2
        || input.iter().chain(&output).any(|x| !(1..=32).contains(x))
    {
        return None;
    }
    let grad: Tensor = Arguments::new(args, DeviceType::CPU.into()).get("grad_output").ok()?;
    let mut shape = input.clone();
    shape[2..].copy_from_slice(&output);
    if !grad.sizes().iter().map(|&s| s as usize).eq(shape.iter().copied()) {
        return None;
    }
    // Read the actual rounded input, including its strides and storage offset.
    let mut sums = grad
        .to(ScalarType::Float)
        .to_vec::<f32>()
        .into_iter()
        .map(|v| {
            let num = v * 256.0;
            (num.abs() <= 512.0 && num.fract() == 0.0).then_some(num as i128)
        })
        .collect::<Option<Vec<_>>>()?;
    let mut denom = 256;
    for axis in (2..shape.len()).rev() {
        let (n, m) = (input[axis], shape[axis]);
        let step = shape[axis + 1..].iter().product::<usize>();
        let mut next = vec![0i128; sums.len() / m * n];
        for i in 0..m {
            let (q, weights) = taps(n, m, i, align, cubic);
            if i == 0 {
                denom *= q;
            }
            for (src, dst) in sums.chunks_exact(m * step).zip(next.chunks_exact_mut(n * step)) {
                for &(j, w) in &weights {
                    for k in 0..step {
                        dst[j * step + k] += src[i * step + k] * w;
                    }
                }
            }
        }
        shape[axis] = n;
        sums = next;
    }
    Some((sums, denom))
}

/// No tolerance change. Require every result to be within the original
/// tolerance of the mathematical value, and every disputed element to have
/// strictly smaller absolute error than PyTorch. Never excuse metadata.
pub(super) fn verified(call: &Value, dtype: &str, actual: &[Value], expected: &[Value]) -> bool {
    if !matches!(dtype, "float16" | "bfloat16") || call["args"]["grad_output"]["dtype"] != dtype {
        return false;
    }
    let Some((sums, denom)) = exact(call) else { return false };
    if sums.len() != actual.len() || sums.len() != expected.len() {
        return false;
    }
    let mut disputed = 0;
    for ((r, t), s) in actual.iter().zip(expected).zip(sums) {
        let (Some(r), Some(t)) = (r.as_f64(), t.as_f64()) else { return false };
        let value = s as f64 / denom as f64;
        if (r - value).abs() > cpu_tolerance(dtype, value) {
            return false;
        }
        if (r - t).abs() > cpu_tolerance(dtype, t) {
            // Both reduced values must fit this exact common binary scale.
            const SCALE: i128 = 1 << 40;
            let error = |v: f64| {
                let a = v * SCALE as f64;
                (a.fract() == 0.0 && v.abs() < 1e6).then(|| (a as i128 * denom - s * SCALE).abs())
            };
            let (Some(er), Some(et)) = (error(r), error(t)) else { return false };
            if er >= et {
                return false;
            }
            disputed += 1;
        }
    }
    println!(
        "{} {dtype}: {} checked exactly, {disputed} closer than MPS",
        call["op"],
        actual.len()
    );
    disputed > 0
}
