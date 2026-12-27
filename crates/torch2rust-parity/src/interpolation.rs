// SPDX-License-Identifier: BSD-3-Clause

//! Independent integer check for reduced interpolation gradients. CUDA and Metal
//! round each atomic addition in the storage type, in an unspecified order.
//! Retain the measured result. Every disputed value must be strictly closer
//! to the rational sum and every Rust value must meet the original tolerance.

use crate::{TensorData, Tolerance};
use serde_json::Value;

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

struct Filter {
    cubic: bool,
    aa: bool,
    align: bool,
}

struct Row {
    denominator: i128,
    weights: Vec<(usize, i128)>,
}

impl Filter {
    fn row(&self, n: i128, m: i128, i: i128, scale: Option<f64>) -> Option<Row> {
        // p/q is the source coordinate. For a supplied factor use the exact
        // binary64 argument, including the reciprocal in the coordinate map.
        let (p, q) = if self.align {
            (i * (n - 1), (m - 1).max(1))
        } else {
            let (a, b) = if let Some(s) = scale {
                if self.aa || self.cubic || !(0.5..=4.).contains(&s) {
                    return None;
                }
                let unit = 1i128 << 53;
                let scaled = (s * unit as f64) as i128;
                let g = gcd(unit, scaled);
                (unit / g, scaled / g)
            } else {
                (n, m)
            };
            ((2 * i + 1) * a - b, 2 * b)
        };
        if self.aa {
            if self.align || scale.is_some() {
                return None;
            }
            // Normalize the truncated filter, without duplicating edge pixels.
            // The antialiased cubic uses a=-1/2, ordinary bicubic uses -3/4.
            let r = 2 * n.max(m);
            let mut weights = Vec::new();
            for k in 0..n {
                let d = (p - k * q).abs();
                let w = if !self.cubic {
                    (r - d).max(0)
                } else if d <= r {
                    (3 * d - 5 * r) * d * d + 2 * r.pow(3)
                } else if d < 2 * r {
                    -(d - r) * (d - 2 * r).pow(2)
                } else {
                    0
                };
                if w != 0 {
                    weights.push((k as usize, w));
                }
            }
            let denominator = weights.iter().map(|&(_, w)| w).sum::<i128>();
            return (denominator > 0).then_some(Row { denominator, weights });
        }
        let left = p.div_euclid(q);
        let span = if self.cubic { left - 1..=left + 2 } else { left..=left + 1 };
        let denominator = if self.cubic { 4 * q.pow(3) } else { q };
        let weights = span
            .map(|k| {
                let d = (p - k * q).abs();
                let w = if !self.cubic {
                    q - d
                } else if d <= q {
                    (5 * d - 9 * q) * d * d + 4 * q.pow(3)
                } else {
                    -3 * (d - q) * (d - 2 * q).pow(2)
                };
                (k.clamp(0, n - 1) as usize, w)
            })
            .collect();
        Some(Row { denominator, weights })
    }
}

fn exact(
    call: &Value,
    input: &[usize],
    grad: &TensorData,
    backward: bool,
) -> Option<(Vec<i128>, i128)> {
    let op = call["op"].as_str()?;
    let name = if backward {
        op.trim_end_matches(".grad_input").strip_suffix("_backward")?
    } else {
        op.trim_end_matches(".vec")
    };
    let rank = match name {
        "upsample_linear1d" => 1,
        "upsample_bilinear2d"
        | "upsample_bicubic2d"
        | "_upsample_bilinear2d_aa"
        | "_upsample_bicubic2d_aa" => 2,
        "upsample_trilinear3d" => 3,
        _ => return None,
    };
    let args = &call["args"];
    let filter = Filter {
        cubic: name.contains("bicubic"),
        aa: name.ends_with("_aa"),
        align: args["align_corners"].as_bool()?,
    };
    if ["scales", "scales_d", "scales_h", "scales_w"].iter().any(|k| !args[k].is_null()) {
        return None;
    }
    let mut shape = grad.shape.clone();
    if input.len() != rank + 2
        || shape.len() != input.len()
        || input[..2] != shape[..2]
        || input.iter().chain(&shape).any(|n| !(1..=32).contains(n))
    {
        return None;
    }
    if !args["output_size"].is_null()
        && serde_json::from_value::<Vec<usize>>(args["output_size"].clone()).ok()? != shape[2..]
    {
        return None;
    }
    let scales = args["scale_factors"].as_array();
    if scales.is_some_and(|v| v.len() != rank) {
        return None;
    }
    // Read the actual stored gradient, including the rounded autograd weights.
    let mut denom = 1i128 << 16;
    let mut sums = grad
        .to_f64()
        .into_iter()
        .map(|x| {
            let scaled = x * denom as f64;
            (x.abs() <= 2. && scaled.fract() == 0.).then_some(scaled as i128)
        })
        .collect::<Option<Vec<_>>>()?;
    if sums.len() != shape.iter().product::<usize>() {
        return None;
    }
    for axis in (2..shape.len()).rev() {
        let (n, m) = (input[axis], shape[axis]);
        let scale = match scales {
            Some(v) => Some(v[axis - 2].as_f64()?),
            None => None,
        };
        let rows = (0..m)
            .map(|i| filter.row(n as i128, m as i128, i as i128, scale))
            .collect::<Option<Vec<_>>>()?;
        let common = rows
            .iter()
            .try_fold(1i128, |a, row| (a / gcd(a, row.denominator)).checked_mul(row.denominator))?;
        denom = denom.checked_mul(common)?;
        let step = shape[axis + 1..].iter().product::<usize>();
        let mut next = vec![0i128; sums.len() / m * n];
        for (i, row) in rows.iter().enumerate() {
            for (src, dst) in sums.chunks_exact(m * step).zip(next.chunks_exact_mut(n * step)) {
                for &(j, w) in &row.weights {
                    let w = w.checked_mul(common / row.denominator)?;
                    for k in 0..step {
                        let cell = &mut dst[j * step + k];
                        *cell = cell.checked_add(src[i * step + k].checked_mul(w)?)?;
                    }
                }
            }
        }
        shape[axis] = n;
        sums = next;
    }
    Some((sums, denom))
}

fn closer(sum: i128, denom: i128, actual: f64, expected: f64) -> Option<bool> {
    // A decimal JSON reference may parse one binary64 ulp away from a
    // reduced value. Keep that bit as well. Reject any inexact conversion.
    const SCALE: i128 = 1 << 80;
    // Truncated filters can have different denominators at every border.
    // Cancel factors introduced for other pixels before cross multiplication.
    let factor = gcd(sum, denom);
    let (sum, denom) = (sum / factor, denom / factor);
    let scaled = |x: f64| {
        let a = x * SCALE as f64;
        (a.fract() == 0. && x.abs() < 1e6).then_some(a as i128)
    };
    let (a, b) = (scaled(actual)?, scaled(expected)?);
    // Compare the exact value with the midpoint of the disputed pair.
    let div = gcd(a + b, 2 * SCALE);
    let (mid, base) = ((a + b) / div, 2 * SCALE / div);
    let g = gcd(denom, base);
    let lhs = sum.checked_mul(base / g)?;
    let rhs = mid.checked_mul(denom / g)?;
    Some((a < b && lhs < rhs) || (a > b && lhs > rhs))
}

fn verify(
    call: &Value,
    input: &[usize],
    grad: &TensorData,
    actual: &[f64],
    expected: &[f64],
    tolerance: Option<Tolerance>,
) -> bool {
    if !matches!(grad.dtype.as_str(), "float16" | "bfloat16") {
        return false;
    }
    let Some((sums, denom)) = exact(call, input, grad, tolerance.is_none()) else { return false };
    if actual.len() != sums.len() || expected.len() != sums.len() {
        return false;
    }
    let limit = |x: f64| match tolerance {
        Some(t) => t.atol + t.rtol * x.abs(),
        None => crate::cpu_tolerance(&grad.dtype, x),
    };
    let mut disputed = 0;
    for ((&a, &e), s) in actual.iter().zip(expected).zip(sums) {
        let value = s as f64 / denom as f64;
        if !a.is_finite() || !e.is_finite() || (a - value).abs() > limit(value) {
            return false;
        }
        if (a - e).abs() > limit(e) {
            if closer(s, denom, a, e) != Some(true) {
                return false;
            }
            disputed += 1;
        }
    }
    if disputed > 0 {
        println!(
            "{} {}: {} checked exactly, {disputed} closer than PyTorch",
            call["op"],
            grad.dtype,
            actual.len()
        );
    }
    disputed > 0
}

pub fn gradient(
    call: &Value,
    root: &TensorData,
    actual: &TensorData,
    expected: &TensorData,
    tolerance: Tolerance,
) -> bool {
    let source =
        if call["op"].as_str().is_some_and(|op| op.ends_with(".vec")) { "input" } else { "self" };
    let spec = &call["args"][source];
    spec["dtype"] == actual.dtype
        && serde_json::from_value::<Vec<usize>>(spec["size"].clone())
            .is_ok_and(|v| v == actual.shape)
        && actual.shape == expected.shape
        && actual.dtype == expected.dtype
        && root.dtype == actual.dtype
        && verify(call, &actual.shape, root, &actual.to_f64(), &expected.to_f64(), Some(tolerance))
}

pub fn backward(call: &Value, grad: &TensorData, actual: &[Value], expected: &[Value]) -> bool {
    let Ok(input) = serde_json::from_value::<Vec<usize>>(call["args"]["input_size"].clone()) else {
        return false;
    };
    let numbers = |v: &[Value]| v.iter().map(Value::as_f64).collect::<Option<Vec<_>>>();
    let (Some(a), Some(e)) = (numbers(actual), numbers(expected)) else { return false };
    verify(call, &input, grad, &a, &e, None)
}

#[cfg(test)]
mod tests {
    use super::closer;

    #[test]
    fn trilinear_cancellation_requires_strict_improvement() {
        // PyTorch 2.12.1, gpu_aten_ops.upsamplings, half, align_corners=false,
        // [1,2,3,4,5] -> [5,3,7]. The exact input gradient at flat index 1
        // is -1/21. The CUDA atomic sum and the CPU float32 result cast to
        // half below are measurements, not substitutes for live references.
        let atomic = -0.0472412109375;
        let wide = -0.047607421875;
        assert_eq!(closer(-1, 21, wide, atomic), Some(true));
        assert_eq!(closer(-1, 21, atomic, wide), Some(false));
        assert_eq!(closer(-1, 21, wide, wide), Some(false));
        assert_ne!(closer(-1, 21, f64::NAN, atomic), Some(true));
    }
}
