// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/GridSampler.cpp
//   merged  aten/src/ATen/native/GridSampler.h
//   merged  aten/src/ATen/native/GridSamplerUtils.h
//   replaced aten/src/ATen/native/cpu/GridSamplerKernel.cpp
//   replaced aten/src/ATen/native/cuda/GridSampler.cu
//   replaced aten/src/ATen/native/mps/operations/GridSampler.mm

//! Separable interpolation on the input device. Each tap stores its weight
//! and first two derivatives with respect to one normalized coordinate.
use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check};

fn constant(x: &Tensor, v: f64) -> Result<Tensor> {
    ops::full_like::call(x, v.into(), None, None, None, None, None)
}

fn zeros(x: &Tensor) -> Result<Tensor> {
    ops::zeros_like::call(x, None, None, None, None, None)
}

fn coordinate(grid: &Tensor, d: usize) -> Result<Tensor> {
    let component = ops::select::call(grid, -1, d as i64)?;
    ops::unsqueeze::call(&ops::flatten::call(&component, 1, -1)?, 1)
}

// Reflect about pixel centers or half-pixel edges, then clip. The derivative
// at a clipped endpoint is zero, including an input axis of length one.
fn pad(x: Tensor, len: i64, padding: i64, align: bool) -> Result<(Tensor, Tensor)> {
    if padding == 0 {
        return Ok((x.shallow_clone(), constant(&x, 1.)?));
    }
    let hi = (len - 1) as f64;
    let (v, slope) = if padding == 2 && len > 1 {
        let low = if align { 0. } else { -0.5 };
        let span = if align { hi } else { len as f64 };
        let phase = x.try_sub_scalar(low)?.try_remainder_scalar(2. * span)?;
        let descending = phase.try_ge_scalar(span)?;
        let folded = ops::where_self::call(
            &descending,
            &phase.try_neg()?.try_add_scalar(2. * span)?,
            &phase,
        )?;
        (folded.try_add_scalar(low)?, constant(&x, 1.)?.try_masked_fill_scalar(&descending, -1.)?)
    } else {
        (x.shallow_clone(), constant(&x, 1.)?)
    };
    let interior = v.try_gt_scalar(0.)?.try_logical_and(&v.try_lt_scalar(hi)?)?;
    Ok((
        v.try_clamp_min(0.)?.try_clamp_max(hi)?,
        slope.try_masked_fill_scalar(&interior.try_logical_not()?, 0.)?,
    ))
}

struct Tap {
    index: Tensor,
    invalid: Tensor,
    factors: [Tensor; 3],
}

fn cubic(t: &Tensor, j: i64, scale: f64) -> Result<[Tensor; 3]> {
    // PyTorch's cubic convolution parameter A = -0.75.
    let (a, b, c, d) =
        if j == 0 || j == 1 { (1.25, -2.25, 0., 1.) } else { (-0.75, 3.75, -6., 3.) };
    let sign = if j <= 0 { 1. } else { -1. };
    let u = t.try_sub_scalar(j)?.try_mul_scalar(sign)?;
    let w = u
        .try_mul_scalar(a)?
        .try_add_scalar(b)?
        .try_mul(&u)?
        .try_add_scalar(c)?
        .try_mul(&u)?
        .try_add_scalar(d)?;
    let dw = u
        .try_mul_scalar(3. * a)?
        .try_add_scalar(2. * b)?
        .try_mul(&u)?
        .try_add_scalar(c)?
        .try_mul_scalar(sign * scale)?;
    let ddw = u.try_mul_scalar(6. * a)?.try_add_scalar(2. * b)?.try_mul_scalar(scale * scale)?;
    Ok([w, dw, ddw])
}

struct Axis {
    taps: Vec<Tap>,
    multiplier: Tensor,
}

fn axis(grid: &Tensor, d: usize, len: i64, mode: i64, padding: i64, align: bool) -> Result<Axis> {
    let u = coordinate(grid, d)?;
    let scale = if align { (len - 1) as f64 / 2. } else { len as f64 / 2. };
    let raw = u.try_add_scalar(1.)?.try_mul_scalar(scale)?.try_sub_scalar(if align {
        0.
    } else {
        0.5
    })?;
    let (x, mult) =
        if mode == 2 { (raw, constant(&u, 1.)?) } else { pad(raw, len, padding, align)? };
    let start = if mode == 1 { x.try_round()? } else { x.try_floor()? };
    let t = x.try_sub(&start)?;
    let range = match mode {
        1 => 0..=0,
        2 => -1..=2,
        _ => 0..=1,
    };
    let mut taps = Vec::new();
    for j in range {
        let mut pos = start.try_add_scalar(j)?;
        if mode == 2 {
            pos = pad(pos, len, padding, align)?.0;
        }
        let valid = pos.try_ge_scalar(0.)?.try_logical_and(&pos.try_lt_scalar(len)?)?;
        let invalid = valid.try_logical_not()?;
        let index = pos.try_masked_fill_scalar(&invalid, 0.)?.try_to(ScalarType::Long)?;
        let mut factors = match mode {
            1 => [constant(&t, 1.)?, zeros(&t)?, zeros(&t)?],
            2 => cubic(&t, j, scale)?,
            _ if j == 0 => {
                [t.try_neg()?.try_add_scalar(1.)?, mult.try_mul_scalar(-scale)?, zeros(&t)?]
            }
            _ => [t.shallow_clone(), mult.try_mul_scalar(scale)?, zeros(&t)?],
        };
        for factor in &mut factors {
            *factor = factor.try_masked_fill_scalar(&invalid, 0.)?;
        }
        taps.push(Tap { index, invalid, factors });
    }
    Ok(Axis { taps, multiplier: mult.try_mul_scalar(scale)? })
}

struct Plan {
    axes: Vec<Axis>,
    input: Tensor,
    shape: Vec<i64>,
    dtype: ScalarType,
}

struct Point<'a> {
    taps: Vec<&'a Tap>,
    index: Tensor,
    invalid: Tensor,
}

impl Point<'_> {
    // Each requested derivative replaces one factor of the separable weight.
    fn weight(&self, derivatives: &[usize]) -> Result<Tensor> {
        let factor =
            |d: usize| &self.taps[d].factors[derivatives.iter().filter(|&&i| i == d).count()];
        let mut w = factor(0).shallow_clone();
        for d in 1..self.taps.len() {
            w = w.try_mul(factor(d))?;
        }
        Ok(w)
    }

    fn read(&self, input: &Tensor) -> Result<Tensor> {
        // The safe placeholder index for a zero-padded pixel can itself
        // contain NaN or infinity. Mask before multiplying by the weight.
        ops::gather::call(input, 2, &self.index, false)?.try_masked_fill_scalar(&self.invalid, 0.)
    }
}

fn work(x: &Tensor) -> Result<Tensor> {
    if x.dtype().is_reduced_floating_type() {
        x.try_to(ScalarType::Float)
    } else {
        Ok(x.shallow_clone())
    }
}

impl Plan {
    fn new(
        n: usize,
        input: &Tensor,
        grid: &Tensor,
        mode: i64,
        padding: i64,
        align: bool,
        backward: bool,
    ) -> Result<Self> {
        torch_check!(
            matches!(n, 2 | 3),
            "grid_sampler(): expected two or three spatial dimensions"
        );
        let s = input.sizes();
        let g = grid.sizes();
        torch_check!(
            s.len() == n + 2 && g.len() == n + 2,
            "grid_sampler(): expected input and grid with {} dimensions",
            n + 2
        );
        torch_check!(
            s[0] == g[0],
            "grid_sampler(): expected grid and input to have same batch size"
        );
        torch_check!(
            g[n + 1] == n as i64,
            "grid_sampler(): expected grid to have size {n} in last dimension"
        );
        torch_check!(
            input.device() == grid.device() && input.dtype() == grid.dtype(),
            "grid_sampler(): input and grid must have same dtype and device"
        );
        torch_check!(
            s[2..].iter().all(|&len| len > 0),
            "grid_sampler(): expected input to have non-empty spatial dimensions"
        );
        torch_check!(
            mode != 2 || n == 2,
            "grid_sampler(): bicubic interpolation only supports 4D input"
        );
        torch_check!(
            (0..=2).contains(&mode) && (0..=2).contains(&padding),
            "grid_sampler(): invalid interpolation or padding mode"
        );
        if !input.is_floating_point() {
            return Err(crate::dispatch_macros::dtype_not_implemented(
                "grid_sampler",
                input.dtype(),
            ));
        }
        let mut shape = s[..2].to_vec();
        shape.extend_from_slice(&g[1..n + 1]);
        // GridSampler.cpp evaluates 3D interpolation in scalar_t, rounding
        // each product and partial sum. CUDA widens its forward accumulator.
        let grid = if n == 3 && mode == 0 && (backward || !grid.device().is_cuda()) {
            grid.shallow_clone()
        } else {
            work(grid)?
        };
        let axes = (0..n)
            .map(|d| axis(&grid, d, s[n + 1 - d], mode, padding, align))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            axes,
            input: ops::flatten::call(&work(input)?, 2, -1)?,
            shape,
            dtype: input.dtype(),
        })
    }

    fn each(&self, input: &Tensor, mut visit: impl FnMut(Point<'_>) -> Result<()>) -> Result<()> {
        let n = self.axes.len();
        let sizes = input.sizes();
        let count = self.axes[0].taps.len();
        for mut i in 0..count.pow(n as u32) {
            let mut taps = Vec::new();
            for axis in &self.axes {
                taps.push(&axis.taps[i % count]);
                i /= count;
            }
            let mut invalid = taps[n - 1].invalid.shallow_clone();
            let mut offset = taps[n - 1].index.shallow_clone();
            for d in (0..n - 1).rev() {
                invalid = invalid.try_logical_or(&taps[d].invalid)?;
                offset = offset.try_mul_scalar(sizes[n + 1 - d])?.try_add(&taps[d].index)?;
            }
            let index = ops::expand::call(&offset, &[-1, sizes[1], -1], false)?;
            visit(Point { taps, index, invalid })?;
        }
        Ok(())
    }

    fn grad(&self, g: &Tensor) -> Result<Tensor> {
        torch_check!(
            g.sizes().as_slice() == self.shape.as_slice()
                && g.dtype() == self.dtype
                && g.device() == self.input.device(),
            "grid_sampler_backward(): invalid grad_output"
        );
        ops::flatten::call(&work(g)?, 2, -1)
    }

    fn output(&self, y: &Tensor) -> Result<Tensor> {
        ops::reshape::call(&y.try_to(self.dtype)?, &self.shape)
    }
}

pub fn sample(x: &Tensor, grid: &Tensor, mode: i64, padding: i64, align: bool) -> Result<Tensor> {
    match x.dim() {
        4 => ops::grid_sampler_2d::call(x, grid, mode, padding, align),
        5 => ops::grid_sampler_3d::call(x, grid, mode, padding, align),
        _ => Err(torch2rust_c10::torch_error!(Runtime, "grid_sampler(): expected 4D or 5D input")),
    }
}

pub fn forward<const N: usize>(
    x: &Tensor,
    grid: &Tensor,
    mode: i64,
    padding: i64,
    align: bool,
) -> Result<Tensor> {
    let plan = Plan::new(N, x, grid, mode, padding, align, false)?;
    let mut y = None;
    plan.each(x, |p| {
        let weight = p.weight(&[])?;
        let term = p.read(&plan.input)?.try_to(weight.dtype())?.try_mul(&weight)?;
        accumulate(&mut y, term)
    })?;
    plan.output(&y.expect("every interpolation mode has at least one tap"))
}

fn accumulate(total: &mut Option<Tensor>, term: Tensor) -> Result<()> {
    *total = Some(if let Some(old) = total { old.try_add(&term)? } else { term });
    Ok(())
}

fn channel_sum(value: &Tensor) -> Result<Tensor> {
    ops::sum_dim_intlist::call(value, Some(&[1]), false, None)
}

fn grid_result(components: &[Tensor], grid: &Tensor) -> Result<Tensor> {
    let stacked = ops::stack::call(components, -1)?;
    ops::reshape::call(&stacked.try_to(grid.dtype())?, &grid.sizes())
}

// In the scalar volume kernel the channel loop surrounds the eight corners.
// For each partial derivative multiply the source by the other two weights
// in x/y/z order, then by grad_output. Apply the grid scale only after summing.
fn volume_grid_gradient(plan: &Plan, x: &Tensor, grad: &Tensor) -> Result<Vec<Tensor>> {
    let dtype = plan.dtype;
    let grad = grad.try_to(dtype)?;
    let input = plan.input.try_to(dtype)?;
    let mut sums = plan.axes.iter().map(|a| zeros(&a.multiplier)).collect::<Result<Vec<_>>>()?;
    for c in 0..x.try_size(1)? {
        let g = ops::narrow::call(&grad, 1, c, 1)?;
        let channel = ops::narrow::call(&input, 1, c, 1)?;
        let mut corner = 0usize;
        plan.each(x, |p| {
            let index = ops::narrow::call(&p.index, 1, c, 1)?;
            let value = ops::gather::call(&channel, 2, &index, false)?
                .try_masked_fill_scalar(&p.invalid, 0.)?;
            for (d, total) in sums.iter_mut().enumerate() {
                let mut term = value.shallow_clone();
                for (axis, tap) in p.taps.iter().enumerate() {
                    if axis != d {
                        term = term.try_mul(&tap.factors[0])?;
                    }
                }
                let subtract = corner & (1 << d) == 0;
                // The ARM CPU build contracts the final product with the
                // addition for full precision. Half and bfloat round twice.
                *total = if cfg!(target_arch = "aarch64")
                    && x.device().is_cpu()
                    && !dtype.is_reduced_floating_type()
                {
                    ops::addcmul::call(
                        total,
                        &term,
                        &g,
                        if subtract { (-1).into() } else { 1.into() },
                    )?
                } else if subtract {
                    total.try_sub(&term.try_mul(&g)?)?
                } else {
                    total.try_add(&term.try_mul(&g)?)?
                };
            }
            corner += 1;
            Ok(())
        })?;
    }
    sums.iter()
        .zip(&plan.axes)
        .map(|(sum, axis)| ops::squeeze_dim::call(&sum.try_mul(&axis.multiplier)?, 1))
        .collect()
}

pub fn backward<const N: usize>(
    g: &Tensor,
    x: &Tensor,
    grid: &Tensor,
    mode: i64,
    padding: i64,
    align: bool,
    mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let plan = Plan::new(N, x, grid, mode, padding, align, true)?;
    let grad = plan.grad(g)?;
    let volume = N == 3 && mode == 0;
    let mut dg = if volume {
        volume_grid_gradient(&plan, x, &grad)?
    } else {
        (0..N).map(|_| zeros(&channel_sum(&grad)?)).collect::<Result<Vec<_>>>()?
    };
    // The CPU kernel visits output positions in spatial order and, at each
    // position, adds its eight corners in x-fastest order. Stacking the
    // corners last preserves that order even for repeated destinations.
    let ordered = volume && mask[0] && x.device().is_cpu();
    let mut indices = Vec::new();
    let mut contributions = Vec::new();
    let mut dx = mask[0].then(|| zeros(&plan.input)).transpose()?;
    let upstream = if ordered { grad.try_to(x.dtype())? } else { grad.shallow_clone() };
    if mask[0] || !volume {
        plan.each(x, |p| {
            if let Some(v) = &mut dx {
                let src = upstream.try_mul(&p.weight(&[])?)?;
                if ordered {
                    contributions.push(src);
                    indices.push(p.index.shallow_clone());
                } else {
                    *v = ops::scatter_add::call(v, 2, &p.index, &src)?;
                }
            }
            if mode != 1 && !volume {
                let value = p.read(&plan.input)?.try_mul(&grad)?;
                for (d, v) in dg.iter_mut().enumerate() {
                    *v = v.try_add(&channel_sum(&value.try_mul(&p.weight(&[d])?)?)?)?;
                }
            }
            Ok(())
        })?;
    }
    if ordered && let Some(v) = &mut dx {
        let interleave = |ts: &[Tensor]| ops::flatten::call(&ops::stack::call(ts, -1)?, 2, 3);
        *v = ops::scatter_add::call(
            &v.try_to(x.dtype())?,
            2,
            &interleave(&indices)?,
            &interleave(&contributions)?,
        )?;
    }
    let dx = dx.map(|v| ops::reshape::call(&v.try_to(x.dtype())?, &x.sizes())).transpose()?;
    Ok((dx, Some(grid_result(&dg, grid)?)))
}

pub fn fallback_backward(
    g: &Tensor,
    x: &Tensor,
    grid: &Tensor,
    mode: i64,
    padding: i64,
    align: bool,
) -> Result<(Tensor, Tensor)> {
    let (a, b) = backward::<2>(g, x, grid, mode, padding, align, [true, true])?;
    Ok((a.expect("requested input gradient"), b.expect("grid gradient")))
}

/// VJP of the two first derivatives. The directional weight is the inner
/// product of the upstream grid gradient and the coordinate derivatives.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn double_backward<const N: usize>(
    gg_input: Option<&Tensor>,
    gg_grid: Option<&Tensor>,
    g: &Tensor,
    x: &Tensor,
    grid: &Tensor,
    mode: i64,
    padding: i64,
    align: bool,
    mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let plan = Plan::new(N, x, grid, mode, padding, align, false)?;
    let grad = plan.grad(g)?;
    let h = gg_input.map(|t| ops::flatten::call(&work(t)?, 2, -1)).transpose()?;
    let direction = gg_grid.filter(|_| mode != 1).map(work).transpose()?;
    let mut dy = None;
    let mut dx = (mask[1] && direction.is_some()).then(|| zeros(&plan.input)).transpose()?;
    let need_grid = mask[2] && (h.is_some() || direction.is_some());
    let mut dg = (0..N).map(|_| zeros(&channel_sum(&grad)?)).collect::<Result<Vec<_>>>()?;
    plan.each(x, |p| {
        if let Some(h) = &h {
            let sampled = p.read(h)?;
            if mask[0] {
                accumulate(&mut dy, sampled.try_mul(&p.weight(&[])?)?)?;
            }
            if need_grid && mode != 1 {
                let weighted = sampled.try_mul(&grad)?;
                for (d, v) in dg.iter_mut().enumerate() {
                    *v = v.try_add(&channel_sum(&weighted.try_mul(&p.weight(&[d])?)?)?)?;
                }
            }
        }
        if let Some(direction) = &direction {
            let sampled = p.read(&plan.input)?;
            let weighted = sampled.try_mul(&grad)?;
            let mut dw = None;
            for j in 0..N {
                let component = coordinate(direction, j)?;
                accumulate(&mut dw, component.try_mul(&p.weight(&[j])?)?)?;
                if need_grid {
                    for (d, v) in dg.iter_mut().enumerate() {
                        let dd = component.try_mul(&p.weight(&[d, j])?)?;
                        *v = v.try_add(&channel_sum(&weighted.try_mul(&dd)?)?)?;
                    }
                }
            }
            let dw = dw.expect("at least two spatial axes");
            if mask[0] {
                accumulate(&mut dy, sampled.try_mul(&dw)?)?;
            }
            if let Some(v) = &mut dx {
                *v = ops::scatter_add::call(v, 2, &p.index, &grad.try_mul(&dw)?)?;
            }
        }
        Ok(())
    })?;
    let dy = dy.map(|v| plan.output(&v)).transpose()?;
    let dx = dx.map(|v| ops::reshape::call(&v.try_to(x.dtype())?, &x.sizes())).transpose()?;
    Ok((dy, dx, need_grid.then(|| grid_result(&dg, grid)).transpose()?))
}
