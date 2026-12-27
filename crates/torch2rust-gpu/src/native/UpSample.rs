// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/UpSample.cuh
//   replaced aten/src/ATen/native/cuda/UpSampleNearest1d.cu
//   replaced aten/src/ATen/native/cuda/UpSampleNearest2d.cu
//   replaced aten/src/ATen/native/cuda/UpSampleNearest3d.cu
//   replaced aten/src/ATen/native/cuda/UpSampleLinear1d.cu
//   replaced aten/src/ATen/native/cuda/UpSampleBilinear2d.cu
//   replaced aten/src/ATen/native/cuda/UpSampleBicubic2d.cu
//   replaced aten/src/ATen/native/cuda/UpSampleTrilinear3d.cu
//   replaced aten/src/ATen/native/cuda/AdaptiveAveragePooling3d.cu
//   replaced aten/src/ATen/native/mps/operations/UpSample.mm
//   replaced aten/src/ATen/native/mps/kernels/UpSample.metal
//   replaced aten/src/ATen/native/mps/kernels/UpSample.h

//! GPU kernels for 1D/2D/3D upsampling and 3D adaptive average pooling.
//!
//! Every backward kernel gathers from `grad_output` into one `grad_input` element per thread,
//! avoiding atomics and non-determinism across all floating and reduced-precision types.

use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, number};
use crate::stream::queue;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use torch2rust_aten::native::pool::Averages;
use torch2rust_aten::native::up_sample::{
    Rules, UpsampleMode, Upsampling, Weights, with_upsample_layout,
};
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Access, Result, ScalarType, torch_check, torch_error};

// -------------------------------------------------------------------------------------------------
// Device math helpers

#[cube]
fn nearest_src_idx(
    out_idx: u32,
    in_size: u32,
    out_size: u32,
    scale: f32,
    #[comptime] exact: bool,
) -> u32 {
    if comptime!(exact) {
        let v = ((f32::cast_from(out_idx) + 0.5f32) * scale).floor();
        let idx = u32::cast_from(clamp_min(v, 0.0f32));
        clamp_max(idx, in_size - 1u32)
    } else if out_size == in_size {
        out_idx
    } else if out_size == 2u32 * in_size {
        out_idx / 2u32
    } else {
        let v = (f32::cast_from(out_idx) * scale).floor();
        let idx = u32::cast_from(clamp_min(v, 0.0f32));
        clamp_max(idx, in_size - 1u32)
    }
}

#[cube]
fn nearest_out_range(
    in_idx: u32,
    in_size: u32,
    out_size: u32,
    scale: f32,
    #[comptime] exact: bool,
) -> (u32, u32) {
    // Lower bound: first `o` with `nearest_src_idx(o) >= in_idx`.
    let mut lo = 0u32;
    let mut hi = out_size;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u32;
        if nearest_src_idx(mid, in_size, out_size, scale, exact) < in_idx {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    let start = lo;
    // Upper bound: first `o` with `nearest_src_idx(o) > in_idx`.
    let mut lo2 = start;
    let mut hi2 = out_size;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2u32;
        if nearest_src_idx(mid, in_size, out_size, scale, exact) <= in_idx {
            lo2 = mid + 1u32;
        } else {
            hi2 = mid;
        }
    }
    (start, lo2)
}

#[cube]
fn linear_src_idx_lambda<A: Float>(
    out_idx: u32,
    in_size: u32,
    out_size: u32,
    ratio: A,
    #[comptime] align_corners: bool,
) -> (u32, u32, A, A) {
    if out_size == in_size {
        (out_idx, out_idx, A::new(1.0f32), A::new(0.0f32))
    } else {
        let real = if comptime!(align_corners) {
            ratio * A::cast_from(out_idx)
        } else {
            let v = ratio * (A::cast_from(out_idx) + A::new(0.5f32)) - A::new(0.5f32);
            clamp_min(v, A::new(0.0f32))
        };
        let floored = real.floor();
        let i0_raw = u32::cast_from(clamp_min(floored, A::new(0.0f32)));
        let i0 = clamp_max(i0_raw, in_size - 1u32);
        let l1 = clamp(real - A::cast_from(i0), A::new(0.0f32), A::new(1.0f32));
        let i1 = select(i0 < in_size - 1u32, i0 + 1u32, i0);
        (i0, i1, A::new(1.0f32) - l1, l1)
    }
}

#[cube]
fn linear_out_range<A: Float>(
    in_idx: u32,
    in_size: u32,
    out_size: u32,
    ratio: A,
    #[comptime] align_corners: bool,
) -> (u32, u32) {
    // An output index `o` contributes to `in_idx` iff `i0(o) == in_idx || i1(o) == in_idx`,
    // i.e., `i1(o) >= in_idx` and `i0(o) <= in_idx`.
    let mut lo = 0u32;
    let mut hi = out_size;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u32;
        let (_, i1, _, _) =
            linear_src_idx_lambda::<A>(mid, in_size, out_size, ratio, align_corners);
        if i1 < in_idx {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    let start = lo;
    let mut lo2 = start;
    let mut hi2 = out_size;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2u32;
        let (i0, _, _, _) =
            linear_src_idx_lambda::<A>(mid, in_size, out_size, ratio, align_corners);
        if i0 <= in_idx {
            lo2 = mid + 1u32;
        } else {
            hi2 = mid;
        }
    }
    (start, lo2)
}

#[cube]
fn cubic_conv1<A: Float>(x: A, a: A) -> A {
    ((a + A::new(2.0f32)) * x - (a + A::new(3.0f32))) * x * x + A::new(1.0f32)
}

#[cube]
fn cubic_conv2<A: Float>(x: A, a: A) -> A {
    ((a * x - A::new(5.0f32) * a) * x + A::new(8.0f32) * a) * x - A::new(4.0f32) * a
}

#[cube]
fn cubic_idx_and_t<A: Float>(
    out_idx: u32,
    in_size: u32,
    ratio: A,
    #[comptime] align_corners: bool,
) -> (i32, A) {
    let real = if comptime!(align_corners) {
        ratio * A::cast_from(out_idx)
    } else {
        ratio * (A::cast_from(out_idx) + A::new(0.5f32)) - A::new(0.5f32)
    };
    let fl = real.floor();
    let ix_raw = i32::cast_from(fl);
    let max_i = i32::cast_from(in_size) - 1i32;
    let ix = clamp_max(ix_raw, max_i);
    let t = clamp(real - A::cast_from(ix), A::new(0.0f32), A::new(1.0f32));
    (ix, t)
}

#[cube]
fn clamp_i32_to_u32(v: i32, max_v: i32) -> u32 {
    u32::cast_from(clamp(v, 0i32, max_v))
}

#[cube]
fn cubic_tap<A: Float>(
    out_idx: u32,
    input: u32,
    ratio: A,
    tap: u32,
    #[comptime] align_corners: bool,
) -> (u32, A) {
    let (base, t) = cubic_idx_and_t::<A>(out_idx, input, ratio, align_corners);
    let a = A::new(-0.75f32);
    // CUDA computes the complementary fraction first. Rounding 1-t before
    // adding one can change the last coefficient after conversion to E.
    let one = A::new(1.0f32);
    let fraction = select(tap < 2u32, t, one - t);
    let distance = select(tap == 0u32 || tap == 3u32, fraction + one, fraction);
    let w = select(
        tap == 0u32 || tap == 3u32,
        cubic_conv2::<A>(distance, a),
        cubic_conv1::<A>(distance, a),
    );
    (clamp_i32_to_u32(base + i32::cast_from(tap) - 1i32, i32::cast_from(input) - 1i32), w)
}

#[cube]
fn cubic_weight_for_input<A: Float>(
    out_idx: u32,
    in_idx: u32,
    in_size: u32,
    ratio: A,
    #[comptime] align_corners: bool,
) -> A {
    let (ix, t) = cubic_idx_and_t::<A>(out_idx, in_size, ratio, align_corners);
    let a = A::new(-0.75f32);
    let c0 = cubic_conv2::<A>(t + A::new(1.0f32), a);
    let c1 = cubic_conv1::<A>(t, a);
    let c2 = cubic_conv1::<A>(A::new(1.0f32) - t, a);
    let c3 = cubic_conv2::<A>(A::new(2.0f32) - t, a);
    let max_i = i32::cast_from(in_size) - 1i32;
    let mut w = A::new(0.0f32);
    if clamp_i32_to_u32(ix - 1i32, max_i) == in_idx {
        w += c0;
    }
    if clamp_i32_to_u32(ix, max_i) == in_idx {
        w += c1;
    }
    if clamp_i32_to_u32(ix + 1i32, max_i) == in_idx {
        w += c2;
    }
    if clamp_i32_to_u32(ix + 2i32, max_i) == in_idx {
        w += c3;
    }
    w
}

#[cube]
fn cubic_out_range<A: Float>(
    in_idx: u32,
    in_size: u32,
    out_size: u32,
    ratio: A,
    #[comptime] align_corners: bool,
) -> (u32, u32) {
    let max_i = i32::cast_from(in_size) - 1i32;
    let mut lo = 0u32;
    let mut hi = out_size;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u32;
        let (ix, _) = cubic_idx_and_t::<A>(mid, in_size, ratio, align_corners);
        if clamp_i32_to_u32(ix + 2i32, max_i) < in_idx {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    let start = lo;
    let mut lo2 = start;
    let mut hi2 = out_size;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2u32;
        let (ix, _) = cubic_idx_and_t::<A>(mid, in_size, ratio, align_corners);
        if clamp_i32_to_u32(ix - 1i32, max_i) <= in_idx {
            lo2 = mid + 1u32;
        } else {
            hi2 = mid;
        }
    }
    (start, lo2)
}

#[cube]
fn aa_filter_eval<A: Float>(x: A, #[comptime] is_cubic: bool) -> A {
    let ax = x.abs();
    if comptime!(is_cubic) {
        let a = A::new(-0.5f32);
        select(
            ax < A::new(1.0f32),
            cubic_conv1::<A>(ax, a),
            select(ax < A::new(2.0f32), cubic_conv2::<A>(ax, a), A::new(0.0f32)),
        )
    } else {
        select(ax < A::new(1.0f32), A::new(1.0f32) - ax, A::new(0.0f32))
    }
}

#[cube]
fn aa_span<A: Float>(
    out_idx: u32,
    in_size: u32,
    scale: A,
    #[comptime] is_cubic: bool,
) -> (u32, u32, A) {
    let half_interp = if comptime!(is_cubic) { A::new(2.0f32) } else { A::new(1.0f32) };
    let support = select(scale >= A::new(1.0f32), half_interp * scale, half_interp);
    let max_interp = u32::cast_from(support.ceil()) * 2u32 + 1u32;
    let center = scale * (A::cast_from(out_idx) + A::new(0.5f32));
    let xmin_f = center - support + A::new(0.5f32);
    let xmin = u32::cast_from(clamp_min(xmin_f, A::new(0.0f32)));
    let xmax_f = center + support + A::new(0.5f32);
    let xmax_raw = u32::cast_from(clamp_min(xmax_f, A::new(0.0f32)));
    let xmax = clamp_max(xmax_raw, in_size);
    let xsize_raw = select(xmax > xmin, xmax - xmin, 0u32);
    let xsize = clamp_max(xsize_raw, max_interp);
    (xmin, xsize, center)
}

#[cube]
fn aa_normalized<E: Numeric, A: Float>(weight: A, total: A, #[comptime] cuda_reduced: bool) -> A {
    // In UpSample.cuh, wt_ptr[j] /= total_w uses the Half/BFloat16
    // compound assignment. Its divisor is converted to the storage type too.
    if comptime!(cuda_reduced) {
        let numerator = A::cast_from(E::cast_from(weight));
        let divisor = A::cast_from(E::cast_from(total));
        A::cast_from(E::cast_from(numerator / divisor))
    } else {
        weight / total
    }
}

#[cube]
fn aa_distance<A: Float>(start: u32, tap: u32, center: A, #[comptime] cuda_reduced: bool) -> A {
    // _compute_weights receives xmin - center as an already rounded scalar.
    let delta = if comptime!(cuda_reduced) {
        A::cast_from(tap) + (A::cast_from(start) - center)
    } else {
        A::cast_from(start + tap) - center
    };
    delta + A::new(0.5f32)
}

#[cube]
fn aa_weight_for_input<E: Numeric, A: Float>(
    out_idx: u32,
    in_idx: u32,
    in_size: u32,
    scale: A,
    #[comptime] is_cubic: bool,
    #[comptime] cuda_reduced: bool,
) -> A {
    let (xmin, xsize, center) = aa_span::<A>(out_idx, in_size, scale, is_cubic);
    let invscale = select(scale >= A::new(1.0f32), A::new(1.0f32) / scale, A::new(1.0f32));
    let mut total = A::new(0.0f32);
    let mut target = A::new(0.0f32);
    for j in 0..xsize {
        let pos = xmin + j;
        let w = aa_filter_eval::<A>(
            aa_distance::<A>(xmin, j, center, cuda_reduced) * invscale,
            is_cubic,
        );
        total += w;
        if pos == in_idx {
            target = w;
        }
    }
    select(
        total != A::new(0.0f32),
        aa_normalized::<E, A>(target, total, cuda_reduced),
        A::new(0.0f32),
    )
}

#[cube]
fn aa_out_range<A: Float>(
    in_idx: u32,
    in_size: u32,
    out_size: u32,
    scale: A,
    #[comptime] is_cubic: bool,
) -> (u32, u32) {
    let mut lo = 0u32;
    let mut hi = out_size;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u32;
        let (xmin, xsize, _) = aa_span::<A>(mid, in_size, scale, is_cubic);
        if xmin + xsize <= in_idx {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    let start = lo;
    let mut lo2 = start;
    let mut hi2 = out_size;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2u32;
        let (xmin, _, _) = aa_span::<A>(mid, in_size, scale, is_cubic);
        if xmin <= in_idx {
            lo2 = mid + 1u32;
        } else {
            hi2 = mid;
        }
    }
    (start, lo2)
}

// -------------------------------------------------------------------------------------------------
// Nearest 1D / 2D / 3D kernels

#[cube(launch_unchecked)]
fn nearest_fwd<E: Numeric>(
    input: &[E],
    out: &mut [E],
    scale_d: f32,
    scale_h: f32,
    scale_w: f32,
    count: u32,
    id: u32,
    ih: u32,
    iw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    #[comptime] exact: bool,
    #[define(E)] _e: ElemType,
) {
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ox = idx % ow;
        let r1 = idx / ow;
        let oy = r1 % oh;
        let r2 = r1 / oh;
        let oz = r2 % od;
        let nc = r2 / od;
        let ix = nearest_src_idx(ox, iw, ow, scale_w, exact);
        let iy = nearest_src_idx(oy, ih, oh, scale_h, exact);
        let iz = nearest_src_idx(oz, id, od, scale_d, exact);
        let src_pos = ((nc * id + iz) * ih + iy) * iw + ix;
        out[idx as usize] = input[src_pos as usize];
    }
}

#[cube(launch_unchecked)]
fn nearest_bwd<E: Numeric, A: Numeric>(
    grad_out: &[E],
    grad_in: &mut [E],
    scale_d: f32,
    scale_h: f32,
    scale_w: f32,
    count: u32,
    id: u32,
    ih: u32,
    iw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    #[comptime] exact: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ix = idx % iw;
        let r1 = idx / iw;
        let iy = r1 % ih;
        let r2 = r1 / ih;
        let iz = r2 % id;
        let nc = r2 / id;
        let (oz0, oz1) = nearest_out_range(iz, id, od, scale_d, exact);
        let (oy0, oy1) = nearest_out_range(iy, ih, oh, scale_h, exact);
        let (ox0, ox1) = nearest_out_range(ix, iw, ow, scale_w, exact);
        let mut acc = A::from_int(0);
        for oz in oz0..oz1 {
            for oy in oy0..oy1 {
                let base = ((nc * od + oz) * oh + oy) * ow;
                for ox in ox0..ox1 {
                    acc += A::cast_from(grad_out[(base + ox) as usize]);
                }
            }
        }
        grad_in[idx as usize] = E::cast_from(acc);
    }
}

// -------------------------------------------------------------------------------------------------
// Linear 1D / Bilinear 2D / Trilinear 3D kernels

#[cube(launch_unchecked)]
fn linear_fwd<E: Numeric, A: Float>(
    input: &[E],
    out: &mut [E],
    ratio_d: InputScalar,
    ratio_h: InputScalar,
    ratio_w: InputScalar,
    count: u32,
    id: u32,
    ih: u32,
    iw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    #[comptime] nd: u32,
    #[comptime] align_corners: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let ratio_d = ratio_d.get::<A>();
    let ratio_h = ratio_h.get::<A>();
    let ratio_w = ratio_w.get::<A>();
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ox = idx % ow;
        let r1 = idx / ow;
        let oy = r1 % oh;
        let r2 = r1 / oh;
        let oz = r2 % od;
        let nc = r2 / od;
        let (x0, x1, wx0, wx1) = linear_src_idx_lambda::<A>(ox, iw, ow, ratio_w, align_corners);
        if comptime!(nd == 1u32) {
            let base = nc * iw;
            let v0 = A::cast_from(input[(base + x0) as usize]);
            let v1 = A::cast_from(input[(base + x1) as usize]);
            out[idx as usize] = E::cast_from(v0 * wx0 + v1 * wx1);
        } else if comptime!(nd == 2u32) {
            let (y0, y1, wy0, wy1) = linear_src_idx_lambda::<A>(oy, ih, oh, ratio_h, align_corners);
            let b0 = (nc * ih + y0) * iw;
            let b1 = (nc * ih + y1) * iw;
            let v00 = A::cast_from(input[(b0 + x0) as usize]);
            let v01 = A::cast_from(input[(b0 + x1) as usize]);
            let v10 = A::cast_from(input[(b1 + x0) as usize]);
            let v11 = A::cast_from(input[(b1 + x1) as usize]);
            let acc = (v00 * wx0 + v01 * wx1) * wy0 + (v10 * wx0 + v11 * wx1) * wy1;
            out[idx as usize] = E::cast_from(acc);
        } else {
            let (y0, y1, wy0, wy1) = linear_src_idx_lambda::<A>(oy, ih, oh, ratio_h, align_corners);
            let (z0, z1, wz0, wz1) = linear_src_idx_lambda::<A>(oz, id, od, ratio_d, align_corners);
            let b00 = ((nc * id + z0) * ih + y0) * iw;
            let b01 = ((nc * id + z0) * ih + y1) * iw;
            let b10 = ((nc * id + z1) * ih + y0) * iw;
            let b11 = ((nc * id + z1) * ih + y1) * iw;
            let d0 = (A::cast_from(input[(b00 + x0) as usize]) * wx0
                + A::cast_from(input[(b00 + x1) as usize]) * wx1)
                * wy0
                + (A::cast_from(input[(b01 + x0) as usize]) * wx0
                    + A::cast_from(input[(b01 + x1) as usize]) * wx1)
                    * wy1;
            let d1 = (A::cast_from(input[(b10 + x0) as usize]) * wx0
                + A::cast_from(input[(b10 + x1) as usize]) * wx1)
                * wy0
                + (A::cast_from(input[(b11 + x0) as usize]) * wx0
                    + A::cast_from(input[(b11 + x1) as usize]) * wx1)
                    * wy1;
            out[idx as usize] = E::cast_from(d0 * wz0 + d1 * wz1);
        }
    }
}

// CUDA casts each contribution before atomicAdd, then rounds the sum to
// storage precision. Gather in tap order so each input has one writer.
// The actual order of colliding CUDA atomics can vary.
#[cube]
fn reduced_add<E: Numeric, A: Float>(sum: A, contribution: A) -> A {
    let term = A::cast_from(E::cast_from(contribution));
    A::cast_from(E::cast_from(sum + term))
}

#[cube]
fn linear_tap<A: Float>(
    out_idx: u32,
    input: u32,
    output: u32,
    ratio: A,
    high: bool,
    #[comptime] align_corners: bool,
) -> (u32, A) {
    let (lo, hi, a, b) = linear_src_idx_lambda::<A>(out_idx, input, output, ratio, align_corners);
    (select(high, hi, lo), select(high, b, a))
}

#[cube(launch_unchecked)]
fn linear_bwd<E: Numeric, A: Float>(
    grad_out: &[E],
    grad_in: &mut [E],
    ratio_d: InputScalar,
    ratio_h: InputScalar,
    ratio_w: InputScalar,
    count: u32,
    id: u32,
    ih: u32,
    iw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    #[comptime] nd: u32,
    #[comptime] align_corners: bool,
    #[comptime] cuda_reduced: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let ratio_d = ratio_d.get::<A>();
    let ratio_h = ratio_h.get::<A>();
    let ratio_w = ratio_w.get::<A>();
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ix = idx % iw;
        let r1 = idx / iw;
        let iy = r1 % ih;
        let r2 = r1 / ih;
        let iz = r2 % id;
        let nc = r2 / id;
        let (ox0, ox1) = linear_out_range::<A>(ix, iw, ow, ratio_w, align_corners);
        let mut acc = A::new(0.0f32);
        if comptime!(cuda_reduced) {
            let (oy0, oy1) = linear_out_range::<A>(iy, ih, oh, ratio_h, align_corners);
            let (oz0, oz1) = linear_out_range::<A>(iz, id, od, ratio_d, align_corners);
            let taps = comptime!(1u32 << nd);
            for tap in 0..taps {
                for oz in oz0..oz1 {
                    let (z, wz) =
                        linear_tap::<A>(oz, id, od, ratio_d, (tap & 4u32) != 0u32, align_corners);
                    if z == iz {
                        for oy in oy0..oy1 {
                            let (y, wy) = linear_tap::<A>(
                                oy,
                                ih,
                                oh,
                                ratio_h,
                                (tap & 2u32) != 0u32,
                                align_corners,
                            );
                            if y == iy {
                                let base = ((nc * od + oz) * oh + oy) * ow;
                                for ox in ox0..ox1 {
                                    let (x, wx) = linear_tap::<A>(
                                        ox,
                                        iw,
                                        ow,
                                        ratio_w,
                                        (tap & 1u32) != 0u32,
                                        align_corners,
                                    );
                                    if x == ix {
                                        let value = A::cast_from(grad_out[(base + ox) as usize]);
                                        acc = reduced_add::<E, A>(acc, wz * wy * wx * value);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if comptime!(nd == 1u32) {
            let base = nc * ow;
            for ox in ox0..ox1 {
                let (x0, x1, wx0, wx1) =
                    linear_src_idx_lambda::<A>(ox, iw, ow, ratio_w, align_corners);
                let mut wx = A::new(0.0f32);
                if x0 == ix {
                    wx += wx0;
                }
                if x1 == ix {
                    wx += wx1;
                }
                acc += A::cast_from(grad_out[(base + ox) as usize]) * wx;
            }
        } else if comptime!(nd == 2u32) {
            let (oy0, oy1) = linear_out_range::<A>(iy, ih, oh, ratio_h, align_corners);
            for oy in oy0..oy1 {
                let (y0, y1, wy0, wy1) =
                    linear_src_idx_lambda::<A>(oy, ih, oh, ratio_h, align_corners);
                let mut wy = A::new(0.0f32);
                if y0 == iy {
                    wy += wy0;
                }
                if y1 == iy {
                    wy += wy1;
                }
                let base = (nc * oh + oy) * ow;
                for ox in ox0..ox1 {
                    let (x0, x1, wx0, wx1) =
                        linear_src_idx_lambda::<A>(ox, iw, ow, ratio_w, align_corners);
                    let mut wx = A::new(0.0f32);
                    if x0 == ix {
                        wx += wx0;
                    }
                    if x1 == ix {
                        wx += wx1;
                    }
                    acc += A::cast_from(grad_out[(base + ox) as usize]) * (wy * wx);
                }
            }
        } else {
            let (oy0, oy1) = linear_out_range::<A>(iy, ih, oh, ratio_h, align_corners);
            let (oz0, oz1) = linear_out_range::<A>(iz, id, od, ratio_d, align_corners);
            for oz in oz0..oz1 {
                let (z0, z1, wz0, wz1) =
                    linear_src_idx_lambda::<A>(oz, id, od, ratio_d, align_corners);
                let mut wz = A::new(0.0f32);
                if z0 == iz {
                    wz += wz0;
                }
                if z1 == iz {
                    wz += wz1;
                }
                for oy in oy0..oy1 {
                    let (y0, y1, wy0, wy1) =
                        linear_src_idx_lambda::<A>(oy, ih, oh, ratio_h, align_corners);
                    let mut wy = A::new(0.0f32);
                    if y0 == iy {
                        wy += wy0;
                    }
                    if y1 == iy {
                        wy += wy1;
                    }
                    let wyz = wz * wy;
                    let base = ((nc * od + oz) * oh + oy) * ow;
                    for ox in ox0..ox1 {
                        let (x0, x1, wx0, wx1) =
                            linear_src_idx_lambda::<A>(ox, iw, ow, ratio_w, align_corners);
                        let mut wx = A::new(0.0f32);
                        if x0 == ix {
                            wx += wx0;
                        }
                        if x1 == ix {
                            wx += wx1;
                        }
                        acc += A::cast_from(grad_out[(base + ox) as usize]) * (wyz * wx);
                    }
                }
            }
        }
        grad_in[idx as usize] = E::cast_from(acc);
    }
}

// -------------------------------------------------------------------------------------------------
// Bicubic 2D kernels

#[cube(launch_unchecked)]
fn bicubic_fwd<E: Numeric, A: Float>(
    input: &[E],
    out: &mut [E],
    ratio_h: InputScalar,
    ratio_w: InputScalar,
    count: u32,
    ih: u32,
    iw: u32,
    oh: u32,
    ow: u32,
    #[comptime] align_corners: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let ratio_h = ratio_h.get::<A>();
    let ratio_w = ratio_w.get::<A>();
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ox = idx % ow;
        let r1 = idx / ow;
        let oy = r1 % oh;
        let nc = r1 / oh;
        let (iy, ty) = cubic_idx_and_t::<A>(oy, ih, ratio_h, align_corners);
        let (ix, tx) = cubic_idx_and_t::<A>(ox, iw, ratio_w, align_corners);
        let a = A::new(-0.75f32);
        let cy0 = cubic_conv2::<A>(ty + A::new(1.0f32), a);
        let cy1 = cubic_conv1::<A>(ty, a);
        let cy2 = cubic_conv1::<A>(A::new(1.0f32) - ty, a);
        let cy3 = cubic_conv2::<A>(A::new(2.0f32) - ty, a);
        let cx0 = cubic_conv2::<A>(tx + A::new(1.0f32), a);
        let cx1 = cubic_conv1::<A>(tx, a);
        let cx2 = cubic_conv1::<A>(A::new(1.0f32) - tx, a);
        let cx3 = cubic_conv2::<A>(A::new(2.0f32) - tx, a);
        let max_y = i32::cast_from(ih) - 1i32;
        let max_x = i32::cast_from(iw) - 1i32;
        let x0 = clamp_i32_to_u32(ix - 1i32, max_x);
        let x1 = clamp_i32_to_u32(ix, max_x);
        let x2 = clamp_i32_to_u32(ix + 1i32, max_x);
        let x3 = clamp_i32_to_u32(ix + 2i32, max_x);
        let mut acc = A::new(0.0f32);
        for jj in 0..4u32 {
            let cy = select(jj == 0u32, cy0, select(jj == 1u32, cy1, select(jj == 2u32, cy2, cy3)));
            let y = clamp_i32_to_u32(iy - 1i32 + i32::cast_from(jj), max_y);
            let row = (nc * ih + y) * iw;
            let row_val = A::cast_from(input[(row + x0) as usize]) * cx0
                + A::cast_from(input[(row + x1) as usize]) * cx1
                + A::cast_from(input[(row + x2) as usize]) * cx2
                + A::cast_from(input[(row + x3) as usize]) * cx3;
            acc += row_val * cy;
        }
        out[idx as usize] = E::cast_from(acc);
    }
}

#[cube(launch_unchecked)]
fn bicubic_bwd<E: Numeric, A: Float>(
    grad_out: &[E],
    grad_in: &mut [E],
    ratio_h: InputScalar,
    ratio_w: InputScalar,
    count: u32,
    ih: u32,
    iw: u32,
    oh: u32,
    ow: u32,
    #[comptime] align_corners: bool,
    #[comptime] cuda_reduced: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let ratio_h = ratio_h.get::<A>();
    let ratio_w = ratio_w.get::<A>();
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ix = idx % iw;
        let r1 = idx / iw;
        let iy = r1 % ih;
        let nc = r1 / ih;
        if ih == oh && iw == ow {
            grad_in[idx as usize] = grad_out[idx as usize];
        } else {
            let (oy0, oy1) = cubic_out_range::<A>(iy, ih, oh, ratio_h, align_corners);
            let (ox0, ox1) = cubic_out_range::<A>(ix, iw, ow, ratio_w, align_corners);
            let mut acc = A::new(0.0f32);
            if comptime!(cuda_reduced) {
                // Edge taps may clamp to the same pixel. They still round separately.
                for tap in 0..16u32 {
                    for oy in oy0..oy1 {
                        let (y, wy) = cubic_tap::<A>(oy, ih, ratio_h, tap / 4u32, align_corners);
                        if y == iy {
                            let base = (nc * oh + oy) * ow;
                            for ox in ox0..ox1 {
                                let (x, wx) =
                                    cubic_tap::<A>(ox, iw, ratio_w, tap % 4u32, align_corners);
                                if x == ix {
                                    let value = A::cast_from(grad_out[(base + ox) as usize]);
                                    acc = reduced_add::<E, A>(acc, value * wy * wx);
                                }
                            }
                        }
                    }
                }
            } else {
                for oy in oy0..oy1 {
                    let wy = cubic_weight_for_input::<A>(oy, iy, ih, ratio_h, align_corners);
                    let base = (nc * oh + oy) * ow;
                    for ox in ox0..ox1 {
                        let wx = cubic_weight_for_input::<A>(ox, ix, iw, ratio_w, align_corners);
                        acc += A::cast_from(grad_out[(base + ox) as usize]) * (wy * wx);
                    }
                }
            }
            grad_in[idx as usize] = E::cast_from(acc);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Antialiased 2D kernels (bilinear_aa, bicubic_aa)

#[cube(launch_unchecked)]
fn aa2d_fwd<E: Numeric, A: Float>(
    input: &[E],
    out: &mut [E],
    scale_h: InputScalar,
    scale_w: InputScalar,
    count: u32,
    ih: u32,
    iw: u32,
    oh: u32,
    ow: u32,
    #[comptime] is_cubic: bool,
    #[comptime] cuda_reduced: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let scale_h = scale_h.get::<A>();
    let scale_w = scale_w.get::<A>();
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ox = idx % ow;
        let r1 = idx / ow;
        let oy = r1 % oh;
        let nc = r1 / oh;
        let (ymin, ysize, ycenter) = aa_span::<A>(oy, ih, scale_h, is_cubic);
        let (xmin, xsize, xcenter) = aa_span::<A>(ox, iw, scale_w, is_cubic);
        let inv_h = select(scale_h >= A::new(1.0f32), A::new(1.0f32) / scale_h, A::new(1.0f32));
        let inv_w = select(scale_w >= A::new(1.0f32), A::new(1.0f32) / scale_w, A::new(1.0f32));
        let mut total_y = A::new(0.0f32);
        for j in 0..ysize {
            total_y += aa_filter_eval::<A>(
                aa_distance::<A>(ymin, j, ycenter, cuda_reduced) * inv_h,
                is_cubic,
            );
        }
        let mut total_x = A::new(0.0f32);
        for i in 0..xsize {
            total_x += aa_filter_eval::<A>(
                aa_distance::<A>(xmin, i, xcenter, cuda_reduced) * inv_w,
                is_cubic,
            );
        }
        let mut acc = A::new(0.0f32);
        if total_y != A::new(0.0f32) && total_x != A::new(0.0f32) {
            for j in 0..ysize {
                let wy = aa_filter_eval::<A>(
                    aa_distance::<A>(ymin, j, ycenter, cuda_reduced) * inv_h,
                    is_cubic,
                );
                let wy = aa_normalized::<E, A>(wy, total_y, cuda_reduced);
                let row = (nc * ih + ymin + j) * iw;
                let mut row_acc = A::new(0.0f32);
                for i in 0..xsize {
                    let wx = aa_filter_eval::<A>(
                        aa_distance::<A>(xmin, i, xcenter, cuda_reduced) * inv_w,
                        is_cubic,
                    );
                    let wx = aa_normalized::<E, A>(wx, total_x, cuda_reduced);
                    row_acc += A::cast_from(input[(row + xmin + i) as usize]) * wx;
                }
                if comptime!(cuda_reduced) {
                    row_acc = A::cast_from(E::cast_from(row_acc));
                }
                acc += row_acc * wy;
            }
        }
        out[idx as usize] = E::cast_from(acc);
    }
}

// All outputs with the same clamped window start reach a given input
// at the same filter tap. Window starts are monotone in the output index.
#[cube]
fn aa_last_group<A: Float>(
    begin: u32,
    end: u32,
    size: u32,
    scale: A,
    #[comptime] cubic: bool,
) -> u32 {
    let mut first = end - 1u32;
    let (start, _, _) = aa_span::<A>(first, size, scale, cubic);
    while first > begin {
        let (previous, _, _) = aa_span::<A>(first - 1u32, size, scale, cubic);
        if previous != start {
            break;
        }
        first -= 1u32;
    }
    first
}

#[cube(launch_unchecked)]
fn aa2d_bwd<E: Numeric, A: Float>(
    grad_out: &[E],
    grad_in: &mut [E],
    scale_h: InputScalar,
    scale_w: InputScalar,
    count: u32,
    ih: u32,
    iw: u32,
    oh: u32,
    ow: u32,
    #[comptime] is_cubic: bool,
    #[comptime] cuda_reduced: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let scale_h = scale_h.get::<A>();
    let scale_w = scale_w.get::<A>();
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ix = idx % iw;
        let r1 = idx / iw;
        let iy = r1 % ih;
        let nc = r1 / ih;
        let (oy0, oy1) = aa_out_range::<A>(iy, ih, oh, scale_h, is_cubic);
        let (ox0, ox1) = aa_out_range::<A>(ix, iw, ow, scale_w, is_cubic);
        let mut acc = A::new(0.0f32);
        if comptime!(cuda_reduced) {
            // UpSampleBilinear2d.cu visits filter rows then columns, with
            // output lanes in parallel. For a fixed input, increasing taps
            // correspond to decreasing window starts. Keep the lane order
            // inside each group without racing stores to the same gradient.
            let mut ye = oy1;
            while ye > oy0 {
                let ys = aa_last_group::<A>(oy0, ye, ih, scale_h, is_cubic);
                let mut xe = ox1;
                while xe > ox0 {
                    let xs = aa_last_group::<A>(ox0, xe, iw, scale_w, is_cubic);
                    for oy in ys..ye {
                        let wy = aa_weight_for_input::<E, A>(oy, iy, ih, scale_h, is_cubic, true);
                        let base = (nc * oh + oy) * ow;
                        for ox in xs..xe {
                            let wx =
                                aa_weight_for_input::<E, A>(ox, ix, iw, scale_w, is_cubic, true);
                            let grad = A::cast_from(grad_out[(base + ox) as usize]);
                            let weight = A::cast_from(E::cast_from(wx * wy));
                            acc = reduced_add::<E, A>(acc, weight * grad);
                        }
                    }
                    xe = xs;
                }
                ye = ys;
            }
        } else {
            for oy in oy0..oy1 {
                let wy = aa_weight_for_input::<E, A>(oy, iy, ih, scale_h, is_cubic, false);
                let base = (nc * oh + oy) * ow;
                for ox in ox0..ox1 {
                    let wx = aa_weight_for_input::<E, A>(ox, ix, iw, scale_w, is_cubic, false);
                    let grad = A::cast_from(grad_out[(base + ox) as usize]);
                    acc += grad * (wy * wx);
                }
            }
        }
        grad_in[idx as usize] = E::cast_from(acc);
    }
}

// -------------------------------------------------------------------------------------------------
// AdaptiveAvgPool3d kernels

#[cube]
fn adaptive_start(out_idx: u32, out_size: u32, in_size: u32) -> u32 {
    (out_idx / out_size) * in_size + ((out_idx % out_size) * in_size) / out_size
}

#[cube]
fn adaptive_end(out_idx: u32, out_size: u32, in_size: u32) -> u32 {
    1u32 + ((out_idx + 1u32) * in_size - 1u32) / out_size
}

#[cube(launch_unchecked)]
fn adaptive_avg_pool3d_fwd<E: Numeric, A: Float>(
    input: &[E],
    out: &mut [E],
    count: u32,
    id: u32,
    ih: u32,
    iw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    #[comptime] cuda_reduced: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ox = idx % ow;
        let r1 = idx / ow;
        let oy = r1 % oh;
        let r2 = r1 / oh;
        let oz = r2 % od;
        let nc = r2 / od;
        let z0 = adaptive_start(oz, od, id);
        let z1 = adaptive_end(oz, od, id);
        let y0 = adaptive_start(oy, oh, ih);
        let y1 = adaptive_end(oy, oh, ih);
        let x0 = adaptive_start(ox, ow, iw);
        let x1 = adaptive_end(ox, ow, iw);
        let mut sum = A::new(0.0f32);
        for iz in z0..z1 {
            for iy in y0..y1 {
                let row = ((nc * id + iz) * ih + iy) * iw;
                for ix in x0..x1 {
                    sum += A::cast_from(input[(row + ix) as usize]);
                    if comptime!(!cuda_reduced) {
                        sum = A::cast_from(E::cast_from(sum));
                    }
                }
            }
        }
        if comptime!(cuda_reduced) {
            // AdaptiveAveragePooling3d.cu sums in accscalar_t and divides once.
            let count = (z1 - z0) * (y1 - y0) * (x1 - x0);
            out[idx as usize] = E::cast_from(sum / A::cast_from(count));
        } else {
            let depth = E::cast_from(sum / A::cast_from(z1 - z0));
            let height = E::cast_from(A::cast_from(depth) / A::cast_from(y1 - y0));
            out[idx as usize] = E::cast_from(A::cast_from(height) / A::cast_from(x1 - x0));
        }
    }
}

#[cube(launch_unchecked)]
fn adaptive_avg_pool3d_bwd<E: Numeric, A: Float>(
    grad_out: &[E],
    grad_in: &mut [E],
    count: u32,
    id: u32,
    ih: u32,
    iw: u32,
    od: u32,
    oh: u32,
    ow: u32,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let idx = ABSOLUTE_POS_X;
    if idx < count {
        let ix = idx % iw;
        let r1 = idx / iw;
        let iy = r1 % ih;
        let r2 = r1 / ih;
        let iz = r2 % id;
        let nc = r2 / id;
        let oz0 = (iz * od) / id;
        let oz1 = clamp_max(((iz + 1u32) * od).div_ceil(id), od);
        let oy0 = (iy * oh) / ih;
        let oy1 = clamp_max(((iy + 1u32) * oh).div_ceil(ih), oh);
        let ox0 = (ix * ow) / iw;
        let ox1 = clamp_max(((ix + 1u32) * ow).div_ceil(iw), ow);
        let mut sum = A::new(0.0f32);
        for oz in oz0..oz1 {
            let z0 = adaptive_start(oz, od, id);
            let z1 = adaptive_end(oz, od, id);
            if iz >= z0 && iz < z1 {
                for oy in oy0..oy1 {
                    let y0 = adaptive_start(oy, oh, ih);
                    let y1 = adaptive_end(oy, oh, ih);
                    if iy >= y0 && iy < y1 {
                        let base = ((nc * od + oz) * oh + oy) * ow;
                        for ox in ox0..ox1 {
                            let x0 = adaptive_start(ox, ow, iw);
                            let x1 = adaptive_end(ox, ow, iw);
                            if ix >= x0 && ix < x1 {
                                let value = A::cast_from(grad_out[(base + ox) as usize]);
                                let depth = E::cast_from(value / A::cast_from(z1 - z0));
                                let height =
                                    E::cast_from(A::cast_from(depth) / A::cast_from(y1 - y0));
                                let delta =
                                    E::cast_from(A::cast_from(height) / A::cast_from(x1 - x0));
                                sum = A::cast_from(E::cast_from(sum + A::cast_from(delta)));
                            }
                        }
                    }
                }
            }
        }
        grad_in[idx as usize] = E::cast_from(sum);
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel wrappers

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NearestFwdKernel {
    elem: Elem,
    exact: bool,
}

impl Kernel for NearestFwdKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        Box::new(nearest_fwd::NearestFwd::new(
            settings,
            device,
            props,
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            self.exact,
            self.elem.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NearestBwdKernel {
    elem: Elem,
    acc: Elem,
    exact: bool,
}

impl Kernel for NearestBwdKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        Box::new(nearest_bwd::NearestBwd::new(
            settings,
            device,
            props,
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            self.exact,
            self.elem.ty(),
            self.acc.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LinearKernel {
    cuda_reduced: bool,
    elem: Elem,
    acc: Elem,
    nd: u32,
    align_corners: bool,
    backward: bool,
}

impl Kernel for LinearKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        let n = || number(self.acc.ty());
        if self.backward {
            Box::new(linear_bwd::LinearBwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                n(),
                n(),
                n(),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                self.nd,
                self.align_corners,
                self.cuda_reduced,
                self.elem.ty(),
                self.acc.ty(),
            ))
        } else {
            Box::new(linear_fwd::LinearFwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                n(),
                n(),
                n(),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                self.nd,
                self.align_corners,
                self.elem.ty(),
                self.acc.ty(),
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BicubicKernel {
    cuda_reduced: bool,
    elem: Elem,
    acc: Elem,
    align_corners: bool,
    backward: bool,
}

impl Kernel for BicubicKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        let n = || number(self.acc.ty());
        if self.backward {
            Box::new(bicubic_bwd::BicubicBwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                n(),
                n(),
                (),
                (),
                (),
                (),
                (),
                self.align_corners,
                self.cuda_reduced,
                self.elem.ty(),
                self.acc.ty(),
            ))
        } else {
            Box::new(bicubic_fwd::BicubicFwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                n(),
                n(),
                (),
                (),
                (),
                (),
                (),
                self.align_corners,
                self.elem.ty(),
                self.acc.ty(),
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Aa2dKernel {
    cuda_reduced: bool,
    elem: Elem,
    acc: Elem,
    is_cubic: bool,
    backward: bool,
}

impl Kernel for Aa2dKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        let n = || number(self.acc.ty());
        if self.backward {
            Box::new(aa2d_bwd::Aa2dBwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                n(),
                n(),
                (),
                (),
                (),
                (),
                (),
                self.is_cubic,
                self.cuda_reduced,
                self.elem.ty(),
                self.acc.ty(),
            ))
        } else {
            Box::new(aa2d_fwd::Aa2dFwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                n(),
                n(),
                (),
                (),
                (),
                (),
                (),
                self.is_cubic,
                self.cuda_reduced,
                self.elem.ty(),
                self.acc.ty(),
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AdaptiveAvg3dKernel {
    cuda_reduced: bool,
    elem: Elem,
    acc: Elem,
    backward: bool,
}

impl Kernel for AdaptiveAvg3dKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        if self.backward {
            Box::new(adaptive_avg_pool3d_bwd::AdaptiveAvgPool3dBwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                self.elem.ty(),
                self.acc.ty(),
            ))
        } else {
            Box::new(adaptive_avg_pool3d_fwd::AdaptiveAvgPool3dFwd::new(
                settings,
                device,
                props,
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                self.cuda_reduced,
                self.elem.ty(),
                self.acc.ty(),
            ))
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Dispatch entry points

/// `compute_scales_value`
fn compute_scales_value_f64(scale: Option<f64>, input: i64, output: i64) -> f64 {
    scale.filter(|scale| *scale > 0.0).map_or(input as f64 / output as f64, |scale| 1.0 / scale)
}

/// `area_pixel_compute_scale`
fn area_pixel_compute_scale_f64(
    input: i64,
    output: i64,
    align_corners: bool,
    scale: Option<f64>,
) -> f64 {
    match (align_corners, output) {
        (true, 2..) => (input - 1) as f64 / (output - 1) as f64,
        (true, _) => 0.0,
        _ => compute_scales_value_f64(scale, input, output),
    }
}

fn run(own: &Upsampling, name: &str, from: &Tensor, to: &Tensor, is_backward: bool) -> Result<()> {
    let (mode, align_corners, scales) = (own.mode, own.align_corners, &own.scales[..]);
    if from.device().is_cuda() {
        // The Lanczos schemas only register CPU implementations upstream.
        if mode == UpsampleMode::LanczosAA {
            return Err(torch_error!(NotImplemented, "Could not run 'aten::{name}' on CUDA"));
        }
        if !mode.is_nearest() && from.dtype() == ScalarType::Byte {
            let op = if mode == UpsampleMode::Cubic {
                "upsample_bicubic2d"
            } else {
                "upsample_bilinear2d"
            };
            return Err(torch_error!(
                NotImplemented,
                "\"{op}_out_frame\" not implemented for 'Byte'"
            ));
        }
        // The CUDA antialias forward launch uses batch * channels as grid.z.
        if !is_backward && mode.is_antialiased() && from.numel() == 0 {
            return Err(torch_error!(Accelerator, "CUDA error: invalid configuration argument"));
        }
    }
    with_upsample_layout(from, to, false, |from, to, _| match mode {
        _ if !is_backward
            && from.dtype() == ScalarType::Byte
            && (from.dim() == 4 || (from.dim() == 5 && mode == UpsampleMode::Linear))
            && !mode.is_nearest() =>
        {
            separable(own, from, to, false)
        }
        UpsampleMode::Nearest => upsample_nearest_gpu(from, to, scales, false, is_backward),
        UpsampleMode::NearestExact => upsample_nearest_gpu(from, to, scales, true, is_backward),
        UpsampleMode::Linear => upsample_linear_gpu(from, to, align_corners, scales, is_backward),
        UpsampleMode::Cubic => {
            upsample_bicubic2d_gpu(from, to, align_corners, scales[0], scales[1], is_backward)
        }
        UpsampleMode::LinearAA | UpsampleMode::CubicAA => {
            let is_cubic = mode == UpsampleMode::CubicAA;
            let [height, width] = [scales[0], scales[1]];
            upsample_aa2d_gpu(from, to, align_corners, height, width, is_cubic, is_backward)
        }
        UpsampleMode::LanczosAA => separable(own, from, to, is_backward),
    })
}

pub(crate) fn upsample_kernel(
    own: &Upsampling,
    name: &str,
    x: &Tensor,
    out: &Tensor,
) -> Result<()> {
    run(own, name, x, out, false)
}

pub(crate) fn upsample_backward_kernel(
    own: &Upsampling,
    name: &str,
    grad: &Tensor,
    out: &Tensor,
) -> Result<()> {
    run(own, name, grad, out, true)
}

/// Only the adaptive windows, which are the only ones that exist for three dimensions so far.
pub(crate) fn average_kernel(_: &Averages<3>, input: &Tensor, out: &Tensor) -> Result<()> {
    adaptive_avg_pool3d_gpu(input, out, false)
}

pub(crate) fn average_backward_kernel(_: &Averages<3>, grad: &Tensor, out: &Tensor) -> Result<()> {
    adaptive_avg_pool3d_gpu(grad, out, true)
}

fn elem_float_or_byte(dtype: ScalarType, name: &str) -> Result<Elem> {
    match dtype {
        ScalarType::Float | ScalarType::Double | ScalarType::Half | ScalarType::BFloat16 => {
            Elem::real(dtype, name)
        }
        ScalarType::Byte => Ok(Elem::U8),
        _ => {
            Err(torch_error!(NotImplemented, "\"{name}\" not implemented for '{dtype}' on the GPU"))
        }
    }
}

fn spatial_3d(sizes: &[i64], nd: usize) -> [u32; 3] {
    match nd {
        1 => [1, 1, sizes[2] as u32],
        2 => [1, sizes[2] as u32, sizes[3] as u32],
        3 => [sizes[2] as u32, sizes[3] as u32, sizes[4] as u32],
        _ => unreachable!(),
    }
}

fn upsample_nearest_gpu(
    src: &Tensor,
    dst: &Tensor,
    scales: &[Option<f64>],
    exact: bool,
    backward: bool,
) -> Result<()> {
    let name = match (exact, backward) {
        (false, false) => "upsample_nearest",
        (true, false) => "_upsample_nearest_exact",
        (false, true) => "upsample_nearest_backward",
        (true, true) => "_upsample_nearest_exact_backward",
    };
    let elem = elem_float_or_byte(src.dtype(), name)?;
    let operands = KernelOperands::new([(src, Access::Read), (dst, Access::Write)]);
    let locked = operands.lock()?;
    let m0 = operands.meta(0);
    let m1 = operands.meta(1);
    let max = u32::MAX as i64;
    torch_check!(m0.numel() <= max && m1.numel() <= max, "{name} is too large for the GPU");
    let nd = scales.len();
    let (in_meta, out_meta) = if backward { (m1, m0) } else { (m0, m1) };
    let [id, ih, iw] = spatial_3d(in_meta.sizes(), nd);
    let [od, oh, ow] = spatial_3d(out_meta.sizes(), nd);
    let mut sc = [1.0f32; 3];
    let in_dims = [id, ih, iw];
    let out_dims = [od, oh, ow];
    for (d, &scale) in scales.iter().enumerate() {
        let slot = 3 - nd + d;
        sc[slot] =
            compute_scales_value_f64(scale, in_dims[slot] as i64, out_dims[slot] as i64) as f32;
    }
    let count = m1.numel() as u32;
    let mem0 = locked.guard().data_ptr(m0.storage()?)?;
    let mem1 = locked.guard().data_ptr(m1.storage()?)?;
    let off0 = m0.storage_offset() as usize * m0.itemsize();
    let off1 = m1.storage_offset() as usize * m1.itemsize();

    if backward {
        let acc = if elem == Elem::U8 { Elem::U32 } else { elem.opmath() };
        let kernel = NearestBwdKernel { elem, acc, exact };
        let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
            .read(mem0, off0, u32::MAX)
            .write(mem1, off1, u32::MAX)
            .f32(sc[0])
            .f32(sc[1])
            .f32(sc[2])
            .u32s([count, id, ih, iw, od, oh, ow]);
        queue(src.device())?.push(cmd)
    } else {
        let kernel = NearestFwdKernel { elem, exact };
        let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
            .read(mem0, off0, u32::MAX)
            .write(mem1, off1, u32::MAX)
            .f32(sc[0])
            .f32(sc[1])
            .f32(sc[2])
            .u32s([count, id, ih, iw, od, oh, ow]);
        queue(src.device())?.push(cmd)
    }
}

fn upsample_linear_gpu(
    src: &Tensor,
    dst: &Tensor,
    align_corners: bool,
    scales: &[Option<f64>],
    backward: bool,
) -> Result<()> {
    let name = if backward { "upsample_linear_backward" } else { "upsample_linear" };
    let elem = Elem::real(src.dtype(), name)?;
    let acc = elem.opmath();
    let operands = KernelOperands::new([(src, Access::Read), (dst, Access::Write)]);
    let locked = operands.lock()?;
    let m0 = operands.meta(0);
    let m1 = operands.meta(1);
    let max = u32::MAX as i64;
    torch_check!(m0.numel() <= max && m1.numel() <= max, "{name} is too large for the GPU");
    let nd = scales.len();
    let (in_meta, out_meta) = if backward { (m1, m0) } else { (m0, m1) };
    let [id, ih, iw] = spatial_3d(in_meta.sizes(), nd);
    let [od, oh, ow] = spatial_3d(out_meta.sizes(), nd);
    let mut ratios = [1.0f64; 3];
    let in_dims = [id, ih, iw];
    let out_dims = [od, oh, ow];
    for (d, &scale) in scales.iter().enumerate() {
        let slot = 3 - nd + d;
        ratios[slot] = area_pixel_compute_scale_f64(
            in_dims[slot] as i64,
            out_dims[slot] as i64,
            align_corners,
            scale,
        );
    }
    let count = m1.numel() as u32;
    let mem0 = locked.guard().data_ptr(m0.storage()?)?;
    let mem1 = locked.guard().data_ptr(m1.storage()?)?;
    let off0 = m0.storage_offset() as usize * m0.itemsize();
    let off1 = m1.storage_offset() as usize * m1.itemsize();
    let kernel = LinearKernel {
        cuda_reduced: src.device().is_cuda() && src.dtype().is_reduced_floating_type(),
        elem,
        acc,
        nd: nd as u32,
        align_corners,
        backward,
    };
    let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(mem0, off0, u32::MAX)
        .write(mem1, off1, u32::MAX)
        .real(acc, ratios[0])
        .real(acc, ratios[1])
        .real(acc, ratios[2])
        .u32s([count, id, ih, iw, od, oh, ow]);
    queue(src.device())?.push(cmd)
}

fn upsample_bicubic2d_gpu(
    src: &Tensor,
    dst: &Tensor,
    align_corners: bool,
    scales_h: Option<f64>,
    scales_w: Option<f64>,
    backward: bool,
) -> Result<()> {
    let name = if backward { "upsample_bicubic2d_backward" } else { "upsample_bicubic2d" };
    let elem = Elem::real(src.dtype(), name)?;
    let acc = elem.opmath();
    let operands = KernelOperands::new([(src, Access::Read), (dst, Access::Write)]);
    let locked = operands.lock()?;
    let m0 = operands.meta(0);
    let m1 = operands.meta(1);
    let max = u32::MAX as i64;
    torch_check!(m0.numel() <= max && m1.numel() <= max, "{name} is too large for the GPU");
    let (in_meta, out_meta) = if backward { (m1, m0) } else { (m0, m1) };
    let [_, ih, iw] = spatial_3d(in_meta.sizes(), 2);
    let [_, oh, ow] = spatial_3d(out_meta.sizes(), 2);
    let rh = area_pixel_compute_scale_f64(ih as i64, oh as i64, align_corners, scales_h);
    let rw = area_pixel_compute_scale_f64(iw as i64, ow as i64, align_corners, scales_w);
    let count = m1.numel() as u32;
    let mem0 = locked.guard().data_ptr(m0.storage()?)?;
    let mem1 = locked.guard().data_ptr(m1.storage()?)?;
    let off0 = m0.storage_offset() as usize * m0.itemsize();
    let off1 = m1.storage_offset() as usize * m1.itemsize();
    let kernel = BicubicKernel {
        cuda_reduced: src.device().is_cuda() && src.dtype().is_reduced_floating_type(),
        elem,
        acc,
        align_corners,
        backward,
    };
    let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(mem0, off0, u32::MAX)
        .write(mem1, off1, u32::MAX)
        .real(acc, rh)
        .real(acc, rw)
        .u32s([count, ih, iw, oh, ow]);
    queue(src.device())?.push(cmd)
}

fn upsample_aa2d_gpu(
    src: &Tensor,
    dst: &Tensor,
    align_corners: bool,
    scales_h: Option<f64>,
    scales_w: Option<f64>,
    is_cubic: bool,
    backward: bool,
) -> Result<()> {
    let name = match (is_cubic, backward) {
        (false, false) => "_upsample_bilinear2d_aa",
        (false, true) => "_upsample_bilinear2d_aa_backward",
        (true, false) => "_upsample_bicubic2d_aa",
        (true, true) => "_upsample_bicubic2d_aa_backward",
    };
    let elem = Elem::real(src.dtype(), name)?;
    let acc = elem.opmath();
    let operands = KernelOperands::new([(src, Access::Read), (dst, Access::Write)]);
    let locked = operands.lock()?;
    let m0 = operands.meta(0);
    let m1 = operands.meta(1);
    let max = u32::MAX as i64;
    torch_check!(m0.numel() <= max && m1.numel() <= max, "{name} is too large for the GPU");
    let (in_meta, out_meta) = if backward { (m1, m0) } else { (m0, m1) };
    let [_, ih, iw] = spatial_3d(in_meta.sizes(), 2);
    let [_, oh, ow] = spatial_3d(out_meta.sizes(), 2);
    let sh = area_pixel_compute_scale_f64(ih as i64, oh as i64, align_corners, scales_h);
    let sw = area_pixel_compute_scale_f64(iw as i64, ow as i64, align_corners, scales_w);
    let count = m1.numel() as u32;
    let mem0 = locked.guard().data_ptr(m0.storage()?)?;
    let mem1 = locked.guard().data_ptr(m1.storage()?)?;
    let off0 = m0.storage_offset() as usize * m0.itemsize();
    let off1 = m1.storage_offset() as usize * m1.itemsize();
    let kernel = Aa2dKernel {
        cuda_reduced: src.device().is_cuda() && src.dtype().is_reduced_floating_type(),
        elem,
        acc,
        is_cubic,
        backward,
    };
    let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(mem0, off0, u32::MAX)
        .write(mem1, off1, u32::MAX)
        .real(acc, sh)
        .real(acc, sw)
        .u32s([count, ih, iw, oh, ow]);
    queue(src.device())?.push(cmd)
}

fn adaptive_avg_pool3d_gpu(src: &Tensor, dst: &Tensor, backward: bool) -> Result<()> {
    let name = if backward { "adaptive_avg_pool3d_backward" } else { "adaptive_avg_pool3d" };
    let elem = Elem::real(src.dtype(), name)?;
    let acc = elem.opmath();
    let operands = KernelOperands::new([(src, Access::Read), (dst, Access::Write)]);
    let locked = operands.lock()?;
    let m0 = operands.meta(0);
    let m1 = operands.meta(1);
    let max = u32::MAX as i64;
    torch_check!(m0.numel() <= max && m1.numel() <= max, "{name} is too large for the GPU");
    let (in_meta, out_meta) = if backward { (m1, m0) } else { (m0, m1) };
    let isz = in_meta.sizes();
    let osz = out_meta.sizes();
    let r = isz.len();
    let (id, ih, iw) = (isz[r - 3] as u32, isz[r - 2] as u32, isz[r - 1] as u32);
    let (od, oh, ow) = (osz[r - 3] as u32, osz[r - 2] as u32, osz[r - 1] as u32);
    let count = m1.numel() as u32;
    let mem0 = locked.guard().data_ptr(m0.storage()?)?;
    let mem1 = locked.guard().data_ptr(m1.storage()?)?;
    let off0 = m0.storage_offset() as usize * m0.itemsize();
    let off1 = m1.storage_offset() as usize * m1.itemsize();
    let kernel = AdaptiveAvg3dKernel {
        cuda_reduced: src.device().is_cuda() && src.dtype().is_reduced_floating_type(),
        elem,
        acc,
        backward,
    };
    let cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(mem0, off0, u32::MAX)
        .write(mem1, off1, u32::MAX)
        .u32s([count, id, ih, iw, od, oh, ow]);
    queue(src.device())?.push(cmd)
}

// The host prepares coefficients from dimensions only. Each pass reads and
// filters pixels on the device, including the intermediate rounding of bytes.
#[cube(launch_unchecked)]
fn filter_axis<E: Numeric, A: Numeric>(
    src: &[E],
    dst: &mut [E],
    offsets: &[u32],
    indices: &[u32],
    weights: &[A],
    count: u32,
    input: u32,
    output: u32,
    step: u32,
    bits: u32,
    #[comptime] byte: bool,
    #[define(E)] _e: ElemType,
    #[define(A)] _a: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let j = i / step % output;
        let base = (i / step / output) * input * step + i % step;
        let mut value = A::cast_from(0i32);
        for k in offsets[j as usize]..offsets[(j + 1u32) as usize] {
            let pos = base + indices[k as usize] * step;
            value += A::cast_from(src[pos as usize]) * weights[k as usize];
        }
        if comptime!(byte) {
            let bits = i32::cast_from(bits);
            let rounded = (i32::cast_from(value) + (1i32 << (bits - 1i32))) >> bits;
            dst[i as usize] = E::cast_from(clamp(rounded, 0i32, 255i32));
        } else {
            dst[i as usize] = E::cast_from(value);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FilterAxis(Elem, Elem);

impl Kernel for FilterAxis {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, props) = target.properties();
        Box::new(filter_axis::FilterAxis::new(
            settings,
            device,
            props,
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            (),
            self.0 == Elem::U8,
            self.0.ty(),
            self.1.ty(),
        ))
    }
}

fn filter_pass(src: &Tensor, dst: &Tensor, axis: usize, table: Weights) -> Result<()> {
    let device = src.device();
    let elem = elem_float_or_byte(src.dtype(), "upsample")?;
    let (table, weights, bits, acc) = if elem == Elem::U8 {
        let (merged, values, bits) = table.fixed_point();
        let values: Vec<i32> = values.into_iter().map(i32::from).collect();
        let weights = Tensor::try_from_slice(&values, [values.len() as i64])?;
        (merged, weights, bits, Elem::I32)
    } else {
        let weights = Tensor::try_from_slice(&table.weights, [table.weights.len() as i64])?;
        (table, weights.try_to(src.dtype())?, 0, elem)
    };
    let upload = |values: &[usize]| {
        let words: Vec<u32> = values.iter().map(|&n| n as u32).collect();
        Tensor::try_from_slice(&words, [words.len() as i64])?.try_to(device)
    };
    torch_check!(table.indices.len() < u32::MAX as usize, "upsample filter is too large");
    let starts = upload(&table.starts)?;
    let indices = upload(&table.indices)?;
    let weights = weights.try_to(device)?;
    let operands = KernelOperands::new([
        (src, Access::Read),
        (dst, Access::Write),
        (&starts, Access::Read),
        (&indices, Access::Read),
        (&weights, Access::Read),
    ]);
    let locked = operands.lock()?;
    let (from, to) = (operands.meta(0), operands.meta(1));
    torch_check!(
        from.numel() <= u32::MAX as i64 && to.numel() <= u32::MAX as i64,
        "upsample is too large for the GPU"
    );
    let count = to.numel() as u32;
    let step = to.sizes()[axis + 1..].iter().product::<i64>() as u32;
    let kernel = FilterAxis(elem, acc);
    let mut cmd = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1]);
    for i in 0..5 {
        let meta = operands.meta(i);
        let mem = locked.guard().data_ptr(meta.storage()?)?;
        let offset = meta.storage_offset() as usize * meta.itemsize();
        cmd = if i == 1 {
            cmd.write(mem, offset, count)
        } else {
            cmd.read(mem, offset, meta.numel() as u32)
        };
    }
    queue(device)?.push(cmd.u32s([
        count,
        from.sizes()[axis] as u32,
        to.sizes()[axis] as u32,
        step,
        bits,
    ]))
}

fn separable(own: &Upsampling, src: &Tensor, dst: &Tensor, backward: bool) -> Result<()> {
    let (input, output) = if backward { (dst, src) } else { (src, dst) };
    let rules = Rules {
        is_double: true,
        stored: ScalarType::Double,
        by_index: false,
        skips_equal: !backward,
    };
    let tables = own.all_weights(&input.sizes(), &output.sizes(), rules);
    let mut size = src.sizes();
    let opts = src.options();
    let mut source = src.shallow_clone();
    for (axis, mut table) in (2..size.len()).rev().zip(tables.into_iter().rev()) {
        if backward {
            table = table.transposed(input.sizes()[axis] as usize);
        }
        size[axis] = dst.sizes()[axis];
        let target = if axis == 2 {
            dst.shallow_clone()
        } else {
            torch2rust_aten::ops::empty::call(
                &size,
                opts.dtype_opt,
                None,
                opts.device_opt,
                None,
                None,
            )?
        };
        filter_pass(&source, &target, axis, table)?;
        source = target;
    }
    Ok(())
}
