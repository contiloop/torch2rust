// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/UpSample.h
//   ported  aten/src/ATen/native/UpSample.cpp
//   merged  aten/src/ATen/native/UpSampleNearest1d.cpp
//   merged  aten/src/ATen/native/UpSampleNearest2d.cpp
//   merged  aten/src/ATen/native/UpSampleNearest3d.cpp
//   merged  aten/src/ATen/native/UpSampleLinear1d.cpp
//   merged  aten/src/ATen/native/UpSampleBilinear2d.cpp
//   merged  aten/src/ATen/native/UpSampleBicubic2d.cpp
//   merged  aten/src/ATen/native/UpSampleLanczos2d.cpp
//   merged  aten/src/ATen/native/UpSampleTrilinear3d.cpp

//! Interpolation of images: the sizes, and for each dimension the elements of the input that an element of
//! the output adds up ([`Weights`]). With these, all modes and their gradients are the same computation.

use crate::memory_overlap::{MemOverlapStatus, get_overlap_status};
use crate::native::pool::Window;
use crate::{StructuredOutputs, Tensor, ops};
use smallvec::SmallVec;
use std::ops::Range;
use torch2rust_c10::{
    MemoryFormat, Result, ScalarType, TensorOptions, bf16, f16, torch_check, torch_error,
};

/// How an element of the output comes from its neighbours in the input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UpsampleMode {
    /// The neighbour that `nearest` picks, kept as it is although it leans to the start.
    Nearest,
    NearestExact,
    Linear,
    Cubic,
    /// With antialiasing, the filter gets wider when an image shrinks.
    LinearAA,
    CubicAA,
    LanczosAA,
}

impl UpsampleMode {
    pub fn is_nearest(self) -> bool {
        matches!(self, UpsampleMode::Nearest | UpsampleMode::NearestExact)
    }

    pub fn is_antialiased(self) -> bool {
        matches!(self, UpsampleMode::LinearAA | UpsampleMode::CubicAA | UpsampleMode::LanczosAA)
    }

    /// The width of the filter of an antialiased mode and its value at a distance (`aa_filter`).
    fn filter(self) -> (f64, fn(f64) -> f64) {
        fn cubic(x: f64) -> f64 {
            const A: f64 = -0.5;
            match x.abs() {
                x if x < 1.0 => cubic_convolution1(x, A),
                x if x < 2.0 => cubic_convolution2(x, A),
                _ => 0.0,
            }
        }
        fn sinc(x: f64) -> f64 {
            let x = x * std::f64::consts::PI;
            if x == 0.0 { 1.0 } else { x.sin() / x }
        }
        match self {
            UpsampleMode::CubicAA => (4.0, cubic),
            UpsampleMode::LanczosAA => {
                (6.0, |x| if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 })
            }
            _ => (2.0, |x| (1.0 - x.abs()).max(0.0)),
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Output size and shape checks

pub fn compute_output_size(
    input_size: &[i64],
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<SmallVec<[i64; 3]>> {
    let spatial_dimensions = input_size.len() as i64 - 2;
    if let Some(osize) = output_size {
        torch_check!(
            scale_factors.is_none(),
            "Must specify exactly one of output_size and scale_factors"
        );
        torch_check!(
            osize.len() as i64 == spatial_dimensions,
            "Expected output_size to have length {spatial_dimensions}, got {}",
            osize.len()
        );
        return Ok(SmallVec::from_slice(osize));
    }
    if let Some(scales) = scale_factors {
        torch_check!(
            scales.len() as i64 == spatial_dimensions,
            "Expected scale_factors to have length {spatial_dimensions}, got {}",
            scales.len()
        );
        let mut ret = SmallVec::with_capacity(spatial_dimensions as usize);
        for i in 0..spatial_dimensions as usize {
            let odim = (input_size[i + 2] as f64) * scales[i];
            torch_check!(
                odim.is_finite() && odim >= i64::MIN as f64 && odim < 9_223_372_036_854_775_808.0,
                "value cannot be converted to type int64_t without overflow"
            );
            ret.push(odim as i64);
        }
        return Ok(ret);
    }
    Err(torch_error!(Runtime, "Must specify exactly one of output_size and scale_factors"))
}

#[inline]
pub fn get_scale_value(scales: Option<&[f64]>, idx: usize) -> Option<f64> {
    scales.map(|s| s[idx])
}

pub fn upsample_1d_common_check(input_size: &[i64], output_size: &[i64]) -> Result<[i64; 3]> {
    torch_check!(
        output_size.len() == 1,
        "It is expected output_size equals to 1, but got size {}",
        output_size.len()
    );
    torch_check!(
        input_size.len() == 3,
        "It is expected input_size equals to 3, but got size {}",
        input_size.len()
    );
    let output_width = output_size[0];
    let nbatch = input_size[0];
    let channels = input_size[1];
    let input_width = input_size[2];
    torch_check!(
        input_width > 0 && output_width > 0,
        "Input and output sizes should be greater than 0, but got input (W: {input_width}) and \
         output (W: {output_width})"
    );
    Ok([nbatch, channels, output_width])
}

pub fn upsample_2d_common_check(input_size: &[i64], output_size: &[i64]) -> Result<[i64; 4]> {
    torch_check!(
        output_size.len() == 2,
        "It is expected output_size equals to 2, but got size {}",
        output_size.len()
    );
    torch_check!(
        input_size.len() == 4,
        "It is expected input_size equals to 4, but got size {}",
        input_size.len()
    );
    let output_height = output_size[0];
    let output_width = output_size[1];
    let nbatch = input_size[0];
    let channels = input_size[1];
    let input_height = input_size[2];
    let input_width = input_size[3];
    torch_check!(
        input_height > 0 && input_width > 0 && output_height > 0 && output_width > 0,
        "Input and output sizes should be greater than 0, but got input (H: {input_height}, W: \
         {input_width}) output (H: {output_height}, W: {output_width})"
    );
    Ok([nbatch, channels, output_height, output_width])
}

pub fn upsample_3d_common_check(input_size: &[i64], output_size: &[i64]) -> Result<[i64; 5]> {
    torch_check!(
        output_size.len() == 3,
        "It is expected output_size equals to 3, but got size {}",
        output_size.len()
    );
    torch_check!(
        input_size.len() == 5,
        "It is expected input_size equals to 5, but got size {}",
        input_size.len()
    );
    let output_depth = output_size[0];
    let output_height = output_size[1];
    let output_width = output_size[2];
    let nbatch = input_size[0];
    let channels = input_size[1];
    let input_depth = input_size[2];
    let input_height = input_size[3];
    let input_width = input_size[4];
    torch_check!(
        input_depth > 0
            && input_height > 0
            && input_width > 0
            && output_depth > 0
            && output_height > 0
            && output_width > 0,
        "Input and output sizes should be greater than 0, but got input (D: {input_depth}, H: \
         {input_height}, W: {input_width}) output (D: {output_depth}, H: {output_height}, W: \
         {output_width})"
    );
    Ok([nbatch, channels, output_depth, output_height, output_width])
}

fn check_non_empty_data(input: &Tensor, dims: usize) -> Result<()> {
    let sizes = input.sizes();
    let non_batch_non_zero = sizes.len() == dims && sizes[1..].iter().all(|&s| s != 0);
    torch_check!(
        (input.numel() != 0 || non_batch_non_zero) && sizes.len() == dims,
        "Non-empty {dims}D data tensor expected but got a tensor with sizes {sizes:?}"
    );
    Ok(())
}

fn check_grad_output_shape(grad_output: &Tensor, full_output_size: &[i64]) -> Result<()> {
    let dims = full_output_size.len();
    torch_check!(
        grad_output.dim() as usize == dims,
        "Expected grad_output to be a tensor of dimension {dims} but got: dimension {}",
        grad_output.dim()
    );
    let gsizes = grad_output.sizes();
    for i in 0..dims {
        torch_check!(
            gsizes[i] == full_output_size[i],
            "Expected grad_output to have the same shape as output; output.size({i}) = {} but \
             got grad_output.size({i}) = {}",
            full_output_size[i],
            gsizes[i]
        );
    }
    Ok(())
}

fn options_preserve_format(tensor: &Tensor) -> TensorOptions {
    TensorOptions { memory_format_opt: Some(tensor.suggest_memory_format()), ..tensor.options() }
}

// -------------------------------------------------------------------------------------------------
// Structured shape functions

pub fn upsample_1d_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    output_size: &[i64],
) -> Result<()> {
    let full = upsample_1d_common_check(&input.sizes(), output_size)?;
    check_non_empty_data(input, 3)?;
    outputs.set_output_raw_strided(0, &full, None, input.options())
}

pub fn upsample_1d_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    output_size: &[i64],
    input_size: &[i64],
) -> Result<()> {
    let full = upsample_1d_common_check(input_size, output_size)?;
    check_grad_output_shape(grad_output, &full)?;
    outputs.set_output_raw_strided(0, input_size, None, grad_output.options())
}

// Both structured Lanczos operators have only CPU kernels upstream. CUDA dispatch
// fails before the structured wrapper checks the dtype or resizes an out tensor.
pub(crate) fn check_lanczos_dispatch(input: &Tensor) -> Result<()> {
    if input.device().is_cuda() {
        return Err(torch_error!(
            NotImplemented,
            "Lanczos interpolation is not implemented for CUDA"
        ));
    }
    Ok(())
}

pub fn upsample_2d_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    output_size: &[i64],
) -> Result<()> {
    let full = upsample_2d_common_check(&input.sizes(), output_size)?;
    check_non_empty_data(input, 4)?;
    outputs.set_output_raw_strided(0, &full, None, options_preserve_format(input))
}

pub fn upsample_2d_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    output_size: &[i64],
    input_size: &[i64],
    preserve_format: bool,
) -> Result<()> {
    let full = upsample_2d_common_check(input_size, output_size)?;
    check_grad_output_shape(grad_output, &full)?;
    let opts =
        if preserve_format { options_preserve_format(grad_output) } else { grad_output.options() };
    outputs.set_output_raw_strided(0, input_size, None, opts)
}

pub fn upsample_3d_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    output_size: &[i64],
) -> Result<()> {
    let full = upsample_3d_common_check(&input.sizes(), output_size)?;
    check_non_empty_data(input, 5)?;
    outputs.set_output_raw_strided(0, &full, None, options_preserve_format(input))
}

pub fn upsample_3d_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    output_size: &[i64],
    input_size: &[i64],
) -> Result<()> {
    let full = upsample_3d_common_check(input_size, output_size)?;
    check_grad_output_shape(grad_output, &full)?;
    outputs.set_output_raw_strided(0, input_size, None, options_preserve_format(grad_output))
}

// -------------------------------------------------------------------------------------------------
// Composite `.vec` overloads

pub fn upsample_nearest1d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_nearest1d::call(input, &osize, get_scale_value(scale_factors, 0))
}

pub fn _upsample_nearest_exact1d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::_upsample_nearest_exact1d::call(input, &osize, get_scale_value(scale_factors, 0))
}

pub fn upsample_linear1d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_linear1d::call(input, &osize, align_corners, get_scale_value(scale_factors, 0))
}

pub fn upsample_nearest2d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_nearest2d::call(
        input,
        &osize,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn _upsample_nearest_exact2d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::_upsample_nearest_exact2d::call(
        input,
        &osize,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn upsample_bilinear2d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_bilinear2d::call(
        input,
        &osize,
        align_corners,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn _upsample_bilinear2d_aa_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::_upsample_bilinear2d_aa::call(
        input,
        &osize,
        align_corners,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn upsample_bicubic2d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_bicubic2d::call(
        input,
        &osize,
        align_corners,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn _upsample_bicubic2d_aa_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::_upsample_bicubic2d_aa::call(
        input,
        &osize,
        align_corners,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn _upsample_lanczos2d_aa_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::_upsample_lanczos2d_aa::call(
        input,
        &osize,
        align_corners,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
    )
}

pub fn upsample_nearest3d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_nearest3d::call(
        input,
        &osize,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
        get_scale_value(scale_factors, 2),
    )
}

pub fn _upsample_nearest_exact3d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::_upsample_nearest_exact3d::call(
        input,
        &osize,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
        get_scale_value(scale_factors, 2),
    )
}

pub fn upsample_trilinear3d_vec(
    input: &Tensor,
    output_size: Option<&[i64]>,
    align_corners: bool,
    scale_factors: Option<&[f64]>,
) -> Result<Tensor> {
    let osize = compute_output_size(&input.sizes(), output_size, scale_factors)?;
    ops::upsample_trilinear3d::call(
        input,
        &osize,
        align_corners,
        get_scale_value(scale_factors, 0),
        get_scale_value(scale_factors, 1),
        get_scale_value(scale_factors, 2),
    )
}

// -------------------------------------------------------------------------------------------------
// What the kernels get

/// The arguments of an upsampling. The scales are for the last dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct Upsampling {
    pub mode: UpsampleMode,
    pub align_corners: bool,
    pub scales: SmallVec<[Option<f64>; 3]>,
}

/// Where the kernels of the original differ in how they compute the weights and the indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rules {
    /// The coordinates are `float64` instead of `float32`.
    pub is_double: bool,
    /// The type in which the weights are kept before they are used.
    pub stored: ScalarType,
    /// Takes the index of `nearest_idx` and `nearest_exact_idx`. The original has them beside
    /// `HelperInterpNearest`, which gives other indices for some scales.
    pub by_index: bool,
    /// Antialiasing leaves a dimension as it is that keeps its size, whatever the scale says.
    pub skips_equal: bool,
}

impl Rules {
    fn round(&self, value: f64) -> f64 {
        if self.is_double { value } else { f64::from(value as f32) }
    }

    fn store(&self, weight: f64) -> f64 {
        match self.stored {
            ScalarType::Double => weight,
            ScalarType::Half => f16::from_f32(weight as f32).to_f64(),
            ScalarType::BFloat16 => bf16::from_f32(weight as f32).to_f64(),
            _ => f64::from(weight as f32),
        }
    }
}

/// For each element along a dimension of a result, the elements of the source that it adds up and their
/// weights.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Weights {
    /// Where the elements of each result start, and the end of the last.
    pub starts: Vec<usize>,
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
}

impl Weights {
    /// The place of `result` in the other two lists.
    #[inline(always)]
    pub fn of(&self, result: usize) -> Range<usize> {
        self.starts[result]..self.starts[result + 1]
    }

    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn collect<I: IntoIterator<Item = (usize, f64)>>(results: impl Iterator<Item = I>) -> Weights {
        let mut all = Weights { starts: vec![0], ..Default::default() };
        for result in results {
            for (index, weight) in result {
                all.indices.push(index);
                all.weights.push(weight);
            }
            all.starts.push(all.indices.len());
        }
        all
    }

    /// Every element is that of the source.
    pub fn identity(len: usize) -> Weights {
        Weights::collect((0..len).map(|i| [(i, 1.0)]))
    }

    /// The mean of each window.
    pub fn means(windows: &[Window], is_divided: bool) -> Weights {
        Weights::collect(windows.iter().map(|window| {
            let weight = if is_divided { 1.0 / window.count as f64 } else { 1.0 };
            (window.start as usize..window.end as usize).map(move |index| (index, weight))
        }))
    }

    /// The weights of the gradient: what each of `len` elements of the source gives to the results.
    pub fn transposed(&self, len: usize) -> Weights {
        let mut starts = vec![0; len + 1];
        self.indices.iter().for_each(|index| starts[index + 1] += 1);
        (0..len).for_each(|i| starts[i + 1] += starts[i]);
        let mut next = starts.clone();
        let (mut indices, mut weights) =
            (vec![0; self.indices.len()], vec![0.0; self.indices.len()]);
        for result in 0..self.len() {
            for i in self.of(result) {
                let place = &mut next[self.indices[i]];
                indices[*place] = result;
                weights[*place] = self.weights[i];
                *place += 1;
            }
        }
        Weights { starts, indices, weights }
    }

    /// Integers of 16 bits that stand for the weights times a power of two, and its exponent
    /// (`_compute_index_ranges_int16_weights`). Elements that occur twice become one.
    pub fn fixed_point(self) -> (Weights, Vec<i16>, u32) {
        let mut largest = 0f64;
        let merged = Weights::collect((0..self.len()).map(|result| {
            let mut own: SmallVec<[(usize, f64); 8]> = SmallVec::new();
            for i in self.of(result) {
                match own.last_mut() {
                    Some((index, weight)) if *index == self.indices[i] => {
                        *weight += self.weights[i];
                    }
                    _ => own.push((self.indices[i], self.weights[i])),
                }
                largest = own.last().map_or(largest, |(_, weight)| largest.max(*weight));
            }
            own
        }));
        let fits = |bits: &u32| (0.5 + largest * f64::from(1u32 << (bits + 1))) as i32 >= 1 << 15;
        let bits = (0..22).find(fits).unwrap_or(22);
        let scaled = |weight: &f64| {
            let weight = weight * f64::from(1u32 << bits);
            (weight + if weight < 0.0 { -0.5 } else { 0.5 }) as i32 as i16
        };
        let integers = merged.weights.iter().map(scaled).collect();
        (merged, integers, bits)
    }
}

impl Upsampling {
    pub fn new(mode: UpsampleMode, align_corners: bool, scales: &[Option<f64>]) -> Upsampling {
        Upsampling { mode, align_corners, scales: scales.into() }
    }

    /// The weights along one of the last dimensions, for `input` and `output` elements there.
    pub fn weights(&self, dim: usize, input: i64, output: i64, rules: Rules) -> Weights {
        let r = |value: f64| rules.round(value);
        let given = self.scales[dim].filter(|scale| *scale > 0.0);
        let last = input - 1;
        // `area_pixel_compute_scale`
        let scale = match given {
            _ if self.align_corners && output > 1 => r(r(last as f64) / r((output - 1) as f64)),
            _ if self.align_corners => 0.0,
            Some(scale) => r(1.0 / scale),
            None => r(r(input as f64) / r(output as f64)),
        };
        // `area_pixel_compute_source_index`. The original has one instruction for the product and the
        // difference where the processor does.
        let source = |i: i64| {
            if self.align_corners {
                r(scale * r(i as f64))
            } else {
                r(scale.mul_add(r(r(i as f64) + 0.5), -0.5))
            }
        };
        // `floorf`, also for `float64`.
        let floor = |value: f64| (value as f32).floor() as i64;
        // `guard_index_and_lambda`
        let split = |place: f64| {
            let index = floor(place).min(last);
            (index, r(place - index as f64).clamp(0.0, 1.0))
        };
        let results = 0..output;
        match self.mode {
            UpsampleMode::Nearest => Weights::collect(results.map(|i| {
                let index = if rules.by_index && output == input {
                    i
                } else if rules.by_index && output == 2 * input {
                    i >> 1
                } else {
                    floor(r(scale * r(i as f64)))
                };
                [(index.min(last) as usize, 1.0)]
            })),
            UpsampleMode::NearestExact => Weights::collect(results.map(|i| {
                let place = if rules.by_index {
                    (i as f64 + 0.5) * scale
                } else {
                    source(i).max(0.0) + 0.5
                };
                [(floor(place).min(last) as usize, 1.0)]
            })),
            UpsampleMode::Linear => Weights::collect(results.map(|i| {
                if input == output {
                    return [(i as usize, 1.0), (i as usize, 0.0)];
                }
                let (index, right) = split(source(i).max(0.0));
                let right = rules.store(right);
                let next = (index + 1).min(last);
                [(index as usize, rules.store(1.0 - right)), (next as usize, right)]
            })),
            UpsampleMode::Cubic => Weights::collect(results.map(|i| {
                let (index, t) = split(source(i));
                // `get_cubic_upsample_coefficients`
                const A: f64 = -0.75;
                let weights = [
                    cubic_convolution2(t + 1.0, A),
                    cubic_convolution1(t, A),
                    cubic_convolution1(1.0 - t, A),
                    cubic_convolution2(2.0 - t, A),
                ];
                let place = |k: usize| (index + k as i64 - 1).clamp(0, last) as usize;
                std::array::from_fn::<_, 4, _>(|k| (place(k), rules.store(weights[k])))
            })),
            // `_compute_indices_min_size_weights_aa`
            _ => {
                let (width, filter) = self.mode.filter();
                let support = r(width * 0.5 * scale.max(1.0));
                let inverse = r(1.0 / scale.max(1.0));
                let most = support.ceil() as i64 * 2 + 1;
                Weights::collect(results.map(|i| {
                    let center = r(scale * (i as f64 + 0.5));
                    let first = ((r(center - support) + 0.5) as i64).max(0);
                    let end = ((r(center + support) + 0.5) as i64).min(input);
                    let own = first..first + (end - first).clamp(0, most);
                    let weight = |j: i64| filter(r((r(j as f64 - center) + 0.5) * inverse));
                    let sum: f64 = own.clone().map(weight).sum();
                    let sum = if sum == 0.0 { 1.0 } else { sum };
                    own.map(move |j| (j as usize, rules.store(weight(j) / sum)))
                        .collect::<SmallVec<[_; 8]>>()
                }))
            }
        }
    }

    /// The weights for the depth, the height and the width of an image. Dimensions that it does not have
    /// get one element.
    pub fn all_weights(&self, input: &[i64], output: &[i64], rules: Rules) -> [Weights; 3] {
        let missing = 3 - self.scales.len();
        std::array::from_fn(|dim| match dim.checked_sub(missing) {
            None => Weights::identity(1),
            Some(dim)
                if rules.skips_equal
                    && self.mode.is_antialiased()
                    && input[dim + 2] == output[dim + 2] =>
            {
                Weights::identity(input[dim + 2] as usize)
            }
            Some(dim) => self.weights(dim, input[dim + 2], output[dim + 2], rules),
        })
    }
}

fn cubic_convolution1(x: f64, a: f64) -> f64 {
    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
}

fn cubic_convolution2(x: f64, a: f64) -> f64 {
    ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
}

/// Runs a kernel with tensors that are dense in the same memory format. It gets copies of an input in
/// another format, and of an output that overlaps the input or has gaps. Without `may_be_last`, the
/// format is the contiguous one.
pub fn with_upsample_layout(
    input: &Tensor,
    output: &Tensor,
    may_be_last: bool,
    kernel: impl FnOnce(&Tensor, &Tensor, MemoryFormat) -> Result<()>,
) -> Result<()> {
    if output.numel() == 0 {
        return Ok(());
    }
    let last =
        if input.dim() == 5 { MemoryFormat::ChannelsLast3d } else { MemoryFormat::ChannelsLast };
    let is_last = may_be_last
        && input.dim() > 3
        && output.is_contiguous(last)
        && !output.is_contiguous(MemoryFormat::Contiguous);
    let format = if is_last { last } else { MemoryFormat::Contiguous };
    let overlaps = get_overlap_status(&input.meta(), &output.meta()) != MemOverlapStatus::No;
    let from = ops::contiguous::call(input, format)?;
    if !overlaps && output.is_contiguous(format) {
        return kernel(&from, output, format);
    }
    let TensorOptions { dtype_opt, device_opt, .. } = output.options();
    let to = ops::empty::call(&output.sizes(), dtype_opt, None, device_opt, None, Some(format))?;
    kernel(&from, &to, format)?;
    ops::copy_::call(output, &to, false)?;
    Ok(())
}

/// UpSampleBicubic2d.cpp copies equal-sized images with copy_, but indexes
/// the gradient as a dense array when it actually resamples an image.
pub fn bicubic_backward_out(
    grad: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor) -> Result<()>,
) -> Result<()> {
    if out.device().is_cuda() || grad.sizes() == out.sizes() {
        return kernel(out);
    }
    crate::native::pool::with_dense_writes(out, true, kernel)
}

/// In UpSampleKernel.cpp the vertical inner loop uses the weights at
/// its first position for the entire line. If height is the fastest axis
/// of out, that line is a column and the first row repeats.
pub fn bilinear_aa_out(
    input: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor) -> Result<()>,
) -> Result<()> {
    let size = out.sizes();
    let stride = out.strides();
    if out.device().is_cuda()
        || size[2] == input.sizes()[2]
        || size[2] <= 1
        || out.numel() == 0
        || (0..4).any(|d| d != 2 && size[d] > 1 && stride[d] <= stride[2])
    {
        return kernel(out);
    }
    let opts = out.options();
    let scratch = ops::empty::call(&size, opts.dtype_opt, None, opts.device_opt, None, None)?;
    kernel(&scratch)?;
    let first = ops::narrow::call(&scratch, 2, 0, 1)?;
    ops::copy_::call(out, &first, false)?;
    Ok(())
}
