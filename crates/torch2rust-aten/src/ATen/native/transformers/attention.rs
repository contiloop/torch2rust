// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/transformers/attention.cpp (missing: _triton_multi_head_attention, nested tensors, the padding for the kernels of CUDA)
//   ported aten/src/ATen/native/transformers/attention.h
//   partial aten/src/ATen/native/transformers/sdp_utils_cpp.h (missing: nested tensors, the warnings with the reason for a choice)
//   partial aten/src/ATen/native/transformers/sdp_utils_cpp.cpp (missing: the warnings with the reason for a choice)
//   replaced aten/src/ATen/native/transformers/sdp_utils.h
//   replaced aten/src/ATen/native/transformers/cuda/sdp_utils.cpp

//! Attention: `softmax(query @ key^T * scale + mask) @ value`.
//!
//! There are two ways to compute it, between which [`scaled_dot_product_attention`] chooses:
//!
//! - One kernel for everything. On the CPU this is `_scaled_dot_product_flash_attention_for_cpu`, as in
//!   the original. On a GPU it is `_scaled_dot_product_efficient_attention`, which the original only has
//!   for CUDA. The kernels never hold the scores of all pairs at once.
//! - [`_scaled_dot_product_attention_math`], which consists of other operators, for everything that the
//!   kernels do not support, dropout above all.

use crate::{Tensor, ops};
use std::borrow::Cow;
use torch2rust_c10::{
    DimVector, GradMode, MemoryFormat, Result, Scalar, ScalarType, torch_check,
    torch_check_not_implemented,
};

/// Backend numbers from ATen's SDPBackend enum.
pub const MATH: u8 = 0;
pub const FLASH_ATTENTION: u8 = 1;
pub const MEMORY_EFFICIENT: u8 = 2;
pub const CUDNN: u8 = 3;
pub const OVERRIDEABLE: u8 = 4;

/// A single atomic snapshot of the process-wide flags and CUDA priority.
/// The bottom five bits are enables, followed by five three-bit backend IDs.
#[derive(Clone, Copy)]
pub struct SdpSettings(u32);

const fn packed(order: [u8; 5], enabled: u8) -> u32 {
    let mut bits = enabled as u32;
    let mut i = 0;
    while i < 5 {
        bits |= (order[i] as u32) << (5 + 3 * i);
        i += 1;
    }
    bits
}

use std::sync::atomic::{AtomicU32, Ordering};
static SDP: AtomicU32 =
    AtomicU32::new(packed([FLASH_ATTENTION, MEMORY_EFFICIENT, MATH, CUDNN, OVERRIDEABLE], 31));

impl SdpSettings {
    pub fn current() -> Self {
        Self(SDP.load(Ordering::Acquire))
    }
    pub fn enabled(self, backend: u8) -> bool {
        backend < 5 && self.0 & (1 << backend) != 0
    }
    pub fn priority(self) -> [u8; 5] {
        std::array::from_fn(|i| ((self.0 >> (5 + 3 * i)) & 7) as u8)
    }
    pub fn enable(backend: u8, enabled: bool) {
        if backend >= 5 {
            return;
        }
        if enabled {
            SDP.fetch_or(1 << backend, Ordering::AcqRel);
        } else {
            SDP.fetch_and(!(1 << backend), Ordering::AcqRel);
        }
    }
    pub fn enter(enabled: u8, priority: &[u8]) -> Self {
        let previous = SDP
            .try_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                let mut order = [0; 5];
                let mut n = 0;
                for id in priority.iter().copied().chain(Self(old).priority()) {
                    if id < 5 && !order[..n].contains(&id) {
                        order[n] = id;
                        n += 1;
                    }
                }
                Some(packed(order, enabled & 31))
            })
            .expect("the update always supplies a setting");
        Self(previous)
    }
    pub fn restore(self) {
        SDP.store(self.0, Ordering::Release);
    }
}

/// What the kernels get. All tensors have the same floating point type and at least one element.
#[derive(Debug, Clone, Copy)]
pub struct AttentionInputs<'a> {
    /// With the shape `(batch, heads, L, E)`.
    pub query: &'a Tensor,
    /// With the shape `(batch, K, S, E)`. `K` divides the number of heads, and so many neighbouring heads
    /// of the query share one of the key. On a GPU both numbers are equal.
    pub key: &'a Tensor,
    /// With the shape of the key.
    pub value: &'a Tensor,
    /// What is added to the scores, expanded to `(batch, heads, L, S)`.
    pub mask: Option<&'a Tensor>,
    /// Whether the place `i` of the query only sees the places up to `i` of the key.
    pub is_causal: bool,
    pub scale: f64,
}

/// What the kernels of the backward operators get in addition.
#[derive(Debug, Clone, Copy)]
pub struct AttentionBackwardInputs<'a> {
    pub inputs: AttentionInputs<'a>,
    /// With the shape of the query, like `out`.
    pub grad_out: &'a Tensor,
    pub out: &'a Tensor,
    /// The logarithm of the sum over `exp(scores)` for each place of the query: `(batch, heads, L)`. For
    /// a place that sees nothing it is 0.
    pub logsumexp: &'a Tensor,
}

/// The gradients that the kernels write, with the shapes of the inputs.
#[derive(Debug)]
pub struct AttentionGrads {
    pub query: Tensor,
    pub key: Tensor,
    pub value: Tensor,
}

fn calculate_scale(query: &Tensor, scale: Option<f64>) -> Result<f64> {
    Ok(scale.unwrap_or(1.0 / (query.try_size(-1)? as f64).sqrt()))
}

fn validate_sdpa_input(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_mask: Option<&Tensor>,
) -> Result<()> {
    let tensors = [query, key, value];
    let [dtypes, devices] = [0, 1].map(|what| {
        tensors.map(|x| if what == 0 { x.dtype().to_string() } else { x.device().to_string() })
    });
    torch_check!(
        dtypes.iter().all(|dtype| *dtype == dtypes[0]),
        "Expected query, key, and value to have the same dtype, but got query.dtype: {} key.dtype: {} \
         and value.dtype: {} instead.",
        dtypes[0],
        dtypes[1],
        dtypes[2]
    );
    torch_check!(
        devices.iter().all(|device| *device == devices[0]),
        "Expected query, key, and value to have the same device type, but got query.device: {} \
         key.device: {} and value.device: {} instead.",
        devices[0],
        devices[1],
        devices[2]
    );
    torch_check!(
        tensors.iter().all(|x| x.dim() >= 2),
        "Expected query, key, and value to all be  at least 2 dimensional, but got query.dim: {} \
         key.dim: {} and value.dim: {} instead.",
        query.dim(),
        key.dim(),
        value.dim()
    );
    if let Some(mask) = attn_mask {
        let dtype = mask.dtype();
        torch_check!(
            matches!(dtype, ScalarType::Bool | ScalarType::Float) || dtype == query.dtype(),
            "Expected attn_mask dtype to be bool or float or to match query dtype, but got \
             attn_mask.dtype: {dtype} and  query.dtype: {} instead.",
            query.dtype()
        );
    }
    Ok(())
}

/// Turns a mask that is true for what takes part into one that is added to the scores.
fn convert_boolean_attn_mask(mask: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    if mask.dtype() != ScalarType::Bool {
        return Ok(mask.shallow_clone());
    }
    let (hidden, device) = (Scalar::Double(f64::NEG_INFINITY), Some(mask.device()));
    let hidden = ops::scalar_tensor::call(hidden, Some(dtype), None, device, None)?;
    ops::where_scalarself::call(mask, Scalar::Double(0.0), &hidden)
}

/// Repeats the heads of a key or a value, so that each head of the query has its own.
fn repeat_heads(x: &Tensor, repeats: i64) -> Result<Tensor> {
    let mut sizes = x.sizes();
    let dim = sizes.len() - 3;
    let mut expanded = sizes.clone();
    expanded.insert(dim + 1, repeats);
    sizes[dim] *= repeats;
    let x = ops::unsqueeze::call(x, dim as i64 + 1)?;
    ops::reshape::call(&ops::expand::call(&x, &expanded, false)?, &sizes)
}

fn pre_process_group_query_attention_input(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let [heads, key_heads, value_heads] =
        [query.try_size(-3)?, key.try_size(-3)?, value.try_size(-3)?];
    torch_check!(
        heads % key_heads == 0 && heads % value_heads == 0,
        "Number of heads in key and value must divide the number of heads in the query"
    );
    if heads == key_heads && heads == value_heads {
        return Ok((key.shallow_clone(), value.shallow_clone()));
    }
    Ok((repeat_heads(key, heads / key_heads)?, repeat_heads(value, heads / value_heads)?))
}

/// `softmax` that gives 0 instead of NaN where all inputs are minus infinity.
pub fn _safe_softmax(self_: &Tensor, dim: i64, dtype: Option<ScalarType>) -> Result<Tensor> {
    let out = ops::softmax::call(self_, dim, dtype)?;
    let is_hidden = ops::eq_scalar::call(self_, Scalar::Double(f64::NEG_INFINITY))?;
    let is_hidden = ops::all_dim::call(&is_hidden, dim, true)?;
    ops::masked_fill__scalar::call(&out, &is_hidden, Scalar::Long(0))
}

/// Whether the mask can be expanded to the scores, and no gradient is wanted for it.
fn check_attn_mask_shape(query: &Tensor, key: &Tensor, mask: &Tensor) -> Result<bool> {
    if mask.requires_grad() || (query.device().is_cuda() && mask.dim() < 2) {
        return Ok(false);
    }
    let fits = |dim: i64, size: i64| mask.try_size(dim).map(|own| own == size || own == 1);
    let fits_scores = fits(-2, query.try_size(2)?)? && fits(-1, key.try_size(2)?)?;
    Ok(fits_scores
        && match mask.dim() {
            2 => true,
            4 => fits(0, query.try_size(0)?)? && fits(1, query.try_size(1)?)?,
            _ => false,
        })
}

/// Whether one kernel can compute everything (`use_flash_attention_cpp`).
#[allow(clippy::too_many_arguments)]
fn use_fused_kernel(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_mask: Option<&Tensor>,
    dropout_p: f64,
    is_causal: bool,
    enable_gqa: bool,
) -> Result<bool> {
    let device = query.device();
    // Keep the widened scores and probabilities on the graph. Saving only a
    // rounded half output loses information needed for the key gradient.
    if device.is_mps() && query.dtype().is_reduced_floating_type() {
        return Ok(false);
    }
    if device.is_meta() || dropout_p > 0.0 || [query, key, value].iter().any(|x| x.dim() != 4) {
        return Ok(false);
    }
    let [q, k, v] = [query.sizes(), key.sizes(), value.sizes()];
    // CUDA efficient attention has no double kernel. The math path returns
    // contiguous results and supports second derivatives.
    if device.is_cuda() && query.dtype() == ScalarType::Double {
        return Ok(false);
    }
    let heads_fit = if enable_gqa && device.is_cpu() {
        k[1] != 0 && k[1] == v[1] && q[1] % k[1] == 0
    } else {
        q[1] == k[1] && q[1] == v[1]
    };
    if q[0] != k[0] || q[0] != v[0] || !heads_fit {
        return Ok(false);
    }
    if let Some(mask) = attn_mask
        && !check_attn_mask_shape(query, key, mask)?
    {
        return Ok(false);
    }
    // The kernel of the original looks at as many keys as there are values, even if there are fewer. The
    // other way fails, as it should.
    let lengths_fit = q[3] == k[3] && q[3] == v[3] && k[2] == v[2];
    let has_lines = [query, key, value].iter().all(|x| x.strides()[3] == 1);
    // For both, the original computes the parts on `mps`, which reject them.
    let is_contradictory = device.is_mps() && is_causal && attn_mask.is_some();
    Ok(lengths_fit && has_lines && query.dtype().is_floating_type() && !is_contradictory)
}

/// CPU tests flash before math regardless of the configurable CUDA priority.
#[allow(clippy::too_many_arguments)]
pub fn fused_sdp_choice(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_mask: Option<&Tensor>,
    dropout_p: f64,
    is_causal: bool,
    _scale: Option<f64>,
    enable_gqa: bool,
) -> Result<i64> {
    let config = SdpSettings::current();
    let device = query.device();
    if device.is_meta() || device.is_mps() {
        return Ok(MATH.into());
    }
    if device.is_cuda() {
        let (flash, efficient) =
            cuda_candidates(query, key, value, attn_mask, is_causal, enable_gqa)?;
        for id in config.priority() {
            if config.enabled(id)
                && (id == MATH
                    || (id == FLASH_ATTENTION && flash)
                    || (id == MEMORY_EFFICIENT && efficient))
            {
                return Ok(id.into());
            }
        }
    } else {
        if config.enabled(FLASH_ATTENTION)
            && use_fused_kernel(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)?
            && query.try_size(2)? != 0
            && key.try_size(2)? != 0
        {
            return Ok(FLASH_ATTENTION.into());
        }
        if config.enabled(MATH) {
            return Ok(MATH.into());
        }
        if config.enabled(FLASH_ATTENTION) {
            torch2rust_c10::torch_warn!("Flash attention kernel not used because:");
            if dropout_p > 0.0 {
                torch2rust_c10::torch_warn!("Both fused kernels do not support non-zero dropout.");
            } else if [query, key, value].iter().any(|x| x.dim() != 4) {
                torch2rust_c10::torch_warn!(
                    "All fused kernels requires query, key and value to be 4 dimensional, but got Query dim: {}, Key dim: {}, Value dim: {} instead.",
                    query.dim(),
                    key.dim(),
                    value.dim()
                );
            }
            return Err(torch2rust_c10::torch_error!(
                Runtime,
                "No available kernel.  Aborting execution."
            ));
        }
    }
    Err(torch2rust_c10::torch_error!(
        Runtime,
        "No viable backend for scaled_dot_product_attention was found. This is likely due to turning off both the math kernel and the fused kernels."
    ))
}

pub fn cuda_candidates(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    gqa: bool,
) -> Result<(bool, bool)> {
    if !query.device().is_cuda() || !use_fused_kernel(query, key, value, None, 0.0, causal, gqa)? {
        return Ok((false, false));
    }
    let flash = uses_cuda_flash_layout(query, key, mask, causal);
    let efficient = query.try_size(-1)? % (16 / query.dtype().element_size() as i64) == 0
        && mask.is_none_or(|m| m.dim() > 0 && m.stride(-1) == 1);
    Ok((flash, efficient))
}

#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_mask: Option<&Tensor>,
    dropout_p: f64,
    is_causal: bool,
    scale: Option<f64>,
    enable_gqa: bool,
) -> Result<Tensor> {
    validate_sdpa_input(query, key, value, attn_mask)?;
    let tensors = [query, key, value];
    if tensors.iter().any(|x| x.numel() == 0) {
        // Depends on all inputs, so that each gets a gradient, which is 0.
        let mut shape = query.sizes();
        *shape.last_mut().expect("there are at least two dimensions") = value.try_size(-1)?;
        let (dtype, device) = (Some(query.dtype()), Some(query.device()));
        let out = ops::zeros::call(&shape, dtype, None, device, None)?;
        let sum =
            tensors[1..].iter().try_fold(query.try_sum()?, |sum, x| sum.try_add(&x.try_sum()?))?;
        return out.try_add(&sum.try_mul_scalar(0)?);
    }
    let choice =
        fused_sdp_choice(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)?;
    let flash = query.device().is_cuda() && choice == i64::from(FLASH_ATTENTION);
    let efficient = choice == i64::from(MEMORY_EFFICIENT);
    if flash {
        torch_check!((dropout_p as f32) < 1.0, "p_dropout < 1.f");
    }
    let is_fused = if query.is_cpu() {
        choice == i64::from(FLASH_ATTENTION)
    } else {
        let enabled = if query.device().is_mps() {
            SdpSettings::current().enabled(MEMORY_EFFICIENT)
        } else {
            (flash || efficient) && dropout_p == 0.0
        };
        enabled && use_fused_kernel(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)?
    };
    let mask = attn_mask.map(|mask| convert_boolean_attn_mask(mask, query.dtype())).transpose()?;
    let mask = mask.as_ref();
    if efficient && let Some(mask) = mask {
        // preprocess_mask expands after padding. Broadcasting the key axis
        // gives it stride zero, rejected by the CUDA bias check even when
        // the original mask had unit stride.
        let sizes = [query.size(0), query.size(1), query.size(2), key.size(2)];
        let bias = ops::expand::call(mask, &sizes, false)?;
        torch_check!(bias.stride(-1) == 1, "(*bias): last dimension must be contiguous");
        torch_check!(
            bias.dtype() == query.dtype(),
            "invalid dtype for bias - should match query's dtype"
        );
    }
    if !is_fused {
        // The CUDA kernel thresholds uniform numbers, then divides by the
        // keep probability. At p=1 the discarded weights are 0/0.
        let p = if efficient {
            dropout_p.clamp(0.0, 1.0)
        } else if flash && dropout_p < 0.0 {
            0.0
        } else {
            dropout_p
        };
        let (result, scores) = ops::_scaled_dot_product_attention_math::call(
            query, key, value, mask, p, is_causal, None, scale, enable_gqa,
        )?;
        // The CUDA efficient kernel also accepts broadcast masks and dropout.
        // Preserve its layout when the arithmetic is decomposed.
        if flash || efficient {
            let result = if dropout_p.is_nan() {
                // The efficient kernel draws once per score. No sample exceeds
                // NaN, and multiplying by the reciprocal keep rate gives NaN.
                let draws = ops::empty_like::call(&scores, None, None, None, None, None)?;
                ops::bernoulli__float::call(&draws, 0.0, None)?;
                result.try_mul_scalar(f64::NAN)?
            } else if dropout_p < 0.0 || dropout_p == 1.0 {
                result.try_mul_scalar(1.0 / (1.0 - dropout_p))?
            } else {
                result
            };
            if flash {
                return flash_output(query, result);
            }
            let transposed = ops::transpose::call(&result, 1, 2)?;
            let dense =
                ops::contiguous::call(&transposed, torch2rust_c10::MemoryFormat::Contiguous)?;
            return ops::transpose::call(&dense, 1, 2);
        }
        return Ok(result);
    }
    if query.is_cpu() {
        return Ok(ops::_scaled_dot_product_flash_attention_for_cpu::call(
            query, key, value, dropout_p, is_causal, mask, scale,
        )?
        .0);
    }
    // The backward operator takes a tensor for the mask in any case. One without elements stands for none.
    let mask = match mask {
        Some(mask) => mask.shallow_clone(),
        // An explicit zero bias distinguishes a forced efficient call from flash
        // in both forward and backward, even after the context has exited.
        None if efficient && uses_cuda_flash_layout(query, key, None, is_causal) => {
            ops::zeros::call(
                &[1, key.try_size(2)?],
                Some(query.dtype()),
                None,
                Some(query.device()),
                None,
            )?
        }
        None => no_elements(query)?,
    };
    let needs_logsumexp = GradMode::is_enabled() && tensors.iter().any(|x| x.requires_grad());
    let output = ops::_scaled_dot_product_efficient_attention::call(
        query,
        key,
        value,
        Some(&mask),
        needs_logsumexp,
        dropout_p,
        is_causal,
        scale,
    )?
    .0;
    if flash { flash_output(query, output) } else { Ok(output) }
}

/// Match the allocation in flash_api.cpp without changing the scale or
/// adding padded elements to the attention calculation.
fn flash_output(query: &Tensor, result: Tensor) -> Result<Tensor> {
    let width = query.size(-1);
    let padding = (8 - width % 8) % 8;
    if padding != 0 {
        let dense = ops::contiguous::call(&result, query.suggest_memory_format())?;
        let padded = ops::constant_pad_nd::call(&dense, &[0, padding], Scalar::Long(0))?;
        return ops::narrow::call(&padded, -1, 0, width);
    }
    let q = ops::transpose::call(query, 1, 2)?;
    let out = ops::empty_like::call(&q, None, None, None, None, None)?;
    ops::copy_::call(&out, &ops::transpose::call(&result, 1, 2)?, false)?;
    ops::transpose::call(&out, 1, 2)
}

fn no_elements(like: &Tensor) -> Result<Tensor> {
    ops::empty::call(&[0], Some(like.dtype()), None, Some(like.device()), None, None)
}

fn in_high_precision(x: &Tensor) -> Result<Tensor> {
    match x.dtype() {
        ScalarType::Half | ScalarType::BFloat16 => x.try_to(ScalarType::Float),
        _ => Ok(x.shallow_clone()),
    }
}

/// Returns the output and the probabilities.
#[allow(clippy::too_many_arguments)]
pub fn _scaled_dot_product_attention_math(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_mask: Option<&Tensor>,
    dropout_p: f64,
    is_causal: bool,
    dropout_mask: Option<&Tensor>,
    scale: Option<f64>,
    enable_gqa: bool,
) -> Result<(Tensor, Tensor)> {
    let origin_dtype = query.dtype();
    let (query, key) = (in_high_precision(query)?, in_high_precision(key)?);
    let value = in_high_precision(value)?;
    // Both sides get a part of the scale before the product, which keeps the scores small.
    let scale = calculate_scale(&query, scale)?;
    let factor = scale.abs().sqrt();
    let query = query.try_mul_scalar(if scale < 0.0 { -factor } else { factor })?;
    let mut attn_mask = attn_mask.map(Cow::Borrowed);
    if is_causal {
        torch_check!(
            attn_mask.is_none(),
            "_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True"
        );
        let size = [query.try_size(-2)?, key.try_size(-2)?];
        let (dtype, device) = (Some(ScalarType::Bool), Some(query.device()));
        let visible = ops::ones::call(&size, dtype, None, device, None)?;
        let visible = ops::tril::call(&visible, 0)?;
        attn_mask = Some(Cow::Owned(convert_boolean_attn_mask(&visible, query.dtype())?));
    }
    let (key, value) = if enable_gqa {
        pre_process_group_query_attention_input(&query, &key, &value)?
    } else {
        (key, value)
    };
    let key = ops::transpose::call(&key, -2, -1)?.try_mul_scalar(factor)?;
    let attn = ops::matmul::call(&query, &key)?;
    if let Some(mask) = attn_mask {
        ops::add_::call(&attn, &mask, Scalar::Long(1))?;
    }
    let mut attn = ops::_safe_softmax::call(&attn, -1, None)?;
    let mut value = value;
    if dropout_p > 0.0 {
        if let Some(kept) = dropout_mask {
            let is_dropped = ops::logical_not::call(kept)?;
            attn = ops::masked_fill_scalar::call(&attn, &is_dropped, Scalar::Double(0.0))?;
            value = value.try_mul_scalar(1.0 / (1.0 - dropout_p))?;
        } else {
            attn = ops::dropout::call(&attn, dropout_p, true)?;
        }
    }
    let out = ops::matmul::call(&attn, &value)?;
    Ok((out.try_to(origin_dtype)?, attn.try_to(origin_dtype)?))
}

/// The mask with the type and the shape of the scores (`reshape_attn_mask_to_4d`). A mask without
/// elements is none.
fn expand_mask(
    mask: Option<&Tensor>,
    query: &Tensor,
    key: &Tensor,
    name: &str,
) -> Result<Option<Tensor>> {
    let Some(mask) = mask else { return Ok(None) };
    torch_check!(
        mask.dtype() == ScalarType::Float || mask.dtype() == query.dtype(),
        "{name}: Attention mask is the same data type as query"
    );
    if mask.numel() == 0 {
        return Ok(None);
    }
    torch_check!(matches!(mask.dim(), 2 | 4), "{name}: Attention mask dim in {{2, 4}}");
    let mask = mask.try_to(query.dtype())?;
    let scores = [query.try_size(0)?, query.try_size(1)?, query.try_size(2)?, key.try_size(2)?];
    ops::expand::call(&mask, &scores, false).map(Some)
}

fn check_fused_inputs([query, key, value]: [&Tensor; 3], dropout_p: f64, name: &str) -> Result<()> {
    torch_check!(
        query.dtype().is_floating_type(),
        "{name}: Expected data type in FP32, FP64, BF16, FP16, but got {} instead.",
        query.dtype()
    );
    torch_check!(
        [query, key, value].iter().all(|x| x.dim() == 4),
        "{name}: Accept only 4 dims inputs shape of {{B, H, T, K}}"
    );
    torch_check!(dropout_p == 0.0, "{name}: Currently do not support dropout > 0");
    let [q, k, v] = [query.sizes(), key.sizes(), value.sizes()];
    torch_check!(q[3] == v[3] && k[3] == v[3], "{name}: Q/K/V should have the same head size");
    // The original relies on its caller for these.
    let heads_fit = if query.is_cpu() { k[1] > 0 && q[1] % k[1] == 0 } else { q[1] == k[1] };
    torch_check!(
        k == v && q[0] == k[0] && heads_fit && query.numel() > 0 && key.numel() > 0,
        "{name}: a query of the size {q:?} does not fit a key of {k:?} and a value of {v:?}"
    );
    torch_check!(
        query.dtype() == key.dtype() && query.dtype() == value.dtype(),
        "{name}: Q/K/V should have the same data type"
    );
    Ok(())
}

/// A new tensor with these sizes, seen with its second and third dimension exchanged.
fn empty_transposed(sizes: &[i64], like: &Tensor) -> Result<Tensor> {
    let dtype = if sizes.len() == 3 && like.is_cpu() && like.dtype().is_reduced_floating_type() {
        ScalarType::Float
    } else {
        like.dtype()
    };
    let mut sizes = DimVector::from_slice(sizes);
    sizes.swap(1, 2);
    let (dtype, device) = (Some(dtype), Some(like.device()));
    ops::transpose::call(&ops::empty::call(&sizes, dtype, None, device, None, None)?, 1, 2)
}

const FLASH: &str = "scaled_dot_product_attention_flash_attention";

/// `_scaled_dot_product_flash_attention_for_cpu` with the kernel of the CPU, which also gets the output
/// and the logarithm of the sums ([`AttentionBackwardInputs::logsumexp`]).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_for_cpu(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    dropout_p: f64,
    is_causal: bool,
    attn_mask: Option<&Tensor>,
    scale: Option<f64>,
    kernel: impl FnOnce(&AttentionInputs, &Tensor, &Tensor) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    check_fused_inputs([query, key, value], dropout_p, FLASH)?;
    let mask = expand_mask(attn_mask, query, key, FLASH)?;
    let scale = calculate_scale(query, scale)?;
    let inputs = AttentionInputs { query, key, value, mask: mask.as_ref(), is_causal, scale };
    let output = ops::empty_like::call(query, None, None, None, None, None)?;
    let logsumexp = empty_transposed(&query.sizes()[..3], query)?;
    kernel(&inputs, &output, &logsumexp)?;
    Ok((output, logsumexp))
}

/// Checks what a backward operator gets, and gives it to the kernel.
#[allow(clippy::too_many_arguments)]
fn attention_backward(
    grad_out: &Tensor,
    [query, key, value]: [&Tensor; 3],
    out: &Tensor,
    logsumexp: &Tensor,
    is_causal: bool,
    attn_mask: Option<&Tensor>,
    scale: Option<f64>,
    name: &str,
    kernel: impl FnOnce(&AttentionBackwardInputs, &AttentionGrads) -> Result<()>,
) -> Result<AttentionGrads> {
    torch_check!(
        grad_out.is_same_size(query)
            && out.is_same_size(query)
            && *logsumexp.sizes() == query.sizes()[..3],
        "{name}: the gradient, the output and the sums do not fit a query of the size {:?}",
        query.sizes()
    );
    let dtype = query.dtype();
    torch_check!(
        [grad_out, out].iter().all(|x| x.dtype() == dtype)
            && logsumexp.dtype()
                == if query.is_cpu() && dtype.is_reduced_floating_type() {
                    ScalarType::Float
                } else {
                    dtype
                },
        "{name}: the gradient and output must match the query and the sums must use its accumulation type"
    );
    let mask = expand_mask(attn_mask, query, key, name)?;
    let scale = calculate_scale(query, scale)?;
    let inputs = AttentionInputs { query, key, value, mask: mask.as_ref(), is_causal, scale };
    let grads = AttentionGrads {
        query: empty_transposed(&query.sizes(), query)?,
        key: empty_transposed(&key.sizes(), key)?,
        value: empty_transposed(&value.sizes(), value)?,
    };
    // A gradient that was expanded has no neighbours in memory.
    let grad_out = &ops::contiguous::call(grad_out, MemoryFormat::Contiguous)?;
    kernel(&AttentionBackwardInputs { inputs, grad_out, out, logsumexp }, &grads)?;
    Ok(grads)
}

/// `_scaled_dot_product_flash_attention_for_cpu_backward` with the kernel of the CPU.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_for_cpu_backward(
    grad_out: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    out: &Tensor,
    logsumexp: &Tensor,
    dropout_p: f64,
    is_causal: bool,
    attn_mask: Option<&Tensor>,
    scale: Option<f64>,
    kernel: impl FnOnce(&AttentionBackwardInputs, &AttentionGrads) -> Result<()>,
) -> Result<(Tensor, Tensor, Tensor)> {
    if query.is_cpu() && !query.dtype().is_floating_type() {
        return Err(crate::dispatch_macros::dtype_not_implemented(
            "flash_attention_backward",
            query.dtype(),
        ));
    }
    let tensors = [query, key, value];
    check_fused_inputs(tensors, dropout_p, FLASH)?;
    let AttentionGrads { query, key, value } = attention_backward(
        grad_out, tensors, out, logsumexp, is_causal, attn_mask, scale, FLASH, kernel,
    )?;
    Ok((query, key, value))
}

const EFFICIENT: &str = "_scaled_dot_product_efficient_attention";

// Flash attention preserves the input layout. An explicit mask or a
// non-square causal attention selects the efficient kernel instead.
fn uses_cuda_flash_layout(
    query: &Tensor,
    key: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
) -> bool {
    query.dtype().is_reduced_floating_type()
        && mask.is_none()
        && query.size(-1) <= 256
        && (!causal || query.size(2) == key.size(2))
}

/// `_scaled_dot_product_efficient_attention` with the kernel of a GPU, which also gets the output and,
/// if there will be a gradient, a place for the logarithm of the sums.
///
/// The last two results of the operator belong to dropout, which the kernel does not support.
#[allow(clippy::too_many_arguments)]
pub fn efficient_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_bias: Option<&Tensor>,
    compute_log_sumexp: bool,
    dropout_p: f64,
    is_causal: bool,
    scale: Option<f64>,
    kernel: impl FnOnce(&AttentionInputs, &Tensor, Option<&Tensor>) -> Result<()>,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    check_fused_inputs([query, key, value], dropout_p, EFFICIENT)?;
    let mask = expand_mask(attn_bias, query, key, EFFICIENT)?;
    let scale = calculate_scale(query, scale)?;
    let inputs = AttentionInputs { query, key, value, mask: mask.as_ref(), is_causal, scale };
    let output = if query.device().is_cuda() {
        empty_transposed(&query.sizes(), query)?
    } else {
        ops::empty_like::call(query, None, None, None, None, None)?
    };
    let logsumexp = if compute_log_sumexp {
        empty_transposed(&query.sizes()[..3], query)?
    } else {
        no_elements(query)?
    };
    kernel(&inputs, &output, compute_log_sumexp.then_some(&logsumexp))?;
    Ok((output, logsumexp, no_elements(query)?, no_elements(query)?))
}

/// `_scaled_dot_product_efficient_attention_backward` with the kernel of a GPU.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn efficient_attention_backward(
    grad_out: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_bias: &Tensor,
    out: &Tensor,
    logsumexp: &Tensor,
    dropout_p: f64,
    grad_input_mask: [bool; 4],
    is_causal: bool,
    scale: Option<f64>,
    kernel: impl FnOnce(&AttentionBackwardInputs, &AttentionGrads) -> Result<()>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let [needs_query, needs_key, needs_value, needs_bias] = grad_input_mask;
    torch_check_not_implemented!(
        !needs_bias,
        "{EFFICIENT}: the gradient of the mask is not implemented; scaled_dot_product_attention \
         computes it with other operators"
    );
    if !(needs_query || needs_key || needs_value) {
        return Ok((None, None, None, None));
    }
    let tensors = [query, key, value];
    check_fused_inputs(tensors, dropout_p, EFFICIENT)?;
    let mask = Some(attn_bias);
    let AttentionGrads { query, key, value } = attention_backward(
        grad_out, tensors, out, logsumexp, is_causal, mask, scale, EFFICIENT, kernel,
    )?;
    Ok((needs_query.then_some(query), needs_key.then_some(key), needs_value.then_some(value), None))
}

impl AttentionInputs<'_> {
    /// Preserve the storage type until the rounding points of CUDA FlashAttention.
    pub fn uses_cuda_flash(&self) -> bool {
        self.query.device().is_cuda()
            && uses_cuda_flash_layout(self.query, self.key, self.mask, self.is_causal)
    }
}

fn scores_by_parts(inputs: &AttentionInputs) -> Result<Tensor> {
    let AttentionInputs { query, key, mask, is_causal, scale, .. } = *inputs;
    let query = in_high_precision(query)?;
    let key = in_high_precision(key)?;
    let scores = ops::matmul::call(&query, &ops::transpose::call(&key, -2, -1)?)?;
    let mut scores = scores.try_mul_scalar(scale)?;
    if let Some(mask) = mask {
        scores = scores.try_add(mask)?;
    }
    if is_causal {
        let size = [query.try_size(-2)?, key.try_size(-2)?];
        let (dtype, device) = (Some(ScalarType::Bool), Some(query.device()));
        let hidden = ops::triu::call(&ops::ones::call(&size, dtype, None, device, None)?, 1)?;
        let infinity = Scalar::Double(f64::NEG_INFINITY);
        scores = ops::masked_fill_scalar::call(&scores, &hidden, infinity)?;
    }
    Ok(scores)
}

/// The kernel of [`efficient_attention`] for a GPU that has none for these sizes, with other operators.
pub fn attention_by_parts(
    inputs: &AttentionInputs,
    out: &Tensor,
    logsumexp: Option<&Tensor>,
) -> Result<()> {
    let scores = scores_by_parts(inputs)?;
    let value = in_high_precision(inputs.value)?;
    let result = if inputs.uses_cuda_flash() {
        // flash_fwd_kernel.h converts the shifted exponentials before the
        // product with V. The denominator still uses the float32 terms.
        let max = ops::amax::call(&scores, &[-1], true)?;
        let hidden = ops::eq_scalar::call(&max, Scalar::Double(f64::NEG_INFINITY))?;
        let shift = ops::masked_fill_scalar::call(&max, &hidden, Scalar::Long(0))?;
        let terms = scores.try_sub(&shift)?.try_exp()?;
        let sum = ops::sum_dim_intlist::call(&terms, Some(&[-1]), true, None)?;
        let sum = ops::masked_fill_scalar::call(&sum, &hidden, Scalar::Long(1))?;
        let weights = terms.try_to(inputs.query.dtype())?.try_to(ScalarType::Float)?;
        ops::matmul::call(&weights, &value)?.try_mul(&sum.try_reciprocal()?)?
    } else {
        let probabilities = ops::_safe_softmax::call(&scores, -1, None)?;
        ops::matmul::call(&probabilities, &value)?
    };
    ops::copy_::call(out, &result, false)?;
    // The backward operator below does without the sums.
    logsumexp.map_or(Ok(()), |sums| ops::zero_::call(sums).map(|_| ()))
}

/// The kernel of [`efficient_attention_backward`] that belongs to [`attention_by_parts`].
pub fn attention_backward_by_parts(
    inputs: &AttentionBackwardInputs,
    grads: &AttentionGrads,
) -> Result<()> {
    let AttentionInputs { query, key, value, scale, .. } = inputs.inputs;
    let grad = &in_high_precision(inputs.grad_out)?;
    let transposed = |x: &Tensor| ops::transpose::call(x, -2, -1);
    let scores = scores_by_parts(&inputs.inputs)?;
    let probabilities = ops::_safe_softmax::call(&scores, -1, None)?;
    let slope = ops::matmul::call(grad, &transposed(&in_high_precision(value)?)?)?;
    let flash = inputs.inputs.uses_cuda_flash();
    // flash_bwd_kernel.h uses the stored output for the row dot product,
    // then rounds dS and P separately before the gradient matrix products.
    let along = if flash {
        grad.try_mul(&inputs.out.try_to(ScalarType::Float)?)?
    } else {
        slope.try_mul(&probabilities)?
    };
    let mean = ops::sum_dim_intlist::call(&along, Some(&[-1]), true, None)?;
    let slope = slope.try_sub(&mean)?.try_mul(&probabilities)?;
    let (slope, probabilities) = if flash {
        let round = |x: Tensor| x.try_to(query.dtype())?.try_to(ScalarType::Float);
        (round(slope)?, round(probabilities)?)
    } else {
        (slope.try_mul_scalar(scale)?, probabilities)
    };
    for (to, a, b) in [(&grads.query, &slope, key), (&grads.key, &transposed(&slope)?, query)] {
        let product = ops::matmul::call(a, &in_high_precision(b)?)?;
        let product = if flash { product.try_mul_scalar(scale)? } else { product };
        ops::copy_::call(to, &product, false)?;
    }
    ops::copy_::call(&grads.value, &ops::matmul::call(&transposed(&probabilities)?, grad)?, false)?;
    Ok(())
}

/// Pack three views into a single contiguous [3, B, H, T, D/H] allocation.
pub fn transform_bias_rescale_qkv(
    qkv: &Tensor,
    bias: &Tensor,
    heads: i64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let size = qkv.sizes();
    let &[batch, time, width] = size.as_slice() else {
        return Err(torch2rust_c10::torch_error!(Runtime, "expected 3-D qkv"));
    };
    torch_check!(
        heads > 0 && width % 3 == 0 && (width / 3) % heads == 0,
        "qkv width must be divisible by three times the positive head count"
    );
    torch_check!(bias.sizes()[..] == [width], "expected qkv_bias to match qkv width");
    torch_check!(
        bias.dtype() == qkv.dtype() && bias.device() == qkv.device(),
        "expected qkv and bias to have the same dtype and device"
    );
    torch_check_not_implemented!(
        qkv.dtype().is_floating_type(),
        "transform_bias_rescale_qkv requires a floating point tensor"
    );
    let head_size = width / 3 / heads;
    let added = qkv.try_add(bias)?;
    let parts = ops::reshape::call(&added, &[batch, time, 3, heads, head_size])?;
    let part = |i| ops::transpose::call(&ops::select::call(&parts, 2, i)?, 1, 2);
    let q = part(0)?.try_mul_scalar(1.0 / (head_size as f64).sqrt())?;
    let packed = ops::stack::call(&[q, part(1)?, part(2)?], 0)?;
    let view = |i| ops::select::call(&packed, 0, i);
    Ok((view(0)?, view(1)?, view(2)?))
}

fn qkv_projection(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    width: i64,
    weight: &Tensor,
) -> Result<Tensor> {
    if query.is_same(key) && key.is_same(value) {
        return ops::linear::call(query, weight, None);
    }
    let project = |x: &Tensor, start, len| {
        ops::linear::call(x, &ops::narrow::call(weight, 0, start, len)?, None)
    };
    let q = project(query, 0, width)?;
    if key.is_same(value) {
        ops::cat::call(&[q, project(key, width, 2 * width)?], 2)
    } else {
        ops::cat::call(&[q, project(key, width, width)?, project(value, 2 * width, width)?], 2)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn native_multi_head_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    embed_dim: i64,
    num_head: i64,
    qkv_weight: &Tensor,
    qkv_bias: &Tensor,
    proj_weight: &Tensor,
    proj_bias: &Tensor,
    mask: Option<&Tensor>,
    need_weights: bool,
    average_attn_weights: bool,
    mask_type: Option<i64>,
) -> Result<(Tensor, Option<Tensor>)> {
    for (name, tensor) in [("query", query), ("key", key), ("value", value)] {
        torch_check!(tensor.dim() == 3, "expected 3-D `{name}`, got {}-D tensor", tensor.dim());
    }
    let (batch, time, width) = (query.try_size(0)?, query.try_size(1)?, query.try_size(2)?);
    torch_check!(
        width == embed_dim,
        "passed-in embed_dim {embed_dim} didn't match last dim of query {width}"
    );
    torch_check!(
        query.sizes() == key.sizes() && key.sizes() == value.sizes(),
        "expected `query`/`key`/`value` shapes to match"
    );
    torch_check!(
        num_head > 0 && width % num_head == 0,
        "`embed_dim` must divide evenly by `num_heads`"
    );
    let packed = width
        .checked_mul(3)
        .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "qkv width overflow"))?;
    torch_check!(
        qkv_weight.sizes()[..] == [packed, width],
        "expected `qkv_weight` of shape (3 * embed_dim, embed_dim)"
    );
    torch_check!(
        qkv_bias.sizes()[..] == [packed],
        "expected `qkv_bias` first dim and first dim of query to be equal"
    );
    if query.numel() == 0 {
        let output = ops::empty_like::call(query, None, None, None, None, None)?;
        let weights = if query.device().is_meta() { Some(no_elements(query)?) } else { None };
        return Ok((output, weights));
    }
    let packed = qkv_projection(query, key, value, width, qkv_weight)?;
    let (q, k, v) = ops::_transform_bias_rescale_qkv::call(&packed, qkv_bias, num_head)?;
    let scores = ops::matmul::call(&q, &ops::transpose::call(&k, -2, -1)?)?;
    let weights = if let Some(mask) = mask {
        let mask = mask.try_to(ScalarType::Bool)?;
        ops::_masked_softmax::call(&scores, &mask, Some(3), mask_type)?
    } else {
        ops::_softmax::call(&scores, -1, false)?
    };
    let context = ops::matmul::call(&weights, &v)?;
    let joined = ops::reshape::call(&ops::transpose::call(&context, 1, 2)?, &[batch, time, width])?;
    let output = ops::linear::call(&joined, proj_weight, Some(proj_bias))?;
    let weights = if !need_weights {
        if query.device().is_meta() { Some(no_elements(query)?) } else { None }
    } else if average_attn_weights {
        Some(ops::mean_dim::call(&weights, Some(&[1]), false, None)?)
    } else {
        Some(weights)
    };
    Ok((output, weights))
}
