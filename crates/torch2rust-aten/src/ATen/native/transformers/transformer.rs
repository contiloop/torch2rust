// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/transformers/transformer.cpp (missing: nested tensors)

//! The dense encoder inference operator.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, torch_check};

#[allow(clippy::too_many_arguments)]
pub fn transformer_encoder_layer_forward(
    src: &Tensor,
    embed_dim: i64,
    num_heads: i64,
    qkv_weight: &Tensor,
    qkv_bias: &Tensor,
    proj_weight: &Tensor,
    proj_bias: &Tensor,
    use_gelu: bool,
    norm_first: bool,
    eps: f64,
    norm_weight_1: &Tensor,
    norm_bias_1: &Tensor,
    norm_weight_2: &Tensor,
    norm_bias_2: &Tensor,
    ffn_weight_1: &Tensor,
    ffn_bias_1: &Tensor,
    ffn_weight_2: &Tensor,
    ffn_bias_2: &Tensor,
    mask: Option<&Tensor>,
    mask_type: Option<i64>,
) -> Result<Tensor> {
    if src.numel() == 0 {
        return ops::clone::call(src, None);
    }
    let norm = |x: &Tensor, weight: &Tensor, bias: &Tensor| {
        ops::layer_norm::call(x, &[embed_dim], Some(weight), Some(bias), eps, true)
    };
    let x = if norm_first { norm(src, norm_weight_1, norm_bias_1)? } else { src.shallow_clone() };
    let (attended, _) = ops::_native_multi_head_attention::call(
        &x,
        &x,
        &x,
        embed_dim,
        num_heads,
        qkv_weight,
        qkv_bias,
        proj_weight,
        proj_bias,
        mask,
        false,
        true,
        mask_type,
    )?;
    let residual = attended.try_add(src)?;
    let residual = if norm_first { residual } else { norm(&residual, norm_weight_1, norm_bias_1)? };
    let input = if norm_first {
        norm(&residual, norm_weight_2, norm_bias_2)?
    } else {
        residual.shallow_clone()
    };
    torch_check!(input.dim() == 3, "batched input size should be 3");
    torch_check!(ffn_weight_1.dim() == 2 && ffn_weight_2.dim() == 2, "2d weights expected");
    let hidden = ops::linear::call(&input, ffn_weight_1, Some(ffn_bias_1))?;
    let hidden =
        if use_gelu { ops::gelu::call(&hidden, "none")? } else { ops::relu::call(&hidden)? };
    let output = ops::linear::call(&hidden, ffn_weight_2, Some(ffn_bias_2))?.try_add(&residual)?;
    if norm_first { Ok(output) } else { norm(&output, norm_weight_2, norm_bias_2) }
}
