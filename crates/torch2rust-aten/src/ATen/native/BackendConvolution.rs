// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/NNPACK.cpp
//   partial aten/src/ATen/native/mkldnn/Conv.cpp (missing: blocked layouts and fused post-ops)
//   replaced aten/src/ATen/native/mps/operations/Convolution.mm

//! Device-specific names for dense convolution.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check};

/// Dense inputs to the MKLDNN name. The macOS reference build has no
/// MKLDNN support. Supported CPU calls use this crate's native convolution.
pub fn mkldnn_convolution(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    padding: &[i64],
    stride: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    torch_check!(
        !cfg!(target_os = "macos"),
        "mkldnn_convolution_forward: ATen not compiled with MKLDNN support"
    );
    torch_check!(
        x.device().is_cpu() && w.device().is_cpu() && bias.is_none_or(|b| b.device().is_cpu()),
        "mkldnn_convolution requires CPU tensors"
    );
    torch_check!(
        matches!(x.dtype(), ScalarType::Float | ScalarType::Half | ScalarType::BFloat16),
        "unsupported mkldnn_convolution dtype {}",
        x.dtype()
    );
    ops::convolution::call(x, w, bias, stride, padding, dilation, false, &[0], groups)
}

/// NNPACK's spatial entry point accepts dense float32 images only.
pub fn nnpack_spatial_convolution(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: &[i64],
    stride: &[i64],
) -> Result<Tensor> {
    torch_check!(input.dim() == 4, "NNPack convolutionOutput expects 4D input Tensor N,C,H,W");
    torch_check!(
        weight.dim() == 4,
        "NNPack convolutionOutput expects 4D weight Tensor oC,iC,kH,kW"
    );
    let valid = |t: &Tensor| t.device().is_cpu() && t.dtype() == ScalarType::Float;
    torch_check!(
        valid(input) && valid(weight) && bias.is_none_or(valid),
        "Mismatched Tensor types in NNPack convolutionOutput"
    );
    let x = ops::contiguous::call(input, torch2rust_c10::MemoryFormat::Contiguous)?;
    let w = ops::contiguous::call(weight, torch2rust_c10::MemoryFormat::Contiguous)?;
    ops::convolution::call(&x, &w, bias, stride, padding, &[1, 1], false, &[0, 0], 1)
}

/// The MPS-specific entry points use ordinary convolution dispatch on
/// the original device. A transposed convolution has no bias argument.
#[allow(clippy::too_many_arguments)]
pub fn mps_forward(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    padding: &[i64],
    output_padding: Option<&[i64]>,
    stride: &[i64],
    dilation: &[i64],
    groups: i64,
) -> Result<Tensor> {
    torch_check!(x.is_floating_point(), "Convolution is supported only for Floating types");
    torch_check!(matches!(x.dim(), 4 | 5), "expected a 4D or 5D input tensor");
    torch_check!(
        !(output_padding.is_some() && x.dim() == 5 && x.dtype().is_reduced_floating_type()),
        "ConvTranspose 3D with BF16 or FP16 types is not supported on MPS"
    );
    ops::convolution::call(
        x,
        w,
        bias,
        stride,
        padding,
        dilation,
        output_padding.is_some(),
        output_padding.unwrap_or(&[0]),
        groups,
    )
}
