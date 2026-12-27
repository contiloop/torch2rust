// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Embedding.cpp (missing: embedding_sparse_backward)

//! Rows of a table by their numbers.

use crate::tensor_utils::check_same_device;
use crate::{Tensor, ops};
use torch2rust_c10::{
    DeviceType, MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_check_not_implemented,
};

/// Fails unless the elements are of the type `int64` or `int32` (`checkScalarTypes`).
fn check_indices(name: &str, indices: &Tensor, position: usize) -> Result<()> {
    let dtype = indices.dtype();
    let own = match indices.device().device_type() {
        DeviceType::CPU => format!("torch.{dtype}Tensor"),
        DeviceType::CUDA => format!("torch.cuda.{dtype}Tensor"),
        other => format!("{}{dtype}Type", other.to_string().to_uppercase()),
    };
    torch_check!(
        matches!(dtype, ScalarType::Long | ScalarType::Int),
        "Expected tensor for argument #{position} 'indices' to have one of the following scalar types: \
         Long, Int; but got {own} instead (while checking arguments for {name})"
    );
    Ok(())
}

pub fn embedding(
    weight: &Tensor,
    indices: &Tensor,
    _padding_idx: i64,
    _scale_grad_by_freq: bool,
    _sparse: bool,
) -> Result<Tensor> {
    torch_check!(weight.dim() == 2, "'weight' must be 2-D");
    check_indices("embedding", indices, 1)?;
    if indices.dim() == 1 {
        return ops::index_select::call(weight, 0, indices);
    }
    let mut size = indices.sizes();
    size.push(weight.try_size(1)?);
    let rows = ops::index_select::call(weight, 0, &ops::reshape::call(indices, &[-1])?)?;
    ops::view::call(&rows, &size)
}

pub fn embedding_backward(
    grad: &Tensor,
    indices: &Tensor,
    num_weights: i64,
    padding_idx: i64,
    scale_grad_by_freq: bool,
    sparse: bool,
) -> Result<Tensor> {
    torch_check_not_implemented!(
        !sparse,
        "aten::embedding_sparse_backward is not implemented, because there are no sparse tensors yet; \
         use sparse=False"
    );
    ops::embedding_dense_backward::call(grad, indices, num_weights, padding_idx, scale_grad_by_freq)
}

/// What the kernel of `embedding_dense_backward` gets. It adds the row `i` of the gradient to the row
/// `indices[i]` of the output, which is filled with zeros.
#[derive(Debug, Clone, Copy)]
pub struct EmbeddingGrads<'a> {
    /// Contiguous, with a row for each index and at least one element.
    pub grad: &'a Tensor,
    /// Contiguous, of the type `int64` or `int32`, with any number of dimensions.
    pub indices: &'a Tensor,
    /// Rows with this index do not count.
    pub padding_idx: i64,
    /// Whether each row is divided by the number of times that its index occurs.
    pub scale_grad_by_freq: bool,
}

/// `embedding_dense_backward` with the kernel of a backend, which also gets the output.
pub fn embedding_dense_backward(
    grad: &Tensor,
    indices: &Tensor,
    num_weights: i64,
    padding_idx: i64,
    scale_grad_by_freq: bool,
    kernel: impl FnOnce(&EmbeddingGrads, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    check_same_device(grad.device(), indices.device())?;
    check_indices("embedding_backward", indices, 2)?;
    let columns = grad.try_size(-1)?;
    let (dtype, device) = (Some(grad.dtype()), Some(grad.device()));
    let out = ops::zeros::call(&[num_weights, columns], dtype, None, device, None)?;
    let contiguous = |tensor: &Tensor| ops::contiguous::call(tensor, MemoryFormat::Contiguous);
    let grad = ops::view::call(&contiguous(grad)?, &[indices.numel(), columns])?;
    // The CUDA frequency-counting path rejects an empty launch. The
    // unscaled kernel and the other devices return the empty sum instead.
    if grad.device().is_cuda() && scale_grad_by_freq && indices.numel() == 0 {
        return Err(torch2rust_c10::torch_error!(
            Accelerator,
            "CUDA error: invalid configuration argument"
        ));
    }
    if grad.numel() > 0 && out.numel() > 0 {
        let indices = &contiguous(indices)?;
        kernel(&EmbeddingGrads { grad: &grad, indices, padding_idx, scale_grad_by_freq }, &out)?;
    }
    Ok(out)
}

/// The kernel of `embedding_dense_backward` for a backend that only has one for `index_add_`.
pub fn add_rows(inputs: &EmbeddingGrads, out: &Tensor) -> Result<()> {
    let EmbeddingGrads { grad, indices, padding_idx, scale_grad_by_freq } = *inputs;
    let one = Scalar::Long(1);
    let places = ops::view::call(indices, &[-1])?;
    ops::index_add_::call(out, 0, &places, grad, one)?;
    if scale_grad_by_freq {
        let zeros = |rows: i64| {
            let (dtype, device) = (Some(out.dtype()), Some(out.device()));
            ops::zeros::call(&[rows, 1], dtype, None, device, None)
        };
        let ones = ops::add__scalar::call(&zeros(places.numel())?, one, one)?;
        let counts = ops::index_add_::call(&zeros(out.try_size(0)?)?, 0, &places, &ones, one)?;
        ops::div_::call(out, &ops::clamp_min::call(&counts, one)?)?;
    }
    if (0..out.try_size(0)?).contains(&padding_idx) {
        ops::zero_::call(&ops::select::call(out, 0, padding_idx)?)?;
    }
    Ok(())
}

/// Scale each referenced row at most once. A presence mask avoids sorting
/// and prevents duplicate writes. Always use the logical width, not stride(0).
pub fn embedding_renorm_(
    weight: &Tensor,
    indices: &Tensor,
    max_norm: f64,
    norm_type: f64,
) -> Result<Tensor> {
    torch_check!(weight.dim() == 2, "'weight' must be 2-D");
    check_indices("embedding_renorm_", indices, 2)?;
    check_same_device(weight.device(), indices.device())?;
    if indices.numel() == 0 || weight.is_meta() {
        return Ok(weight.shallow_clone());
    }
    let count = weight.try_size(0)?;
    let ids = ops::reshape::call(&indices.try_to(ScalarType::Long)?, &[-1])?;
    let lo = ops::min::call(&ids)?.try_item()?.to::<i64>()?;
    let hi = ops::max::call(&ids)?.try_item()?.to::<i64>()?;
    let lower = if weight.device().is_cpu() { -count } else { 0 };
    torch2rust_c10::torch_check_index!(
        lo >= lower && hi < count,
        "index out of range in embedding_renorm_"
    );
    let ids = if lo < 0 { ops::remainder_scalar::call(&ids, count.into())? } else { ids };
    let mask =
        ops::zeros::call(&[count], Some(ScalarType::Long), None, Some(weight.device()), None)?;
    let ones = ops::ones_like::call(&ids, None, None, None, None, None)?;
    let mask = ops::scatter_add::call(&mask, 0, &ids, &ones)?;
    let unique = ops::reshape::call(&ops::nonzero::call(&mask)?, &[-1])?;
    let rows = ops::index_select::call(weight, 0, &unique)?;
    let norm = ops::norm_scalaropt_dim::call(&rows, Some(norm_type.into()), &[1], true)?;
    let factor = norm.try_add_scalar(1e-7)?.try_reciprocal()?.try_mul_scalar(max_norm)?;
    let scaled = rows.try_mul(&factor)?;
    let result = ops::where_self::call(&norm.try_gt_scalar(max_norm)?, &scaled, &rows)?;
    ops::index_copy_::call(weight, 0, &unique, &result)
}
