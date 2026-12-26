// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Pooling

pub fn max_pool_double_backward(grad: &Tensor, indices: &Tensor, dim: i64) -> Result<Tensor> {
    torch_check!(indices.dim() >= dim);
    if indices.numel() == 0 {
        let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
        return ops::empty_like::call(indices, dtype_opt, layout_opt, device_opt, None, None);
    }
    let shape = indices.sizes();
    let mut size = DimVector::from_slice(&shape[..shape.len() - dim as usize]);
    size.push(-1);
    let flat = ops::contiguous::call(grad, indices.suggest_memory_format())?;
    let flat = ops::view::call(&flat, &size)?;
    let picked = ops::gather::call(&flat, -1, &ops::view::call(indices, &size)?, false)?;
    ops::view::call(&picked, &shape)
}
