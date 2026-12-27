// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Pooling

// The MPS-only form has no saved indices for its double backward.
pub fn error_for_max_pool2d_double_backward() -> Result<Tensor> {
    Err(torch_error!(
        Runtime,
        "max_pool2d with `return_indices=False` is not infinitely differentiable. If you want to calculate higher order derivatives, e.g. second order, set `return_indices=True`."
    ))
}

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

#[allow(clippy::too_many_arguments)]
pub fn convolution_jvp(
    x: &Tensor,
    dx: &Tensor,
    w: &Tensor,
    dw: &Tensor,
    _b: Option<&Tensor>,
    db: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
) -> Result<Tensor> {
    let conv = |a, b, c| {
        ops::convolution::call(
            a,
            b,
            c,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
    };
    conv(dx, w, None)?.try_add(&conv(x, dw, db)?)
}
#[allow(clippy::too_many_arguments)]
pub fn _convolution_jvp(
    x: &Tensor,
    dx: &Tensor,
    w: &Tensor,
    dw: &Tensor,
    _b: Option<&Tensor>,
    db: Option<&Tensor>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    benchmark: bool,
    deterministic: bool,
    cudnn: bool,
    tf32: bool,
) -> Result<Tensor> {
    let conv = |a, b, c| {
        ops::_convolution::call(
            a,
            b,
            c,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            benchmark,
            deterministic,
            cudnn,
            tf32,
        )
    };
    conv(dx, w, None)?.try_add(&conv(x, dw, db)?)
}
pub fn convolution_backward_jvp_grad_bias(t: &Tensor, _bias: &Tensor) -> Result<Tensor> {
    let dims: Vec<_> = (0..t.dim()).filter(|d| *d != 1).collect();
    sum_dims(t, &dims, false)
}

macro_rules! grid_double_backward {
    ($name:ident,$n:literal) => {
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        pub fn $name(
            gg_input: Option<&Tensor>,
            gg_grid: Option<&Tensor>,
            grad: &Tensor,
            input: &Tensor,
            grid: &Tensor,
            mode: i64,
            padding: i64,
            align: bool,
            mask: [bool; 3],
        ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
            torch2rust_aten::native::grid_sampler::double_backward::<$n>(
                gg_input, gg_grid, grad, input, grid, mode, padding, align, mask,
            )
        }
    };
}
grid_double_backward!(grid_sampler_2d_double_backward, 2);
grid_double_backward!(grid_sampler_3d_double_backward, 3);

/// Both CUDA convolution names use the general convolution derivative without a bias.
#[allow(clippy::too_many_arguments)]
pub fn _cudnn_convolution_backward(
    input: &Tensor,
    grad: &Tensor,
    weight: &Tensor,
    padding: &[i64],
    output_padding: &[i64],
    stride: &[i64],
    dilation: &[i64],
    transposed: bool,
    groups: i64,
    mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let (dx, dw, _) = ops::convolution_backward::call(
        grad,
        input,
        weight,
        None,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        [mask[0], mask[1], false],
    )?;
    Ok((dx, dw))
}
