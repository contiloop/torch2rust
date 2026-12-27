// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Fourier transforms

pub fn fft_c2r_backward(grad: &Tensor, dim: &[i64], normalization: i64) -> Result<Tensor> {
    let g_i = ops::_fft_r2c::call(grad, dim, normalization, true)?;
    let last_dim = *dim.last().unwrap();
    let double_length = grad.size(last_dim) - g_i.size(last_dim);
    if double_length > 0 {
        let narrowed = ops::narrow::call(&g_i, last_dim, 1, double_length)?;
        ops::mul__scalar::call(&narrowed, Scalar::Long(2))?;
    }
    Ok(g_i)
}

pub fn fft_r2c_backward(
    grad: &Tensor,
    dim: &[i64],
    normalization: i64,
    onesided: bool,
    last_dim_size: i64,
) -> Result<Tensor> {
    if !onesided {
        let c = ops::_fft_c2c::call(grad, dim, normalization, false)?;
        return ops::real::call(&c);
    }
    let half_sizes = grad.sizes();
    let last_dim = maybe_wrap_dim(*dim.last().unwrap(), half_sizes.len() as i64, false)?;
    let zero_length = last_dim_size - half_sizes[last_dim as usize];
    let complex_full_grad = if zero_length > 0 {
        let mut pad_shape = half_sizes.clone();
        pad_shape[last_dim as usize] = zero_length;
        let zeros = ops::zeros::call(
            &pad_shape,
            Some(grad.dtype()),
            None,
            Some(grad.device()),
            None,
        )?;
        ops::cat::call(&[grad.shallow_clone(), zeros], last_dim)?
    } else {
        grad.shallow_clone()
    };
    let c = ops::_fft_c2c::call(&complex_full_grad, dim, normalization, false)?;
    ops::real::call(&c)
}
