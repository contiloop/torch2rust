// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/Im2Col.cpp
//   merged aten/src/ATen/native/Col2Im.cpp
//   merged aten/src/ATen/native/im2col_shape_check.h
//   merged aten/src/ATen/native/im2col.h

//! Each kernel offset maps a rectangular subset of the block grid to a strided image slice.
//! Copies and additions stay on the input device. Offsets are processed in row-major order so
//! overlapping blocks never write the same pixel concurrently.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check, torch_check_not_implemented, torch_error};

fn pair(values: &[i64], name: &str, minimum: i64) -> Result<[i64; 2]> {
    torch_check!(values.len() == 2, "Expected 2D {name}, but got {name}={values:?}");
    torch_check!(values.iter().all(|&v| v >= minimum), "Invalid {name}={values:?}");
    Ok([values[0], values[1]])
}

fn product(x: i64, y: i64) -> Result<i64> {
    x.checked_mul(y).ok_or_else(|| torch_error!(Runtime, "image column size overflow"))
}

struct Axis {
    image: i64,
    kernel: i64,
    dilation: i64,
    padding: i64,
    stride: i64,
    blocks: i64,
}

impl Axis {
    fn new(image: i64, kernel: i64, dilation: i64, padding: i64, stride: i64) -> Result<Self> {
        let extent = i128::from(image) + 2 * i128::from(padding)
            - i128::from(dilation) * i128::from(kernel - 1)
            - 1;
        torch_check!(
            extent >= 0,
            "Calculated shape of the array of sliding blocks must be at least one"
        );
        let blocks = i64::try_from(extent / i128::from(stride) + 1)
            .map_err(|_| torch_error!(Runtime, "sliding block count overflow"))?;
        Ok(Self { image, kernel, dilation, padding, stride, blocks })
    }

    // For a fixed kernel offset, clip the arithmetic progression to the actual image.
    fn span(&self, offset: i64) -> Option<(i64, i64, i64)> {
        let origin = i128::from(offset) * i128::from(self.dilation) - i128::from(self.padding);
        let step = i128::from(self.stride);
        let first = (-origin + step - 1).div_euclid(step).max(0);
        let end =
            (i128::from(self.image) - origin + step - 1).div_euclid(step).min(self.blocks.into());
        if first >= end {
            return None;
        }
        Some((first as i64, end as i64, (origin + first * step) as i64))
    }

    fn slices(
        &self,
        offset: i64,
        dim: i64,
        image: &Tensor,
        grid: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some((first, end, start)) = self.span(offset) else { return Ok(None) };
        let stop = start + (end - first - 1) * self.stride + 1;
        let pixels = ops::slice::call(image, dim, Some(start), Some(stop), self.stride)?;
        let cells = ops::slice::call(grid, dim, Some(first), Some(end), 1)?;
        Ok(Some((pixels, cells)))
    }
}

fn transform(
    input: &Tensor,
    output_size: Option<&[i64]>,
    kernel: &[i64],
    dilation: &[i64],
    padding: &[i64],
    stride: &[i64],
) -> Result<Tensor> {
    let k = pair(kernel, "kernel_size", 1)?;
    let d = pair(dilation, "dilation", 1)?;
    let p = pair(padding, "padding", 0)?;
    let s = pair(stride, "stride", 1)?;
    let area = product(k[0], k[1])?;
    let fold = output_size.is_some();
    let rank = if fold { 2 } else { 3 };
    let sizes = input.sizes();
    if !fold && sizes.len() < rank {
        input.try_size(1)?;
        input.try_size(2)?;
    }
    torch_check!(sizes.len() == rank || sizes.len() == rank + 1, "Invalid input size {sizes:?}");
    let batched = sizes.len() != rank;
    let n = if batched { sizes[0] } else { 1 };
    let sample = &sizes[sizes.len() - rank..];
    torch_check!(
        sample.iter().all(|&v| v > 0),
        "Expected non-zero non-batch dimensions, got {sizes:?}"
    );
    let (c, [height, width]) = if let Some(size) = output_size {
        torch_check!(
            sample[0] % area == 0,
            "Expected input channels divisible by kernel area {area}"
        );
        (sample[0] / area, pair(size, "output_size", 1)?)
    } else {
        (sample[0], [sample[1], sample[2]])
    };
    let y = Axis::new(height, k[0], d[0], p[0], s[0])?;
    let x = Axis::new(width, k[1], d[1], p[1], s[1])?;
    let count = product(y.blocks, x.blocks)?;
    torch_check!(!fold || sample[1] == count, "Expected {count} sliding blocks, got {}", sample[1]);
    let dtype = input.dtype();
    torch_check_not_implemented!(
        input.is_meta()
            || input.is_floating_point()
            || input.is_complex()
            || dtype == ScalarType::Bool,
        "{} not implemented for '{dtype:?}'",
        if fold { "col2im" } else { "im2col" }
    );
    let image_shape = [n, c, height, width];
    let column_shape = [n, product(c, area)?, count];
    let shape = if fold { &image_shape[..] } else { &column_shape[..] };
    let shape = if batched { shape } else { &shape[1..] };
    let result = ops::zeros::call(shape, Some(dtype), None, Some(input.device()), None)?;
    if n == 0 || input.is_meta() {
        return Ok(result);
    }
    let (image, columns) = if fold { (&result, input) } else { (input, &result) };
    let image = ops::reshape::call(image, &image_shape)?;
    let columns = ops::reshape::call(columns, &[n, c, area, y.blocks, x.blocks])?;
    for row in 0..y.kernel {
        for col in 0..x.kernel {
            let grid = ops::select::call(&columns, 2, row * x.kernel + col)?;
            let Some((pixels, cells)) = y.slices(row, 2, &image, &grid)? else { continue };
            let Some((pixels, cells)) = x.slices(col, 3, &pixels, &cells)? else { continue };
            if fold {
                ops::add_::call(&pixels, &cells, 1.into())?;
            } else {
                ops::copy_::call(&cells, &pixels, false)?;
            }
        }
    }
    Ok(result)
}

pub fn im2col(
    input: &Tensor,
    kernel: &[i64],
    dilation: &[i64],
    padding: &[i64],
    stride: &[i64],
) -> Result<Tensor> {
    transform(input, None, kernel, dilation, padding, stride)
}

pub fn col2im(
    input: &Tensor,
    size: &[i64],
    kernel: &[i64],
    dilation: &[i64],
    padding: &[i64],
    stride: &[i64],
) -> Result<Tensor> {
    transform(input, Some(size), kernel, dilation, padding, stride)
}

pub fn im2col_out(
    input: &Tensor,
    kernel: &[i64],
    dilation: &[i64],
    padding: &[i64],
    stride: &[i64],
    out: &Tensor,
) -> Result<Tensor> {
    super::pad_nd::write_out(im2col(input, kernel, dilation, padding, stride)?, out)
}

pub fn col2im_out(
    input: &Tensor,
    size: &[i64],
    kernel: &[i64],
    dilation: &[i64],
    padding: &[i64],
    stride: &[i64],
    out: &Tensor,
) -> Result<Tensor> {
    super::pad_nd::write_out(col2im(input, size, kernel, dilation, padding, stride)?, out)
}
