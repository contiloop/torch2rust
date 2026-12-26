// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Views, and other operators that move elements

pub fn permute_backwards(grad: &Tensor, fwd_dims: &[i64]) -> Result<Tensor> {
    let mut dims = DimVector::from_elem(0, fwd_dims.len());
    for (i, dim) in fwd_dims.iter().enumerate() {
        dims[maybe_wrap_dim(*dim, fwd_dims.len() as i64, true)? as usize] = i as i64;
    }
    ops::permute::call(grad, &dims)
}

/// Puts back the dimensions of size 1 that `is_removed` names.
fn unsqueeze_where(
    self_: &Tensor,
    sizes: &[i64],
    is_removed: impl Fn(usize) -> bool,
) -> Result<Tensor> {
    let mut result = self_.shallow_clone();
    for (dim, size) in sizes.iter().enumerate() {
        if *size == 1 && is_removed(dim) {
            result = ops::unsqueeze::call(&result, dim as i64)?;
        }
    }
    Ok(result)
}

pub fn unsqueeze_to(self_: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    unsqueeze_where(self_, sizes, |_| true)
}

pub fn unsqueeze_to_dim(self_: &Tensor, dim: i64, sizes: &[i64]) -> Result<Tensor> {
    unsqueeze_to_dims(self_, &[dim], sizes)
}

pub fn unsqueeze_to_dims(self_: &Tensor, dims: &[i64], sizes: &[i64]) -> Result<Tensor> {
    let mask = dim_list_to_bitset(dims, sizes.len() as i64)?;
    unsqueeze_where(self_, sizes, |dim| mask.has(dim))
}

pub fn unbind_backward(grads: &[Option<Tensor>], dim: i64) -> Result<Tensor> {
    let Some(first) = grads.iter().flatten().next() else {
        return Err(torch_error!(Runtime, "unbind_backward needs a gradient"));
    };
    let grads: Vec<Tensor> = grads
        .iter()
        .map(|grad| match grad {
            Some(grad) => Ok(grad.shallow_clone()),
            None => ops::expand::call(&zeros(&[], first.options())?, &first.sizes(), false),
        })
        .collect::<Result<_>>()?;
    ops::stack::call(&grads, dim)
}

pub fn stack_tensors_backward(
    grad: &Tensor,
    dim: i64,
    dtypes: &[ScalarType],
) -> Result<Vec<Tensor>> {
    (0..dtypes.len() as i64).map(|i| ops::select::call(grad, dim, i)).collect()
}

pub fn cat_tensors_backward(
    grad: &Tensor,
    sizes: &[DimVector],
    _dtypes: &[ScalarType],
    dim: i64,
) -> Result<Vec<Tensor>> {
    // Tensors with the shape [0] may be mixed with all others.
    let is_skipped = |shape: &DimVector| **shape == [0];
    let dim = match sizes.iter().find(|shape| !is_skipped(shape)) {
        Some(shape) => maybe_wrap_dim(dim, shape.len() as i64, true)?,
        None => dim,
    };
    let mut start = 0;
    sizes
        .iter()
        .map(|shape| {
            if is_skipped(shape) {
                return zeros(&[0], grad.options());
            }
            let length = shape[dim as usize];
            start += length;
            ops::narrow::call(grad, dim, start - length, length)
        })
        .collect()
}

pub fn split_with_sizes_backward(
    grads: &[Option<Tensor>],
    split_sizes: &[i64],
    dim: i64,
    sizes: &[i64],
    options: TensorOptions,
) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, sizes.len() as i64, true)?;
    let grads: Vec<Tensor> = grads
        .iter()
        .zip(split_sizes)
        .map(|(grad, length)| match grad {
            Some(grad) => Ok(grad.shallow_clone()),
            None => {
                let mut sizes = DimVector::from_slice(sizes);
                sizes[dim as usize] = *length;
                zeros(&sizes, options)
            }
        })
        .collect::<Result<_>>()?;
    ops::cat::call(&grads, dim)
}

pub fn split_backward(
    grads: &[Option<Tensor>],
    split_size: i64,
    dim: i64,
    sizes: &[i64],
    options: TensorOptions,
) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, sizes.len() as i64, true)?;
    let mut split_sizes = vec![split_size; grads.len()];
    if let Some(last) = split_sizes.last_mut() {
        *last = sizes[dim as usize] - split_size * (grads.len() as i64 - 1);
    }
    split_with_sizes_backward(grads, &split_sizes, dim, sizes, options)
}

pub fn repeat_backward(grad: &Tensor, repeats: &[i64], input_shape: &[i64]) -> Result<Tensor> {
    if repeats.contains(&0) {
        return zeros(input_shape, grad.options());
    }
    let num_unsqueezed = grad.dim() as usize - input_shape.len();
    let mut grad = grad.shallow_clone();
    for _ in 0..num_unsqueezed {
        grad = sum_dims(&grad, &[0], false)?;
    }
    // Splits each repeated dimension into the repetitions and the original elements, and adds up
    // the former.
    let (mut grad_size, mut dims) = (DimVector::new(), DimVector::new());
    for (repeat, size) in repeats[num_unsqueezed..].iter().zip(input_shape) {
        if *repeat != 1 {
            dims.push(grad_size.len() as i64);
            grad_size.push(*repeat);
        }
        grad_size.push(*size);
    }
    if dims.is_empty() {
        return Ok(grad);
    }
    sum_dims(&ops::reshape::call(&grad, &grad_size)?, &dims, false)
}

pub fn slice_backward_wrapper(
    grad: &Tensor,
    input_sizes: &[i64],
    dim: i64,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<Tensor> {
    let (start, end) = (start.unwrap_or(0), end.unwrap_or(i64::MAX));
    ops::slice_backward::call(grad, input_sizes, dim, start, end, step)
}

pub fn index_backward(
    zeros_like_self: &Tensor,
    indices: &[Option<Tensor>],
    grad: &Tensor,
) -> Result<Tensor> {
    ops::_index_put_impl_::call(zeros_like_self, indices, grad, true, true)
}

/// Sizes and strides without the dimensions of size 1.
type Places = (DimVector, DimVector);

/// Steps 2 to 4 of the note "Detecting Memory Overlap Within A Strided Tensor" in the original.
fn may_overlap((sizes, strides): &Places) -> bool {
    let mut dims: DimVector = (0..sizes.len() as i64).collect();
    dims.sort_by_key(|dim| strides[*dim as usize]);
    let mut max_index_in_slice = 0;
    dims.iter().any(|dim| {
        let dim = *dim as usize;
        let overlaps = strides[dim] <= max_index_in_slice;
        max_index_in_slice += strides[dim] * (sizes[dim] - 1);
        overlaps
    })
}

fn min_storage_size((sizes, strides): &Places, storage_offset: i64) -> i64 {
    let extent = sizes.iter().zip(strides).map(|(size, stride)| (size - 1) * stride);
    storage_offset + 1 + extent.sum::<i64>()
}

/// Follows the note "as_strided Backward and layout-aware/agnostic autograd" in the original: puts
/// the gradient into a tensor that stands for the storage, and looks at it like the input did.
pub fn as_strided_backward(
    grad: &Tensor,
    input_geometry: &TensorGeometry,
    sizes: &[i64],
    strides: &[i64],
    storage_offset: Option<i64>,
) -> Result<Tensor> {
    let storage_offset = storage_offset.unwrap_or(input_geometry.storage_offset());
    if sizes.contains(&0) || input_geometry.sizes().contains(&0) {
        return zeros(input_geometry.sizes(), grad.options());
    }
    let mut grad = grad.shallow_clone();
    let mut output = Places::default();
    for dim in (0..sizes.len()).rev() {
        if sizes[dim] == 1 {
            grad = ops::squeeze_dim::call(&grad, dim as i64)?;
        } else if strides[dim] == 0 {
            grad = sum_dims(&grad, &[dim as i64], false)?;
        } else {
            output.0.insert(0, sizes[dim]);
            output.1.insert(0, strides[dim]);
        }
    }
    let input: Places = input_geometry
        .sizes()
        .iter()
        .zip(input_geometry.strides())
        .filter(|(size, _)| **size != 1)
        .map(|(size, stride)| (*size, *stride))
        .unzip();

    let shared_offset = storage_offset.min(input_geometry.storage_offset());
    let input_offset = input_geometry.storage_offset() - shared_offset;
    let output_offset = storage_offset - shared_offset;
    let base_size =
        min_storage_size(&input, input_offset).max(min_storage_size(&output, output_offset));
    let storage = ops::new_zeros::call(&grad, &[base_size], None, None, None, None)?;
    // The number of each element, seen with the sizes and strides of a tensor.
    let places_of = |(sizes, strides): &Places, offset| {
        let device = Some(grad.device());
        let dtype = Some(ScalarType::Long);
        let all = ops::arange::call(Scalar::Long(base_size), dtype, None, device, None)?;
        let places = ops::as_strided::call(&all, sizes, strides, Some(offset))?;
        ops::reshape::call(&places, &[-1])
    };

    let storage = if may_overlap(&output) {
        let places = places_of(&output, output_offset)?;
        ops::index_add_::call(&storage, 0, &places, &ops::reshape::call(&grad, &[-1])?, ONE)?
    } else {
        let part = ops::as_strided::call(&storage, &output.0, &output.1, Some(output_offset))?;
        ops::copy_::call(&part, &grad, false)?;
        storage
    };
    // An element that the input shows several times shares its gradient among them.
    if may_overlap(&input) {
        let places = places_of(&input, input_offset)?;
        let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
        let one = ops::ones::call(&[1], dtype_opt, layout_opt, device_opt, None)?;
        let ones = ops::expand_as::call(&one, &places)?;
        let count = ops::index_add_::call(&zeros_like(&storage)?, 0, &places, &ones, ONE)?;
        ops::div_::call(&storage, &count)?;
    }
    let (sizes, strides) = (input_geometry.sizes(), input_geometry.strides());
    ops::as_strided::call(&storage, sizes, strides, Some(input_offset))
}

pub fn cat_jvp(xs: &[Tensor], dim: i64) -> Result<Tensor> {
    let ts = xs.iter().map(crate::forward_ad::tangent_or_zero).collect::<Result<Vec<_>>>()?;
    ops::cat::call(&ts, dim)
}
pub fn stack_jvp(xs: &[Tensor], dim: i64) -> Result<Tensor> {
    let ts = xs.iter().map(crate::forward_ad::tangent_or_zero).collect::<Result<Vec<_>>>()?;
    ops::stack::call(&ts, dim)
}
pub fn gather_with_keepdimed_indices(
    t: &Tensor,
    dim: i64,
    indices: &Tensor,
    keepdim: bool,
) -> Result<Tensor> {
    if keepdim || t.dim() == 0 {
        return t.try_gather(dim, indices);
    }
    t.try_gather(dim, &indices.try_unsqueeze(dim)?)?.try_squeeze_dim(dim)
}

pub fn constant_pad_nd_backward(grad: &Tensor, pad: &[i64]) -> Result<Tensor> {
    let inverse: Vec<_> = pad.iter().map(|p| -p).collect();
    ops::constant_pad_nd::call(grad, &inverse, Scalar::Long(0))
}

pub fn take_backward(grad: &Tensor, input: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let result = ops::zeros_like::call(input, None, None, None, None, None)?;
    ops::put_::call(&result, indices, grad, true)
}

pub fn block_diag_backward(
    grad: &Tensor,
    sizes: &[DimVector],
    dtypes: &[ScalarType],
) -> Result<Vec<Tensor>> {
    let mut start = [0; 2];
    sizes
        .iter()
        .zip(dtypes)
        .map(|(s, dtype)| {
            let mut part = if grad.is_complex() && !dtype.is_complex_type() {
                grad.try_real()?
            } else {
                grad.shallow_clone()
            };
            let dims = match s.as_slice() {
                [] => [1, 1],
                [n] => [1, *n],
                [a, b] => [*a, *b],
                _ => return Err(torch_error!(Runtime, "expected at most two dimensions")),
            };
            for (i, len) in dims.into_iter().enumerate() {
                part = ops::narrow::call(&part, i as i64, start[i], len)?;
                start[i] += len;
            }
            // Preserve PyTorch's intermediate row for a vector. The
            // engine sums the leading singleton dimension into the leaf.
            for _ in s.len()..2 {
                part = ops::squeeze_dim::call(&part, -1)?;
            }
            Ok(part)
        })
        .collect()
}

pub fn block_diag_jvp(xs: &[Tensor]) -> Result<Tensor> {
    let ts = xs.iter().map(crate::forward_ad::tangent_or_zero).collect::<Result<Vec<_>>>()?;
    ops::block_diag::call(&ts)
}

#[allow(clippy::too_many_arguments)]
pub fn scatter_reduce_jvp(
    input: &Tensor,
    tangent: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    src_t: &Tensor,
    reduce: &str,
    include: bool,
    result: &Tensor,
) -> Result<Option<Tensor>> {
    let apply = |a: &Tensor, b: &Tensor, kind: &str| {
        ops::scatter_reduce::call(a, dim, index, b, kind, include)
    };
    match reduce {
        "sum" | "mean" => Ok(Some(apply(tangent, src_t, reduce)?)),
        "amin" | "amax" => {
            let a = input.try_eq(result)?;
            let b = src.try_eq(&result.try_gather(dim, index)?)?;
            let count = apply(&a.try_to(tangent.dtype())?, &b.try_to(tangent.dtype())?, "sum")?;
            let masked =
                |mask: &Tensor, x: &Tensor| ops::where_self::call(mask, x, &zeros_like(x)?);
            let sum = apply(&masked(&a, tangent)?, &masked(&b, src_t)?, "sum")?;
            Ok(Some(sum.try_div(&count)?))
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scatter_reduce_backward(
    grad: &Tensor,
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    reduce: &str,
    include: bool,
    result: &Tensor,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let gather = |x: &Tensor| ops::gather::call(x, dim, index, false);
    let add = |x: &Tensor, y: &Tensor| ops::scatter_add::call(x, dim, index, y);
    let ones = |x: &Tensor| ops::ones_like::call(x, None, None, None, None, None);
    let (own, other) = match reduce {
        "sum" => (grad.shallow_clone(), gather(grad)?),
        "mean" => {
            let initial = if include { ones(grad)? } else { zeros_like(grad)? };
            let count = add(&initial, &ones(src)?)?;
            let count = ops::masked_fill_scalar::call(&count, &count.try_eq_scalar(0)?, 1.into())?;
            (grad.try_div(&count)?, gather(grad)?.try_div(&gather(&count)?)?)
        }
        "amin" | "amax" => {
            let a = input.try_eq(result)?.try_to(input.dtype())?;
            let b = src.try_eq(&gather(result)?)?.try_to(input.dtype())?;
            let shared = grad.try_div(&add(&a, &b)?)?;
            (a.try_mul(&shared)?, b.try_mul(&gather(&shared)?)?)
        }
        "prod" => {
            let product = |a: &Tensor, b: &Tensor| {
                ops::scatter_reduce::call(a, dim, index, b, "prod", include)
            };
            let replace =
                |x: &Tensor, mask: &Tensor| ops::masked_fill_scalar::call(x, mask, 1.into());
            let safe = replace(input, &input.try_eq_scalar(0)?)?;
            let own = grad.try_mul(&product(&safe, src)?)?.try_div(&safe)?;
            let zero = src.try_eq_scalar(0)?;
            let counts = gather(&add(&zeros_like(input)?, &zero.try_to(input.dtype())?)?)?;
            let single = zero.try_logical_and(&counts.try_eq_scalar(1)?)?;
            let nonzero = product(input, &replace(src, &single)?)?;
            let at_zero = gather(&grad.try_mul(&nonzero)?)?;
            let normal = gather(&grad.try_mul(result)?)?.try_div(&replace(src, &zero)?)?;
            let mut other = ops::where_self::call(&single, &at_zero, &normal)?;
            if GradMode::is_enabled()
                && ops::item::call(&counts.try_gt_scalar(1)?.try_any()?)?.to::<bool>()?
            {
                use crate::function::{Node, NodeBase};
                use std::sync::Arc;
                struct ProductError(NodeBase);
                impl Node for ProductError {
                    fn base(&self) -> &NodeBase {
                        &self.0
                    }
                    fn name(&self) -> &'static str {
                        "Error"
                    }
                    fn apply(self: Arc<Self>, _: VariableList) -> Result<VariableList> {
                        Err(torch_error!(
                            Runtime,
                            "Double backward is unsupported for src when >1 zeros in src are scattered to the same position in self"
                        ))
                    }
                }
                other = other.try_detach()?;
                let node: Arc<dyn Node> = Arc::new(ProductError(NodeBase::new(Default::default())));
                crate::set_history([Some(&other)], &node)?;
            }
            (own, other)
        }
        _ => return Err(torch_error!(Runtime, "invalid reduction {reduce}")),
    };
    let own = if include { own } else { ops::scatter_value::call(&own, dim, index, 0.into())? };
    Ok((Some(own), Some(other)))
}

#[allow(clippy::too_many_arguments)]
pub fn index_reduce_backward(
    grad: &Tensor,
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    reduce: &str,
    include: bool,
    result: &Tensor,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let expanded =
        torch2rust_aten::native::tensor_advanced_indexing::expanded_indices(index, dim, src)?;
    scatter_reduce_backward(grad, input, dim, &expanded, src, reduce, include, result)
}

// Only elements outside the overwritten slice still depend on the base.
// See test_as_strided_scatter_derivative for the exact difference from PyTorch.
pub fn as_strided_scatter_backward(
    grad: &Tensor,
    input: &TensorGeometry,
    src: &TensorGeometry,
    size: &[i64],
    stride: &[i64],
    offset: Option<i64>,
) -> Result<Tensor> {
    let zeros = zeros(src.sizes(), grad.options())?;
    let base = ops::contiguous::call(grad, MemoryFormat::Contiguous)?;
    let start = offset
        .unwrap_or(input.storage_offset())
        .checked_sub(input.storage_offset())
        .ok_or_else(|| torch_error!(Runtime, "invalid storage offset"))?;
    ops::as_strided_scatter::call(&base, &zeros, size, stride, Some(start))
}
