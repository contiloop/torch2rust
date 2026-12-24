// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/ExpandUtils.h (missing: symbolic sizes, expand_inplace and expand_outplace of three tensors, sum_to for symbolic sizes, expand_outplace of a list with None)
//   ported  aten/src/ATen/ExpandUtils.cpp

//! Broadcasting: tensors whose shapes differ only by dimensions of length one work together.

use crate::{Tensor, ops};
use smallvec::SmallVec;
use torch2rust_c10::{DimVector, Result, torch_check};

/// The shape that both shapes broadcast to.
pub fn infer_size(a: &[i64], b: &[i64]) -> Result<DimVector> {
    let ndim = a.len().max(b.len());
    let mut result = DimVector::from_elem(0, ndim);
    for i in 0..ndim {
        let length =
            |sizes: &[i64]| (i + sizes.len()).checked_sub(ndim).map_or(1, |dim| sizes[dim]);
        let (size_a, size_b) = (length(a), length(b));
        torch_check!(
            size_a == size_b || size_a == 1 || size_b == 1,
            "The size of tensor a ({size_a}) must match the size of tensor b ({size_b}) at \
             non-singleton dimension {i}"
        );
        result[i] = if size_a == 1 { size_b } else { size_a };
    }
    Ok(result)
}

/// The sizes and strides with which a tensor looks like one of the shape `sizes`, where `-1` keeps a
/// length (`inferExpandGeometry`).
pub fn infer_expand_geometry(
    tensor_sizes: &[i64],
    tensor_strides: &[i64],
    sizes: &[i64],
) -> Result<(DimVector, DimVector)> {
    let ndim = sizes.len();
    if tensor_sizes.is_empty() {
        return Ok((DimVector::from_slice(sizes), DimVector::from_elem(0, ndim)));
    }
    let mut result_sizes = DimVector::from_elem(0, ndim);
    let mut result_strides = DimVector::from_elem(0, ndim);
    for i in (0..ndim).rev() {
        let dim = (i + tensor_sizes.len()).checked_sub(ndim);
        let (mut size, mut stride) = match dim {
            Some(dim) => (tensor_sizes[dim], tensor_strides[dim]),
            None => (1, result_sizes[i + 1] * result_strides[i + 1]),
        };
        let mut target = sizes[i];
        if target == -1 {
            torch_check!(
                dim.is_some(),
                "The expanded size of the tensor ({target}) isn't allowed in a leading, \
                 non-existing dimension {i}"
            );
            target = size;
        }
        if size != target {
            torch_check!(
                size == 1,
                "The expanded size of the tensor ({target}) must match the existing size ({size}) \
                 at non-singleton dimension {i}.  Target sizes: {sizes:?}.  Tensor sizes: \
                 {tensor_sizes:?}"
            );
            size = target;
            stride = 0;
        }
        result_sizes[i] = size;
        result_strides[i] = stride;
    }
    Ok((result_sizes, result_strides))
}

/// Strides without gaps whose dimensions have the same order as those of the tensor. A new tensor
/// for `clone` and `empty_like` gets them.
pub fn infer_dense_strides(sizes: &[i64], strides: &[i64]) -> DimVector {
    let ndim = sizes.len();
    let mut perm: SmallVec<[usize; 6]> = (0..ndim).rev().collect();
    // Whether dimension `a` belongs outside `b`, if that is clear.
    let compare = |a: usize, b: usize| {
        if strides[a] == 0 || strides[b] == 0 {
            None
        } else if strides[a] != strides[b] {
            Some(strides[a] > strides[b])
        } else {
            (sizes[a] > sizes[b]).then_some(true)
        }
    };
    for i in 1..ndim {
        let mut current = i;
        for candidate in (0..i).rev() {
            match compare(perm[candidate], perm[current]) {
                Some(true) => {
                    perm.swap(candidate, current);
                    current = candidate;
                }
                Some(false) => break,
                None => {}
            }
        }
    }
    let mut result = DimVector::from_elem(0, ndim);
    let mut step = 1;
    for dim in perm {
        result[dim] = step;
        step *= sizes[dim].max(1);
    }
    result
}

/// Whether a tensor of the shape `shape` can be expanded to `desired`.
pub fn is_expandable_to(shape: &[i64], desired: &[i64]) -> bool {
    let mut pairs = shape.iter().rev().zip(desired.iter().rev());
    shape.len() <= desired.len() && pairs.all(|(size, target)| size == target || *size == 1)
}

pub fn are_expandable(a: &[i64], b: &[i64]) -> bool {
    a.iter().rev().zip(b.iter().rev()).all(|(a, b)| a == b || *a == 1 || *b == 1)
}

/// The tensor in the given shape; the same tensor if it has that already.
pub fn expand_size(tensor: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    if *tensor.sizes() == *sizes {
        return Ok(tensor.shallow_clone());
    }
    ops::expand::call(tensor, sizes, false)
}

/// Two tensors in the shape that both broadcast to.
pub fn expand_outplace(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    let sizes = infer_size(&a.sizes(), &b.sizes())?;
    Ok((expand_size(a, &sizes)?, expand_size(b, &sizes)?))
}

/// Brings the tensors of a list to the shape that all broadcast to. `None` stays.
pub fn expand_outplace_list(tensors: &[Option<Tensor>]) -> Result<Vec<Option<Tensor>>> {
    let mut sizes: Option<DimVector> = None;
    for tensor in tensors.iter().flatten() {
        sizes = Some(match sizes {
            None => tensor.sizes(),
            Some(sizes) => infer_size(&sizes, &tensor.sizes())?,
        });
    }
    let sizes = sizes.unwrap_or_default();
    let expand =
        |tensor: &Option<Tensor>| tensor.as_ref().map(|t| expand_size(t, &sizes)).transpose();
    tensors.iter().map(expand).collect()
}

/// Undoes broadcasting for a gradient: sums over the dimensions in which `shape` is shorter
/// (`sum_to`). The result has exactly the shape `shape`.
pub fn sum_to(tensor: &Tensor, shape: &[i64]) -> Result<Tensor> {
    let sizes = tensor.sizes();
    if shape.is_empty() {
        return if sizes.is_empty() {
            Ok(tensor.shallow_clone())
        } else {
            ops::sum::call(tensor, None)
        };
    }
    let leading = sizes.len() - shape.len();
    let is_reduced =
        |dim: &usize| *dim < leading || (shape[dim - leading] == 1 && sizes[*dim] != 1);
    let dims: DimVector = (0..sizes.len()).filter(is_reduced).map(|dim| dim as i64).collect();
    if dims.is_empty() {
        return Ok(tensor.shallow_clone());
    }
    // Usually only leading dimensions go, and then the sum needs no view that removes them.
    let keeps_dims = dims.len() > leading;
    let result = ops::sum_dim_intlist::call(tensor, Some(&dims), keeps_dims, None)?;
    if keeps_dims && leading > 0 { ops::view::call(&result, shape) } else { Ok(result) }
}
