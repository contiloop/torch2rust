// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/IndexingUtils.h (missing: transposeToFrontAndInvPerm, toListOfOptionalTensors)
//   merged  aten/src/ATen/native/TensorAdvancedIndexingUtils.h
//   merged  aten/src/ATen/native/ScatterGatherChecks.h
//   merged  aten/src/ATen/native/ReductionType.h

//! What the operators that take tensors of indices share.

use crate::expand_utils::expand_outplace_list;
use crate::{Tensor, ops};
use torch2rust_c10::{
    DimVector, ErrorKind, Result, ScalarType, torch_check, torch_check_index, torch_error,
};

/// `Some` for the dimensions that are indexed.
pub type Indices = Vec<Option<Tensor>>;

fn is_mask(index: &Tensor) -> bool {
    matches!(index.dtype(), ScalarType::Bool | ScalarType::Byte)
}

fn check_mask(self_: &Tensor, mask: &Tensor, first_dim: usize) -> Result<()> {
    let (sizes, mask_sizes) = (self_.sizes(), mask.sizes());
    for (j, length) in mask_sizes.iter().enumerate() {
        torch_check_index!(
            sizes.get(first_dim + j) == Some(length),
            "The shape of the mask {mask_sizes:?} at index {j} does not match the shape of the \
             indexed tensor {sizes:?} at index {}",
            first_dim + j
        );
    }
    Ok(())
}

pub fn check_index_tensor_types(indices: &[Option<Tensor>]) -> Result<()> {
    for index in indices.iter().flatten() {
        torch_check_index!(
            is_mask(index) || matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
            "tensors used as indices must be long, int, byte or bool tensors"
        );
    }
    Ok(())
}

/// Replaces every mask by the places at which it is true, one tensor for each of its dimensions
/// (`expandTensors`).
pub fn expand_masks(self_: &Tensor, indices: &[Option<Tensor>]) -> Result<Indices> {
    let mut result = Indices::new();
    for index in indices {
        let Some(mask) = index.as_ref().filter(|index| is_mask(index)) else {
            result.push(index.as_ref().map(Tensor::shallow_clone));
            continue;
        };
        if mask.dtype() == ScalarType::Byte {
            torch2rust_c10::torch_warn!(
                "indexing with dtype torch.uint8 is now deprecated, please use a dtype torch.bool \
                 instead."
            );
        }
        check_mask(self_, mask, result.len())?;
        let places = ops::nonzero::call(mask)?;
        for dim in 0..mask.dim() {
            result.push(Some(ops::select::call(&places, 1, dim)?));
        }
    }
    Ok(result)
}

/// Whether no dimension without an index lies between two with one.
fn has_contiguous_subspace(indices: &[Option<Tensor>]) -> bool {
    let first = indices.iter().position(Option::is_some);
    let last = indices.iter().rposition(Option::is_some);
    first.zip(last).is_none_or(|(first, last)| indices[first..=last].iter().all(Option::is_some))
}

/// Indexing as an elementwise operation (`AdvancedIndex`). The source has the shape of the result,
/// and stride 0 in the dimensions that come from the indices.
pub struct AdvancedIndex {
    pub src: Tensor,
    /// The indices, in shapes that broadcast to that of the result.
    pub indices: Vec<Tensor>,
    /// The length of each indexed dimension of the original tensor.
    pub indexed_sizes: DimVector,
    /// How far neighbours are apart there, in bytes.
    pub indexed_strides: DimVector,
    /// How many dimensions the result has in front of those of the indices.
    dims_before: usize,
}

/// Prepares indexing (`make_info`).
pub fn make_info(self_: &Tensor, indices: &[Option<Tensor>]) -> Result<AdvancedIndex> {
    check_index_tensor_types(indices)?;
    let expanded = expand_masks(self_, indices)?;
    let indices = expand_outplace_list(&expanded).map_err(|error| match error.kind() {
        ErrorKind::Runtime => {
            let shapes: Vec<DimVector> = expanded.iter().flatten().map(Tensor::sizes).collect();
            torch_error!(
                Index,
                "shape mismatch: indexing tensors could not be broadcast together with shapes \
                 {shapes:?}"
            )
        }
        _ => error,
    })?;
    make_info_of(self_, indices)
}

/// Like [`make_info`], with the errors of `makeLinearIndex`.
pub fn make_linear_info(self_: &Tensor, indices: &[Option<Tensor>]) -> Result<AdvancedIndex> {
    check_index_tensor_types(indices)?;
    let indices = expand_outplace_list(&expand_masks(self_, indices)?)?;
    make_info_of(self_, indices).map_err(|error| match error.kind() {
        // An assertion of a kernel finds that the indices are too large.
        ErrorKind::Index => torch_error!(Accelerator, "{}", error.message()),
        _ => error,
    })
}

fn make_info_of(self_: &Tensor, mut indices: Vec<Option<Tensor>>) -> Result<AdvancedIndex> {
    let rank = self_.dim() as usize;
    if indices.len() < rank {
        indices.resize_with(rank, || None);
    }
    let mut source = self_.shallow_clone();
    if !has_contiguous_subspace(&indices) {
        // The indexed dimensions go to the front, and so do those of the result.
        let (indexed, others): (Vec<usize>, Vec<usize>) =
            (0..rank).partition(|dim| indices[*dim].is_some());
        let order: DimVector = indexed.iter().chain(&others).map(|dim| *dim as i64).collect();
        source = ops::permute::call(self_, &order)?;
        indices.sort_by_key(Option::is_none);
    }
    for index in indices.iter_mut().flatten() {
        *index = ops::to_device::call(index, self_.device(), ScalarType::Long, false, false, None)?;
    }
    AdvancedIndex::new(&source, &indices)
}

impl AdvancedIndex {
    /// Whether there is no index, or nothing behind an index.
    pub fn has_no_values(&self) -> bool {
        self.src.sizes()[self.dims_before..].contains(&0)
    }

    fn new(source: &Tensor, indices: &[Option<Tensor>]) -> Result<AdvancedIndex> {
        let (sizes, strides) = (source.sizes(), source.strides());
        let itemsize = source.itemsize() as i64;
        let dims_before = indices.iter().position(Option::is_some).unwrap_or(0);
        let is_indexed = |dim: &usize| indices[*dim].is_some();
        let indexed: Vec<usize> = (0..sizes.len()).filter(is_indexed).collect();
        let dims_after = sizes.len() - dims_before - indexed.len();
        let replacement = indices.iter().flatten().next().map(Tensor::sizes).unwrap_or_default();
        let indexed_sizes: DimVector = indexed.iter().map(|dim| sizes[*dim]).collect();
        torch_check_index!(
            !indexed_sizes.contains(&0) || replacement.contains(&0),
            "index is out of bounds for dimension with size 0"
        );

        // Puts the dimensions of the indices where the indexed ones were.
        let after = dims_before + indexed.len();
        let join = |own: &[i64], new: &[i64]| -> DimVector {
            [&own[..dims_before], new, &own[after..]].concat().into()
        };
        let zeros = vec![0; replacement.len()];
        let src = ops::as_strided::call(
            source,
            &join(&sizes, &replacement),
            &join(&strides, &zeros),
            None,
        )?;
        let shape: DimVector =
            [&vec![1; dims_before][..], &replacement, &vec![1; dims_after]].concat().into();
        let reshaped = indices.iter().flatten().map(|index| ops::reshape::call(index, &shape));
        Ok(AdvancedIndex {
            src,
            indices: reshaped.collect::<Result<_>>()?,
            indexed_sizes,
            indexed_strides: indexed.iter().map(|dim| strides[*dim] * itemsize).collect(),
            dims_before,
        })
    }
}

/// The mask for `masked_fill_`, if `index_put_` with these arguments does the same.
pub fn can_dispatch_to_masked_fill(
    self_: &Tensor,
    indices: &[Option<Tensor>],
    value: &Tensor,
) -> Result<Option<Tensor>> {
    if value.numel() != 1 || !value.is_cpu() {
        return Ok(None);
    }
    let mut dims = 0;
    let mut mask: Option<Tensor> = None;
    for index in indices {
        let Some(index) = index else {
            // Those behind the mask need a dimension in it.
            dims += usize::from(mask.is_none());
            continue;
        };
        if !is_mask(index) || index.device() != self_.device() || mask.is_some() {
            return Ok(None);
        }
        check_mask(self_, index, dims)?;
        dims += index.dim() as usize;
        mask = Some(index.shallow_clone());
    }
    let Some(mut mask) = mask else { return Ok(None) };
    if mask.dtype() == ScalarType::Byte {
        mask = ops::to_dtype::call(&mask, ScalarType::Bool, false, false, None)?;
    }
    for _ in dims..self_.dim() as usize {
        mask = ops::unsqueeze::call(&mask, -1)?;
    }
    Ok(Some(mask))
}

/// How `scatter` combines values. Kernels get it instead of the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionType {
    Sum,
    Prod,
}

impl ReductionType {
    /// The names that `scatter` knows (`get_operator_enum`).
    pub fn parse(reduce: &str) -> Result<ReductionType> {
        match reduce {
            "add" => Ok(ReductionType::Sum),
            "multiply" => Ok(ReductionType::Prod),
            _ => Err(torch_error!(Runtime, "reduce argument must be either add or multiply.")),
        }
    }
}

pub fn scatter_gather_dtype_check(
    name: &str,
    self_: &Tensor,
    index: &Tensor,
    src: Option<&Tensor>,
) -> Result<()> {
    torch_check!(
        index.numel() == 0 || matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
        "{name}(): Expected dtype int32/int64 for index"
    );
    torch_check!(
        src.is_none_or(|src| src.dtype() == self_.dtype()),
        "{name}(): Expected self.dtype to be equal to src.dtype"
    );
    Ok(())
}

/// The sizes of a tensor, where one without dimensions counts as one with a single element.
fn nonempty_sizes(tensor: &Tensor) -> DimVector {
    let sizes = tensor.sizes();
    if sizes.is_empty() { DimVector::from_elem(1, 1) } else { sizes }
}

/// Fails unless the index fits into `other` in every dimension except `dim`.
fn index_fits(index: &[i64], other: &[i64], dim: i64) -> bool {
    let mut dims = index.iter().zip(other).enumerate();
    dims.all(|(d, (index_size, size))| d as i64 == dim || index_size <= size)
}

pub fn gather_shape_check(self_: &Tensor, dim: i64, index: &Tensor) -> Result<()> {
    let (sizes, index_sizes) = (nonempty_sizes(self_), nonempty_sizes(index));
    torch_check!(
        sizes.len() == index_sizes.len(),
        "Index tensor must have the same number of dimensions as input tensor"
    );
    torch_check!(
        index_fits(&index_sizes, &sizes, dim),
        "Size does not match: expected index {index_sizes:?} to be no larger than self {sizes:?} \
         apart from dimension {dim}"
    );
    Ok(())
}

pub fn scatter_shape_check(
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    src: Option<&Tensor>,
) -> Result<()> {
    if index.numel() == 0 {
        return Ok(());
    }
    let (sizes, index_sizes) = (nonempty_sizes(self_), nonempty_sizes(index));
    torch_check!(
        sizes.len() == index_sizes.len(),
        "Index tensor must have the same number of dimensions as self tensor"
    );
    let mut fits = index_fits(&index_sizes, &sizes, dim);
    if let Some(src) = src {
        // Asking for a dimension that the source does not have is an error of another kind, so the
        // number of dimensions is checked only after this, as in the original.
        for (dim, index_size) in index_sizes.iter().enumerate() {
            fits = fits && (src.dim() == 0 || *index_size <= src.try_size(dim as i64)?);
        }
        torch_check!(
            nonempty_sizes(src).len() == index_sizes.len(),
            "Index tensor must have the same number of dimensions as src tensor"
        );
    }
    torch_check!(
        fits,
        "Expected index {index_sizes:?} to be no larger than self {sizes:?} apart from dimension \
         {dim} and to be no larger size than src"
    );
    Ok(())
}
