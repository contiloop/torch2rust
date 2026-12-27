// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/TensorAdvancedIndexing.h (missing: kernels of unselected operators)
//   partial aten/src/ATen/native/TensorAdvancedIndexing.cpp (missing: operators outside selection.rs, deterministic paths, can_use_expanded_index_path, sparse gradients)

//! Operators that take the places of elements from a tensor.

use crate::expand_utils::{expand_outplace, is_expandable_to};
use crate::memory_overlap::{
    assert_no_internal_overlap, assert_no_overlap, assert_no_partial_overlap,
};
use crate::native::indexing_utils::{
    AdvancedIndex, ReductionType, can_dispatch_to_masked_fill, gather_shape_check, make_info,
    make_linear_info, scatter_gather_dtype_check, scatter_shape_check,
};
use crate::native::resize::resize_output;
use crate::native::unary_ops::empty_out;
use crate::tensor_utils::{check_cuda_device, check_same_device};
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    MemoryFormat, Result, Scalar, ScalarType, TensorOptions, maybe_wrap_dim, torch_check,
    torch_check_index,
};

pub fn gather_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    _sparse_grad: bool,
) -> Result<()> {
    check_cuda_device(self_, &[Some(index), outputs.maybe_get_output(0)])?;
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    let given = outputs.maybe_get_output(0).map(Tensor::shallow_clone);
    outputs.set_output_raw_strided(0, &index.sizes(), None, self_.options())?;
    if let Some(output) = given {
        assert_no_internal_overlap(&output.meta())?;
        assert_no_overlap(&output, self_)?;
        assert_no_partial_overlap(&output.meta(), &index.meta())?;
    }
    if index.numel() == 0 {
        return Ok(());
    }
    torch_check!(
        matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
        "gather(): Expected dtype int32/int64 for index"
    );
    gather_shape_check(self_, dim, index)
}

/// `gather.out` with the kernel of a backend, which gets the input, the dimension, the index and the
/// output. A tensor without dimensions counts as one with a single one. For an index outside the
/// input, the kernel returns a `Runtime` error.
pub fn gather_out(
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    if index.numel() == 0 {
        return Ok(());
    }
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    check_restrided(self_, dim, index)?;
    kernel(self_, dim, index, out)
}

/// The kernels for CUDA view the tensor in the shape of the index, with stride 0 along the indexed
/// dimension. So a tensor without elements fails already here, unless others share its memory.
fn check_restrided(tensor: &Tensor, dim: i64, index: &Tensor) -> Result<()> {
    if !tensor.device().is_cuda() || tensor.dim() == 0 || tensor.try_size(dim)? != 0 {
        return Ok(());
    }
    let mut strides = tensor.strides();
    strides[dim as usize] = 0;
    ops::as_strided::call(tensor, &index.sizes(), &strides, None).map(|_| ())
}

fn scatter_shape_with(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    src: Option<&Tensor>,
    reduce: Option<&str>,
) -> Result<()> {
    check_cuda_device(self_, &[Some(index), src, outputs.maybe_get_output(0)])?;
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    scatter_gather_dtype_check("scatter", self_, index, src)?;
    scatter_shape_check(self_, dim, index, src)?;
    if let Some(output) = outputs.maybe_get_output(0) {
        assert_no_internal_overlap(&output.meta())?;
        assert_no_overlap(output, index)?;
        if let Some(src) = src {
            assert_no_overlap(output, src)?;
        }
    }
    outputs.set_output_raw_strided(0, &self_.sizes(), None, self_.options())?;
    reduce.map(ReductionType::parse).transpose().map(|_| ())
}

/// The shape function of `scatter` with a tensor and of `scatter_add`.
pub fn scatter_src_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
) -> Result<()> {
    scatter_shape_with(outputs, self_, dim, index, Some(src), None)
}

pub fn scatter_value_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    _value: Scalar,
) -> Result<()> {
    scatter_shape_with(outputs, self_, dim, index, None, None)
}

pub fn scatter_reduce_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    reduce: &str,
) -> Result<()> {
    torch2rust_c10::torch_warn_once!(
        "The reduce argument of torch.scatter with Tensor src is deprecated and will be removed in a \
         future PyTorch release. Use torch.scatter_reduce instead for more reduction options."
    );
    scatter_shape_with(outputs, self_, dim, index, Some(src), Some(reduce))
}

pub fn scatter_value_reduce_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    _value: Scalar,
    reduce: &str,
) -> Result<()> {
    scatter_shape_with(outputs, self_, dim, index, None, Some(reduce))
}

/// Every form of `scatter` with the kernel of a backend. The output has the elements of the input
/// already, and the kernel, which gets the output, the dimension and the index, changes some. For an
/// index outside the output, it returns a `Runtime` error in the forms of `scatter`, and an `Index`
/// error in `index_add`.
pub fn scatter_out(
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, &Tensor) -> Result<()>,
) -> Result<()> {
    if !self_.is_same(out) {
        ops::copy_::call(out, self_, false)?;
    }
    if index.numel() == 0 {
        return Ok(());
    }
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    check_restrided(out, dim, index)?;
    kernel(out, dim, index)
}

/// Like [`scatter_out`], for `index_add`.
pub fn index_add_out(
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, &Tensor) -> Result<()>,
) -> Result<()> {
    // With one dimension, the original still finds that the index is out of range.
    if out.dim() > 1 && out.numel() == 0 {
        torch2rust_c10::torch_check_with!(
            Accelerator,
            !out.device().is_cuda() || index.numel() == 0 || out.try_size(dim)? != 0,
            "index_add(): index out of range for dimension {dim} with size 0"
        );
        return Ok(());
    }
    if !self_.is_same(out) {
        ops::copy_::call(out, self_, false)?;
    }
    if index.numel() == 0 {
        return Ok(());
    }
    kernel(out, maybe_wrap_dim(dim, self_.dim(), true)?, index)
}

/// The original works on slices with iterators, which check that they do not overlap.
fn check_first_slices(out: &Tensor, input: &Tensor, dim: i64) -> Result<()> {
    let out = ops::select::call(out, dim, 0)?.meta();
    let input = ops::select::call(input, dim, 0)?.meta();
    assert_no_internal_overlap(&out)?;
    assert_no_partial_overlap(&out, &input)
}

pub fn index_add_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
    _alpha: Scalar,
) -> Result<ops::index_add_out::Precomputed> {
    check_cuda_device(self_, &[Some(index), Some(source), outputs.maybe_get_output(0)])?;
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    torch_check_index!(
        index.dim() <= 1,
        "index_add_(): Index is supposed to be a vector, but got dim: {} with type: {} and size: \
         {:?}",
        index.dim(),
        index.dtype(),
        index.sizes()
    );
    torch_check!(
        matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
        "index_add_(): Expected dtype int32/int64 for index but got: {}",
        index.dtype()
    );
    torch_check!(
        self_.dtype() == source.dtype(),
        "index_add_(): self ({}) and source ({}) must have the same scalar type",
        self_.dtype(),
        source.dtype()
    );
    torch_check!(
        dim == 0 || dim < source.dim(),
        "index_add_(): Indexing dim {dim} is out of bounds of the source tensor with dim {}",
        source.dim()
    );
    let length = if source.dim() == 0 { 1 } else { source.try_size(dim)? };
    torch_check!(
        index.numel() == length,
        "index_add_(): Number of indices ({}) should be equal to source.size(dim): ({}), for dim: \
         {dim}",
        index.numel(),
        source.try_size(dim)?
    );
    let (mut sizes, mut source_sizes) = (self_.sizes(), source.sizes());
    if !sizes.is_empty() && !source_sizes.is_empty() {
        sizes.remove(dim as usize);
        source_sizes.remove(dim as usize);
    }
    torch_check!(
        sizes == source_sizes,
        "source tensor shape must match self tensor shape, excluding the specified dimension. Got \
         self.shape = {:?} source.shape = {:?}",
        self_.sizes(),
        source.sizes()
    );
    let given = outputs.maybe_get_output(0).map(Tensor::shallow_clone);
    outputs.set_output_raw_strided(0, &self_.sizes(), None, self_.options())?;
    if let Some(output) = given {
        assert_no_internal_overlap(&output.meta())?;
        assert_no_overlap(&output, index)?;
        assert_no_overlap(&output, source)?;
    }
    let out = outputs.get(0)?;
    if out.is_meta() && out.dim() > 0 {
        check_first_slices(out, source, dim)?;
    }
    Ok(ops::index_add_out::Precomputed { dim })
}

/// The iterator has the source and then the indices as inputs. The kernel adds, for every element,
/// `index * stride` of each index to the address of the source.
pub fn index_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    indices: &[Option<Tensor>],
) -> Result<(TensorIterator, ops::index_tensor_out::Precomputed)> {
    torch_check_index!(!indices.is_empty(), "at least one index must be provided");
    check_index_count(self_, indices)?;
    let device = self_.device();
    torch_check!(
        indices.iter().flatten().all(|index| index.is_cpu() || index.device() == device),
        "indices should be either on cpu or on the same device as the indexed tensor ({device})"
    );
    if let Some(output) = outputs.maybe_get_output(0) {
        torch_check!(
            self_.dtype() == output.dtype(),
            "index_out: self ({}) and result ({}) must have the same scalar type",
            self_.dtype(),
            output.dtype()
        );
        assert_no_internal_overlap(&output.meta())?;
        assert_no_overlap(output, self_)?;
        for index in indices.iter().flatten() {
            assert_no_overlap(output, index)?;
        }
    }
    let info = make_info(self_, indices)?;
    let mut config = TensorIteratorConfig::new()
        .check_mem_overlap(false)
        .check_all_same_dtype(false)
        .declare_static_dtype(self_.dtype())
        .declare_static_device(self_.device())
        .add_output(outputs.maybe_get_output(0))
        .add_const_input(&info.src);
    for index in &info.indices {
        config = config.add_const_input(index);
    }
    let iter = config.build_structured(outputs)?;
    let AdvancedIndex { indexed_sizes: sizes, indexed_strides: strides, .. } = info;
    Ok((iter, ops::index_tensor_out::Precomputed { sizes, strides }))
}

fn check_index_count(self_: &Tensor, indices: &[Option<Tensor>]) -> Result<()> {
    torch_check_index!(
        indices.len() as i64 <= self_.dim(),
        "too many indices for tensor of dimension {} (got {})",
        self_.dim(),
        indices.len()
    );
    Ok(())
}

pub fn index_put(
    self_: &Tensor,
    indices: &[Option<Tensor>],
    values: &Tensor,
    accumulate: bool,
) -> Result<Tensor> {
    let copy = ops::clone::call(self_, Some(MemoryFormat::Preserve))?;
    ops::index_put_::call(&copy, indices, values, accumulate)
}

pub fn index_put_(
    self_: &Tensor,
    indices: &[Option<Tensor>],
    values: &Tensor,
    accumulate: bool,
) -> Result<Tensor> {
    ops::_index_put_impl_::call(self_, indices, values, accumulate, false)
}

/// `_index_put_impl_` with the kernel of a backend, which gets the iterator, the lengths and the
/// strides in bytes of the indexed dimensions, and whether to add to the elements instead of
/// replacing them. The output of the iterator is the tensor, and its inputs are the values and then
/// the indices, which the kernel uses as in [`index_shape`].
pub fn _index_put_impl_(
    self_: &Tensor,
    indices: &[Option<Tensor>],
    values: &Tensor,
    accumulate: bool,
    kernel: impl FnOnce(&mut TensorIterator, &[i64], &[i64], bool) -> Result<()>,
) -> Result<Tensor> {
    check_index_count(self_, indices)?;
    // make_info converts indices to the destination device. CPU indices are allowed,
    // but a CUDA index from another device must fail before that conversion.
    for index in indices.iter().flatten().filter(|index| !index.is_cpu()) {
        check_cuda_device(self_, &[Some(index)])?;
    }
    if crate::memory_overlap::has_internal_overlap(&self_.meta())
        == crate::memory_overlap::MemOverlap::Yes
    {
        torch2rust_c10::torch_warn!(
            "Use of index_put_ on expanded tensors is deprecated. Please clone() the tensor before \
             performing this operation. This also applies to advanced indexing e.g. tensor[indices] = \
             tensor"
        );
    }
    if !accumulate && let Some(mask) = can_dispatch_to_masked_fill(self_, indices, values)? {
        return ops::masked_fill__scalar::call(self_, &mask, ops::item::call(values)?);
    }
    // A scalar can move between the host and a GPU, but not between two GPUs.
    if values.dim() != 0 || (!self_.is_cpu() && !values.is_cpu()) {
        check_cuda_device(self_, &[Some(values)])?;
    }
    let values = if values.device() != self_.device() && values.dim() == 0 {
        ops::to_device::call(values, self_.device(), values.dtype(), false, false, None)?
    } else {
        values.shallow_clone()
    };
    assert_no_overlap(self_, &values)?;
    for index in indices.iter().flatten() {
        assert_no_overlap(self_, index)?;
    }
    // For sums, the original for CUDA sorts the indices and adds up what belongs to one place. It
    // needs values of the right type only if there are some, and has another kind of error for
    // indices that do not fit together.
    let sorts = accumulate && self_.device().is_cuda();
    let info = if sorts { make_linear_info(self_, indices)? } else { make_info(self_, indices)? };
    torch_check!(
        is_expandable_to(&values.sizes(), &info.src.sizes()),
        "shape mismatch: value tensor of shape {:?} cannot be broadcast to indexing result of shape \
         {:?}",
        values.sizes(),
        info.src.sizes()
    );
    if sorts && info.has_no_values() {
        return Ok(self_.shallow_clone());
    }
    torch_check!(
        values.dtype() == self_.dtype(),
        "Index put requires the source and destination dtypes match, got {} for the destination and \
         {} for the source.",
        self_.dtype(),
        values.dtype()
    );
    let mut config = TensorIteratorConfig::new()
        .check_mem_overlap(false)
        .resize_outputs(false)
        .check_all_same_dtype(false)
        .add_output(&info.src)
        .add_const_input(&values);
    for index in &info.indices {
        config = config.add_const_input(index);
    }
    let run = |iter: &mut TensorIterator| {
        kernel(iter, &info.indexed_sizes, &info.indexed_strides, accumulate)
    };
    config.build()?.run(run)?;
    Ok(self_.shallow_clone())
}

/// `index_select.out` with the kernel of a backend, which gets the input, the dimension, the index
/// with one dimension, and the output. For an index outside the input, the kernel returns an `Index`
/// error.
pub fn index_select_out(
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    torch_check_index!(index.dim() <= 1, "index_select(): Index is supposed to be a vector");
    torch_check!(
        !(self_.dim() == 0 && index.numel() != 1),
        "index_select(): Index to scalar can have only 1 value, got {} value(s)",
        index.numel()
    );
    if self_.device().is_cuda() {
        torch2rust_c10::torch_check_not_implemented!(
            matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
            "index_select_out_cuda_impl not implemented for {}",
            index.dtype()
        );
    }
    torch_check!(
        matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
        "index_select(): Expected dtype int32 or int64 for index"
    );
    torch_check!(
        self_.dtype() == out.dtype(),
        "index_select(): self and result must have the same scalar type"
    );
    torch_check!(
        self_.device() == index.device() && self_.device() == out.device(),
        "index_select(): self, index and result must be on the same device"
    );
    let mut sizes = self_.sizes();
    if !sizes.is_empty() {
        sizes[dim as usize] = index.numel();
    }
    assert_no_internal_overlap(&out.meta())?;
    assert_no_overlap(out, self_)?;
    assert_no_overlap(out, index)?;
    resize_output(out, &sizes)?;
    torch_check!(
        self_.dim() <= 1 || index.numel() == 0 || self_.try_size(dim)? != 0,
        "index_select(): self indexing axis dim should be positive"
    );
    if out.numel() != 0 {
        if out.dim() > 1 {
            check_first_slices(out, self_, dim)?;
        }
        let index =
            if index.dim() == 0 { ops::view::call(index, &[1])? } else { index.shallow_clone() };
        // PyTorch's contiguous CPU fast path for dim 1 checks bounds with
        // TORCH_CHECK, while the general kernel uses TORCH_CHECK_INDEX.
        let fast = self_.is_cpu() && dim == 1 && out.is_contiguous(MemoryFormat::Contiguous);
        kernel(self_, dim, &index, out).map_err(|error| {
            if fast && error.kind() == torch2rust_c10::ErrorKind::Index {
                torch2rust_c10::torch_error!(Runtime, "INDICES element is out of DATA bounds")
            } else {
                error
            }
        })?;
    } else if self_.dim() > 1 && self_.is_cpu() && index.numel() != 0 {
        // There is nothing to copy, but a wrong index is still an error. A GPU would have to wait for it.
        let number = |x: Tensor| ops::item::call(&x)?.to::<i64>();
        let (first, last) = (number(ops::min::call(index)?)?, number(ops::max::call(index)?)?);
        let size = self_.try_size(dim)?;
        let wrong = if first < 0 { first } else { last };
        torch_check!(
            (0..size).contains(&wrong),
            "INDICES element is out of DATA bounds, id={wrong} axis_dim={size}"
        );
    }
    Ok(out.shallow_clone())
}

/// `index_select` for every backend.
pub fn index_select(self_: &Tensor, dim: i64, index: &Tensor) -> Result<Tensor> {
    ops::index_select_out::call(self_, dim, index, &empty_out(self_.options())?)
}

pub fn index_select_backward(
    grad: &Tensor,
    self_sizes: &[i64],
    dim: i64,
    index: &Tensor,
) -> Result<Tensor> {
    let zeros = ops::new_zeros::call(grad, self_sizes, None, None, None, None)?;
    ops::index_add_::call(&zeros, dim, index, grad, Scalar::Long(1))
}

pub fn gather_backward(
    grad: &Tensor,
    self_: &Tensor,
    dim: i64,
    index: &Tensor,
    sparse_grad: bool,
) -> Result<Tensor> {
    torch2rust_c10::torch_check_not_implemented!(
        !sparse_grad,
        "torch2rust has no sparse gradients"
    );
    let zeros = ops::new_zeros::call(grad, &self_.sizes(), None, None, None, None)?;
    ops::scatter_add_::call(&zeros, dim, index, grad)
}

/// `masked_fill_.Scalar` with the kernel of a backend, which gets the number. The input of the
/// iterator is the mask.
pub fn masked_fill__scalar(
    self_: &Tensor,
    mask: &Tensor,
    value: Scalar,
    kernel: impl FnOnce(&mut TensorIterator, Scalar) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(
        mask.dtype() == ScalarType::Bool,
        "masked_fill_ only supports boolean masks, but got mask with dtype {}",
        mask.dtype()
    );
    if crate::memory_overlap::has_internal_overlap(&self_.meta())
        == crate::memory_overlap::MemOverlap::Yes
    {
        torch2rust_c10::torch_warn!(
            "Use of masked_fill_ on expanded tensors is deprecated. Please clone() the tensor before \
             performing this operation. This also applies to advanced indexing e.g. tensor[mask] = \
             scalar"
        );
    }
    if !mask.is_same(self_) {
        assert_no_partial_overlap(&self_.meta(), &mask.meta())?;
    }
    TensorIteratorConfig::new()
        .check_mem_overlap(false)
        .check_all_same_dtype(false)
        .resize_outputs(false)
        .add_output(self_)
        .add_const_input(mask)
        .build()?
        .run(|iter| kernel(iter, value))?;
    Ok(self_.shallow_clone())
}

/// `masked_fill_.Tensor` for every backend.
pub fn masked_fill_(self_: &Tensor, mask: &Tensor, value: &Tensor) -> Result<Tensor> {
    torch_check!(
        value.dim() == 0,
        "masked_fill_ only supports a 0-dimensional value tensor, but got tensor with {} \
         dimension(s).",
        value.dim()
    );
    // Without memory the number does not matter.
    let value = if value.is_meta() { Scalar::Long(0) } else { ops::item::call(value)? };
    ops::masked_fill__scalar::call(self_, mask, value)
}

fn expanded_copy(self_: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let (_, expanded) = expand_outplace(mask, self_)?;
    ops::clone::call(&expanded, Some(MemoryFormat::Contiguous))
}

pub fn masked_fill_scalar(self_: &Tensor, mask: &Tensor, value: Scalar) -> Result<Tensor> {
    ops::masked_fill__scalar::call(&expanded_copy(self_, mask)?, mask, value)
}

pub fn masked_fill(self_: &Tensor, mask: &Tensor, value: &Tensor) -> Result<Tensor> {
    ops::masked_fill_::call(&expanded_copy(self_, mask)?, mask, value)
}

/// `nonzero.out` with the two halves of the kernel of a backend. The first counts the elements that
/// are not zero, and the second writes their places in row-major order, one row for each. A new
/// output has the places of one dimension next to each other, as in the original.
pub fn nonzero_out(
    self_: &Tensor,
    out: &Tensor,
    count: impl FnOnce(&Tensor) -> Result<i64>,
    write: impl FnOnce(&Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(
        out.dtype() == ScalarType::Long,
        "nonzero: Expected out tensor to have scalar type Long but got scalar type {}",
        out.dtype()
    );
    torch_check!(
        out.device() == self_.device(),
        "nonzero: Expected self and out to be on the same device"
    );
    assert_no_internal_overlap(&out.meta())?;
    assert_no_overlap(out, self_)?;
    let total = if self_.numel() == 0 { 0 } else { count(self_)? };
    let shape = [total, self_.dim()];
    if resize_output(out, &shape)? {
        // CUDA transposes a contiguous [rank, count] allocation. Empty
        // dimensions contribute one to its strides, including for unbind.
        let stride = if self_.device().is_cuda() { total.max(1) } else { total };
        ops::as_strided_::call(out, &shape, &[1, stride], None)?;
    }
    if out.numel() != 0 {
        write(self_, out)?;
    }
    Ok(out.shallow_clone())
}

/// `nonzero` for every backend.
pub fn nonzero(self_: &Tensor) -> Result<Tensor> {
    let options = TensorOptions { dtype_opt: Some(ScalarType::Long), ..self_.options() };
    ops::nonzero_out::call(self_, &empty_out(options)?)
}

pub fn nonzero_numpy(self_: &Tensor) -> Result<Vec<Tensor>> {
    let places = if self_.dim() == 0 {
        ops::nonzero::call(&ops::unsqueeze::call(self_, 0)?)?
    } else {
        ops::nonzero::call(self_)?
    };
    ops::unbind::call(&places, 1)
}

fn check_mask(input: &Tensor, mask: &Tensor) -> Result<()> {
    torch_check!(mask.dtype() == ScalarType::Bool, "masked_select: expected BoolTensor for mask");
    torch_check!(input.device() == mask.device(), "input and mask must be on the same device");
    Ok(())
}

pub fn masked_select(input: &Tensor, mask: &Tensor) -> Result<Tensor> {
    check_mask(input, mask)?;
    let (x, m) = expand_outplace(input, mask)?;
    let mask = ops::reshape::call(&m, &[-1])?;
    let places = ops::reshape::call(&ops::nonzero::call(&mask)?, &[-1])?;
    ops::index_select::call(&ops::reshape::call(&x, &[-1])?, 0, &places)
}

fn index_result(result: Tensor, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        out.dtype() == result.dtype() && out.device() == result.device(),
        "result and out must have the same dtype and device"
    );
    assert_no_internal_overlap(&out.meta())?;
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)
}

pub fn masked_select_out(input: &Tensor, mask: &Tensor, out: &Tensor) -> Result<Tensor> {
    assert_no_overlap(out, input)?;
    assert_no_overlap(out, mask)?;
    index_result(masked_select(input, mask)?, out)
}

pub fn masked_scatter_(input: &Tensor, mask: &Tensor, source: &Tensor) -> Result<Tensor> {
    check_mask(input, mask)?;
    torch_check!(
        input.dtype() == source.dtype() && input.device() == source.device(),
        "masked_scatter: expected self and source to have same dtypes and devices"
    );
    assert_no_internal_overlap(&input.meta())?;
    let mask = ops::expand::call(mask, &input.sizes(), false)?;
    if input.is_meta() {
        return Ok(input.shallow_clone());
    }
    let places = nonzero_numpy(&mask)?;
    let count = places[0].numel();
    torch_check!(source.numel() >= count, "Number of elements of source < number of ones in mask");
    let indices: Vec<_> = places.into_iter().map(Some).collect();
    let values = ops::narrow::call(&ops::reshape::call(source, &[-1])?, 0, 0, count)?;
    let target =
        if input.dim() == 0 { ops::view::call(input, &[1])? } else { input.shallow_clone() };
    ops::index_put_::call(&target, &indices, &values, false)?;
    Ok(input.shallow_clone())
}

pub fn masked_scatter(input: &Tensor, mask: &Tensor, source: &Tensor) -> Result<Tensor> {
    ops::masked_scatter_::call(&expanded_copy(input, mask)?, mask, source)
}

pub fn masked_select_backward(grad: &Tensor, input: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let (x, _) = expand_outplace(input, mask)?;
    let result = ops::zeros_like::call(&x, None, None, None, None, Some(MemoryFormat::Preserve))?;
    ops::masked_scatter_::call(&result, mask, grad)
}

pub fn masked_scatter_backward(grad: &Tensor, mask: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    let values = ops::masked_select::call(grad, mask)?;
    let count = sizes
        .iter()
        .try_fold(1i64, |a, &b| a.checked_mul(b))
        .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "size overflow"))?;
    let result = if count > values.numel() {
        ops::constant_pad_nd::call(&values, &[0, count - values.numel()], Scalar::Long(0))?
    } else {
        values
    };
    ops::view::call(&result, sizes)
}

fn check_flat_index(input: &Tensor, index: &Tensor, op: &str) -> Result<()> {
    torch2rust_c10::torch_check_not_implemented!(
        !input.device().is_mps(),
        "The operator 'aten::{op}' is not currently implemented for the MPS device"
    );
    torch_check!(
        index.dtype() == ScalarType::Long,
        "{op}(): Expected a long tensor for index, but got {}",
        index.dtype()
    );
    torch_check!(
        input.device() == index.device(),
        "{op}(): self and index must be on the same device"
    );
    torch_check_index!(
        input.numel() != 0 || index.numel() == 0,
        "{op}(): tried to access a tensor with no elements"
    );
    Ok(())
}

pub fn take(input: &Tensor, index: &Tensor) -> Result<Tensor> {
    check_flat_index(input, index, "take")?;
    ops::index::call(&ops::reshape::call(input, &[-1])?, &[Some(index.shallow_clone())])
}

pub fn take_out(input: &Tensor, index: &Tensor, out: &Tensor) -> Result<Tensor> {
    assert_no_overlap(out, input)?;
    assert_no_overlap(out, index)?;
    index_result(take(input, index)?, out)
}

pub fn put_(input: &Tensor, index: &Tensor, source: &Tensor, accumulate: bool) -> Result<Tensor> {
    check_flat_index(input, index, "put_")?;
    torch_check!(
        source.dtype() == input.dtype() && source.device() == input.device(),
        "put_(): self and source must have the same dtype and device"
    );
    torch_check!(
        source.numel() == index.numel(),
        "put_(): Expected source and index to have the same number of elements"
    );
    assert_no_internal_overlap(&input.meta())?;
    assert_no_overlap(input, index)?;
    assert_no_overlap(input, source)?;
    let flat = ops::reshape::call(input, &[-1])?;
    let values = ops::reshape::call(source, &index.sizes())?;
    ops::index_put_::call(&flat, &[Some(index.shallow_clone())], &values, accumulate)?;
    if !flat.try_storage()?.is_alias_of(&input.try_storage()?) {
        ops::copy_::call(input, &ops::reshape::call(&flat, &input.sizes())?, false)?;
    }
    Ok(input.shallow_clone())
}

pub fn put(input: &Tensor, index: &Tensor, source: &Tensor, accumulate: bool) -> Result<Tensor> {
    ops::put_::call(&ops::clone::call(input, None)?, index, source, accumulate)
}

pub fn nonzero_static(input: &Tensor, size: i64, fill_value: i64) -> Result<Tensor> {
    torch_check!(size >= 0, "nonzero_static: 'size' must be an non-negative integer");
    let out = ops::empty::call(
        &[size, input.dim()],
        Some(ScalarType::Long),
        None,
        Some(input.device()),
        None,
        None,
    )?;
    if input.device().is_cuda() {
        ops::as_strided_::call(&out, &[size, input.dim()], &[1, size.max(1)], None)?;
    }
    if out.numel() != 0 && !input.is_meta() {
        let indices = ops::nonzero::call(input)?;
        let n = size.min(indices.try_size(0)?);
        ops::copy_::call(
            &ops::narrow::call(&out, 0, 0, n)?,
            &ops::narrow::call(&indices, 0, 0, n)?,
            false,
        )?;
        if size > n {
            ops::fill__scalar::call(
                &ops::narrow::call(&out, 0, n, size - n)?,
                Scalar::Long(fill_value),
            )?;
        }
    }
    Ok(out)
}

pub fn nonzero_static_out(
    input: &Tensor,
    size: i64,
    fill_value: i64,
    out: &Tensor,
) -> Result<Tensor> {
    assert_no_overlap(out, input)?;
    let result = nonzero_static(input, size, fill_value)?;
    if input.device().is_cuda() && out.sizes() != result.sizes() {
        // Nonzero.cu discards the view from resize_({ndim, size}).t().
        // The caller sees the dimension-major buffer, including its padding.
        check_cuda_device(input, &[Some(out)])?;
        torch_check!(
            out.dtype() == ScalarType::Long,
            "nonzero_static: Expected out tensor to have scalar type Long but got {}",
            out.dtype()
        );
        assert_no_internal_overlap(&out.meta())?;
        let transposed = ops::t::call(&result)?;
        crate::native::resize::resize_(out, &transposed.sizes(), None)?;
        return ops::copy_::call(out, &transposed, false);
    }
    index_result(result, out)
}

pub fn index_copy_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
) -> Result<ops::index_copy_out::Precomputed> {
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    torch_check_index!(
        index.dim() <= 1,
        "index_copy_(): Index should have dimension 1 or 0 (got {})",
        index.dim()
    );
    torch_check_index!(
        source.dim() != 0 || index.numel() == 1,
        "index_copy_(): When source is scalar, index should have one element"
    );
    torch_check_index!(
        source.dim() == 0 || input.dim() == 0 || source.dim() == input.dim(),
        "index_copy_(): When source and destination are not scalars, their dimensionality must match"
    );
    torch_check!(
        index.dtype() == ScalarType::Long,
        "index_copy_(): Expected a long tensor for index, but got {}",
        index.dtype()
    );
    torch_check!(
        input.dtype() == source.dtype(),
        "index_copy_(): self and source expected to have the same dtype"
    );
    torch_check!(
        input.device() == index.device() && input.device() == source.device(),
        "index_copy_(): self, index and source expected to be in the same device"
    );
    let slice = |x: &Tensor| {
        let mut sizes = x.sizes();
        if !sizes.is_empty() {
            sizes.remove(dim as usize);
        }
        sizes
    };
    torch_check!(
        slice(input) == slice(source),
        "index_copy_(): Source/destination tensor must have same slice shapes."
    );
    torch_check_index!(
        source.dim() == 0 || source.try_size(dim)? == index.numel(),
        "index_copy_(): Number of indices should be equal to source.size(dim)"
    );
    if let Some(out) = outputs.maybe_get_output(0) {
        assert_no_internal_overlap(&out.meta())?;
        assert_no_overlap(out, index)?;
        assert_no_overlap(out, source)?;
    }
    outputs.set_output_raw_strided(0, &input.sizes(), None, input.options())?;
    Ok(ops::index_copy_out::Precomputed { dim })
}

fn update_slices(input: &Tensor, dim: i64, index: &Tensor, source: &Tensor) -> Result<()> {
    let target =
        if input.dim() == 0 { ops::view::call(input, &[1])? } else { input.shallow_clone() };
    let mut indices: Vec<Option<Tensor>> = (0..dim).map(|_| None).collect();
    indices.push(Some(ops::reshape::call(index, &[-1])?));
    ops::index_put_::call(&target, &indices, source, false)?;
    Ok(())
}

pub fn index_copy_out(
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
    out: &Tensor,
) -> Result<()> {
    // Unlike advanced indexing, index_copy rejects negative positions. Use an
    // out-of-range sentinel so the device checks the bounds without a host read.
    let bound = if input.dim() == 0 { 1 } else { input.try_size(dim)? };
    let negative = ops::lt_scalar::call(index, Scalar::Long(0))?;
    let checked = ops::masked_fill_scalar::call(index, &negative, Scalar::Long(bound))?;
    if !input.is_same(out) {
        ops::copy_::call(out, input, false)?;
    }
    update_slices(out, dim, &checked, source)
}

pub fn index_fill_(input: &Tensor, dim: i64, index: &Tensor, value: Scalar) -> Result<Tensor> {
    torch_check_index!(
        index.dtype() == ScalarType::Long,
        "index_fill_(): Expected dtype int64 for index."
    );
    assert_no_overlap(input, index)?;
    torch_check!(
        input.is_complex() || !value.is_complex(),
        "index_fill_(): Converting complex Scalar to non-complex type is not supported"
    );
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    torch_check!(index.dim() <= 1, "Index has to be a vector/scalar");
    let source =
        ops::scalar_tensor::call(value, Some(input.dtype()), None, Some(input.device()), None)?;
    update_slices(input, dim, index, &source)?;
    Ok(input.shallow_clone())
}

pub fn index_fill_tensor_(
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    value: &Tensor,
) -> Result<Tensor> {
    torch_check!(
        value.dim() == 0,
        "index_fill_ only supports a 0-dimensional value tensor, but got tensor with {} dimension(s).",
        value.dim()
    );
    let number = if value.is_meta() { Scalar::Long(0) } else { ops::item::call(value)? };
    index_fill_(input, dim, index, number)
}

pub fn scatter_reduce_two_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    reduce: &str,
    _include: bool,
) -> Result<()> {
    torch_check!(
        matches!(reduce, "sum" | "prod" | "mean" | "amax" | "amin"),
        "reduce argument must be either sum, prod, mean, amax or amin, got {reduce}"
    );
    scatter_shape_with(outputs, input, dim, index, Some(src), None)
}

pub fn index_reduce_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
    reduce: &str,
    _include: bool,
) -> Result<ops::index_reduce_out::Precomputed> {
    torch_check!(
        matches!(reduce, "prod" | "mean" | "amax" | "amin"),
        "reduce argument must be either prod, mean, amax or amin, got {reduce}"
    );
    // MPS also requires local indices and sources for index_reduce, even when empty.
    check_same_device(input.device(), index.device())?;
    check_same_device(input.device(), source.device())?;
    let shape = index_add_shape(outputs, input, dim, index, source, Scalar::Long(1))?;
    Ok(ops::index_reduce_out::Precomputed { dim: shape.dim })
}

pub fn expanded_indices(index: &Tensor, dim: i64, source: &Tensor) -> Result<Tensor> {
    let index = index.try_to(ScalarType::Long)?;
    if source.dim() == 0 {
        return ops::reshape::call(&index, &[]);
    }
    let dim = maybe_wrap_dim(dim, source.dim(), true)?;
    let mut shape = vec![1; source.dim() as usize];
    shape[dim as usize] = index.numel();
    ops::expand::call(&ops::reshape::call(&index, &shape)?, &source.sizes(), false)
}

pub fn index_reduce_out(
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    source: &Tensor,
    reduce: &str,
    include: bool,
    out: &Tensor,
) -> Result<()> {
    torch2rust_c10::torch_warn_once!(
        "index_reduce() is in beta and the API may change at any time."
    );
    torch2rust_c10::torch_check_not_implemented!(
        !input.is_complex() && input.dtype() != ScalarType::Bool,
        "index_reduce not implemented for {}",
        input.dtype()
    );
    let indices = expanded_indices(index, dim, source)?;
    scatter_reduce_two(input, dim, &indices, source, reduce, include, out)
}

// Every slice perpendicular to dim has at most one update for each destination.
// Process slices in index order, so repeated indices have one writer even on
// devices which cannot atomically multiply a whole element.
pub fn scatter_reduce_two(
    input: &Tensor,
    dim: i64,
    index: &Tensor,
    src: &Tensor,
    reduce: &str,
    include: bool,
    out: &Tensor,
) -> Result<()> {
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    let dtype = input.dtype();
    if !input.is_same(out) {
        ops::copy_::call(out, input, false)?;
    }
    if index.numel() == 0 {
        return Ok(());
    }
    torch2rust_c10::torch_check_not_implemented!(
        !(input.is_complex() && matches!(reduce, "amax" | "amin")),
        "scatter_reduce {reduce} not implemented for {dtype}"
    );
    if !include {
        let initial = match reduce {
            "prod" => Scalar::Long(1),
            "amax" | "amin" => {
                let high = reduce == "amin";
                if dtype == ScalarType::Bool {
                    Scalar::Bool(high)
                } else if let Some((a, b)) = dtype.integer_limits() {
                    if high { Scalar::from(b) } else { Scalar::Long(a) }
                } else {
                    Scalar::Double(if high { f64::INFINITY } else { f64::NEG_INFINITY })
                }
            }
            _ => Scalar::Long(0),
        };
        ops::scatter__value::call(out, dim, index, initial)?;
    }
    if matches!(reduce, "sum" | "mean") {
        ops::scatter_add_::call(out, dim, index, src)?;
        if reduce == "mean" {
            let count = if include {
                ops::ones_like::call(out, None, None, None, None, None)?
            } else {
                ops::zeros_like::call(out, None, None, None, None, None)?
            };
            let ones = ops::ones_like::call(src, None, None, None, None, None)?;
            ops::scatter_add_::call(&count, dim, index, &ones)?;
            ops::masked_fill__scalar::call(&count, &count.try_eq_scalar(0)?, 1.into())?;
            if dtype.is_floating_type() || dtype.is_complex_type() {
                ops::div_::call(out, &count)?;
            } else {
                ops::div__tensor_mode::call(out, &count, Some("floor"))?;
            }
        }
        return Ok(());
    }
    let vector =
        |t: &Tensor| if t.dim() == 0 { ops::view::call(t, &[1]) } else { Ok(t.shallow_clone()) };
    let (index, out, mut src) = (vector(index)?, vector(out)?, vector(src)?);
    for (i, n) in index.sizes().into_iter().enumerate() {
        if src.try_size(i as i64)? != n {
            src = ops::narrow::call(&src, i as i64, 0, n)?;
        }
    }
    for i in 0..index.try_size(dim)? {
        let positions = ops::narrow::call(&index, dim, i, 1)?;
        let part = ops::narrow::call(&src, dim, i, 1)?;
        let current = ops::gather::call(&out, dim, &positions, false)?;
        let next = match reduce {
            "prod" => ops::mul::call(&current, &part)?,
            "amax" => ops::maximum::call(&current, &part)?,
            "amin" => ops::minimum::call(&current, &part)?,
            _ => unreachable!(),
        };
        ops::scatter_::call(&out, dim, &positions, &next)?;
    }
    Ok(())
}

pub fn unsafe_index(input: &Tensor, indices: &[Option<Tensor>]) -> Result<Tensor> {
    for index in indices.iter().flatten() {
        torch_check!(
            matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
            "_unsafe_index found unexpected index type {}",
            index.dtype()
        );
    }
    ops::index::call(input, indices)
}

fn clamped_indices(input: &Tensor, indices: &[Option<Tensor>]) -> Result<Vec<Option<Tensor>>> {
    check_index_count(input, indices)?;
    indices
        .iter()
        .enumerate()
        .map(|(d, index)| {
            let Some(index) = index else { return Ok(None) };
            torch_check!(
                matches!(index.dtype(), ScalarType::Long | ScalarType::Int),
                "_unsafe_masked_index found unexpected index type {}",
                index.dtype()
            );
            let n = input.try_size(d as i64)?;
            Ok(Some(ops::clamp::call(index, Some((-n).into()), Some((n - 1).into()))?))
        })
        .collect()
}

pub fn unsafe_masked_index(
    input: &Tensor,
    mask: &Tensor,
    indices: &[Option<Tensor>],
    fill: Scalar,
) -> Result<Tensor> {
    let clamped = clamped_indices(input, indices)?;
    if input.numel() == 0 {
        let mut shape = input.sizes();
        for (n, i) in shape.iter_mut().zip(indices) {
            if i.is_some() && *n == 0 {
                *n = 1;
            }
        }
        let filled = ops::new_full::call(input, &shape, fill, None, None, None, None)?;
        return ops::_unsafe_index::call(&filled, &clamped);
    }
    let values = ops::_unsafe_index::call(input, &clamped)?;
    ops::masked_fill_scalar::call(&values, &mask.try_logical_not()?, fill)
}

pub fn unsafe_masked_index_put_accumulate(
    input: &Tensor,
    mask: &Tensor,
    indices: &[Option<Tensor>],
    values: &Tensor,
) -> Result<Tensor> {
    if input.numel() == 0 {
        return ops::clone::call(input, None);
    }
    let clamped = clamped_indices(input, indices)?;
    let selected = ops::masked_fill_scalar::call(values, &mask.try_logical_not()?, 0.into())?;
    ops::_unsafe_index_put::call(input, &clamped, &selected, true)
}

fn take_along_args(
    input: &Tensor,
    index: &Tensor,
    dim: Option<i64>,
) -> Result<(Tensor, i64, Tensor)> {
    torch_check!(input.device() == index.device(), "input and indices must be on the same device");
    let Some(dim) = dim else {
        return Ok((ops::view::call(input, &[-1])?, 0, ops::view::call(index, &[-1])?));
    };
    torch_check!(
        input.dim() == index.dim(),
        "torch.take_along_dim(): input and indices should have the same number of dimensions"
    );
    torch_check!(
        index.dtype() == ScalarType::Long,
        "torch.take_along_dim(): dtype of indices should be Long"
    );
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    let n = input.try_size(dim)?;
    let mut shape = input.sizes();
    shape[dim as usize] = index.try_size(dim)?;
    let mut shape = crate::expand_utils::infer_size(&shape, &index.sizes())?;
    let idx = ops::expand::call(index, &shape, false)?;
    shape[dim as usize] = n;
    let x = ops::expand::call(input, &shape, false)?;
    let quotient = ops::div_scalar_mode::call(&idx, n.into(), Some("floor"))?;
    let wrapped = idx.try_sub(&quotient.try_mul_scalar(n)?)?;
    Ok((x, dim, wrapped))
}

pub fn take_along_dim(input: &Tensor, index: &Tensor, dim: Option<i64>) -> Result<Tensor> {
    let (x, dim, idx) = take_along_args(input, index, dim)?;
    ops::gather::call(&x, dim, &idx, false)
}

pub fn take_along_dim_out(
    input: &Tensor,
    index: &Tensor,
    dim: Option<i64>,
    out: &Tensor,
) -> Result<Tensor> {
    let (x, dim, idx) = take_along_args(input, index, dim)?;
    ops::gather_out::call(&x, dim, &idx, false, out)
}
