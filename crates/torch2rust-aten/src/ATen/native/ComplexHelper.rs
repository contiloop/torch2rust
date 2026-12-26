// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/ComplexHelper.h

//! Reinterpret paired real components without moving them.

use crate::{Tensor, native::tensor_shape::new_view};
use torch2rust_c10::{DimVector, Result, ScalarType, torch_check, torch_error};

pub fn view_as_real(x: &Tensor) -> Result<Tensor> {
    let m = x.meta();
    torch_check!(
        !m.is_conj(),
        "view_as_real doesn't work on unresolved conjugated tensors. Use resolve_conj() first."
    );
    torch_check!(m.dtype().is_complex_type(), "view_as_real is only supported for complex tensors");
    let twice = |n: i64| {
        n.checked_mul(2)
            .ok_or_else(|| torch_error!(Runtime, "view_as_real stride or offset overflow"))
    };
    let mut sizes = DimVector::from_slice(m.sizes());
    sizes.push(2);
    let mut strides = m.strides().iter().copied().map(twice).collect::<Result<DimVector>>()?;
    strides.push(1);
    new_view(x, &m, m.dtype().to_real_value_type(), &sizes, &strides, twice(m.storage_offset())?)
}

pub fn view_as_complex(x: &Tensor) -> Result<Tensor> {
    let m = x.meta();
    torch_check!(
        matches!(m.dtype(), ScalarType::Half | ScalarType::Float | ScalarType::Double),
        "view_as_complex is only supported for half, float and double tensors"
    );
    let Some((&last, sizes)) = m.sizes().split_last() else {
        return Err(torch_error!(Runtime, "Input tensor must have one or more dimensions"));
    };
    torch_check!(last == 2, "Tensor must have a last dimension of size 2");
    torch_check!(m.strides().last() == Some(&1), "Tensor must have a last dimension with stride 1");
    let mut strides = DimVector::new();
    for (&size, &stride) in sizes.iter().zip(m.strides()) {
        torch_check!(
            size == 1 || stride % 2 == 0,
            "Tensor must have a stride divisible by 2 for all but last dimension"
        );
        strides.push(stride / 2);
    }
    torch_check!(m.storage_offset() % 2 == 0, "Tensor must have a storage_offset divisible by 2");
    let dtype = m.dtype().to_complex_type()?;
    crate::empty_tensor::check_dtype(dtype, m.device())?;
    new_view(x, &m, dtype, sizes, &strides, m.storage_offset() / 2)
}
