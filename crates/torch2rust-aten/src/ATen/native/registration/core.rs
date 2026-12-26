// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { core
    ShapeFunctions {
    }
    CompositeImplicitAutogradKernels {
        item: scalar::item,
        requires_grad_: variable_method_stubs::requires_grad_,
        to: tensor_conversions::to,
        to_device: tensor_conversions::to_device,
        to_dtype: tensor_conversions::to_dtype,
        to_other: tensor_conversions::to_other,
    }
    CompositeExplicitAutogradKernels {
        _to_copy: tensor_conversions::_to_copy,
        detach: tensor_shape::detach,
        detach_: tensor_shape::detach_,
    }
    MetaKernels {
        _local_scalar_dense: |_| {
            Err(torch_error!(Runtime, "Tensor.item() cannot be called on meta tensors"))
        },
    }
}
