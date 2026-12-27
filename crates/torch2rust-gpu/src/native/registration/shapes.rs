// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::native::pad_nd;

#[path = "../RangeFactories.rs"]
mod range_factories;
#[path = "../Indexing.rs"]
mod indexing_kernels;
#[path = "../Nonzero.rs"]
mod nonzero;
#[path = "../Shape.rs"]
mod shape;

kernel_family! { shapes
    GpuKernels {
        _masked_scale: |x, mask, scale| {
            use torch2rust_c10::ScalarType;
            torch2rust_c10::torch_check!(mask.dtype()==ScalarType::Byte, "mask should be torch.uint8 dtype");
            torch2rust_c10::torch_check_not_implemented!(x.dtype().is_floating_type(), "masked_scale requires a floating point input");
            let dtype = if x.dtype().is_reduced_floating_type() {ScalarType::Float} else {x.dtype()};
            x.try_to(dtype)?.try_mul(mask)?.try_mul_scalar(scale)?.try_to(x.dtype())
        },
        _chunk_cat: |xs, d, n| tensor_shape::chunk_cat(xs, d, n, None),
        _chunk_cat_out: |xs, d, n, out| tensor_shape::chunk_cat(xs, d, n, Some(out)),
        repeat_interleave: torch2rust_aten::native::repeat::repeat_interleave,
        tril_indices: aten::tensor_factories::triangle_indices::<false>,
        triu_indices: aten::tensor_factories::triangle_indices::<true>,
        logspace_out: aten::range_factories::logspace_out,
        range_out: |start, end, step, out| aten::range_factories::range_out(start, end, step, out, |iter| range_factories::arange_kernel(iter, start, step)),
        index_reduce_out: indexing::index_reduce_out,
        scatter_reduce_two_out: indexing::scatter_reduce_two,
        index_fill_: indexing::index_fill_,
        index_fill__int_tensor: indexing::index_fill_tensor_,
        index_copy_out: indexing::index_copy_out,
        split_with_sizes_copy_out: |x, sizes, dim, out| tensor_shape::copies_out(torch2rust_aten::ops::split_with_sizes::call(x, sizes, dim)?, out),
        masked_scatter_: indexing::masked_scatter_,
        masked_select: indexing::masked_select,
        masked_select_out: indexing::masked_select_out,
        take: indexing::take,
        take_out: indexing::take_out,
        put_: indexing::put_,
        nonzero_static: indexing::nonzero_static,
        nonzero_static_out: indexing::nonzero_static_out,
        reflection_pad1d_out: pad_nd::edge_out::<0>,
        reflection_pad1d_backward_grad_input: pad_nd::grad_impl::<1, 0>,
        reflection_pad3d_out: pad_nd::edge_out::<0>,
        reflection_pad3d_backward_grad_input: pad_nd::grad_impl::<3, 0>,
        replication_pad1d_out: pad_nd::edge_out::<1>,
        replication_pad1d_backward_grad_input: pad_nd::grad_impl::<1, 1>,
        replication_pad2d_out: pad_nd::edge_out::<1>,
        replication_pad3d_out: pad_nd::edge_out::<1>,
        reflection_pad2d: pad_nd::reflection_pad2d,
        reflection_pad2d_out: pad_nd::reflection_pad2d_out,
        reflection_pad2d_backward: pad_nd::backward::<2, 0>,
        reflection_pad2d_backward_grad_input: pad_nd::backward_out::<2, 0>,
        replication_pad2d_backward: pad_nd::backward::<2, 1>,
        replication_pad2d_backward_grad_input: pad_nd::backward_out::<2, 1>,
        replication_pad3d_backward: pad_nd::backward::<3, 1>,
        replication_pad3d_backward_grad_input: pad_nd::backward_out::<3, 1>,
        _reshape_alias: tensor_shape::_reshape_alias,
        arange_start_out: |start, end, step, out| {
            aten::range_factories::arange_start_out(start, end, step, out, |iter| {
                range_factories::arange_kernel(iter, start, step)
            })
        },
        as_strided: tensor_shape::as_strided,
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        eye_m_out: tensor_factories::eye_m_out,
        eye_out: tensor_factories::eye_out,
        fill_: fill::fill_,
        fill__scalar: |self_, value| {
            fill::fill__scalar(self_, value, |iter, value| {
                pointwise_kernels::fill_kernel(iter, value)
            })
        },
        flip: |self_, dims| {
            tensor_transformations::flip(self_, dims, |iter| {
                // The third operand only marks dimensions.
                iter.nest_mut().remove_operand(2);
                copy::copy_kernel(iter)
            })
        },
        index_select: indexing::index_select,
        linspace_out: |start, end, steps, out| {
            aten::range_factories::linspace_out(start, end, steps, out, |iter| {
                range_factories::linspace_kernel(iter, start, end, steps)
            })
        },
        resize_: resize::resize_,
        _copy_from_and_resize: copy::_copy_from_and_resize_mps,
        roll: tensor_transformations::roll,
        view: tensor_shape::view,
        view_as_real: aten::complex_helper::view_as_real,
        view_as_complex: aten::complex_helper::view_as_complex,
        zero_: fill::zero_,
        _index_put_impl_: |self_, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(
                self_,
                indices,
                values,
                accumulate,
                |iter, sizes, strides, accumulate| {
                    indexing_kernels::index_put_kernel(iter, sizes, strides, accumulate)
                },
            )
        },
        cat_out: |tensors, dim, _, _, _, _, _, out| shape::cat_kernel(tensors, dim, out),
        gather_out: |self_, dim, index, _, out| {
            indexing::gather_out(self_, dim, index, out, indexing_kernels::gather_kernel)
        },
        index_add_out: |self_, dim, index, source, alpha, out| {
            indexing::index_add_out(self_, dim, index, out, |out, dim, index| {
                indexing_kernels::index_add_kernel(out, dim, index, source, alpha)
            })
        },
        index_select_out: |self_, dim, index, out| {
            indexing::index_select_out(
                self_,
                dim,
                index,
                out,
                indexing_kernels::index_select_kernel,
            )
        },
        index_tensor_out: |iter, _, sizes, strides, _| {
            indexing_kernels::index_kernel(iter, sizes, strides)
        },
        scatter_add_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Ok(src), Update::Add)
            })
        },
        scatter_reduce_out: |self_, dim, index, src, reduce, out| {
            let update = reduction(reduce)?;
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Ok(src), update)
            })
        },
        scatter_src_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Ok(src), Update::Replace)
            })
        },
        scatter_value_out: |self_, dim, index, value, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Err(value), Update::Replace)
            })
        },
        scatter_value_reduce_out: |self_, dim, index, value, reduce, out| {
            let update = reduction(reduce)?;
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter_kernel(out, dim, index, Err(value), update)
            })
        },
        tril_out: |self_, k, out| shape::triangle_kernel(self_, k, out, false),
        triu_out: |self_, k, out| shape::triangle_kernel(self_, k, out, true),
        nonzero: indexing::nonzero,
        nonzero_out: nonzero::nonzero_out,
        unfold: tensor_shape::unfold,
        unfold_backward: aten::unfold_backward::unfold_backward,
    }
}
