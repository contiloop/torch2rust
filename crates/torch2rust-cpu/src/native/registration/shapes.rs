// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::native::pad_nd;

kernel_family! { shapes
    CpuKernels {
        repeat_interleave: torch2rust_aten::native::repeat::repeat_interleave,
        tril_indices: tensor_factories::triangle_indices::<false>,
        triu_indices: tensor_factories::triangle_indices::<true>,
        logspace_out: range_factories::logspace_out,
        range_out: |start, end, step, out| range_factories::range_out(start, end, step, out, |iter| arange_kernel(iter, start, step)),
        _stack: tensor_shape::stack,
        _stack_out: tensor_shape::stack_out,
        index_reduce_out: indexing::index_reduce_out,
        scatter_reduce_two_out: indexing::scatter_reduce_two,
        index_fill_: indexing::index_fill_,
        index_fill__int_tensor: indexing::index_fill_tensor_,
        index_copy_out: indexing::index_copy_out,
        narrow_copy: tensor_shape::narrow_copy,
        narrow_copy_out: tensor_shape::narrow_copy_out,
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
        index_tensor_out: |iter, _, sizes, strides, _| index_kernel(iter, sizes, strides),
        _index_put_impl_: |a, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(a, indices, values, accumulate, index_put_kernel)
        },
        index_select: indexing::index_select,
        index_select_out: |a, dim, index, out| {
            indexing::index_select_out(a, dim, index, out, slices::index_select_out_cpu_)
        },
        index_add_out: |a, dim, index, source, alpha, out| {
            indexing::index_add_out(a, dim, index, out, |out, dim, index| {
                slices::index_add_cpu_(out, dim, index, source, alpha)
            })
        },
        gather_out: |a, dim, index, _, out| {
            indexing::gather_out(a, dim, index, out, gather_cpu_kernel)
        },
        scatter_src_out: |a, dim, index, src, out| {
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_cpu_kernel(out, dim, index, src)
            })
        },
        scatter_value_out: |a, dim, index, value, out| {
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_fill_cpu_kernel(out, dim, index, value)
            })
        },
        scatter_reduce_out: |a, dim, index, src, reduce, out| {
            let reduction = ReductionType::parse(reduce)?;
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_reduce_cpu_kernel(out, dim, index, src, reduction)
            })
        },
        scatter_value_reduce_out: |a, dim, index, value, reduce, out| {
            let reduction = ReductionType::parse(reduce)?;
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_scalar_reduce_cpu_kernel(out, dim, index, value, reduction)
            })
        },
        scatter_add_out: |a, dim, index, src, out| {
            indexing::scatter_out(a, dim, index, out, |out, dim, index| {
                scatter_reduce_cpu_kernel(out, dim, index, src, ReductionType::Sum)
            })
        },
        nonzero: indexing::nonzero,
        nonzero_out: |a, out| {
            indexing::nonzero_out(a, out, slices::count_nonzero_impl, slices::nonzero_out_cpu)
        },
        tril_out: |a, diagonal, out| triu_tril_cpu(a, diagonal, out, false),
        triu_out: |a, diagonal, out| triu_tril_cpu(a, diagonal, out, true),
        flip: |a, dims| tensor_transformations::flip(a, dims, flip_kernel),
        roll: tensor_transformations::roll,
        cat_out: |tensors, dim, _, all_contiguous, all_same_dtype, _, format, out| {
            let is_simple = is_simple(all_contiguous, all_same_dtype, format);
            cat_out_cpu(tensors, dim, is_simple, out)
        },
        unfold_backward: unfold_backward::unfold_backward,

        // New tensors and numbers.
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        fill_: fill::fill_,
        fill__scalar: |a, value| fill::fill__scalar(a, value, fill_kernel),
        zero_: fill::zero_,
        eye_out: tensor_factories::eye_out,
        eye_m_out: tensor_factories::eye_m_out,
        arange_start_out: |start, end, step, out| {
            range_factories::arange_start_out(start, end, step, out, |iter| {
                arange_kernel(iter, start, step)
            })
        },
        linspace_out: |start, end, steps, out| {
            range_factories::linspace_out(start, end, steps, out, |iter| {
                linspace_kernel(iter, start, end, steps)
            })
        },
        // Views and other operators that touch no element.
        view_as_real: torch2rust_aten::native::complex_helper::view_as_real,
        view_as_complex: torch2rust_aten::native::complex_helper::view_as_complex,
        as_strided: tensor_shape::as_strided,
        view: tensor_shape::view,
        _reshape_alias: tensor_shape::_reshape_alias,
        unfold: tensor_shape::unfold,
        resize_: resize::resize_,
    }
}
