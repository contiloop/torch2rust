// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::native::histogram;
kernel_family! { reductions
    CpuKernels {
        _masked_softmax: torch2rust_aten::native::soft_max::masked_softmax,
        _masked_softmax_backward: torch2rust_aten::native::soft_max::masked_softmax_backward,
        _weight_norm_interface: torch2rust_aten::native::weight_norm::interface,
        _weight_norm_interface_backward: torch2rust_aten::native::weight_norm::interface_backward,
        segment_reduce: torch2rust_aten::native::segment_reduce::segment_reduce,
        _segment_reduce_backward: torch2rust_aten::native::segment_reduce::backward,
        histc: histogram::histc,
        histc_out: histogram::histc_out,
        histogram: histogram::histogram,
        histogram_bin_ct: histogram::histogram_bin_ct,
        histogram_bins_tensor_out: |x,b,w,d,h,e| histogram::outputs(histogram::histogram(x,b,w,d)?,h,e),
        histogram_bin_ct_out: |x,b,r,w,d,h,e| histogram::outputs(histogram::histogram_bin_ct(x,b,r,w,d)?,h,e),
        _histogramdd_bin_edges: histogram::edges,
        _histogramdd_from_bin_cts: histogram::from_counts,
        _histogramdd_from_bin_tensors: histogram::from_edges,
        bincount: torch2rust_aten::native::summary_ops::bincount,
        _logcumsumexp: torch2rust_aten::native::reduce_ops::logcumsumexp,
        _logcumsumexp_out: torch2rust_aten::native::reduce_ops::logcumsumexp_out,
        bucketize: torch2rust_aten::native::bucketization::bucketize,
        bucketize_tensor_out: torch2rust_aten::native::bucketization::bucketize_out,
        bucketize_scalar: torch2rust_aten::native::bucketization::bucketize_scalar,
        searchsorted: torch2rust_aten::native::bucketization::searchsorted,
        searchsorted_tensor_out: torch2rust_aten::native::bucketization::searchsorted_out,
        searchsorted_scalar: torch2rust_aten::native::bucketization::scalar,
        searchsorted_scalar_out: torch2rust_aten::native::bucketization::scalar_out,
        _unique: torch2rust_aten::native::unique::unique,
        _unique2: |x,_,inv,cnt| torch2rust_aten::native::unique::groups(x,None,false,inv,cnt),
        unique_dim: |x,d,_,inv,cnt| torch2rust_aten::native::unique::groups(x,Some(d),false,inv,cnt),
        unique_consecutive: torch2rust_aten::native::unique::unique_consecutive_cpu,
        unique_dim_consecutive: |x,d,inv,cnt| torch2rust_aten::native::unique::groups(x,Some(d),true,inv,cnt),
        median: |x| torch2rust_aten::native::sorting::median_all(x,false),
        nanmedian: |x| torch2rust_aten::native::sorting::median_all(x,true),
        median_dim_values: |x,d,k,v,i| torch2rust_aten::native::sorting::select_out(x,d,k,torch2rust_aten::native::sorting::Statistic::Median(false),v,i),
        nanmedian_dim_values: |x,d,k,v,i| torch2rust_aten::native::sorting::select_out(x,d,k,torch2rust_aten::native::sorting::Statistic::Median(true),v,i),
        kthvalue_values: |x,n,d,k,v,i| torch2rust_aten::native::sorting::select_out(x,d,k,torch2rust_aten::native::sorting::Statistic::Kth(n),v,i),
        mode: |x,d,k| torch2rust_aten::native::sorting::select_stat(x,d,k,torch2rust_aten::native::sorting::Statistic::Mode),
        aminmax_out: torch2rust_aten::native::reduce_ops::aminmax_out,
        _aminmax: torch2rust_aten::native::reduce_ops::deprecated_aminmax,
        _aminmax_dim: torch2rust_aten::native::reduce_ops::deprecated_aminmax_dim,
        std_mean_correction: |x,d,c,k| torch2rust_aten::native::reduce_ops::paired_stats(x,d,c,k,true),
        var_mean_correction: |x,d,c,k| torch2rust_aten::native::reduce_ops::paired_stats(x,d,c,k,false),
        _cummax_helper: |x,v,i,d| torch2rust_aten::native::reduce_ops::cumextreme_helper(x,v,i,d,true),
        _cummin_helper: |x,v,i,d| torch2rust_aten::native::reduce_ops::cumextreme_helper(x,v,i,d,false),
        count_nonzero_dim_intlist: torch2rust_aten::native::reduce_ops::count_nonzero,
        nansum: torch2rust_aten::native::reduce_ops::nansum,
        nansum_out: torch2rust_aten::native::reduce_ops::nansum_out,
        _softmax_out: |a, dim, half_to_float, out| {
            soft_max::softmax_out(a, dim, half_to_float, out, softmax_kernel)
        },
        _log_softmax_out: |a, dim, half_to_float, out| {
            soft_max::softmax_out(a, dim, half_to_float, out, log_softmax_kernel)
        },
        _softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, softmax_backward_kernel)
        },
        _log_softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, log_softmax_backward_kernel)
        },

        // Reductions.
        sum_intlist_out: |a, dim, keepdim, _, out| {
            reduce_ops::sum_out(a, dim, keepdim, out, sum_kernel_impl)
        },
        mean_out: |a, dim, keepdim, _, out| {
            reduce_ops::mean_out_with(a, dim, keepdim, out, mean_kernel_impl)
        },
        prod: |a, dtype| reduce_ops::prod(a, dtype, prod_kernel_impl),
        prod_int_out: |a, dim, keepdim, _, out| {
            reduce_ops::prod_out(a, dim, keepdim, out, prod_kernel_impl)
        },
        all_all_out: |a, out| reduce_ops::all_any_out(a, None, false, out, true, and_kernel_impl),
        all_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, Some(&[dim]), keepdim, out, true, and_kernel_impl)
        },
        all_dims_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, dim, keepdim, out, true, and_kernel_impl)
        },
        any_all_out: |a, out| reduce_ops::all_any_out(a, None, false, out, false, or_kernel_impl),
        any_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, Some(&[dim]), keepdim, out, false, or_kernel_impl)
        },
        any_dims_out: |a, dim, keepdim, out| {
            reduce_ops::all_any_out(a, dim, keepdim, out, false, or_kernel_impl)
        },
        amax_out: |a, dim, keepdim, out| {
            reduce_ops::amax_amin_out(a, dim, keepdim, out, max_values_kernel_impl)
        },
        amin_out: |a, dim, keepdim, out| {
            reduce_ops::amax_amin_out(a, dim, keepdim, out, min_values_kernel_impl)
        },
        max: |a| reduce_ops::max(a, max_all_kernel_impl),
        max_unary_out: |a, out| reduce_ops::max_unary_out(a, out, max_all_kernel_impl),
        min: |a| reduce_ops::min(a, min_all_kernel_impl),
        min_unary_out: |a, out| reduce_ops::min_unary_out(a, out, min_all_kernel_impl),
        max_dim_max: |a, dim, keepdim, values, indices| {
            tensor_compare::minmax_out(a, dim, keepdim, values, indices, max_kernel_impl)
        },
        min_dim_min: |a, dim, keepdim, values, indices| {
            tensor_compare::minmax_out(a, dim, keepdim, values, indices, min_kernel_impl)
        },
        argmax_out: |a, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(a, dim, keepdim, out, argmax_kernel_impl)
        },
        argmin_out: |a, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(a, dim, keepdim, out, argmin_kernel_impl)
        },
        norm_out: |a, p, dim, keepdim, out| reduce_ops::norm_out(a, p, dim, keepdim, None, out),
        norm_dtype_out: |a, p, dim, keepdim, dtype, out| {
            reduce_ops::norm_out(a, p, dim, keepdim, Some(dtype), out)
        },
        renorm_out: torch2rust_aten::native::normalization::renorm_out,
        linalg_vector_norm_out: |a, order, dim, keepdim, _, out| {
            let kernel = norm_kernel_tensor_iterator_impl;
            linear_algebra::linalg_vector_norm_out(a, order, dim, keepdim, out, kernel)
        },
        std_correction: |a, dim, correction, keepdim| {
            reduce_ops::std_var("std", a, dim, correction, keepdim, std_kernel)
        },
        std_correction_out: |a, dim, correction, keepdim, out| {
            reduce_ops::std_var_out("std", a, dim, correction, keepdim, out, std_kernel)
        },
        var_correction: |a, dim, correction, keepdim| {
            reduce_ops::std_var("var", a, dim, correction, keepdim, var_kernel)
        },
        var_correction_out: |a, dim, correction, keepdim, out| {
            reduce_ops::std_var_out("var", a, dim, correction, keepdim, out, var_kernel)
        },
        cumsum_out: |a, dim, _, out| reduce_ops::cum_op_out(a, dim, out, cumsum_cpu_kernel),
        cumprod_out: |a, dim, _, out| reduce_ops::cum_op_out(a, dim, out, cumprod_cpu_kernel),
        sort_values_stable: |a, stable, dim, descending, values, indices| {
            let kernel = sort_kernel;
            sorting::sort_stable_out(a, stable, dim, descending, values, indices, kernel)
        },
        topk_values: |a, k, dim, largest, sorted, values, indices| {
            sorting::topk_out(a, k, dim, largest, sorted, values, indices, topk_kernel)
        },

    }
}
