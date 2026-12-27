// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::native::histogram;
#[path = "../ReduceOps.rs"]
mod reduce_ops;
#[path = "../Sort.rs"]
mod sort_gpu;

kernel_family! { reductions
    GpuKernels {
        _masked_softmax: torch2rust_aten::native::soft_max::masked_softmax,
        _masked_softmax_backward: torch2rust_aten::native::soft_max::masked_softmax_backward,
        _weight_norm_interface: aten::weight_norm::interface,
        _weight_norm_interface_backward: aten::weight_norm::interface_backward,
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
        unique_consecutive: |x,inv,cnt,d| torch2rust_aten::native::unique::groups(x,d,true,inv,cnt),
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
        sort_values_stable: |x, stable, dim, descending, values, indices| {
            aten::sorting::sort_stable_out(x,stable,dim,descending,values,indices,sort_gpu::sort)
        },
        topk_values: |x,k,dim,largest,sorted,values,indices| {
            aten::sorting::topk_out(x,k,dim,largest,sorted,values,indices,|x,k,d,desc,_,v,i| sort_gpu::topk(x,k,d,desc,v,i))
        },
        cumsum_out: |a, dim, _, out| aten::reduce_ops::cum_op_out(a, dim, out, |x, d, y| reduce_ops::scan(x,d,y,false)),
        cumprod_out: |a, dim, _, out| aten::reduce_ops::cum_op_out(a, dim, out, |x, d, y| reduce_ops::scan(x,d,y,true)),
        prod: |a,dtype| aten::reduce_ops::prod(a,dtype,reduce_ops::prod_kernel),
        prod_int_out: |a,dim,keepdim,_,out| aten::reduce_ops::prod_out(a,dim,keepdim,out,reduce_ops::prod_kernel),
        all_all_out: |self_, out| {
            aten::reduce_ops::all_any_out(self_, None, false, out, true, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        all_dims_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, dim, keepdim, out, true, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        all_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, true, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        amax_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        amin_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_ops::extremum_kernel(iter, false)
            })
        },
        any_all_out: |self_, out| {
            aten::reduce_ops::all_any_out(self_, None, false, out, false, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        any_dims_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, dim, keepdim, out, false, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        any_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, false, |iter| {
                reduce_ops::extremum_kernel(iter, true)
            })
        },
        renorm_out: torch2rust_aten::native::normalization::renorm_out,
        linalg_vector_norm_out: |self_, order, dim, keepdim, _, out| {
            let magnitude;
            let self_ = if self_.is_complex() {
                magnitude = torch2rust_aten::ops::abs::call(self_)?;
                &magnitude
            } else { self_ };
            aten::linear_algebra::linalg_vector_norm_out(
                self_,
                order,
                dim,
                keepdim,
                out,
                |iter, order| reduce_ops::norm_kernel(iter, order),
            )
        },
        max: |self_| {
            aten::reduce_ops::max(self_, |x, out| reduce_ops::extremum_all_kernel(x, out, true))
        },
        max_unary_out: |self_, out| {
            aten::reduce_ops::max_unary_out(self_, out, |x, out| {
                reduce_ops::extremum_all_kernel(x, out, true)
            })
        },
        mean_out: |self_, dim, keepdim, _, out| reduce_ops::mean_out(self_, dim, keepdim, out),
        min: |self_| {
            aten::reduce_ops::min(self_, |x, out| reduce_ops::extremum_all_kernel(x, out, false))
        },
        min_unary_out: |self_, out| {
            aten::reduce_ops::min_unary_out(self_, out, |x, out| {
                reduce_ops::extremum_all_kernel(x, out, false)
            })
        },
        norm_dtype_out: |self_, p, dim, keepdim, dtype, out| {
            aten::reduce_ops::norm_out(self_, p, dim, keepdim, Some(dtype), out)
        },
        norm_out: |self_, p, dim, keepdim, out| {
            aten::reduce_ops::norm_out(self_, p, dim, keepdim, None, out)
        },
        std_correction: |self_, dim, correction, keepdim| {
            aten::reduce_ops::std_var("std", self_, dim, correction, keepdim, |iter, correction| {
                reduce_ops::variance_kernel(iter, correction, true)
            })
        },
        std_correction_out: |self_, dim, correction, keepdim, out| {
            aten::reduce_ops::std_var_out(
                "std",
                self_,
                dim,
                correction,
                keepdim,
                out,
                |iter, correction| reduce_ops::variance_kernel(iter, correction, true),
            )
        },
        sum_intlist_out: |self_, dim, keepdim, _, out| {
            aten::reduce_ops::sum_out(self_, dim, keepdim, out, |iter| reduce_ops::sum_kernel(iter))
        },
        var_correction: |self_, dim, correction, keepdim| {
            aten::reduce_ops::std_var("var", self_, dim, correction, keepdim, |iter, correction| {
                reduce_ops::variance_kernel(iter, correction, false)
            })
        },
        var_correction_out: |self_, dim, correction, keepdim, out| {
            aten::reduce_ops::std_var_out(
                "var",
                self_,
                dim,
                correction,
                keepdim,
                out,
                |iter, correction| reduce_ops::variance_kernel(iter, correction, false),
            )
        },
        argmax_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                tensor_compare_kernels::arg_kernel(iter, true)
            })
        },
        argmin_out: |self_, dim, keepdim, out| {
            aten::reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                tensor_compare_kernels::arg_kernel(iter, false)
            })
        },
        max_dim_max: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim, keepdim, values: &Tensor, indices: &Tensor| {
                tensor_compare_kernels::extremum_dim_kernel(x, dim, keepdim, values, indices, true)
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        min_dim_min: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim, keepdim, values: &Tensor, indices: &Tensor| {
                tensor_compare_kernels::extremum_dim_kernel(x, dim, keepdim, values, indices, false)
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        _log_softmax_backward_data_out: |grad, output, dim, _, out| {
            aten::soft_max::softmax_backward_out(
                grad,
                output,
                dim,
                out,
                normalization::log_softmax_backward_kernel,
            )
        },
        _log_softmax_out: |self_, dim, half_to_float, out| {
            aten::soft_max::softmax_out(
                self_,
                dim,
                half_to_float,
                out,
                normalization::log_softmax_kernel,
            )
        },
        _softmax_backward_data_out: |grad, output, dim, _, out| {
            aten::soft_max::softmax_backward_out(
                grad,
                output,
                dim,
                out,
                normalization::softmax_backward_kernel,
            )
        },
        _softmax_out: |self_, dim, half_to_float, out| {
            aten::soft_max::softmax_out(
                self_,
                dim,
                half_to_float,
                out,
                normalization::softmax_kernel,
            )
        },
    }
}
