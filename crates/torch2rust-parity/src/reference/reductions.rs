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
        _log_softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, |grad, output, dim, out| {
                along_pairs(grad, output, dim, out, |grad, output| {
                    let sum: f64 = grad.iter().sum();
                    grad.iter().zip(output).map(|(grad, y)| grad - y.exp() * sum).collect()
                })
            })
        },
        _softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, |grad, output, dim, out| {
                along_pairs(grad, output, dim, out, |grad, output| {
                    let sum: f64 = grad.iter().zip(output).map(|(grad, y)| grad * y).sum();
                    grad.iter().zip(output).map(|(grad, y)| (grad - sum) * y).collect()
                })
            })
        },
        all_dims_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, dim, keepdim, out, true, |iter| {
                reduce(iter, true.into(), |a, b| (truth(a) && truth(b)).into())
            })
        },
        amax_out: |self_, dim, keepdim, out| {
            reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| best(x, |a, b| a > b).1)
            })
        },
        amin_out: |self_, dim, keepdim, out| {
            reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| best(x, |a, b| a < b).1)
            })
        },
        any_dims_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, dim, keepdim, out, false, |iter| {
                reduce(iter, false.into(), |a, b| (truth(a) || truth(b)).into())
            })
        },
        argmax_out: |self_, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| Scalar::Long(best(x, |a, b| a > b).0 as i64))
            })
        },
        argmin_out: |self_, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| Scalar::Long(best(x, |a, b| a < b).0 as i64))
            })
        },
        renorm_out: torch2rust_aten::native::normalization::renorm_out,
        linalg_vector_norm_out: |self_, order, dim, keepdim, _, out| {
            linear_algebra::linalg_vector_norm_out(self_, order, dim, keepdim, out, vector_norm)
        },
        max_dim_max: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim: i64, _: bool, values: &Tensor, indices: &Tensor| {
                select_along(x, dim, values, indices, |line| vec![best(line, |a, b| a > b).0])
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        min_dim_min: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim: i64, _: bool, values: &Tensor, indices: &Tensor| {
                select_along(x, dim, values, indices, |line| vec![best(line, |a, b| a < b).0])
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        norm_dtype_out: |self_, p, dim, keepdim, dtype, out| {
            reduce_ops::norm_out(self_, p, dim, keepdim, Some(dtype), out)
        },
        norm_out: |self_, p, dim, keepdim, out| {
            reduce_ops::norm_out(self_, p, dim, keepdim, None, out)
        },
        prod_int_out: |self_, dim, keepdim, _, out| {
            reduce_ops::prod_out(self_, dim, keepdim, out, |iter| {
                reduce(iter, Scalar::Long(1), mul)
            })
        },
        sort_values_stable: |self_, stable, dim, descending, values, indices| {
            let kernel = |x: &Tensor,
                          dim: i64,
                          descending: bool,
                          _: bool,
                          values: &Tensor,
                          indices: &Tensor| {
                select_along(x, dim, values, indices, |line| sorted_places(line, descending))
            };
            sorting::sort_stable_out(self_, stable, dim, descending, values, indices, kernel)
        },
        topk_values: |self_, k, dim, largest, sorted, values, indices| {
            let kernel = |x: &Tensor,
                          k: i64,
                          dim: i64,
                          largest: bool,
                          _: bool,
                          values: &Tensor,
                          indices: &Tensor| {
                select_along(x, dim, values, indices, |line| {
                    let mut places = sorted_places(line, largest);
                    places.truncate(k as usize);
                    places
                })
            };
            sorting::topk_out(self_, k, dim, largest, sorted, values, indices, kernel)
        },
        _log_softmax_out: |self_, dim, half_to_float, out| {
            soft_max::softmax_out(self_, dim, half_to_float, out, |x, dim, out| {
                along(x, dim, out, log_softmax)
            })
        },
        _softmax_out: |self_, dim, half_to_float, out| {
            soft_max::softmax_out(self_, dim, half_to_float, out, |x, dim, out| {
                along(x, dim, out, |line| log_softmax(line).into_iter().map(f64::exp).collect())
            })
        },
        all_all_out: |self_, out| {
            reduce_ops::all_any_out(self_, None, false, out, true, |iter| {
                reduce(iter, true.into(), |a, b| (truth(a) && truth(b)).into())
            })
        },
        all_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, true, |iter| {
                reduce(iter, true.into(), |a, b| (truth(a) && truth(b)).into())
            })
        },
        any_all_out: |self_, out| {
            reduce_ops::all_any_out(self_, None, false, out, false, |iter| {
                reduce(iter, false.into(), |a, b| (truth(a) || truth(b)).into())
            })
        },
        any_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, false, |iter| {
                reduce(iter, false.into(), |a, b| (truth(a) || truth(b)).into())
            })
        },
        cumprod_out: |self_, dim, _, out| {
            reduce_ops::cum_op_out(self_, dim, out, |x, dim, out| {
                along(x, dim, out, running(|a, b| a * b))
            })
        },
        cumsum_out: |self_, dim, _, out| {
            reduce_ops::cum_op_out(self_, dim, out, |x, dim, out| {
                along(x, dim, out, running(|a, b| a + b))
            })
        },
        max: |self_| reduce_ops::max(self_, |x, out| select_all(x, out, |a, b| a >= b)),
        max_unary_out: |self_, out| {
            reduce_ops::max_unary_out(self_, out, |x, out| select_all(x, out, |a, b| a >= b))
        },
        mean_out: |self_, dim, keepdim, _, out| reduce_ops::mean_out(self_, dim, keepdim, out),
        min: |self_| reduce_ops::min(self_, |x, out| select_all(x, out, |a, b| a <= b)),
        min_unary_out: |self_, out| {
            reduce_ops::min_unary_out(self_, out, |x, out| select_all(x, out, |a, b| a <= b))
        },
        prod: |self_, dtype| {
            reduce_ops::prod(self_, dtype, |iter| reduce(iter, Scalar::Long(1), mul))
        },
        std_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var("std", self_, dim, correction, keepdim, |iter, correction| {
                variance(iter, correction, true)
            })
        },
        std_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out("std", self_, dim, correction, keepdim, out, |iter, correction| {
                variance(iter, correction, true)
            })
        },
        sum_intlist_out: |self_, dim, keepdim, _, out| {
            reduce_ops::sum_out(self_, dim, keepdim, out, |iter| reduce(iter, Scalar::Long(0), add))
        },
        var_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var("var", self_, dim, correction, keepdim, |iter, correction| {
                variance(iter, correction, false)
            })
        },
        var_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out("var", self_, dim, correction, keepdim, out, |iter, correction| {
                variance(iter, correction, false)
            })
        },
    }
}
