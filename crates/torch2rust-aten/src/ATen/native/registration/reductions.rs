// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { reductions
    ShapeFunctions {
        _log_softmax_backward_data_out: soft_max::log_softmax_backward_data_shape,
        _log_softmax_out: soft_max::softmax_shape,
        _softmax_backward_data_out: soft_max::softmax_backward_data_shape,
        _softmax_out: soft_max::softmax_shape,
        all_all_out: reduce_ops::all_any_all_shape,
        all_dims_out: reduce_ops::all_any_dims_shape,
        all_out: reduce_ops::all_any_dim_shape,
        amax_out: reduce_ops::amax_amin_shape,
        amin_out: reduce_ops::amax_amin_shape,
        any_all_out: reduce_ops::all_any_all_shape,
        any_dims_out: reduce_ops::all_any_dims_shape,
        any_out: reduce_ops::all_any_dim_shape,
        argmax_out: reduce_ops::argmax_argmin_shape,
        argmin_out: reduce_ops::argmax_argmin_shape,
        cumprod_out: reduce_ops::cum_op_shape,
        cumsum_out: reduce_ops::cum_op_shape,
        linalg_vector_norm_out: linear_algebra::linalg_vector_norm_shape,
        max_dim_max: tensor_compare::max_dim_shape,
        mean_out: reduce_ops::mean_shape,
        min_dim_min: tensor_compare::min_dim_shape,
        norm_dtype_out: reduce_ops::norm_dtype_shape,
        norm_out: reduce_ops::norm_shape,
        prod_int_out: reduce_ops::prod_shape,
        sort_values_stable: sorting::sort_stable_shape,
        sum_intlist_out: reduce_ops::sum_shape,
        topk_values: sorting::topk_shape,
    }
    CompositeImplicitAutogradKernels {
        special_logsumexp: crate::ops::logsumexp::call,
        special_logsumexp_out: crate::ops::logsumexp_out::call,
        nanmean: reduce_ops::nanmean,
        nanmean_out: reduce_ops::nanmean_out,
        argwhere: crate::ops::nonzero::call,
        is_nonzero: reduce_ops::is_nonzero,
        sum_to_size: reduce_ops::sum_to_size,
        frobenius_norm: linear_algebra::frobenius_norm,
        frobenius_norm_out: linear_algebra::frobenius_norm_out,
        argsort: |x, dim, descending| Ok(sorting::sort(x,dim,descending)?.1),
        argsort_stable: |x,stable,dim,descending| Ok(crate::ops::sort_stable::call(x,Some(stable),dim,descending)?.1),
        argsort_stable_out: sorting::argsort_out,
        msort: |x| Ok(sorting::sort(x,0,false)?.0),
        msort_out: sorting::msort_out,
        cumprod_backward: reduce_ops::cumprod_backward,
        log_softmax: soft_max::log_softmax,
        softmax: soft_max::softmax,
        std: reduce_ops::std,
        std_dim: reduce_ops::std_dim,
        std_out: reduce_ops::std_out,
        value_selecting_reduction_backward: reduce_ops::value_selecting_reduction_backward,
        var: reduce_ops::var,
        var_dim: reduce_ops::var_dim,
        var_out: reduce_ops::var_out,
    }
    CompositeExplicitAutogradKernels {
        dist: |x,y,p| crate::ops::norm::call(&x.try_sub(y)?,p),
        logsumexp: reduce_ops::logsumexp,
        logsumexp_out: reduce_ops::logsumexp_out,
        count_nonzero: |x,d| reduce_ops::count_nonzero(x,d.as_slice()),
        _is_all_true: |x| reduce_ops::is_true(x,true),
        _is_any_true: |x| reduce_ops::is_true(x,false),
        _safe_softmax: attention::_safe_softmax,
        all_dims: reduce_ops::all_dims,
        all_dims_out: reduce_ops::all_dims_out,
        any_dims: reduce_ops::any_dims,
        any_dims_out: reduce_ops::any_dims_out,
        log_softmax_int_out: soft_max::log_softmax_int_out,
        mean: reduce_ops::mean,
        mean_dtype_out: reduce_ops::mean_dtype_out,
        norm: reduce_ops::norm,
        norm_scalaropt_dtype: reduce_ops::norm_scalaropt_dtype,
        softmax_int_out: soft_max::softmax_int_out,
        sort: sorting::sort,
        sort_values: sorting::sort_values,
        sum: reduce_ops::sum,
    }
    MetaKernels {
        count_nonzero_dim_intlist: reduce_ops::count_nonzero,
        nansum: reduce_ops::nansum,
        nansum_out: reduce_ops::nansum_out,
        max: |self_| reduce_ops::max(self_, |_, _| Ok(())),
        max_unary_out: |self_, out| reduce_ops::max_unary_out(self_, out, |_, _| Ok(())),
        min: |self_| reduce_ops::min(self_, |_, _| Ok(())),
        min_unary_out: |self_, out| reduce_ops::min_unary_out(self_, out, |_, _| Ok(())),
        prod: |self_, dtype| reduce_ops::prod(self_, dtype, |_| Ok(())),
        std_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var("std", self_, dim, correction, keepdim, |_, _| Ok(()))
        },
        std_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out("std", self_, dim, correction, keepdim, out, |_, _| Ok(()))
        },
        var_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var("var", self_, dim, correction, keepdim, |_, _| Ok(()))
        },
        var_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out("var", self_, dim, correction, keepdim, out, |_, _| Ok(()))
        },
    }
}
