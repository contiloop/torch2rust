// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const REDUCTIONS: &[Case] = cases! {
    "special softmax" [M], |x| ops::special_softmax::call(&x[0],-1,None);
    "special log softmax" [M], |x| ops::special_log_softmax::call(&x[0],0,None);
    "masked softmax" [M], |x| {
        let mask=index(&[0,1,0,0,0,1],M).ne_scalar(0);
        ops::_masked_softmax::call(&x[0],&mask,Some(-1),Some(2))
    };
    "renorm" [M], |x| ops::renorm::call(&x[0],scalar(2.0),0,scalar(0.2));
    "logcumsumexp" [M], |x| ops::logcumsumexp::call(&x[0],1);
    "median" [M], |x| ops::median::call(&x[0]);
    "nanmedian" [M], |x| ops::nanmedian::call(&x[0]);
    "median.dim" [M], |x| ops::median_dim::call(&x[0],1,false).map(|pair| pair.0);
    "nanmedian.dim" [M], |x| ops::nanmedian_dim::call(&x[0],1,false).map(|pair| pair.0);
    "kthvalue" [M], |x| ops::kthvalue::call(&x[0],1,1,false).map(|pair| pair.0);
    "mode" [M], |x| ops::mode::call(&x[0],1,false).map(|pair| pair.0);
    "aminmax" [M], |x| ops::aminmax::call(&x[0],Some(1),false).map(|pair| pair.0);
    "std_mean" [M], |x| ops::std_mean::call(&x[0],true).map(|pair| pair.0);
    "var_mean" [M], |x| ops::var_mean::call(&x[0],true).map(|pair| pair.0);
    "cummax" [M], |x| ops::cummax::call(&x[0],1).map(|pair| pair.0);
    "cummin" [M], |x| ops::cummin::call(&x[0],0).map(|pair| pair.0);
    "logsumexp" [M], |x| ops::logsumexp::call(&x[0], &[1], false);
    "nansum" [M], |x| ops::nansum::call(&x[0], Some(&[1]), false, None);
    "dist" [M, M], |x| ops::dist::call(&x[0], &x[1], scalar(2.0));
    "sum" [M], |x| x[0].try_sum();
    "sum over a dimension" [M], |x| ops::sum_dim_intlist::call(&x[0], Some(&[-1]), false, None);
    "mean" [M], |x| x[0].try_mean();
    "mean over a dimension" [M], |x| ops::mean_dim::call(&x[0], Some(&[0]), true, None);
    "var" [M], |x| x[0].try_var();
    "var over a dimension" [M], |x| {
        ops::var_correction::call(&x[0], Some(&[1]), Some(scalar(0.0)), false)
    };
    "std" [M], |x| ops::std_correction::call(&x[0], None, None, true);
    "max" [M], |x| x[0].try_max();
    "min" [M], |x| x[0].try_min();
    "max over a dimension" [M], |x| ops::max_dim::call(&x[0], 1, false).map(|x| x.0);
    "min over a dimension" [M], |x| ops::min_dim::call(&x[0], 0, true).map(|x| x.0);
    "amax" [M], |x| ops::amax::call(&x[0], &[1], false);
    "amin" [M], |x| ops::amin::call(&x[0], &[], false);
    "prod" [M], |x| ops::prod::call(&x[0], None);
    "prod with zeros" [M], |x| {
        let keep = x[0].try_gt_scalar(0.5)?.try_to(ScalarType::Double)?;
        ops::prod_dim_int::call(&x[0].try_mul(&keep)?, 1, false, None)
    };
    "prod over a dimension" [M], |x| ops::prod_dim_int::call(&x[0], 0, true, None);
    "cumsum" [M], |x| ops::cumsum::call(&x[0], 1, None);
    "cumprod" [M], |x| ops::cumprod::call(&x[0], 1, None);
    "norm" [M], |x| x[0].try_norm();
    "norm with p" [M], |x| {
        ops::norm_scalaropt_dim::call(&x[0], Some(scalar(3.0)), &[1], false)
    };
    "norm with a type" [M], |x| {
        ops::norm_scalaropt_dtype::call(&x[0], Some(scalar(2.0)), ScalarType::Double)
    };
    "norm with everything" [M], |x| {
        let p = Some(scalar(1.5));
        ops::norm_scalaropt_dim_dtype::call(&x[0], p, &[0], true, ScalarType::Double)
    };
    "largest norm" [M], |x| ops::norm_scalaropt_dim::call(
        &x[0], Some(scalar(f64::INFINITY)), &[1], false,
    );
    "linalg_vector_norm" [M], |x| {
        ops::linalg_vector_norm::call(&x[0], scalar(2.0), Some(&[1]), false, None)
    };
    "softmax" [M], |x| ops::softmax::call(&x[0], 1, None);
    "log_softmax" [M], |x| ops::log_softmax::call(&x[0], 0, None);
    "sort" [M], |x| ops::sort::call(&x[0], 1, true).map(|x| x.0);
    "sort_stable" [M], |x| ops::sort_stable::call(&x[0], Some(true), 1, false).map(|x| x.0);
    "topk" [M], |x| ops::topk::call(&x[0], 2, 1, true, true).map(|x| x.0);
    "_safe_softmax" [M], |x| ops::_safe_softmax::call(&x[0], 1, None);
};

tests! { reductions REDUCTIONS }

/// PyTorch has the gradient of this operator, but not the gradient of that.
#[test]
fn segments_have_a_first_derivative_only() {
    register();
    for reduce in ["sum", "mean", "max", "min", "prod"] {
        let f = |x: &[Tensor]| {
            let lengths = Tensor::from_slice(&[1i64, 2], [2]);
            ops::segment_reduce::call(&x[0], reduce, Some(&lengths), None, None, 0, false, None)
        };
        gradcheck(reduce, &f, &[(numbers(9, 1), vec![3, 3])]);
        let x = leaf(&numbers(9, 1), &[3, 3]);
        let opts = GradOpts { create_graph: true, ..GradOpts::default() };
        let grad =
            try_grad_opts(&[f(&[x.shallow_clone()]).unwrap().sum()], &[x.shallow_clone()], opts);
        let grad = grad.unwrap()[0].as_ref().unwrap().sum();
        let error = try_grad_opts(&[grad], &[x], GradOpts::default()).unwrap_err();
        assert!(error.message().contains("_segment_reduce_backward is not implemented"), "{error}");
    }
}

pub(super) const NOT_CHECKED: &[&str] = &[
    // `segments_have_a_first_derivative_only` checks it.
    "SegmentReduceBackward0",
    // PyTorch raises NotImplementedError for these derivatives (distinct_values).
    "UniqueBackward0",
    "Unique2Backward0",
    "UniqueDimBackward0",
    "UniqueConsecutiveBackward0",
    "UniqueDimConsecutiveBackward0",
];
