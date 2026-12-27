// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
sum mean var std max min amax amin argmax argmin prod cumsum any all norm native_norm linalg_vector_norm topk
special_softmax special_log_softmax _masked_softmax _masked_softmax_backward
sort softmax _softmax log_softmax _log_softmax cumsum_ cumprod_ argsort msort
is_nonzero sum_to_size _is_all_true _is_any_true frobenius_norm
dist logsumexp special_logsumexp count_nonzero nansum nanmean
cummax cummin _cummax_helper _cummin_helper cummaxmin_backward
std_mean var_mean aminmax _aminmax
kthvalue median nanmedian mode
trapezoid trapz cumulative_trapezoid norm_except_dim
_unique _unique2 unique_consecutive unique_dim unique_dim_consecutive
bucketize searchsorted
logcumsumexp _logcumsumexp
bincount cov corrcoef quantile nanquantile renorm renorm_
histc histogram histogramdd _histogramdd_bin_edges _histogramdd_from_bin_cts _histogramdd_from_bin_tensors
segment_reduce _segment_reduce_backward
";
pub const INTERNAL_OPERATORS: &str = "
_weight_norm _weight_norm_interface _weight_norm_interface_backward _weight_norm_differentiable_backward
cumprod _safe_softmax
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[
    "histogram",
    "_histogramdd_bin_edges",
    "_histogramdd_from_bin_cts",
    "_histogramdd_from_bin_tensors",
];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (83, 241, 57);
