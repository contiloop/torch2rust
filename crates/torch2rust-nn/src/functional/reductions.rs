// SPDX-License-Identifier: BSD-3-Clause

/// Optional arguments of [`softmax`] and [`log_softmax`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SoftmaxOpts {
    /// Converts the input to this type first.
    pub dtype: Option<ScalarType>,
}

/// The dimension that old programs mean when they give none.
fn get_softmax_dim(dim: impl Into<Option<i64>>, input: &Tensor) -> i64 {
    dim.into().unwrap_or(if matches!(input.dim(), 0 | 1 | 3) { 0 } else { 1 })
}

functions! {
    /// `exp(x) / sum(exp(x))` along a dimension. `None` is the choice of an old rule, which PyTorch
    /// warns about: the first dimension for tensors with 0, 1 or 3 dimensions, and else the second.
    fn softmax, try_softmax, softmax_opts, try_softmax_opts(
        input: &Tensor, dim: impl Into<Option<i64>>; opts: SoftmaxOpts
    ) {
        ops::softmax::call(input, get_softmax_dim(dim, input), opts.dtype)
    }

    /// The logarithm of [`softmax`], which is more accurate than two calls.
    fn log_softmax, try_log_softmax, log_softmax_opts, try_log_softmax_opts(
        input: &Tensor, dim: impl Into<Option<i64>>; opts: SoftmaxOpts
    ) {
        ops::log_softmax::call(input, get_softmax_dim(dim, input), opts.dtype)
    }
}
