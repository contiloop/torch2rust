// SPDX-License-Identifier: BSD-3-Clause

// Dropout.

/// Optional arguments of [`dropout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropoutOpts {
    /// The probability with which an element becomes zero.
    pub p: f64,
    /// Without it, nothing changes.
    pub training: bool,
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

impl Default for DropoutOpts {
    fn default() -> DropoutOpts {
        DropoutOpts { p: 0.5, training: true, inplace: false }
    }
}

functions! {
    /// Sets elements to zero with the probability `p`, and divides the others by `1 - p`.
    fn dropout, try_dropout, dropout_opts, try_dropout_opts(input: &Tensor; opts: DropoutOpts) {
        let DropoutOpts { p, training, inplace } = opts;
        torch_check_value!(
            (0.0..=1.0).contains(&p),
            "dropout probability has to be between 0 and 1, but got {p}"
        );
        if inplace {
            ops::dropout_::call(input, p, training)
        } else {
            ops::dropout::call(input, p, training)
        }
    }
}

/// Unlike channel dropout, functional alpha dropout defaults to evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlphaDropoutOpts {
    pub p: f64,
    pub training: bool,
    pub inplace: bool,
}

impl Default for AlphaDropoutOpts {
    fn default() -> Self {
        Self { p: DropoutOpts::default().p, training: false, inplace: false }
    }
}

fn channel_dropout(input: &Tensor, opts: DropoutOpts, spatial: i64) -> Result<Tensor> {
    let DropoutOpts { p, training, inplace } = opts;
    torch_check_value!(
        (0.0..=1.0).contains(&p),
        "dropout probability has to be between 0 and 1, but got {p}"
    );
    let rank = input.dim();
    if rank != spatial + 1 && rank != spatial + 2 {
        torch_check!(
            spatial != 1,
            "dropout1d: Expected 2D or 3D input, but received a {rank}D input."
        );
        let low = spatial + 1;
        let high = spatial + 2;
        torch2rust_c10::torch_warn!(
            "dropout{spatial}d: Received a {rank}-D input to dropout{spatial}d, which is deprecated and will result in an error in a future release. To retain the behavior and silence this warning, please use dropout instead. Note that dropout{spatial}d exists to provide channel-wise dropout on inputs with {spatial} spatial dimensions, a channel dimension, and an optional batch dimension (i.e. {low}D or {high}D inputs)."
        );
    }
    if spatial == 2 && rank == 3 {
        torch2rust_c10::torch_warn!(
            "dropout2d: Received a 3D input to dropout2d and assuming that channel-wise 1D dropout behavior is desired - input is interpreted as shape (N, C, L), where C is the channel dim. This behavior will change in a future release to interpret the input as one without a batch dimension, i.e. shape (C, H, W). To maintain the 1D channel-wise dropout behavior, please switch to using dropout1d instead."
        );
    }
    let apply = if inplace { ops::feature_dropout_::call } else { ops::feature_dropout::call };
    if spatial == 2 || rank == spatial + 2 {
        return apply(input, p, training);
    }
    if inplace {
        let x = ops::unsqueeze_::call(input, 0)?;
        ops::squeeze__dim::call(&apply(&x, p, training)?, 0)
    } else {
        let x = ops::unsqueeze::call(input, 0)?;
        ops::squeeze_dim::call(&apply(&x, p, training)?, 0)
    }
}

functions! {
    fn dropout1d, try_dropout1d, dropout1d_opts, try_dropout1d_opts(input:&Tensor; opts:DropoutOpts) {
        channel_dropout(input,opts,1)
    }
    fn dropout2d, try_dropout2d, dropout2d_opts, try_dropout2d_opts(input:&Tensor; opts:DropoutOpts) {
        channel_dropout(input,opts,2)
    }
    fn dropout3d, try_dropout3d, dropout3d_opts, try_dropout3d_opts(input:&Tensor; opts:DropoutOpts) {
        channel_dropout(input,opts,3)
    }
    fn alpha_dropout, try_alpha_dropout, alpha_dropout_opts, try_alpha_dropout_opts(input:&Tensor; opts:AlphaDropoutOpts) {
        let AlphaDropoutOpts {p,training,inplace}=opts;
        torch_check_value!((0.0..=1.0).contains(&p), "dropout probability has to be between 0 and 1, but got {p}");
        if inplace { ops::alpha_dropout_::call(input,p,training) } else { ops::alpha_dropout::call(input,p,training) }
    }
    fn feature_alpha_dropout, try_feature_alpha_dropout, feature_alpha_dropout_opts, try_feature_alpha_dropout_opts(input:&Tensor; opts:AlphaDropoutOpts) {
        let AlphaDropoutOpts {p,training,inplace}=opts;
        torch_check_value!((0.0..=1.0).contains(&p), "dropout probability has to be between 0 and 1, but got {p}");
        if inplace { ops::feature_alpha_dropout_::call(input,p,training) } else { ops::feature_alpha_dropout::call(input,p,training) }
    }
}

/// Optional arguments of [`rrelu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RReLUOpts {
    pub lower: f64,
    pub upper: f64,
    pub training: bool,
    pub inplace: bool,
}

impl Default for RReLUOpts {
    fn default() -> Self {
        Self { lower: 1.0 / 8.0, upper: 1.0 / 3.0, training: false, inplace: false }
    }
}

functions! {
    /// Randomized leaky ReLU.
    fn rrelu, try_rrelu, rrelu_opts, try_rrelu_opts(input: &Tensor; opts: RReLUOpts) {
        let RReLUOpts { lower, upper, training, inplace } = opts;
        if inplace {
            ops::rrelu_::call(input, lower.into(), upper.into(), training, None)
        } else {
            ops::rrelu::call(input, lower.into(), upper.into(), training, None)
        }
    }
}
