// SPDX-License-Identifier: BSD-3-Clause

options! {
    AlphaDropoutOpts { p, training, inplace }
    DropoutOpts { p, training, inplace }
    RReLUOpts { lower, upper, training, inplace }
}

with_options! {
    dropout1d: try_dropout1d_opts;
    dropout2d: try_dropout2d_opts;
    dropout3d: try_dropout3d_opts;
    alpha_dropout: try_alpha_dropout_opts;
    feature_alpha_dropout: try_feature_alpha_dropout_opts;
    rrelu: try_rrelu_opts;

    dropout: try_dropout_opts;
}
fn random_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"dropout1d",
            || signature_with::<DropoutOpts>("dropout1d(Tensor input"),
            dropout1d,
            "Sets random channels to zero during training."
        ),
        binding!(
            Torch,
            c"dropout2d",
            || signature_with::<DropoutOpts>("dropout2d(Tensor input"),
            dropout2d,
            "Sets random channels to zero during training."
        ),
        binding!(
            Torch,
            c"dropout3d",
            || signature_with::<DropoutOpts>("dropout3d(Tensor input"),
            dropout3d,
            "Sets random channels to zero during training."
        ),
        binding!(
            Torch,
            c"alpha_dropout",
            || signature_with::<AlphaDropoutOpts>("alpha_dropout(Tensor input"),
            alpha_dropout,
            "Dropout that keeps the mean and the variance, for `selu`."
        ),
        binding!(
            Torch,
            c"feature_alpha_dropout",
            || signature_with::<AlphaDropoutOpts>("feature_alpha_dropout(Tensor input"),
            feature_alpha_dropout,
            "`alpha_dropout` for whole channels."
        ),
        binding!(
            Torch,
            c"rrelu",
            || signature_with::<RReLUOpts>("rrelu(Tensor input"),
            rrelu,
            "Leaky ReLU with random slopes during training."
        ),
        binding!(
            Torch,
            c"dropout",
            || signature_with::<DropoutOpts>("dropout(Tensor input"),
            dropout,
            "Sets elements to zero with the probability `p`, and divides the others by `1 - p`. Without \
             `training`, nothing changes."
        ),
    ]
}
