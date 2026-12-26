// SPDX-License-Identifier: BSD-3-Clause

options! {
    DropoutOpts { p, training, inplace }
}

with_options! {
    dropout: try_dropout_opts;
}
fn random_bindings() -> Vec<&'static Binding> {
    vec![binding!(
        Torch,
        c"dropout",
        || signature_with::<DropoutOpts>("dropout(Tensor input"),
        dropout,
        "Sets elements to zero with the probability `p`, and divides the others by `1 - p`. Without \
             `training`, nothing changes."
    )]
}
