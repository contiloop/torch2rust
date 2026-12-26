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
