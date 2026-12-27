// SPDX-License-Identifier: BSD-3-Clause

use super::*;
pub use crate::CTCLossOpts;

functions! {
    /// Connectionist temporal classification for time-major log probabilities.
    fn ctc_loss, try_ctc_loss, ctc_loss_opts, try_ctc_loss_opts(
        log_probs: &Tensor, targets: &Tensor, input_lengths: &Tensor, target_lengths: &Tensor;
        opts: CTCLossOpts
    ) {
        ops::ctc_loss::call(log_probs, targets, input_lengths, target_lengths,
            opts.blank, opts.reduction.into(), opts.zero_infinity)
    }
}
