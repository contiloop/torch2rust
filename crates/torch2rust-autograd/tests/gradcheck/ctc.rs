// SPDX-License-Identifier: BSD-3-Clause
use super::*;

// CTC differentiates normalized log probabilities. PyTorch does not define
// double backward, so check each first derivative through log_softmax.
pub(crate) fn checked() -> BTreeSet<&'static str> {
    register();
    let mut names = BTreeSet::new();
    let target = index(&[1, 2, 2, 1], &[2, 2]);
    let inputs = [(numbers(24, 0), vec![4, 2, 3])];
    for tensor in [false, true] {
        let f = |inputs: &[Tensor]| {
            let x = ops::log_softmax::call(&inputs[0], -1, None)?;
            if tensor {
                ops::ctc_loss::call(
                    &x,
                    &target,
                    &index(&[4, 3], &[2]),
                    &index(&[2, 2], &[2]),
                    0,
                    0,
                    false,
                )
            } else {
                ops::ctc_loss_intlist::call(&x, &target, &[4, 3], &[2, 2], 0, 0, false)
            }
        };
        gradcheck("ctc_loss", &f, &inputs);
        let y = f(&[leaf(&inputs[0].0, &inputs[0].1)]).unwrap();
        collect_nodes(&y, &mut names);
    }
    names
}

#[test]
fn first_derivatives() {
    checked();
}
