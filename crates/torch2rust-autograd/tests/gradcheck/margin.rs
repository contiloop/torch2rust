// SPDX-License-Identifier: BSD-3-Clause
use super::*;

// PyTorch does not define second derivatives for either backward operator.
pub(crate) fn checked() -> BTreeSet<&'static str> {
    register();
    let mut names = BTreeSet::new();
    let data = [(numbers(6, 0), vec![2, 3])];
    for p in 0..=2i64 {
        let f = |inputs: &[Tensor]| {
            if p == 0 {
                ops::multilabel_margin_loss::call(
                    &inputs[0],
                    &index(&[0, -1, 2, 1, 1, -1], &[2, 3]),
                    0,
                )
            } else {
                let weights = Tensor::from_slice(&[0.4f64, 1.25, 0.6], [3]);
                ops::multi_margin_loss::call(
                    &inputs[0],
                    &index(&[0, 1], &[2]),
                    p.into(),
                    0.63.into(),
                    Some(&weights),
                    1,
                )
            }
        };
        gradcheck("margin loss", &f, &data);
        let output = f(&[leaf(&data[0].0, &data[0].1)]).unwrap();
        assert!(output.requires_grad());
        collect_nodes(&output, &mut names);
    }
    names
}

#[test]
fn first_derivatives() {
    checked();
}
