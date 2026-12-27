// SPDX-License-Identifier: BSD-3-Clause

use super::*;

// derivatives.yaml explicitly rejects double backward. Check the two first
// derivatives numerically and visit the nodes that report that limitation.
pub(crate) fn checked() -> BTreeSet<&'static str> {
    register();
    let mut names = BTreeSet::new();
    let ids = index(&[1, 2, 1, 3], &[4]);
    let offsets = index(&[0, 2, 2, 4], &[4]);
    for mode in 0..3 {
        let f = |x: &[Tensor]| {
            ops::_embedding_bag::call(&x[0], &ids, &offsets, false, mode, false, x.get(1), true, -1)
                .map(|v| v.0)
        };
        let mut inputs = vec![(numbers(12, 0), vec![4, 3])];
        if mode == 0 {
            inputs.push((numbers(4, 1), vec![4]));
        }
        gradcheck("embedding_bag", &f, &inputs);
        let leaves = inputs.iter().map(|(v, s)| leaf(v, s)).collect::<Vec<_>>();
        let y = f(&leaves).unwrap();
        collect_nodes(&y, &mut names);
    }
    // derivatives.yaml declares this in-place update non-differentiable.
    let table = leaf(&numbers(12, 0), &[4, 3]).try_mul_scalar(1.).unwrap();
    let updated = ops::embedding_renorm_::call(&table, &ids, 1.5, 2.).unwrap();
    collect_nodes(&updated, &mut names);
    let error = updated.try_sum().unwrap().try_backward().unwrap_err();
    assert!(error.to_string().contains("embedding_renorm"));
    let grad = leaf(&numbers(9, 1), &[3, 3]);
    let map = index(&[0, 0, 2, 2], &[4]);
    let sizes = index(&[2, 0, 2], &[3]);
    let a = ops::_embedding_bag_backward::call(
        &grad, &ids, &offsets, &map, &sizes, &sizes, 4, false, 1, false, None, -1,
    )
    .unwrap();
    let b = ops::_embedding_bag_dense_backward::call(
        &grad, &ids, &map, &sizes, &sizes, 4, false, 1, None, -1,
    )
    .unwrap();
    for t in [a, b] {
        collect_nodes(&t, &mut names);
        let error = ops::sum::call(&t, None).unwrap().try_backward().unwrap_err();
        assert!(error.to_string().contains("not implemented"));
    }
    names
}

#[test]
fn dense_bags() {
    checked();
}
