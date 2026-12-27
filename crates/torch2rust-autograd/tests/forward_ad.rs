// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_autograd::{GradOpts, forward_ad::*, try_grad, try_grad_opts};
use torch2rust_parity::{
    Case, Suite, Tolerance,
    tensors::{assert_close, tensor},
};

#[test]
fn forward_and_reverse() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    let suite = Suite::load("dual");
    let case = |op: &str| suite.cases.iter().find(|case| case.op == op).unwrap();
    a_view_of_a_tangent_has_the_elements_of_the_primal(case("reshape"));
    let case = case("exp");
    let x = tensor(&case.inputs["x"]).requires_grad_();
    let v = tensor(&case.inputs["v"]).requires_grad_();
    let level = try_dual_level().unwrap();
    assert!(try_dual_level().is_err());
    let dual = try_make_dual(&x, &v).unwrap();
    assert!(try_make_dual(&dual, &v).is_err());
    let y = dual.transpose(0, 1).exp();
    let (primal, tangent) = try_unpack_dual(&y).unwrap();
    let tangent = tangent.unwrap();
    let inputs = [x.shallow_clone(), v];
    let grads = try_grad_opts(
        &[tangent.sum()],
        &inputs,
        GradOpts { retain_graph: Some(true), ..Default::default() },
    )
    .unwrap();
    let reverse = try_grad(&[primal.sum()], &[x]).unwrap();
    let hvp = try_unpack_dual(&reverse[0]).unwrap().1.unwrap();
    let actual = [
        &primal,
        &tangent,
        grads[0].as_ref().unwrap(),
        grads[1].as_ref().unwrap(),
        &reverse[0],
        &hvp,
    ];
    assert_eq!(actual.len(), case.outputs.len());
    for (t, expected) in actual.into_iter().zip(&case.outputs) {
        assert_close(&case.name, t, expected, Tolerance::cpu("float64"));
    }
    drop(level);
    assert!(try_unpack_dual(&dual).unwrap().1.is_none());
}

fn a_view_of_a_tangent_has_the_elements_of_the_primal(case: &Case) {
    let _level = try_dual_level().unwrap();
    let dual = try_make_dual(&tensor(&case.inputs["x"]), &tensor(&case.inputs["v"])).unwrap();
    let sorted = dual.movedim_int(1, -1).sort().0;
    let (primal, tangent) = try_unpack_dual(&sorted.reshape([2, 1, 4, 3])).unwrap();
    let actual = [primal, tangent.unwrap()];
    assert_eq!(actual.len(), case.outputs.len());
    for (t, expected) in actual.iter().zip(&case.outputs) {
        assert_close(&case.name, t, expected, Tolerance::cpu("float64"));
    }
}
