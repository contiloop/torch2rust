// SPDX-License-Identifier: BSD-3-Clause

use torch2rust::{LobpcgOpts, try_lobpcg_opts};
use torch2rust_parity::{
    Suite, Tolerance,
    tensors::{assert_close, assert_error, tensor},
};

#[test]
fn dense_eigenpairs_residuals_and_gradients() {
    let mut compared = 0;
    for case in Suite::load("lobpcg").cases {
        let a = tensor(&case.inputs["a"]).requires_grad_();
        let x = case.inputs.get("x").map(tensor);
        let result = try_lobpcg_opts(
            &a,
            LobpcgOpts {
                x: x.as_ref(),
                k: Some(2),
                largest: case.args["largest"].as_bool(),
                tol: Some(1e-11),
                ..Default::default()
            },
        );
        if let Some(error) = case.error {
            assert_error(&case.name, result, &error);
            continue;
        }
        let (d, u) = result.unwrap();
        let residual = a.matmul(&u).sub(&u.mul(&d.unsqueeze(-2)));
        d.sum().add(&u.select(-2, 0).square().sum()).backward();
        let results =
            [d, u.matmul(&u.transpose(-2, -1)), residual.square().sum(), a.grad().unwrap()];
        assert_eq!(results.len(), case.outputs.len());
        for (actual, expected) in results.iter().zip(&case.outputs) {
            assert_close(&case.name, actual, expected, Tolerance::cpu(&expected.dtype));
        }
        compared += 1;
    }
    assert!(compared > 0);
}
