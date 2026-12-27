// SPDX-License-Identifier: BSD-3-Clause

//! The public crate registers the backend and exports the user-facing names.

use torch2rust::{ErrorKind, Tensor, linalg};
use torch2rust_parity::{
    Suite, Tolerance,
    tensors::{assert_close, tensor},
};

#[test]
fn public_solves_and_decompositions() {
    let mut compared = 0;
    for case in Suite::load("cpu_linalg").cases {
        let a = &tensor(&case.inputs["a"]);
        let b = || tensor(&case.inputs["b"]);
        let result = match case.op.as_str() {
            "solve" => linalg::try_solve(a, &b()),
            "inv" => linalg::try_inv(a),
            "cholesky" => linalg::try_cholesky(a),
            "eigvalsh" => linalg::try_eigvalsh(a),
            "svdvals" => linalg::try_svdvals(a),
            "qr" => {
                let (q, r) = linalg::qr(a);
                q.try_matmul(&r)
            }
            _ => continue,
        };
        compared += 1;
        if case.args["rounded_pivot"] == true {
            // A positive rounded MKL pivot cannot make the all-ones block invertible.
            assert_eq!(case.op, "cholesky");
            assert_eq!(result.unwrap_err().kind(), ErrorKind::LinAlg);
        } else if let Some(error) = case.error {
            assert_eq!(error, "_LinAlgError");
            assert_eq!(result.unwrap_err().kind(), ErrorKind::LinAlg);
        } else {
            let expected = &case.outputs[0];
            assert_close(&case.name, &result.unwrap(), expected, Tolerance::cpu(&expected.dtype));
        }
    }
    assert!(compared > 0);
}

#[test]
fn default_norms_agree_on_matrices() {
    let a = Tensor::from_slice(&[1., 2., 3., 4.], [2, 2]);
    assert_eq!(
        linalg::matrix_norm(&a).item().to_double(),
        linalg::vector_norm(&a).item().to_double()
    );
}
