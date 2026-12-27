// SPDX-License-Identifier: BSD-3-Clause

//! Run the public CPU operators on the inputs from PyTorch 2.12.1.

use torch2rust_aten::{Tensor, functions as f, ops};
use torch2rust_c10::{ErrorKind, Result};
use torch2rust_parity::{
    Case, Suite, Tolerance,
    tensors::{assert_close, tensor},
};

fn run(case: &Case) -> Result<Tensor> {
    let a = &tensor(&case.inputs["a"]);
    let b = || tensor(&case.inputs["b"]);
    match case.op.as_str() {
        "rank_one" => Ok(f::try_linalg_eig(a)?.0.try_abs()?.try_sort()?.0),
        "eig" => Ok(f::try_linalg_eig(a)?.0),
        "eigvals" => f::try_linalg_eigvals(a),
        "eigvalsh" => f::try_linalg_eigvalsh(a),
        "svdvals" => f::try_linalg_svdvals(a),
        "cholesky" => f::try_linalg_cholesky(a),
        "inv" => f::try_linalg_inv(a),
        "solve" => f::try_linalg_solve(a, &b()),
        "cholesky_ex" => Ok(f::try_linalg_cholesky_ex(a)?.1),
        "inv_ex" => Ok(f::try_linalg_inv_ex(a)?.1),
        "solve_ex" => Ok(f::try_linalg_solve_ex(a, &b())?.1),
        "qr" => {
            let (q, r) = f::try_linalg_qr(a)?;
            q.try_matmul(&r)
        }
        "svd" => {
            let (u, s, vh) = f::try_linalg_svd(a)?;
            u.try_mul(&s.try_unsqueeze(-2)?)?.try_matmul(&vh)
        }
        "eigh" => {
            let (w, v) = f::try_linalg_eigh(a)?;
            v.try_mul(&w.try_unsqueeze(-2)?)?.try_matmul(&v.try_adjoint()?)
        }
        "lu" => {
            let (p, l, u) = f::try_linalg_lu(a)?;
            p.try_matmul(&l)?.try_matmul(&u)
        }
        "inverse" => f::try_inverse(a),
        "cholesky_inverse" => f::try_cholesky_inverse(&f::try_linalg_cholesky(a)?),
        "cholesky_solve" => f::try_cholesky_solve(&b(), &f::try_linalg_cholesky(a)?),
        "triangular" => f::try_linalg_solve_triangular(a, &b(), true),
        "lstsq" => Ok(f::try_linalg_lstsq(a, &b())?.0),
        "ldl_solve" => {
            let (ld, pivots) = f::try_linalg_ldl_factor(a)?;
            f::try_linalg_ldl_solve(&ld, &pivots, &b())
        }
        "lu_solve" => {
            let (lu, pivots) = f::try_linalg_lu_factor(a)?;
            f::try_linalg_lu_solve(&lu, &pivots, &b())
        }
        "convergence" => {
            ops::_linalg_check_errors::call(a, "linalg.eig", false)?;
            panic!("expected a convergence error")
        }
        other => panic!("unknown operation {other}"),
    }
}

#[test]
fn public_linalg_matches_pytorch() {
    torch2rust_cpu::register();
    for case in Suite::load("cpu_linalg").cases {
        let actual = run(&case);
        // The suite verifies the positive rounded MKL pivot on the all-ones
        // block. Our exact subtraction must still report the singularity.
        if case.args["rounded_pivot"] == true && case.op == "cholesky" {
            let err = actual.unwrap_err();
            assert_eq!(err.kind(), ErrorKind::LinAlg);
            assert!(err.to_string().contains("Batch element 1"), "{err}");
        } else if let Some(error) = &case.error {
            assert_eq!(error, "_LinAlgError", "{}", case.name);
            let err = actual.unwrap_err();
            assert_eq!(err.kind(), ErrorKind::LinAlg, "{}: {err}", case.name);
            assert!(err.to_string().contains("Batch element 1"), "{err}");
            if case.op == "convergence" {
                assert!(err.to_string().contains("error code: 3"), "{err}");
            }
        } else {
            let expected = if case.args["rounded_pivot"] == true {
                assert_eq!(case.op, "cholesky_ex");
                &case.outputs[1] // LU and Cholesky share the exact second pivot here.
            } else {
                &case.outputs[0]
            };
            let value = actual.unwrap_or_else(|err| panic!("{}: {err}", case.name));
            if let Some(stride) = case.args.get("stride") {
                assert_eq!(serde_json::json!(value.strides().as_slice()), *stride, "{}", case.name);
            }
            assert_close(&case.name, &value, expected, Tolerance::cpu(&expected.dtype));
        }
    }
}
