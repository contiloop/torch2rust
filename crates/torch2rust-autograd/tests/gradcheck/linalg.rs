// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const PRODUCTS: &[Case] = cases! {
    "mm" [&[2, 3], &[3, 2]], |x| ops::mm::call(&x[0], &x[1]);
    "mm of transposed matrices" [&[3, 2], &[2, 3]], |x| ops::mm::call(&x[0].t(), &x[1].t());
    "bmm" [&[2, 2, 3], &[2, 3, 1]], |x| ops::bmm::call(&x[0], &x[1]);
    "matmul with broadcasting" [&[2, 1, 2, 3], &[3, 2]], |x| x[0].try_matmul(&x[1]);
    "mv" [&[2, 3], &[3]], |x| ops::mv::call(&x[0], &x[1]);
    "dot" [&[3], &[3]], |x| ops::dot::call(&x[0], &x[1]);
    "outer" [&[3], &[2]], |x| ops::outer::call(&x[0], &x[1]);
    "addmm" [&[2], &[2, 3], &[3, 2]], |x| {
        ops::addmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "addmv" [&[2], &[2, 3], &[3]], |x| {
        ops::addmv::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "baddbmm" [&[2, 2, 2], &[2, 2, 3], &[2, 3, 2]], |x| {
        ops::baddbmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "linear" [&[4, 3], &[2, 3], &[2]], |x| ops::linear::call(&x[0], &x[1], Some(&x[2]));
    "einsum" [&[2, 3], &[3, 2], &[2]], |x| ops::einsum::call("ij,jk,k->i", x, None);
};

const MORE_PRODUCTS: &[Case] = cases! {
    "addbmm" [&[2, 2], &[2, 2, 3], &[2, 3, 2]], |x| {
        ops::addbmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "addbmm_" [&[2, 2], &[2, 2, 3], &[2, 3, 2]], |x| on_copy(&x[0], |a| {
        ops::addbmm_::call(a, &x[1], &x[2], scalar(0.5), scalar(1.5))
    });
    "addr" [&[2, 3], &[2], &[3]], |x| {
        ops::addr::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "addr_" [&[2, 3], &[2], &[3]], |x| on_copy(&x[0], |a| {
        ops::addr_::call(a, &x[1], &x[2], scalar(0.5), scalar(1.5))
    });
    "trace" [M], |x| ops::trace::call(&x[0]);
    "vdot" [&[3], &[3]], |x| ops::vdot::call(&x[0], &x[1]);
    "cross" [M, M], |x| ops::linalg_cross::call(&x[0], &x[1], -1);
    "euclidean distance" [M, &[3, 3]], |x| ops::_euclidean_dist::call(&x[0], &x[1]);
};

const SQUARE: &[i64] = &[2, 2];

// Separate the eigenvalues and keep the pivot choices fixed under perturbations.
fn shifted(a: &Tensor) -> Result<Tensor> {
    a.try_add(&Tensor::from_slice(&[4.0f64, 0.0, 0.0, 2.0], SQUARE))
}

// Perturb both triangles together. A change in just one entry would leave the
// domain on which the Cholesky and Hermitian eigenvalue derivatives are defined.
fn symmetric(a: &Tensor) -> Result<Tensor> {
    shifted(&a.try_add(&a.t())?)
}

const FACTORS: &[Case] = cases! {
    "cholesky" [SQUARE], |x| ops::cholesky::call(&symmetric(&x[0])?, false);
    "linalg_cholesky_ex" [SQUARE], |x| {
        Ok(ops::linalg_cholesky_ex::call(&symmetric(&x[0])?, true, true)?.0)
    };
    "cholesky_inverse" [SQUARE], |x| {
        ops::cholesky_inverse::call(&ops::tril::call(&shifted(&x[0])?, 0)?, false)
    };
    "cholesky_solve" [SQUARE, &[2, 1]], |x| {
        ops::cholesky_solve::call(&x[1], &ops::tril::call(&shifted(&x[0])?, 0)?, false)
    };
    "lu" [SQUARE], |x| {
        let (_, l, u) = ops::linalg_lu::call(&shifted(&x[0])?, true)?;
        ops::cat::call(&[l, u], 0)
    };
    "lu_factor_ex" [SQUARE], |x| {
        Ok(ops::linalg_lu_factor_ex::call(&shifted(&x[0])?, true, true)?.0)
    };
    "lu_unpack" [SQUARE], |x| {
        let (_, l, u) = ops::lu_unpack::call(&x[0], &Tensor::from_slice(&[2i32, 2], [2]), true, true)?;
        ops::cat::call(&[l, u], 0)
    };
    "qr" [&[3, 2]], |x| {
        let (q, r) = ops::linalg_qr::call(&x[0], "reduced")?;
        ops::cat::call(&[q, r], 0)
    };
    "householder_product" [&[3, 2], &[2]], |x| ops::linalg_householder_product::call(&x[0], &x[1]);
    "ormqr" [&[3, 2], &[2], &[3, 1]], |x| ops::ormqr::call(&x[0], &x[1], &x[2], true, false);
    "eig" [SQUARE], |x| ops::real::call(&ops::linalg_eig::call(&shifted(&x[0])?)?.0);
    "eigh" [SQUARE], |x| Ok(ops::_linalg_eigh::call(&symmetric(&x[0])?, "L", true)?.0);
    "svd" [&[3, 2]], |x| Ok(ops::_linalg_svd::call(&x[0], false, true, None)?.1);
};

const SOLVES: &[Case] = cases! {
    "det" [SQUARE], |x| Ok(ops::_linalg_det::call(&shifted(&x[0])?)?.0);
    "slogdet" [SQUARE], |x| Ok(ops::_linalg_slogdet::call(&shifted(&x[0])?)?.1);
    "inv_ex" [SQUARE], |x| Ok(ops::linalg_inv_ex::call(&shifted(&x[0])?, true)?.0);
    "matrix_exp" [SQUARE], |x| ops::linalg_matrix_exp::call(&x[0]);
    "pinv" [&[3, 2]], |x| ops::linalg_pinv_atol_rtol_tensor::call(&x[0], None, None, false);
    "lstsq" [&[3, 2], &[3, 1]], |x| {
        Ok(ops::linalg_lstsq::call(&x[0], &x[1], None, Some("gels"))?.0)
    };
    "solve_ex" [SQUARE, &[2, 1]], |x| {
        Ok(ops::_linalg_solve_ex::call(&shifted(&x[0])?, &x[1], true, true)?.0)
    };
    "solve_triangular" [SQUARE, &[2, 1]], |x| {
        ops::linalg_solve_triangular::call(&shifted(&x[0])?, &x[1], false, true, false)
    };
    "triangular_solve" [SQUARE, &[2, 1]], |x| {
        Ok(ops::triangular_solve::call(&x[1], &shifted(&x[0])?, true, false, false)?.0)
    };
    "lu_solve" [SQUARE, &[2, 1]], |x| {
        let pivots = Tensor::from_slice(&[2i32, 2], [2]);
        ops::linalg_lu_solve::call(&shifted(&x[0])?, &pivots, &x[1], true, false)
    };
};

tests! { products PRODUCTS, more_products MORE_PRODUCTS, factors FACTORS, solves SOLVES }

pub(super) const NOT_CHECKED: &[&str] = &[];

// These operators cannot go through check(), which requires two derivatives in f64.
pub(super) fn checked_special_cases() -> BTreeSet<&'static str> {
    register();
    let mut names = BTreeSet::new();
    grouped_mm(&mut names);

    let distances: [(&str, &Function, usize); 2] = [
        ("_pdist_backward", &|x: &[Tensor]| ops::_pdist_forward::call(&x[0], 2.0), 1),
        ("_cdist_backward", &|x: &[Tensor]| ops::_cdist_forward::call(&x[0], &x[1], 2.0, None), 2),
    ];
    for (name, f, count) in distances {
        let inputs: Vec<_> = (0..count).map(|seed| (numbers(6, seed), vec![3, 2])).collect();
        gradcheck(name, f, &inputs);
        let leaves: Vec<_> = inputs.iter().map(|(v, s)| leaf(v, s)).collect();
        let output = f(&leaves).unwrap();
        collect_nodes(&output, &mut names);
        let opts = GradOpts { create_graph: true, ..GradOpts::default() };
        let grads = try_grad_opts(&[output.sum()], &leaves, opts).unwrap();
        for grad in grads {
            let grad = grad.unwrap();
            collect_nodes(&grad, &mut names);
            assert_missing_derivative(name, grad, &leaves);
        }
    }

    // derivatives.yaml explicitly rejects even the first derivative of geqrf.
    let a = leaf(&numbers(6, 0), &[3, 2]);
    let (qr, _) = ops::geqrf::call(&a).unwrap();
    collect_nodes(&qr, &mut names);
    assert_missing_derivative("geqrf", qr, &[a]);
    names
}

fn assert_missing_derivative(name: &str, output: Tensor, inputs: &[Tensor]) {
    let error = try_grad_opts(&[output.sum()], inputs, GradOpts::default()).unwrap_err();
    assert!(
        error.message().contains(&format!("derivative for '{name}' is not implemented")),
        "{error}"
    );
}

// _grouped_mm rejects double. Multiples of 1/8 and a step of 1/64 keep all the
// products and sums exact in float32. Each entry occurs linearly in the output.
fn grouped_mm(names: &mut BTreeSet<&'static str>) {
    let values = |seed| (0..32).map(|i| ((i + seed) % 13 - 6) as f32 / 8.0).collect::<Vec<_>>();
    let data = [values(0), values(3)];
    let tensor = |v: &[f32]| Tensor::from_slice(v, [2, 4, 4]);
    let leaves = data.each_ref().map(|v| tensor(v).requires_grad_());
    let product = |x: &[Tensor]| ops::_grouped_mm::call(&x[0], &x[1], None, None, None).unwrap();
    let output = product(&leaves);
    collect_nodes(&output, names);
    let weights = tensor(&values(7));
    let given = [Some(weights.shallow_clone())];
    let opts = GradOpts { grad_outputs: Some(&given), ..GradOpts::default() };
    let grads = try_grad_opts(&[output], &leaves, opts).unwrap();
    let _guard = no_grad();
    let step = 1.0 / 64.0;
    for (i, grad) in grads.into_iter().enumerate() {
        for (j, actual) in grad.unwrap().to_vec::<f32>().into_iter().enumerate() {
            let value_at = |delta: f32| {
                let mut inputs = data.clone();
                inputs[i][j] += delta;
                let out = product(&inputs.each_ref().map(|v| tensor(v)));
                out.try_mul(&weights).unwrap().sum().to_vec::<f32>()[0]
            };
            let expected = (value_at(step) - value_at(-step)) / (2.0 * step);
            assert_eq!(actual, expected, "_grouped_mm input {i}, element {j}");
        }
    }
}

#[test]
fn special_cases() {
    checked_special_cases();
}
