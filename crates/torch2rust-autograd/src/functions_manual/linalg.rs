// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Products of matrices

/// Strides are only of interest if there will be a gradient.
pub fn strides_or_error(input: &Tensor, _input_name: &str) -> Result<DimVector> {
    Ok(if input.requires_grad() { input.strides() } else { DimVector::new() })
}

/// Whether the columns of a matrix lie one after the other in memory. Its gradient then gets the same
/// layout.
fn is_column_major(sizes: &[i64], strides: &[i64], layout: Layout) -> bool {
    layout == Layout::Strided && strides[0] == 1 && strides[1] == sizes[0]
}

pub fn mm_mat1_backward(
    grad: &Tensor,
    mat2: &Tensor,
    mat1_sizes: &[i64],
    mat1_strides: &[i64],
    mat1_layout: Layout,
    alpha: Scalar,
) -> Result<Tensor> {
    let mat2 = conj(mat2)?;
    let product = if is_column_major(mat1_sizes, mat1_strides, mat1_layout) {
        ops::t::call(&ops::mm::call(&mat2, &ops::t::call(grad)?)?)?
    } else {
        ops::mm::call(grad, &ops::t::call(&mat2)?)?
    };
    maybe_multiply(&product, alpha.conj())
}

pub fn mm_mat2_backward(
    grad: &Tensor,
    mat1: &Tensor,
    sizes: &[i64],
    strides: &[i64],
    layout: Layout,
    alpha: Scalar,
) -> Result<Tensor> {
    let mat1 = conj(mat1)?;
    let product = if is_column_major(sizes, strides, layout) {
        ops::t::call(&ops::mm::call(&ops::t::call(grad)?, &mat1)?)?
    } else {
        ops::mm::call(&ops::t::call(&mat1)?, grad)?
    };
    maybe_multiply(&product, alpha.conj())
}

pub fn _grouped_mm_mat1_backward(
    grad: &Tensor,
    mat2: &Tensor,
    mat1_sizes: &[i64],
    mat1_strides: &[i64],
    _mat1_layout: Layout,
    offs: Option<&Tensor>,
    alpha: Scalar,
) -> Result<Tensor> {
    let last = mat1_sizes.len() - 1;
    let is_by_columns = mat1_strides[last - 1] == 1 && mat1_strides[last] == mat1_sizes[last - 1];
    let product = if is_by_columns {
        swap(&ops::_grouped_mm::call(mat2, &swap(grad)?, offs, None, None)?)?
    } else {
        ops::_grouped_mm::call(grad, &swap(mat2)?, offs, None, None)?
    };
    maybe_multiply(&product, alpha.conj())
}

pub fn _grouped_mm_mat2_backward(
    grad: &Tensor,
    mat1: &Tensor,
    mat2_sizes: &[i64],
    mat2_strides: &[i64],
    _mat2_layout: Layout,
    offs: Option<&Tensor>,
    alpha: Scalar,
) -> Result<Tensor> {
    let last = mat2_sizes.len() - 1;
    let is_by_columns = mat2_strides[last - 1] == 1 && mat2_strides[last] == mat2_sizes[last - 1];
    let product = if is_by_columns {
        swap(&ops::_grouped_mm::call(&swap(grad)?, mat1, offs, None, None)?)?
    } else {
        ops::_grouped_mm::call(&swap(mat1)?, grad, offs, None, None)?
    };
    maybe_multiply(&product, alpha.conj())
}

// ---------------------------------------------------------------------------------------------------
// Helpers for matrices

/// Exchanges the last two dimensions.
fn swap(t: &Tensor) -> Result<Tensor> {
    ops::transpose::call(t, -2, -1)
}

/// The conjugate transpose.
fn adjoint(t: &Tensor) -> Result<Tensor> {
    conj(&swap(t)?)
}

/// The diagonals of a batch of matrices, as a view.
fn diagonals(t: &Tensor) -> Result<Tensor> {
    ops::diagonal::call(t, 0, -2, -1)
}

/// Matrices with these diagonals.
fn diag_embed(diagonal: &Tensor) -> Result<Tensor> {
    let mut sizes = diagonal.sizes();
    sizes.push(diagonal.try_size(-1)?);
    let result = zeros(&sizes, diagonal.options())?;
    ops::copy_::call(&diagonals(&result)?, diagonal, false)?;
    Ok(result)
}

fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::add::call(a, b, ONE)
}

fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::sub::call(a, b, ONE)
}

fn scale(t: &Tensor, factor: f64) -> Result<Tensor> {
    ops::mul_scalar::call(t, Scalar::Double(factor))
}

/// The product of several matrices from left to right.
fn product(matrices: &[&Tensor]) -> Result<Tensor> {
    let mut result = matrices[0].shallow_clone();
    for matrix in &matrices[1..] {
        result = result.try_matmul(matrix)?;
    }
    Ok(result)
}

/// `A X = B` with a lower or upper triangular `A`.
fn solve_left(a: &Tensor, b: &Tensor, upper: bool, unitriangular: bool) -> Result<Tensor> {
    ops::linalg_solve_triangular::call(a, b, upper, true, unitriangular)
}

/// `X A = B` with a lower or upper triangular `A`.
fn solve_right(a: &Tensor, b: &Tensor, upper: bool, unitriangular: bool) -> Result<Tensor> {
    ops::linalg_solve_triangular::call(a, b, upper, false, unitriangular)
}

/// The sum of the gradients that are defined.
fn sum_defined(a: Option<Tensor>, b: Option<Tensor>) -> Result<Option<Tensor>> {
    Ok(match (a, b) {
        (Some(a), Some(b)) => Some(add(&a, &b)?),
        (a, b) => a.or(b),
    })
}

fn is_vector_rhs(a: &Tensor, b: &Tensor) -> bool {
    linalg_solve_is_vector_rhs(a, b)
}

fn to_matrix(t: &Tensor, is_vector: bool) -> Result<Tensor> {
    if is_vector { ops::unsqueeze::call(t, -1) } else { Ok(t.shallow_clone()) }
}

fn to_vector(t: Tensor, is_vector: bool) -> Result<Tensor> {
    if is_vector { ops::squeeze_dim::call(&t, -1) } else { Ok(t) }
}

/// The matrix `l[j] - l[i]` with ones on the diagonal.
fn differences(l: &Tensor) -> Result<Tensor> {
    let result = sub(&ops::unsqueeze::call(l, -2)?, &ops::unsqueeze::call(l, -1)?)?;
    ops::fill__scalar::call(&diagonals(&result)?, ONE)?;
    Ok(result)
}

const WITHOUT_Q: &str = "The derivative of linalg.qr depends on Q, which is not computed when \
                         mode='r'. Please use linalg.qr(A, mode='reduced') if you are going to \
                         differentiate through linalg.qr.";

// ---------------------------------------------------------------------------------------------------
// Distances

pub fn _euclidean_dist_backward(
    grad: &Tensor,
    x1: &Tensor,
    x2: &Tensor,
    res: &Tensor,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    // Equal points have no direction.
    let ratio = grad.try_div(res)?;
    let ratio = ops::masked_fill_scalar::call(&ratio, &res.try_eq_scalar(0)?, Scalar::Long(0))?;
    let sums = sum_dims(&ratio, &[-1], true)?;
    let grad1 = sub(&x1.try_mul(&sums)?, &ratio.try_matmul(x2)?)?;
    let sums = ops::unsqueeze::call(&sum_dims(&ratio, &[-2], false)?, -1)?;
    let grad2 = sub(&x2.try_mul(&sums)?, &swap(&ratio)?.try_matmul(x1)?)?;
    Ok((Some(grad1), Some(grad2)))
}

// ---------------------------------------------------------------------------------------------------
// Cholesky

pub fn cholesky_jvp(d_a: &Tensor, l: &Tensor, upper: bool) -> Result<Tensor> {
    let l = if upper { adjoint(l)? } else { l.shallow_clone() };
    let d_l = solve_left(&l, d_a, false, false)?;
    let d_l = solve_right(&adjoint(&l)?, &d_l, true, false)?;
    // The lower triangle with half of the diagonal.
    let half = diag_embed(&scale(&diagonals(&d_l)?, 0.5)?)?;
    let d_l = l.try_matmul(&sub(&ops::tril::call(&d_l, 0)?, &half)?)?;
    if upper { adjoint(&d_l) } else { Ok(d_l) }
}

pub fn cholesky_backward(g_l: &Tensor, upper: bool, l: &Tensor) -> Result<Tensor> {
    let (l, g_l) =
        if upper { (adjoint(l)?, adjoint(g_l)?) } else { (l.shallow_clone(), g_l.shallow_clone()) };
    let g_a = ops::tril::call(&adjoint(&l)?.try_matmul(&g_l)?, 0)?;
    // Symmetrize.
    let g_a = scale(&add(&g_a, &adjoint(&ops::tril::call(&g_a, -1)?)?)?, 0.5)?;
    let g_a = solve_left(&adjoint(&l)?, &g_a, true, false)?;
    solve_right(&l, &g_a, false, false)
}

pub fn cholesky_inverse_backward(
    grad: &Tensor,
    l: &Tensor,
    upper: bool,
    inverse: &Tensor,
) -> Result<Tensor> {
    let common = add(grad, &adjoint(grad)?)?;
    let common = inverse.try_matmul(&common.try_matmul(inverse)?)?;
    if upper { l.try_matmul(&common)? } else { common.try_matmul(l)? }.try_neg()
}

pub fn cholesky_inverse_jvp(f: &Tensor, d_f: &Tensor, x: &Tensor, upper: bool) -> Result<Tensor> {
    let (f, d_f) =
        if upper { (f.shallow_clone(), adjoint(d_f)?) } else { (adjoint(f)?, d_f.shallow_clone()) };
    let partial = product(&[x, &d_f, x, &f])?.try_neg()?;
    add(&partial, &adjoint(&partial)?)
}

pub fn cholesky_solve_backward(
    grad_x: &Tensor,
    _self: &Tensor,
    input2: &Tensor,
    result: &Tensor,
    upper: bool,
    output_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let grad_self = ops::cholesky_solve::call(grad_x, input2, upper)?;
    let mut grad_input2 = None;
    if output_mask[1] {
        let common = grad_self.try_matmul(&adjoint(result)?)?;
        let common = add(&common, &adjoint(&common)?)?;
        let grad = if upper { input2.try_matmul(&common)? } else { common.try_matmul(input2)? };
        grad_input2 = Some(grad.try_neg()?);
    }
    Ok((Some(grad_self), grad_input2))
}

pub fn cholesky_solve_jvp(
    x: &Tensor,
    u: &Tensor,
    d_u: &Tensor,
    d_b: &Tensor,
    upper: bool,
) -> Result<Tensor> {
    let d_k = if upper { adjoint(d_u)?.try_matmul(u)? } else { d_u.try_matmul(&adjoint(u)?)? };
    let d_a = add(&d_k, &adjoint(&d_k)?)?;
    ops::cholesky_solve::call(&sub(d_b, &d_a.try_matmul(x)?)?, u, upper)
}

// ---------------------------------------------------------------------------------------------------
// Pseudoinverse and least squares

pub fn pinv_jvp(a: &Tensor, pinv: &Tensor, d_a: &Tensor) -> Result<Tensor> {
    let (d_ah, pinv_h) = (adjoint(d_a)?, adjoint(pinv)?);
    if a.try_size(-2)? <= a.try_size(-1)? {
        let k = pinv_h.try_matmul(&d_ah)?;
        let inner = sub(&sub(&k, &adjoint(&k)?)?, &k.try_matmul(&a.try_matmul(pinv)?)?)?;
        let rest = sub(&d_ah, &pinv.try_matmul(&a.try_matmul(&d_ah)?)?)?;
        let rest = rest.try_matmul(&pinv_h.try_matmul(pinv)?)?;
        add(&pinv.try_matmul(&inner)?, &rest)
    } else {
        let k = pinv.try_matmul(d_a)?;
        let k_h = adjoint(&k)?;
        let inner = sub(&sub(&k_h, &k)?, &product(&[pinv, a, &k_h])?)?;
        let rest = sub(&d_ah, &product(&[&d_ah, a, pinv])?)?;
        let rest = pinv.try_matmul(&pinv_h)?.try_matmul(&rest)?;
        add(&inner.try_matmul(pinv)?, &rest)
    }
}

pub fn pinv_backward(grad: &Tensor, pinv: &Tensor, a: &Tensor) -> Result<Tensor> {
    let (pinv_h, grad_h) = (adjoint(pinv)?, adjoint(grad)?);
    if a.try_size(-2)? <= a.try_size(-1)? {
        let k = grad_h.try_matmul(pinv)?;
        let k_pinv_h = k.try_matmul(&pinv_h)?;
        let first = sub(&k_pinv_h, &adjoint(&pinv.try_matmul(&k)?)?)?;
        let second = product(&[a, pinv])?.try_matmul(&k_pinv_h)?;
        let rest = sub(&grad_h, &k.try_matmul(a)?)?;
        let third = pinv_h.try_matmul(pinv)?.try_matmul(&rest)?;
        add(&sub(&first, &second)?, &third)
    } else {
        let k = pinv.try_matmul(&grad_h)?;
        let pinv_h_k = pinv_h.try_matmul(&k)?;
        let first = adjoint(&k.try_matmul(pinv)?)?;
        let second = sub(&grad_h, &a.try_matmul(&k)?)?;
        let second = product(&[&second, pinv, &pinv_h])?;
        let third = product(&[&pinv_h_k, pinv, a])?;
        sub(&add(&sub(&second, &first)?, &pinv_h_k)?, &third)
    }
}

pub fn linalg_lstsq_solution_jvp(
    a: &Tensor,
    b: &Tensor,
    d_a: &Tensor,
    d_b: &Tensor,
) -> Result<Tensor> {
    let is_vector = is_vector_rhs(a, b);
    let pinv = ops::linalg_pinv_atol_rtol_tensor::call(a, None, None, false)?;
    let d_pinv = pinv_jvp(a, &pinv, d_a)?;
    let first = d_pinv.try_matmul(&to_matrix(b, is_vector)?)?;
    let second = pinv.try_matmul(&to_matrix(d_b, is_vector)?)?;
    to_vector(add(&first, &second)?, is_vector)
}

pub fn linalg_lstsq_residuals_jvp(
    a: &Tensor,
    b: &Tensor,
    d_a: &Tensor,
    d_b: &Tensor,
    x: &Tensor,
    l: &Tensor,
) -> Result<Tensor> {
    // The residuals are empty for some drivers and shapes.
    if l.numel() == 0 {
        return l.try_clone();
    }
    let is_vector = is_vector_rhs(a, b);
    let x = to_matrix(x, is_vector)?;
    let r = sub(&a.try_matmul(&x)?, &to_matrix(b, is_vector)?)?;
    let d_r = sub(&d_a.try_matmul(&x)?, &to_matrix(d_b, is_vector)?)?;
    scale(&sum_dims(&ops::real::call(&r.try_mul(&conj(&d_r)?)?)?, &[-2], false)?, 2.0)
}

pub fn linalg_lstsq_backward(
    g_x: Option<&Tensor>,
    g_l: Option<&Tensor>,
    a: &Tensor,
    b: &Tensor,
    x: &Tensor,
    grad_input_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let [a_requires_grad, b_requires_grad] = grad_input_mask;
    let g_l = g_l.filter(|g_l| g_l.numel() != 0);
    let is_vector = is_vector_rhs(a, b);
    let b = to_matrix(b, is_vector)?;
    let (mut a_grad, mut b_grad) = (None, None);
    if let Some(g_x) = g_x {
        let g_x = to_matrix(g_x, is_vector)?;
        let pinv = ops::linalg_pinv_atol_rtol_tensor::call(a, None, None, false)?;
        if a_requires_grad {
            let pinv_grad = g_x.try_matmul(&adjoint(&b)?)?;
            a_grad = Some(pinv_backward(&pinv_grad, &pinv, a)?);
        }
        if b_requires_grad {
            b_grad = Some(to_vector(adjoint(&pinv)?.try_matmul(&g_x)?, is_vector)?);
        }
    }
    if let Some(g_l) = g_l {
        let x = to_matrix(x, is_vector)?;
        let r = sub(&a.try_matmul(&x)?, &b)?;
        let g_r = scale(&ops::unsqueeze::call(g_l, -2)?.try_mul(&r)?, 2.0)?;
        if a_requires_grad {
            a_grad = sum_defined(a_grad, Some(g_r.try_matmul(&adjoint(&x)?)?))?;
        }
        if b_requires_grad {
            b_grad = sum_defined(b_grad, Some(to_vector(g_r.try_neg()?, is_vector)?))?;
        }
    }
    Ok((a_grad, b_grad))
}

// ---------------------------------------------------------------------------------------------------
// Singular values and eigenvalues

/// `X + X^H`
fn symmetric(x: &Tensor) -> Result<Tensor> {
    add(x, &adjoint(x)?)
}

/// `X - X^H`
fn skew(x: &Tensor) -> Result<Tensor> {
    sub(x, &adjoint(x)?)
}

/// `t / s` for rows or columns that belong to the numbers in `s`.
fn divide(t: &Tensor, s: &Tensor, dim: i64) -> Result<Tensor> {
    t.try_div(&ops::unsqueeze::call(s, dim)?)
}

fn times(t: &Tensor, s: &Tensor, dim: i64) -> Result<Tensor> {
    t.try_mul(&ops::unsqueeze::call(s, dim)?)
}

pub fn linalg_svd_jvp(
    d_a: &Tensor,
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
    full_matrices: bool,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let is_complex = d_a.is_complex();
    let (m, n, k) = (d_a.try_size(-2)?, d_a.try_size(-1)?, s.try_size(-1)?);
    let (u, vh) = if full_matrices {
        (ops::narrow::call(u, -1, 0, k)?, ops::narrow::call(vh, -2, 0, k)?)
    } else {
        (u.shallow_clone(), vh.shallow_clone())
    };
    let (uh, v) = (adjoint(&u)?, adjoint(&vh)?);
    let d_p = if m < n {
        uh.try_matmul(&d_a.try_matmul(&v)?)?
    } else {
        uh.try_matmul(d_a)?.try_matmul(&v)?
    };
    let mut d_s = diagonals(&d_p)?;
    if is_complex {
        d_s = ops::real::call(&d_s)?;
    }
    let d_p = sub(&d_p, &diag_embed(&d_s)?)?;
    // The differences of the squares.
    let e = differences(&s.try_mul(s)?)?;
    let phases = if is_complex {
        Some(diag_embed(&diagonals(&d_p)?.try_div(&scale(s, 2.0)?)?)?)
    } else {
        None
    };
    let with_phases = |t: Tensor| match &phases {
        Some(phases) => add(&t, phases),
        None => Ok(t),
    };

    let part = symmetric(&times(&d_p, s, -2)?)?.try_div(&e)?;
    let mut d_u = u.try_matmul(&with_phases(part)?)?;
    let without = |t: &Tensor, dim: i64, length: i64| {
        let mut sizes = t.sizes();
        let place = (sizes.len() as i64 + dim) as usize;
        sizes[place] = length;
        ops::cat::call(&[t.shallow_clone(), zeros(&sizes, t.options())?], dim)
    };
    if m > n {
        let rest = d_a.try_matmul(&divide(&v, s, -2)?)?;
        d_u = sub(&add(&d_u, &rest)?, &u.try_matmul(&uh.try_matmul(&rest)?)?)?;
        if full_matrices {
            d_u = without(&d_u, -1, m - n)?;
        }
    }
    let part = symmetric(&times(&d_p, &s.try_neg()?, -1)?)?.try_div(&e)?;
    let mut d_vh = with_phases(part)?.try_matmul(&vh)?;
    if m < n {
        let rest = divide(&uh, s, -1)?.try_matmul(d_a)?;
        d_vh = sub(&add(&d_vh, &rest)?, &rest.try_matmul(&v)?.try_matmul(&vh)?)?;
        if full_matrices {
            d_vh = without(&d_vh, -2, n - m)?;
        }
    }
    Ok((Some(d_u), Some(d_s), Some(d_vh)))
}

pub fn svd_backward(
    g_u: Option<&Tensor>,
    g_s: Option<&Tensor>,
    g_vh: Option<&Tensor>,
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
) -> Result<Tensor> {
    let (m, n) = (u.try_size(-2)?, vh.try_size(-1)?);
    if g_u.is_none() && g_vh.is_none() {
        let g_s = defined_gradient(g_s, "svd")?;
        return if m >= n {
            u.try_matmul(&times(vh, g_s, -1)?)
        } else {
            times(u, g_s, -2)?.try_matmul(vh)
        };
    }
    let is_complex = u.is_complex();
    let uh = adjoint(u)?;
    let uh_g_u = g_u.map(|g_u| skew(&uh.try_matmul(g_u)?)).transpose()?;
    let vh_g_v = g_vh.map(|g_vh| skew(&vh.try_matmul(&adjoint(g_vh)?)?)).transpose()?;
    if is_complex {
        let phases = |t: &Option<Tensor>| match t {
            Some(t) => ops::imag::call(&diagonals(t)?),
            None => zeros_like(s),
        };
        let (from_u, from_v) = (phases(&uh_g_u)?, phases(&vh_g_v)?);
        torch_check!(
            ops::allclose::call(&from_u, &from_v.try_neg()?, 1e-2, 1e-2, false)?,
            "svd_backward: The singular vectors in the complex case are specified up to \
             multiplication by e^{{i phi}}. The specified loss function depends on this phase term, \
             making it ill-defined."
        );
    }
    let e = differences(&s.try_mul(s)?)?;
    let mut g_a = match (&uh_g_u, &vh_g_v) {
        (Some(uh_g_u), Some(vh_g_v)) => {
            add(&times(uh_g_u, s, -2)?, &times(vh_g_v, s, -1)?)?.try_div(&e)?
        }
        (Some(uh_g_u), None) => times(&uh_g_u.try_div(&e)?, s, -2)?,
        (None, Some(vh_g_v)) => times(&vh_g_v.try_div(&e)?, s, -1)?,
        (None, None) => unreachable!("one of them is defined"),
    };
    if let Some(g_s) = g_s {
        g_a = add(&g_a, &diag_embed(g_s)?)?;
    }
    if let (true, Some(uh_g_u), Some(_)) = (is_complex, &uh_g_u, &vh_g_v) {
        g_a = add(&g_a, &diag_embed(&diagonals(uh_g_u)?.try_div(&scale(s, 2.0)?)?)?)?;
    }
    match (g_u, g_vh) {
        (Some(g_u), _) if m > n => {
            let rest = divide(g_u, s, -2)?;
            let g_a = add(&u.try_matmul(&g_a)?, &rest)?;
            sub(&g_a, &u.try_matmul(&uh.try_matmul(&rest)?)?)?.try_matmul(vh)
        }
        (_, Some(g_vh)) if m < n => {
            let rest = divide(g_vh, s, -1)?;
            let g_a = add(&g_a.try_matmul(vh)?, &rest)?;
            u.try_matmul(&sub(&g_a, &rest.try_matmul(&adjoint(vh)?)?.try_matmul(vh)?)?)
        }
        _ if m >= n => u.try_matmul(&g_a.try_matmul(vh)?),
        _ => u.try_matmul(&g_a)?.try_matmul(vh),
    }
}

fn defined_gradient<'a>(grad: Option<&'a Tensor>, name: &str) -> Result<&'a Tensor> {
    grad.ok_or_else(|| torch_error!(Runtime, "{name} got no gradient"))
}

pub fn linalg_eig_backward(
    g_l: Option<&Tensor>,
    g_v: Option<&Tensor>,
    l: &Tensor,
    v: &Tensor,
    is_hermitian: bool,
    symeig_eigenvectors: bool,
) -> Result<Tensor> {
    torch_check!(
        symeig_eigenvectors,
        "linalg_eig_backward: torch.symeig(A, eigenvectors=False) is not differentiable. Use \
         torch.linalg.eigvalsh(A) instead."
    );
    let vh = adjoint(v)?;
    let Some(g_v) = g_v else {
        let g_l = defined_gradient(g_l, "linalg_eig_backward")?;
        return if is_hermitian {
            times(v, g_l, -2)?.try_matmul(&vh)
        } else {
            ops::linalg_solve::call(&vh, &times(&vh, g_l, -1)?, true)
        };
    };
    let vh_g_v = vh.try_matmul(g_v)?;
    let diagonal = diagonals(&vh_g_v)?;
    if v.is_complex() {
        let phases = ops::imag::call(&diagonal)?;
        torch_check!(
            ops::allclose::call(&phases, &zeros_like(&phases)?, 1e-2, 1e-2, false)?,
            "{}: The eigenvectors in the complex case are specified up to multiplication by \
             e^{{i phi}}. The specified loss function depends on this quantity, so it is \
             ill-defined.",
            if is_hermitian { "linalg_eigh_backward" } else { "linalg_eig_backward" }
        );
    }
    let projected = if is_hermitian {
        scale(&skew(&vh_g_v)?, 0.5)?
    } else {
        // The eigenvectors keep their length 1.
        let real = if diagonal.is_complex() { ops::real::call(&diagonal)? } else { diagonal };
        sub(&vh_g_v, &vh.try_matmul(&times(v, &real, -2)?)?)?
    };
    let g_a = projected.try_div(&differences(&conj(l)?)?)?;
    if let Some(g_l) = g_l {
        ops::copy_::call(&diagonals(&g_a)?, g_l, false)?;
    }
    if is_hermitian {
        v.try_matmul(&g_a.try_matmul(&vh)?)
    } else {
        ops::linalg_solve::call(&vh, &g_a.try_matmul(&vh)?, true)
    }
}

pub fn linalg_eig_jvp(
    d_a: &Tensor,
    l: &Tensor,
    v: &Tensor,
    is_hermitian: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let vh = adjoint(v)?;
    let d_p = if is_hermitian {
        vh.try_matmul(d_a)?.try_matmul(v)?
    } else {
        let d_a = d_a.try_to(d_a.dtype().to_complex_type()?)?;
        ops::linalg_solve::call(v, &d_a.try_matmul(v)?, true)?
    };
    let mut d_l = diagonals(&d_p)?;
    if is_hermitian && d_a.is_complex() {
        d_l = ops::real::call(&d_l)?;
    }
    let gaps = sub(&ops::unsqueeze::call(l, -2)?, &ops::unsqueeze::call(l, -1)?)?;
    let d_x = d_p.try_div(&gaps)?;
    ops::zero_::call(&diagonals(&d_x)?)?;
    let mut d_v = v.try_matmul(&d_x)?;
    if !is_hermitian {
        let lengths = ops::real::call(&diagonals(&vh.try_matmul(&d_v)?)?)?;
        d_v = sub(&d_v, &times(v, &lengths, -2)?)?;
    }
    Ok((Some(d_l), Some(d_v)))
}

// ---------------------------------------------------------------------------------------------------
// QR

fn check_qr(mode: &str, m: i64, n: i64) -> Result<()> {
    let (compute_q, is_reduced) = parse_qr_mode(mode)?;
    torch_check!(compute_q, "{WITHOUT_Q}");
    torch_check!(
        is_reduced || m <= n,
        "The QR decomposition is not differentiable when mode='complete' and nrows > ncols."
    );
    Ok(())
}

/// Multiplies the diagonal of new matrices.
fn scale_diagonal(t: Tensor, factor: f64) -> Result<Tensor> {
    ops::mul__scalar::call(&diagonals(&t)?, Scalar::Double(factor))?;
    Ok(t)
}

pub fn linalg_qr_jvp(
    d_a: &Tensor,
    q: &Tensor,
    r: &Tensor,
    mode: &str,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let (m, n) = (d_a.try_size(-2)?, d_a.try_size(-1)?);
    check_qr(mode, m, n)?;
    let qh = adjoint(q)?;
    if m >= n {
        let d_a_r_inv = solve_right(r, d_a, true, false)?;
        let d_r = ops::triu::call(&symmetric(&qh.try_matmul(&d_a_r_inv)?)?, 0)?;
        let d_r = scale_diagonal(d_r, 0.5)?;
        let d_q = sub(&d_a_r_inv, &q.try_matmul(&d_r)?)?;
        return Ok((Some(d_q), Some(d_r.try_matmul(r)?)));
    }
    let qh_d_a = qh.try_matmul(d_a)?;
    let first = |t: &Tensor| ops::narrow::call(t, -1, 0, m);
    let x = solve_right(&first(r)?, &first(&qh_d_a)?, true, false)?;
    // The skew-Hermitian matrix with this lower triangle.
    let d_q = if x.is_complex() {
        let lower = ops::tril::call(&x, 0)?;
        ops::zero_::call(&ops::real::call(&diagonals(&lower)?)?)?;
        scale_diagonal(skew(&lower)?, 0.5)?
    } else {
        skew(&ops::tril::call(&x, -1)?)?
    };
    let d_r = sub(&qh_d_a, &d_q.try_matmul(r)?)?;
    Ok((Some(q.try_matmul(&d_q)?), Some(d_r)))
}

pub fn linalg_qr_backward(
    g_q: Option<&Tensor>,
    g_r: Option<&Tensor>,
    q: &Tensor,
    r: &Tensor,
    mode: &str,
) -> Result<Tensor> {
    let (m, n) = (q.try_size(-2)?, r.try_size(-1)?);
    check_qr(mode, m, n)?;
    let from_r = g_r.map(|g_r| g_r.try_matmul(&adjoint(r)?)).transpose()?;
    let from_q = g_q.map(|g_q| adjoint(q)?.try_matmul(g_q)?.try_neg()).transpose()?;
    let g_a = sum_defined(from_r, from_q)?;
    let g_a = g_a.ok_or_else(|| torch_error!(Runtime, "linalg_qr got no gradient"))?;
    if m >= n {
        let part = symmetric(&ops::triu::call(&g_a, 0)?)?;
        let diagonal = diagonals(&part)?;
        let diagonal = if diagonal.is_complex() { ops::real::call(&diagonal)? } else { diagonal };
        ops::mul__scalar::call(&diagonal, Scalar::Double(0.5))?;
        let mut g_a = q.try_matmul(&part)?;
        if let Some(g_q) = g_q {
            g_a = add(&g_a, g_q)?;
        }
        return solve_right(&adjoint(r)?, &g_a, false, false);
    }
    let part = ops::tril::call(&skew(&g_a.try_neg()?)?, 0)?;
    if part.is_complex() {
        ops::mul__scalar::call(&ops::imag::call(&diagonals(&part)?)?, Scalar::Double(0.5))?;
    }
    let square = adjoint(&ops::narrow::call(r, -1, 0, m)?)?;
    let g_a = solve_right(&square, &q.try_matmul(&part)?, false, false)?;
    let mut sizes = r.sizes();
    *sizes.last_mut().expect("a matrix has two dimensions") = n - m;
    let g_a = ops::cat::call(&[g_a.shallow_clone(), zeros(&sizes, g_a.options())?], -1)?;
    match g_r {
        Some(g_r) => add(&g_a, &q.try_matmul(g_r)?),
        None => Ok(g_a),
    }
}

// ---------------------------------------------------------------------------------------------------
// Exponential and determinant

/// The derivative of the exponential is a block of the exponential of a matrix with twice as many rows.
pub fn linalg_matrix_exp_differential(
    self_: &Tensor,
    grad: &Tensor,
    is_adjoint: bool,
) -> Result<Tensor> {
    let a = if is_adjoint { adjoint(self_)? } else { self_.shallow_clone() };
    let n = a.try_size(-1)?;
    let mut sizes = a.sizes();
    let last = sizes.len() - 1;
    sizes[last] = 2 * n;
    sizes[last - 1] = 2 * n;
    let blocks = zeros(&sizes, grad.options())?;
    let block = |t: &Tensor, row: i64, column: i64| {
        ops::narrow::call(&ops::narrow::call(t, -2, row, n)?, -1, column, n)
    };
    ops::copy_::call(&block(&blocks, 0, 0)?, &a, false)?;
    ops::copy_::call(&block(&blocks, n, n)?, &a, false)?;
    ops::copy_::call(&block(&blocks, 0, n)?, grad, false)?;
    block(&ops::linalg_matrix_exp::call(&blocks)?, 0, n)
}

/// `LU` with a small number in place of zeros on the diagonal.
fn perturb(lu: &Tensor) -> Result<Tensor> {
    let eps = get_epsilon(lu.dtype().to_real_value_type())?;
    let diagonal = diagonals(lu)?;
    let shift = ops::where_scalarself::call(
        &diagonal.try_eq_scalar(0)?,
        Scalar::Double(eps),
        &zeros_like(&diagonal)?,
    )?;
    add(lu, &diag_embed(&shift)?)
}

/// The sum of the diagonal of `A^-1 E` for each matrix.
fn trace_of_solution(lu: &Tensor, pivots: &Tensor, d_a: &Tensor, use_a_t: bool) -> Result<Tensor> {
    let solution = ops::linalg_lu_solve::call(lu, pivots, d_a, true, use_a_t)?;
    sum_dims(&diagonals(&solution)?, &[-1], false)
}

pub fn linalg_det_jvp(
    d_a: &Tensor,
    det: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    use_a_t: bool,
) -> Result<Tensor> {
    trace_of_solution(&perturb(lu)?, pivots, d_a, use_a_t)?.try_mul(det)
}

/// Diagonal matrices with one number for each matrix.
fn scaled_identity(numbers: &Tensor, pivots: &Tensor) -> Result<Tensor> {
    let wide = ops::expand::call(&ops::unsqueeze::call(numbers, -1)?, &pivots.sizes(), false)?;
    diag_embed(&wide)
}

/// Whether the factors are those of the transposed matrix.
fn uses_transpose(a: &Tensor) -> bool {
    a.is_contiguous(MemoryFormat::Contiguous) && !a.is_complex()
}

pub fn linalg_det_backward(
    grad: &Tensor,
    det: &Tensor,
    a: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
) -> Result<Tensor> {
    if a.numel() == 0 {
        return zeros_like(a);
    }
    if a.try_size(-1)? == 1 {
        let grad = ops::unsqueeze::call(&ops::unsqueeze::call(grad, -1)?, -1)?;
        return ops::expand::call(&grad, &a.sizes(), false);
    }
    let d = scaled_identity(&grad.try_mul(&conj(det)?)?, pivots)?;
    if !GradMode::is_enabled() {
        let adjoint = !uses_transpose(a);
        return ops::linalg_lu_solve::call(&perturb(lu)?, pivots, &d, true, adjoint);
    }
    // A formula that can be differentiated again divides by the determinant, so singular matrices need
    // another one.
    let non_singular =
        |a: &Tensor, d: &Tensor, _: &Tensor| ops::linalg_solve::call(&adjoint(a)?, d, true);
    let singular = |a: &Tensor, _: &Tensor, grad: &Tensor| {
        let (u, s, vh) = ops::linalg_svd::call(a, true, None)?;
        let signs = ops::linalg_det::call(&u)?.try_mul(&ops::linalg_det::call(&vh)?)?;
        let alpha = conj(&signs)?.try_mul(grad)?;
        let others = prod_safe_zeros_backward(&ops::unsqueeze::call(&alpha, -1)?, &s, s.dim() - 1)?;
        times(&u, &others, -2)?.try_matmul(&vh)
    };
    let eps = get_epsilon(lu.dtype().to_real_value_type())?;
    let mask = ops::lt_scalar::call(&det.try_abs()?, Scalar::Double(100.0 * eps))?;
    let count: i64 = ops::item::call(&mask.try_sum()?)?.to()?;
    if count == mask.numel() {
        return singular(a, &d, grad);
    }
    if count == 0 {
        return non_singular(a, &d, grad);
    }
    let pick = |t: &Tensor, mask: &Tensor| ops::index::call(t, &[Some(mask.shallow_clone())]);
    let rest = ops::logical_not::call(&mask)?;
    let result = ops::empty_like::call(a, None, None, None, None, None)?;
    for (mask, part) in [
        (&mask, singular(&pick(a, &mask)?, &pick(&d, &mask)?, &pick(grad, &mask)?)?),
        (&rest, non_singular(&pick(a, &rest)?, &pick(&d, &rest)?, &pick(grad, &rest)?)?),
    ] {
        ops::index_put_::call(&result, &[Some(mask.shallow_clone())], &part, false)?;
    }
    Ok(result)
}

pub fn slogdet_jvp(
    lu: &Tensor,
    pivots: &Tensor,
    d_a: &Tensor,
    sign: &Tensor,
    use_a_t: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let trace = trace_of_solution(lu, pivots, d_a, use_a_t)?;
    if !lu.is_complex() {
        // The sign is constant almost everywhere.
        return Ok((Some(zeros_like(sign)?), Some(trace)));
    }
    let i = Scalar::ComplexDouble(Complex::new(0.0, 1.0));
    let turned = ops::mul_scalar::call(sign, i)?;
    Ok((Some(ops::imag::call(&trace)?.try_mul(&turned)?), Some(ops::real::call(&trace)?)))
}

pub fn slogdet_backward(
    grad_sign: Option<&Tensor>,
    grad_logabsdet: Option<&Tensor>,
    a: &Tensor,
    signdet: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
) -> Result<Tensor> {
    let mut g = grad_logabsdet.map(Tensor::shallow_clone);
    if a.is_complex() {
        // The part of the gradient that turns the sign.
        let turning = |grad: &Tensor| {
            let part = ops::imag::call(&conj(grad)?.try_mul(signdet)?)?;
            ops::mul_scalar::call(&part, Scalar::ComplexDouble(Complex::new(0.0, -1.0)))
        };
        g = match (grad_sign, g) {
            (Some(grad_sign), g) => sum_defined(g, Some(turning(grad_sign)?))?,
            (None, Some(g)) => Some(g.try_to(a.dtype())?),
            (None, None) => None,
        };
    }
    // The sign of a real determinant has no gradient.
    let Some(g) = g else { return zeros_like(a) };
    let d = scaled_identity(&g, pivots)?;
    if GradMode::is_enabled() {
        ops::linalg_solve::call(&adjoint(a)?, &d, true)
    } else {
        ops::linalg_lu_solve::call(lu, pivots, &d, true, !uses_transpose(a))
    }
}

// ---------------------------------------------------------------------------------------------------
// Triangular systems

#[allow(clippy::too_many_arguments, reason = "the original has them")]
pub fn triangular_solve_backward(
    grad_x: Option<&Tensor>,
    grad_m: Option<&Tensor>,
    b: &Tensor,
    a: &Tensor,
    x: &Tensor,
    upper: bool,
    transpose: bool,
    unitriangular: bool,
    output_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let (mut grad_b, mut grad_a) = (None, None);
    if let Some(grad_x) = grad_x {
        let (solution, _) =
            ops::triangular_solve::call(grad_x, &conj(a)?, upper, !transpose, unitriangular)?;
        if output_mask[1] {
            let product = if transpose {
                conj(x)?.try_matmul(&swap(&solution)?)?
            } else {
                solution.try_matmul(&adjoint(x)?)?
            };
            grad_a = Some(triangle(&product.try_neg()?, upper, unitriangular)?);
        }
        grad_b = Some(solution);
    }
    let zero = |like: &Tensor| ops::expand_as::call(&zeros(&[1], like.options())?, like);
    let grad_b = match grad_b {
        Some(grad_b) => grad_b,
        None => zero(b)?,
    };
    let mut grad_a = match grad_a {
        Some(grad_a) => grad_a,
        None => zero(a)?,
    };
    if let (true, Some(grad_m)) = (output_mask[1], grad_m) {
        grad_a = add(&grad_a, grad_m)?;
    }
    Ok((Some(grad_b), Some(grad_a)))
}

/// The elements that a triangular system reads.
fn triangle(t: &Tensor, upper: bool, unitriangular: bool) -> Result<Tensor> {
    let offset = i64::from(unitriangular);
    if upper { ops::triu::call(t, offset) } else { ops::tril::call(t, -offset) }
}

pub fn triangular_solve_jvp(
    x: &Tensor,
    a: &Tensor,
    d_a: &Tensor,
    d_b: &Tensor,
    upper: bool,
    transpose: bool,
    unitriangular: bool,
) -> Result<Tensor> {
    let is_vector = is_vector_rhs(d_a, d_b);
    // PyTorch 2.12.1 uses generic_solve_jvp for the legacy operator. It
    // multiplies the full tangent by X and applies the flags only to the solve.
    let change = to_vector(d_a.try_matmul(&to_matrix(x, is_vector)?)?, is_vector)?;
    let rhs = sub(d_b, &change)?;
    Ok(ops::triangular_solve::call(&rhs, a, upper, transpose, unitriangular)?.0)
}

pub fn linalg_solve_triangular_forward_ad(
    a_t: &Tensor,
    b_t: &Tensor,
    a: &Tensor,
    x: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> Result<Tensor> {
    let change = triangle(a_t, upper, unitriangular)?;
    let change = if left { change.try_matmul(x)? } else { x.try_matmul(&change)? };
    ops::linalg_solve_triangular::call(a, &sub(b_t, &change)?, upper, left, unitriangular)
}

pub fn linalg_solve_triangular_backward(
    grad: &Tensor,
    a: &Tensor,
    x: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
    output_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let [a_requires_grad, b_requires_grad] = output_mask;
    let g_b = ops::linalg_solve_triangular::call(&adjoint(a)?, grad, !upper, left, unitriangular)?;
    let mut g_a = None;
    if a_requires_grad {
        let xh = adjoint(x)?;
        let product = if left { g_b.try_matmul(&xh)? } else { xh.try_matmul(&g_b)? };
        g_a = Some(triangle(&product.try_neg()?, upper, unitriangular)?);
    }
    Ok((g_a, b_requires_grad.then_some(g_b)))
}

// ---------------------------------------------------------------------------------------------------
// Products of reflectors

/// `K (I - t u v^H)`, `(I - t u v^H) K`, or without the identity, where the vectors begin with `k` zeros
/// (`apply_simple_transformation`). The original changes `K` in place while no gradients are recorded.
fn apply_reflector(
    k: i64,
    u: &Tensor,
    v: &Tensor,
    t: &Tensor,
    matrix: &Tensor,
    (with_identity, left): (bool, bool),
) -> Result<Tensor> {
    let rest = u.try_size(-2)? - k;
    let u = ops::narrow::call(u, -2, k, rest)?;
    let vh = adjoint(&ops::narrow::call(v, -2, k, rest)?)?;
    let t = ops::unsqueeze::call(t, -1)?;
    let dim = if left { -2 } else { -1 };
    let part = ops::narrow::call(matrix, dim, k, rest)?;
    let change = if left {
        t.try_mul(&u)?.try_matmul(&vh.try_matmul(&part)?)?
    } else {
        part.try_matmul(&t.try_mul(&u)?)?.try_matmul(&vh)?
    };
    let changed = if with_identity { sub(&part, &change)? } else { change };
    if k == 0 {
        return Ok(changed);
    }
    let kept = ops::narrow::call(matrix, dim, 0, k)?;
    let kept = if with_identity { kept } else { zeros_like(&kept)? };
    ops::cat::call(&[kept, changed], dim)
}

/// The vectors with their ones and zeros, and the factors of the inverse reflectors.
fn reflectors(input: &Tensor, tau: &Tensor) -> Result<(Tensor, Tensor)> {
    let vectors = ops::tril::call(input, -1)?;
    ops::fill__scalar::call(&diagonals(&vectors)?, Scalar::Double(1.0))?;
    let used = ops::narrow::call(&vectors, -1, 0, tau.try_size(-1)?)?;
    let norms = sum_dims(&used.try_mul(&conj(&used)?)?, &[-2], false)?;
    let sigma =
        tau.try_div(&ops::sub_scalar::call(&tau.try_mul(&norms)?, Scalar::Double(1.0), ONE)?)?;
    Ok((vectors, sigma))
}

pub fn householder_product_backward(
    grad: &Tensor,
    result: &Tensor,
    input: &Tensor,
    tau: &Tensor,
    flip_order: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    if input.numel() == 0 || tau.numel() == 0 {
        return Ok((None, None));
    }
    let (m, k) = (input.try_size(-2)?, tau.try_size(-1)?);
    let (vectors, sigma) = reflectors(input, tau)?;
    let vector = |i: i64| ops::narrow::call(&vectors, -1, i, 1);
    let factor = |t: &Tensor, i: i64| ops::narrow::call(t, -1, i, 1);
    let left = !flip_order;
    let mut matrix = result.try_matmul(&adjoint(grad)?)?;
    let mut input_grads = vec![None; input.try_size(-1)? as usize];
    let mut tau_grads = vec![None; k as usize];
    let order: Vec<i64> = if flip_order { (0..k).rev().collect() } else { (0..k).collect() };
    let apply = |i: i64, t: &Tensor, matrix: &Tensor, left: bool| {
        let v = vector(i)?;
        apply_reflector(i, &v, &v, t, matrix, (true, left))
    };
    matrix = apply(order[0], &factor(&sigma, order[0])?, &matrix, left)?;
    for (place, &i) in order.iter().enumerate() {
        let t = factor(tau, i)?;
        let v = ops::narrow::call(&vector(i)?, -2, i, m - i)?;
        let vh_k = adjoint(&v)?.try_matmul(&ops::narrow::call(&matrix, -2, i, m - i)?)?;
        let k_v = ops::narrow::call(&matrix, -1, i, m - i)?.try_matmul(&v)?;
        let wide = ops::unsqueeze::call(&t, -1)?;
        let first = ops::squeeze_dim::call(&conj(&wide.try_mul(&vh_k)?)?, -2)?;
        let second = ops::squeeze_dim::call(&wide.try_mul(&k_v)?, -1)?;
        let v_grad = add(&first, &second)?.try_neg()?;
        let tau_grad = conj(&ops::narrow::call(&vh_k, -1, i, m - i)?.try_matmul(&v)?)?;
        input_grads[i as usize] = Some(ops::unsqueeze::call(&v_grad, -1)?);
        tau_grads[i as usize] = Some(ops::squeeze_dim::call(&tau_grad.try_neg()?, -1)?);
        if let Some(&next) = order.get(place + 1) {
            matrix = apply(next, &factor(&sigma, next)?, &matrix, left)?;
            matrix = apply(i, &t, &matrix, !left)?;
        }
    }
    let mut sizes = input.sizes();
    *sizes.last_mut().expect("a matrix has two dimensions") = 1;
    let input_grads = input_grads
        .into_iter()
        .map(|grad| grad.map_or_else(|| zeros(&sizes, input.options()), Ok))
        .collect::<Result<Vec<_>>>()?;
    let tau_grads: Vec<Tensor> = tau_grads.into_iter().flatten().collect();
    // Only what is below the diagonal belongs to the vectors.
    let input_grad = ops::tril::call(&ops::cat::call(&input_grads, -1)?, -1)?;
    Ok((Some(input_grad), Some(ops::cat::call(&tau_grads, -1)?)))
}

pub fn householder_product_jvp(
    d_v: &Tensor,
    d_tau: &Tensor,
    result: &Tensor,
    v: &Tensor,
    tau: &Tensor,
) -> Result<Tensor> {
    let (vectors, sigma) = reflectors(v, tau)?;
    let d_v = ops::tril::call(d_v, -1)?;
    let mut sizes = vectors.sizes();
    let last = sizes.len() - 1;
    sizes[last] = 1;
    sizes[last] = sizes[last - 1];
    sizes.remove(last - 1);
    let ones = ops::ones_like::call(&zeros(&sizes, v.options())?, None, None, None, None, None)?;
    // The products of the reflectors before and after the current one.
    let (mut before, mut after) = (diag_embed(&ones)?, result.shallow_clone());
    let mut total = zeros_like(result)?;
    for i in 0..tau.try_size(-1)? {
        let part = |t: &Tensor| ops::narrow::call(t, -1, i, 1);
        let (v, d_v) = (part(&vectors)?, part(&d_v)?);
        let (tau, d_tau) = (part(tau)?, part(d_tau)?);
        after = apply_reflector(0, &v, &v, &part(&sigma)?, &after, (true, true))?;
        let term =
            |u: &Tensor, v: &Tensor, t: &Tensor| apply_reflector(0, u, v, t, &after, (false, true));
        let change = add(&term(&v, &v, &d_tau)?, &term(&d_v, &v, &tau)?)?;
        let change = add(&change, &term(&v, &d_v, &tau)?)?;
        total = sub(&total, &before.try_matmul(&change)?)?;
        before = apply_reflector(0, &v, &v, &tau, &before, (true, false))?;
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments, reason = "the original has them")]
pub fn ormqr_backward(
    grad: &Tensor,
    result: &Tensor,
    self_: &Tensor,
    tau: &Tensor,
    _other: &Tensor,
    left: bool,
    transpose: bool,
    grad_output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let [self_requires_grad, tau_requires_grad, other_requires_grad] = grad_output_mask;
    let (mut self_grad, mut tau_grad, mut other_grad) = (None, None, None);
    if other_requires_grad {
        other_grad = Some(ops::ormqr::call(self_, tau, grad, left, !transpose)?);
    }
    if self_requires_grad || tau_requires_grad {
        let turned = |t: &Tensor, is_turned: bool| {
            if is_turned { adjoint(t) } else { Ok(t.shallow_clone()) }
        };
        (self_grad, tau_grad) = if left != transpose {
            let (grad, result) = (turned(grad, transpose)?, turned(result, transpose)?);
            householder_product_backward(&grad, &result, self_, tau, false)?
        } else {
            let (grad, result) = (turned(result, !transpose)?, turned(grad, !transpose)?);
            householder_product_backward(&grad, &result, self_, tau, true)?
        };
    }
    Ok((self_grad, tau_grad, other_grad))
}

// ---------------------------------------------------------------------------------------------------
// LU

pub fn linalg_lu_solve_lu(
    g_x: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    x: &Tensor,
    left: bool,
    adjoint_: bool,
) -> Result<Tensor> {
    let (p, l, u) = ops::lu_unpack::call(lu, pivots, true, left == adjoint_)?;
    let (lh, uh) = (adjoint(&l)?, adjoint(&u)?);
    let turned =
        |t: &Tensor, is_turned: bool| if is_turned { adjoint(t) } else { Ok(t.shallow_clone()) };
    if left != adjoint_ {
        let product = turned(g_x, !left)?.try_neg()?.try_matmul(&turned(x, left)?)?;
        let g_r = solve_left(&uh, &product, false, false)?;
        let g_l = solve_left(&lh, &g_r.try_matmul(&uh)?, true, true)?;
        add(&ops::tril::call(&g_l, -1)?, &ops::triu::call(&g_r, 0)?)
    } else {
        let first = swap(&p)?.try_neg()?;
        let g_r = product(&[&first, &turned(x, !left)?, &turned(g_x, left)?, &p])?;
        let g_r = solve_right(&lh, &g_r, true, true)?;
        let g_u = solve_right(&uh, &lh.try_matmul(&g_r)?, false, false)?;
        add(&ops::tril::call(&g_r, -1)?, &ops::triu::call(&g_u, 0)?)
    }
}

pub fn linalg_lu_solve_jvp(
    x: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    d_lu: &Tensor,
    d_b: &Tensor,
    left: bool,
    adjoint_: bool,
) -> Result<Tensor> {
    let s = ops::linalg_lu_solve::call(lu, pivots, d_b, left, adjoint_)?;
    let (d_l, d_u) = (ops::tril::call(d_lu, -1)?, ops::triu::call(d_lu, 0)?);
    let change = if left != adjoint_ {
        let r = solve_left(lu, &d_l, false, true)?;
        let u = ops::triu::call(lu, 0)?;
        let r = solve_left(&u, &add(&d_u, &r.try_matmul(&u)?)?, true, false)?.try_neg()?;
        if left { r.try_matmul(x)? } else { x.try_matmul(&adjoint(&r)?)? }
    } else {
        let (p, l, u) = ops::lu_unpack::call(lu, pivots, true, true)?;
        let v = if left { adjoint(x)? } else { x.shallow_clone() };
        let r = add(&solve_right(&u, &l.try_matmul(&d_u)?, true, false)?, &d_l)?;
        let r = product(&[&v.try_neg()?, &p, &r])?;
        let r = solve_right(&l, &r, false, true)?.try_matmul(&swap(&p)?)?;
        if left { adjoint(&r)? } else { r }
    };
    add(&change, &s)
}

pub fn linalg_solve_jvp(
    d_a: &Tensor,
    d_b: &Tensor,
    x: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    left: bool,
) -> Result<Tensor> {
    let is_vector = is_vector_rhs(lu, x);
    let (x, d_b) = (to_matrix(x, is_vector)?, to_matrix(d_b, is_vector)?);
    let change = if left { d_a.try_matmul(&x)? } else { x.try_matmul(d_a)? };
    let result = ops::linalg_lu_solve::call(lu, pivots, &sub(&d_b, &change)?, left, false)?;
    to_vector(result, is_vector)
}

pub fn linalg_solve_backward(
    g_x: &Tensor,
    x: &Tensor,
    a: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    left: bool,
    b_requires_grad: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    // SavedVariable::unpack omits history in first-order backward. In that case
    // the generated node uses its input mask to keep only requested gradients.
    let a_requires_grad = !GradMode::is_enabled() || a.requires_grad();
    let is_vector = is_vector_rhs(lu, x);
    let g_x = to_matrix(g_x, is_vector)?;
    let g_b = if GradMode::is_enabled() {
        ops::linalg_solve::call(&adjoint(a)?, &g_x, left)?
    } else {
        ops::linalg_lu_solve::call(lu, pivots, &g_x, left, true)?
    };
    let mut g_a = None;
    if a_requires_grad {
        let xh = adjoint(&to_matrix(x, is_vector)?)?;
        let product = if left { g_b.try_matmul(&xh)? } else { xh.try_matmul(&g_b)? };
        g_a = Some(product.try_neg()?);
    }
    let g_b = if b_requires_grad { Some(to_vector(g_b, is_vector)?) } else { None };
    Ok((g_a, g_b))
}

/// The matrix with zeros in place of what an undefined gradient would add.
fn pad(t: Tensor, dim: i64, length: i64) -> Result<Tensor> {
    if length == 0 {
        return Ok(t);
    }
    let mut sizes = t.sizes();
    let place = (sizes.len() as i64 + dim) as usize;
    sizes[place] = length;
    let rest = zeros(&sizes, t.options())?;
    ops::cat::call(&[t, rest], dim)
}

pub fn lu_unpack_backward(
    l_grad: Option<&Tensor>,
    u_grad: Option<&Tensor>,
    m: i64,
    n: i64,
) -> Result<Tensor> {
    let from_l = l_grad.map(|l_grad| pad(ops::tril::call(l_grad, -1)?, -1, (n - m).max(0)));
    let from_u = u_grad.map(|u_grad| pad(ops::triu::call(u_grad, 0)?, -2, (m - n).max(0)));
    let sum = sum_defined(from_l.transpose()?, from_u.transpose()?)?;
    sum.ok_or_else(|| torch_error!(Runtime, "lu_unpack got no gradient"))
}

pub fn linalg_lu_backward(
    l_grad: Option<&Tensor>,
    u_grad: Option<&Tensor>,
    p: &Tensor,
    l: &Tensor,
    u: &Tensor,
    pivot: bool,
) -> Result<Tensor> {
    let (m, n) = (l.try_size(-2)?, u.try_size(-1)?);
    let k = m.min(n);
    let (lh, uh) = (adjoint(l)?, adjoint(u)?);
    let first = |t: &Tensor, dim: i64| ops::narrow::call(t, dim, 0, k);
    let rest = |t: &Tensor, dim: i64| ops::narrow::call(t, dim, k, m.max(n) - k);
    let missing = || torch_error!(Runtime, "linalg_lu got no gradient");
    let a_grad = if m == n {
        let from_l =
            l_grad.map(|l_grad| ops::tril::call(&lh.try_matmul(l_grad)?, -1)).transpose()?;
        let from_u =
            u_grad.map(|u_grad| ops::triu::call(&u_grad.try_matmul(&uh)?, 0)).transpose()?;
        let sum = sum_defined(from_l, from_u)?.ok_or_else(missing)?;
        solve_left(&lh, &solve_right(&uh, &sum, false, false)?, true, true)?
    } else if m < n {
        let from_l = l_grad.map(|l_grad| lh.try_matmul(l_grad)).transpose()?;
        let from_u = u_grad
            .map(|u_grad| ops::triu::call(u_grad, 0)?.try_matmul(&uh)?.try_neg())
            .transpose()?;
        let sum = ops::tril::call(&sum_defined(from_l, from_u)?.ok_or_else(missing)?, -1)?;
        let mut a_grad = solve_right(&adjoint(&first(u, -1)?)?, &sum, false, false)?;
        if let Some(u_grad) = u_grad {
            let square = add(&a_grad, &ops::triu::call(&first(u_grad, -1)?, 0)?)?;
            a_grad = ops::cat::call(&[square, rest(u_grad, -1)?], -1)?;
        }
        a_grad = solve_left(&lh, &a_grad, true, true)?;
        if u_grad.is_none() { pad(a_grad, -1, n - k)? } else { a_grad }
    } else {
        let from_u = u_grad.map(|u_grad| u_grad.try_matmul(&uh)).transpose()?;
        let from_l = l_grad
            .map(|l_grad| lh.try_matmul(&ops::tril::call(l_grad, -1)?)?.try_neg())
            .transpose()?;
        let sum = ops::triu::call(&sum_defined(from_u, from_l)?.ok_or_else(missing)?, 0)?;
        let mut a_grad = solve_left(&adjoint(&first(l, -2)?)?, &sum, true, true)?;
        if let Some(l_grad) = l_grad {
            let square = add(&a_grad, &ops::tril::call(&first(l_grad, -2)?, -1)?)?;
            a_grad = ops::cat::call(&[square, rest(l_grad, -2)?], -2)?;
        }
        a_grad = solve_right(&uh, &a_grad, false, false)?;
        if l_grad.is_none() { pad(a_grad, -2, m - k)? } else { a_grad }
    };
    if pivot { p.try_matmul(&a_grad) } else { Ok(a_grad) }
}

pub fn lu_factor_ex_backward(
    grad: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    pivot: bool,
) -> Result<Tensor> {
    let (p, l, u) = ops::lu_unpack::call(lu, pivots, true, pivot)?;
    let k = lu.try_size(-2)?.min(lu.try_size(-1)?);
    let l_grad = ops::narrow::call(grad, -1, 0, k)?;
    let u_grad = ops::narrow::call(grad, -2, 0, k)?;
    linalg_lu_backward(Some(&l_grad), Some(&u_grad), &p, &l, &u, pivot)
}

pub fn linalg_lu_jvp(
    d_a: &Tensor,
    p: &Tensor,
    l: &Tensor,
    u: &Tensor,
    pivot: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let (m, n) = (d_a.try_size(-2)?, d_a.try_size(-1)?);
    let k = m.min(n);
    let square = |t: &Tensor| ops::narrow::call(&ops::narrow::call(t, -2, 0, k)?, -1, 0, k);
    let pd_a = if pivot { swap(p)?.try_matmul(d_a)? } else { d_a.shallow_clone() };
    let (l1, u1) = (square(l)?, square(u)?);
    let d_k = solve_left(&l1, &square(&pd_a)?, false, true)?;
    let d_k = solve_right(&u1, &d_k, true, false)?;
    let (lower, upper) = (ops::tril::call(&d_k, -1)?, ops::triu::call(&d_k, 0)?);
    let (mut d_l, mut d_u) = (l1.try_matmul(&lower)?, upper.try_matmul(&u1)?);
    if m < n {
        let rest = |t: &Tensor| ops::narrow::call(t, -1, k, n - k);
        let d_u2 = solve_left(&l1, &rest(&pd_a)?, false, true)?;
        let d_u2 = sub(&d_u2, &lower.try_matmul(&rest(u)?)?)?;
        d_u = ops::cat::call(&[d_u, d_u2], -1)?;
    } else if m > n {
        let rest = |t: &Tensor| ops::narrow::call(t, -2, k, m - k);
        let d_l2 = solve_right(&u1, &rest(&pd_a)?, true, false)?;
        let d_l2 = sub(&d_l2, &rest(l)?.try_matmul(&upper)?)?;
        d_l = ops::cat::call(&[d_l, d_l2], -2)?;
    }
    Ok((Some(d_l), Some(d_u)))
}

pub fn lu_factor_ex_jvp(d_a: &Tensor, lu: &Tensor, pivots: &Tensor, pivot: bool) -> Result<Tensor> {
    let (p, l, u) = ops::lu_unpack::call(lu, pivots, true, pivot)?;
    let (d_l, d_u) = linalg_lu_jvp(d_a, &p, &l, &u, pivot)?;
    let (m, n) = (d_a.try_size(-2)?, d_a.try_size(-1)?);
    let d_l = pad(d_l.expect("it was computed"), -1, (n - m).max(0))?;
    let d_u = pad(d_u.expect("it was computed"), -2, (m - n).max(0))?;
    add(&d_l, &d_u)
}

/// Replace each differentiated factor by the upstream gradient and contract
/// the axes that were inserted into that factor in the forward pass.
pub fn _trilinear_backward(
    grad: &Tensor,
    i1: Option<&Tensor>,
    i2: Option<&Tensor>,
    i3: Option<&Tensor>,
    expand1: &[i64],
    expand2: &[i64],
    expand3: &[i64],
    sumdim: &[i64],
    mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let mut result = [None, None, None];
    for (j, needed) in mask.into_iter().enumerate() {
        if !needed {
            continue;
        }
        let mut inputs = [i1, i2, i3];
        inputs[j] = Some(grad);
        let [Some(a), Some(b), Some(c)] = inputs else {
            return Err(torch_error!(Runtime, "missing saved input to _trilinear_backward"));
        };
        let mut expansions = [expand1, expand2, expand3];
        let reduce = std::mem::replace(&mut expansions[j], sumdim);
        let [x, y, z] = expansions;
        result[j] = Some(ops::_trilinear::call(a, b, c, x, y, z, reduce, 1)?);
    }
    let [a, b, c] = result;
    Ok((a, b, c))
}

/// Second derivatives of the dense linear backward operator.
pub fn linear_double_backward(
    grads: &[Option<Tensor>],
    input: &Tensor,
    grad: &Tensor,
    weight: &Tensor,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let [gx, gw, gb] = grads else {
        return Err(torch_error!(Runtime, "linear_double_backward expects three output gradients"));
    };
    let dx = gw.as_ref().map(|w| grad.try_matmul(w)).transpose()?;
    let dw = gx
        .as_ref()
        .map(|x| {
            if grad.dim() == 1 {
                ops::unsqueeze::call(grad, 1)?.try_matmul(&ops::unsqueeze::call(x, 0)?)
            } else {
                swap(grad)?.try_matmul(x)
            }
        })
        .transpose()?;
    let mut dg = None;
    if gx.is_some() || gw.is_some() || gb.is_some() {
        let mut total = ops::zeros_like::call(grad, None, None, None, None, None)?;
        if let Some(x) = gx {
            total = total.try_add(&x.try_matmul(&swap(weight)?)?)?;
        }
        if let Some(w) = gw {
            total = total.try_add(&input.try_matmul(&swap(w)?)?)?;
        }
        if let Some(b) = gb {
            total = total.try_add(b)?;
        }
        dg = Some(total);
    }
    Ok((dx, dg, dw))
}
