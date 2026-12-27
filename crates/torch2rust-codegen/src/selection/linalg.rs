// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
mm bmm matmul addmm baddbmm dot mv einsum linear bilinear outer addmm_ baddbmm_
addbmm addbmm_ addr addr_ cdist chain_matmul cholesky cholesky_inverse cholesky_solve cross det geqrf
inner inverse kron linalg_cholesky linalg_cholesky_ex linalg_cond linalg_cross linalg_det
linalg_diagonal linalg_eig linalg_eigh linalg_eigvals linalg_eigvalsh linalg_householder_product
linalg_inv linalg_inv_ex linalg_ldl_factor linalg_ldl_factor_ex linalg_ldl_solve linalg_lstsq
linalg_lu linalg_lu_factor linalg_lu_factor_ex linalg_lu_solve linalg_matmul linalg_matrix_exp
linalg_matrix_norm linalg_matrix_power linalg_matrix_rank linalg_multi_dot linalg_norm linalg_pinv
linalg_qr linalg_slogdet linalg_solve linalg_solve_ex linalg_solve_triangular linalg_svd
linalg_svdvals linalg_tensorinv linalg_tensorsolve linalg_vander linalg_vecdot logdet lu_solve
lu_unpack matrix_H matrix_exp matrix_power nuclear_norm orgqr ormqr pairwise_distance pdist pinverse
qr slogdet svd tensordot trace triangular_solve vdot
";
pub const INTERNAL_OPERATORS: &str = "
linear_backward
addmv addmv_ _addmm_activation _cdist_backward _cdist_forward _cholesky_solve_helper
_compute_linear_combination _euclidean_dist _grouped_mm _int_mm _linalg_check_errors _linalg_det
_linalg_eigh _linalg_eigvals _linalg_slogdet _linalg_solve_ex _linalg_svd _lu_with_info
_pdist_backward _pdist_forward _trilinear linalg__powsum matmul_backward matrix_exp_backward trace_backward
";
// The kernels for GPUs are not written yet.
pub const WITHOUT_GPU_KERNEL: &[&str] = &[
    "_addmm_activation",
    "_cdist_backward",
    "_cdist_forward",
    "_cholesky_solve_helper",
    "_compute_linear_combination",
    "_grouped_mm",
    "_int_mm",
    "_linalg_det",
    "_linalg_eigh",
    "_linalg_eigvals",
    "_linalg_slogdet",
    "_linalg_solve_ex",
    "_linalg_svd",
    "_pdist_backward",
    "_pdist_forward",
    "addbmm",
    "addbmm_",
    "addr",
    "cholesky",
    "cholesky_inverse",
    "geqrf",
    "linalg__powsum",
    "linalg_cholesky_ex",
    "linalg_cross",
    "linalg_eig",
    "linalg_eigvals",
    "linalg_householder_product",
    "linalg_inv_ex",
    "linalg_ldl_factor_ex",
    "linalg_ldl_solve",
    "linalg_lstsq",
    "linalg_lu",
    "linalg_lu_factor_ex",
    "linalg_lu_solve",
    "linalg_matrix_exp",
    "linalg_qr",
    "linalg_solve_triangular",
    "lu_unpack",
    "ormqr",
    "trace",
    "triangular_solve",
    "vdot",
];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (87, 184, 0);
