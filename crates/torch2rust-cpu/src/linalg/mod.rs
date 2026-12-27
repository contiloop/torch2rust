// SPDX-License-Identifier: BSD-3-Clause

//! Factorizations of matrices in plain memory.
//!
//! The matrices are stored by columns ([`Mat`]), and what is only read can have any strides ([`View`]).
//! The functions are generic over the four types that LAPACK has ([`Field`]). They know no tensors and
//! return the codes of LAPACK instead of errors.
//!
//! Most of the work is done by the product of matrices in [`crate::gemm`], which also has the threads.
//! The algorithms divide a problem into halves or into blocks until the rest is small. They follow
//!
//! - G. H. Golub and C. F. Van Loan, Matrix Computations, 4th edition, 2013,
//! - N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd edition, 2002,
//! - the LAPACK Working Notes, as far as a file names one.
//!
//! What a user can see follows LAPACK: the signs and phases of reflectors, pivots, and the first index
//! that an error code names.

mod bidiagonal;
mod cholesky;
mod field;
mod hessenberg;
mod ldl;
mod least_squares;
mod lu;
mod matrix;
mod qr;
mod rotations;
mod triangular;
mod tridiagonal;
mod vector;

pub use bidiagonal::svd;
pub use cholesky::{cholesky, cholesky_inverse};
pub use field::{Field, Real};
pub use hessenberg::EigenField;
pub use ldl::{are_pivots as are_ldl_pivots, ldl_factor, ldl_solve};
pub use least_squares::{Driver, least_squares};
pub use lu::{lu_factor, lu_solve};
pub use matrix::{Mat, Owned, View};
pub use qr::{geqrf, orgqr, ormqr};
pub use triangular::{Triangle, solve_left, solve_right};
pub use tridiagonal::eigh;
