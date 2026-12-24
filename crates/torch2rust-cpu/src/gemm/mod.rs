// SPDX-License-Identifier: BSD-3-Clause

//! Products of matrices and vectors in plain memory.
//!
//! - [`gemm`] computes `C = alpha * A * B + beta * C` for matrices with any strides, so a transposed
//!   or sliced tensor needs no copy. A matrix with one row or column is a vector and takes a
//!   faster way.
//! - [`bmm`] does the same for many matrices of one size.
//! - [`cpu_blas`] and [`blas_kernel`] have the interface of the original, with raw pointers and
//!   matrices stored by columns.
//!
//! The functions divide the work among the threads of [`crate::engine`] when it is large enough.
//! Called inside a parallel region they stay on their thread. For a given number of threads the
//! result does not depend on timing: a sum is always divided in the same way.
//!
//! A product passes through these layers:
//!
//! 1. `driver` handles special cases, chooses the kernels and divides the product into tasks.
//! 2. `kernel` describes what a set of kernels provides. `sme2`, `neon`, `avx2`,
//!    `avx512` and `portable` are such sets. All but the first share the loops in `simd`.
//! 3. `tuning` holds every size at which the method changes.
//!
//! Convolutions do not go through `driver`. They write the panels of the kernels themselves, with the help
//! of `panels`.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[path = "BlasKernel.rs"]
pub mod blas_kernel;
#[path = "CPUBlas.rs"]
pub mod cpu_blas;
pub(crate) mod driver;
mod kernel;
mod matrix;
#[cfg(target_arch = "aarch64")]
mod neon;
pub(crate) mod panels;
mod portable;
mod simd;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod sme2;
pub mod tuning;
mod vector;

pub use cpu_blas::TransposeType;
pub use matrix::{BatchMut, BatchRef, MatMut, MatRef};

use crate::engine::capability::{CpuCapability, get_cpu_capability};
use driver::BatchPlan;
use kernel::Kernel;
use std::ops::{Add, AddAssign, Mul};
use torch2rust_c10::{Result, torch_check};
use tuning::Shape;
use vector::{MatrixUnit, VectorKernel};

/// Bytes of a vector of the matrix unit, for which its kernels are written.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) const STREAMING_VECTOR_BYTES: usize = 64;

mod private {
    pub trait Sealed {}
}

/// The element types that matrices can be multiplied in.
pub trait Numeric: Copy + PartialEq + Send + Sync + private::Sealed + 'static {
    const ZERO: Self;
    const ONE: Self;

    /// `self + other`. Integers wrap.
    fn plus(self, other: Self) -> Self;
    /// `self * other`. Integers wrap.
    fn times(self, other: Self) -> Self;

    #[doc(hidden)]
    fn product(
        capability: CpuCapability,
        alpha: Self,
        a: MatRef<'_, Self>,
        b: MatRef<'_, Self>,
        beta: Self,
        c: MatMut<'_, Self>,
    ) -> Result<()>;

    /// How to share a batch of `count` products of this shape among threads.
    #[doc(hidden)]
    fn plan_batch(capability: CpuCapability, count: usize, shape: &Shape) -> BatchPlan;
}

/// `f32` or `f64`, the types that have fast kernels.
pub trait Float: Numeric + Add<Output = Self> + AddAssign + Mul<Output = Self> {
    /// The kernels of a level that the processor has, for a product of this shape. A level may leave
    /// shapes that do not suit it to a lower one. Without a shape, the result is its own.
    #[doc(hidden)]
    fn kernel(capability: CpuCapability, shape: Option<&Shape>) -> &'static Kernel<Self>;

    #[doc(hidden)]
    fn vector_kernel(capability: CpuCapability) -> &'static VectorKernel<Self>;

    /// The matrix unit, if the level has one that pays off for this much work.
    #[doc(hidden)]
    fn matrix_unit(capability: CpuCapability, work: usize) -> Option<&'static MatrixUnit<Self>>;
}

macro_rules! float {
    ($ty:ty, $name:ident, $vector_name:ident, $unit_name:ident) => {
        impl private::Sealed for $ty {}

        impl Numeric for $ty {
            const ZERO: $ty = 0.0;
            const ONE: $ty = 1.0;

            fn plus(self, other: $ty) -> $ty {
                self + other
            }

            fn times(self, other: $ty) -> $ty {
                self * other
            }

            fn product(
                capability: CpuCapability,
                alpha: $ty,
                a: MatRef<'_, $ty>,
                b: MatRef<'_, $ty>,
                beta: $ty,
                c: MatMut<'_, $ty>,
            ) -> Result<()> {
                driver::product(capability, alpha, a, b, beta, c)
            }

            fn plan_batch(capability: CpuCapability, count: usize, shape: &Shape) -> BatchPlan {
                BatchPlan::new(&Self::kernel(capability, Some(shape)).tuning, count, shape)
            }
        }

        impl Float for $ty {
            // Only the matrix unit looks at the shape.
            #[cfg_attr(
                not(all(target_arch = "aarch64", target_os = "macos")),
                allow(unused_variables)
            )]
            fn kernel(capability: CpuCapability, shape: Option<&Shape>) -> &'static Kernel<$ty> {
                static PORTABLE: Kernel<$ty> = portable::kernel();
                match capability {
                    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
                    CpuCapability::Sme2
                        if shape.is_none_or(|shape| {
                            shape
                                .suits_matrix_unit::<{ STREAMING_VECTOR_BYTES / size_of::<$ty>() }>(
                                )
                        }) && sme2::is_za_free() =>
                    {
                        &sme2::$name
                    }
                    #[cfg(target_arch = "aarch64")]
                    CpuCapability::Neon | CpuCapability::Sme2 => &neon::$name,
                    #[cfg(target_arch = "x86_64")]
                    CpuCapability::Avx2 => &avx2::$name,
                    #[cfg(target_arch = "x86_64")]
                    CpuCapability::Avx512 => &avx512::$name,
                    _ => &PORTABLE,
                }
            }

            fn vector_kernel(capability: CpuCapability) -> &'static VectorKernel<$ty> {
                static PORTABLE: VectorKernel<$ty> = portable::vector_kernel();
                match capability {
                    #[cfg(target_arch = "aarch64")]
                    CpuCapability::Neon | CpuCapability::Sme2 => &neon::$vector_name,
                    #[cfg(target_arch = "x86_64")]
                    CpuCapability::Avx2 => &avx2::$vector_name,
                    #[cfg(target_arch = "x86_64")]
                    CpuCapability::Avx512 => &avx512::$vector_name,
                    _ => &PORTABLE,
                }
            }

            #[cfg_attr(
                not(all(target_arch = "aarch64", target_os = "macos")),
                allow(unused_variables)
            )]
            fn matrix_unit(
                capability: CpuCapability,
                work: usize,
            ) -> Option<&'static MatrixUnit<$ty>> {
                match capability {
                    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
                    CpuCapability::Sme2
                        if work >= tuning::SME2_MIN_VECTOR_WORK && sme2::is_za_free() =>
                    {
                        Some(&sme2::$unit_name)
                    }
                    _ => None,
                }
            }
        }
    };
}

float!(f32, KERNEL_F32, VECTOR_KERNEL_F32, MATRIX_UNIT_F32);
float!(f64, KERNEL_F64, VECTOR_KERNEL_F64, MATRIX_UNIT_F64);

macro_rules! integer {
    ($($ty:ty)*) => {
        $(
            impl private::Sealed for $ty {}

            impl Numeric for $ty {
                const ZERO: $ty = 0;
                const ONE: $ty = 1;

                fn plus(self, other: $ty) -> $ty {
                    self.wrapping_add(other)
                }

                fn times(self, other: $ty) -> $ty {
                    self.wrapping_mul(other)
                }

                fn product(
                    _capability: CpuCapability,
                    alpha: $ty,
                    a: MatRef<'_, $ty>,
                    b: MatRef<'_, $ty>,
                    beta: $ty,
                    c: MatMut<'_, $ty>,
                ) -> Result<()> {
                    cpu_blas::gemm_core_(alpha, a, b, beta, c);
                    Ok(())
                }

                fn plan_batch(_: CpuCapability, count: usize, shape: &Shape) -> BatchPlan {
                    BatchPlan::new(&tuning::PORTABLE, count, shape)
                }
            }
        )*
    };
}

integer!(u8 i8 i16 i32 i64);

/// `C = alpha * A * B + beta * C`.
///
/// If `beta` is 0, `C` is overwritten whatever it holds, and if `alpha` is 0, `A` and `B` are not
/// read, so NaN in them has no effect. `C` must not overlap `A` or `B`, which references in safe code
/// ensure.
pub fn gemm<T: Numeric>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatMut<'_, T>,
) -> Result<()> {
    check_shapes(a, b, &c)?;
    T::product(get_cpu_capability(), alpha, a, b, beta, c)
}

/// [`gemm`] with the kernels of a given level, for tests and measurements. Fails if the processor
/// does not have the level.
pub fn gemm_with<T: Numeric>(
    capability: CpuCapability,
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatMut<'_, T>,
) -> Result<()> {
    torch_check!(
        capability.is_available(),
        "this processor does not have the capability `{}`",
        capability.name()
    );
    check_shapes(a, b, &c)?;
    T::product(capability, alpha, a, b, beta, c)
}

/// `C = A * B`, or `C += A * B`, with the kernels of a level even where [`gemm_with`] would leave the
/// shape to others. So tests reach every edge of these kernels. The columns of `C` must be adjacent.
#[doc(hidden)]
pub fn gemm_on_own_kernel<T: Float>(
    capability: CpuCapability,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    is_added: bool,
    c: MatMut<'_, T>,
) -> Result<()> {
    torch_check!(capability.is_available());
    torch_check!(c.column_stride() == 1);
    check_shapes(a, b, &c)?;
    driver::multiply(T::kernel(capability, None), T::ONE, a, b, is_added, c)
}

fn check_shapes<T>(a: MatRef<'_, T>, b: MatRef<'_, T>, c: &MatMut<'_, T>) -> Result<()> {
    torch_check!(
        a.columns() == b.rows(),
        "mat1 and mat2 shapes cannot be multiplied ({}x{} and {}x{})",
        a.rows(),
        a.columns(),
        b.rows(),
        b.columns()
    );
    torch_check!(
        a.rows() == c.rows() && b.columns() == c.columns(),
        "Expected a result of {}x{}, but got {}x{}",
        a.rows(),
        b.columns(),
        c.rows(),
        c.columns()
    );
    Ok(())
}

/// [`gemm`] for each matrix of a batch: `C[i] = alpha * A[i] * B[i] + beta * C[i]`.
///
/// The threads share the products if these are small, and work on one product at a time if they are
/// large. If all products use the same `B` and the matrices `A` follow each other, they are
/// computed as one.
pub fn bmm<T: Numeric>(
    alpha: T,
    a: BatchRef<'_, T>,
    b: BatchRef<'_, T>,
    beta: T,
    c: BatchMut<'_, T>,
) -> Result<()> {
    torch_check!(
        a.count() == b.count() && a.count() == c.count(),
        "batch1, batch2 and the result must have the same number of matrices, got {}, {} and {}",
        a.count(),
        b.count(),
        c.count()
    );
    driver::batch(get_cpu_capability(), alpha, a, b, beta, c)
}
