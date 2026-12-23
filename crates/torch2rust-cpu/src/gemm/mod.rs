// SPDX-License-Identifier: BSD-3-Clause

//! Products of matrices and vectors in plain memory.

mod driver;
mod kernel;
mod matrix;
#[cfg(target_arch = "aarch64")]
mod neon;
mod portable;
mod simd;
mod vector;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod sme2;
pub mod tuning;

pub use matrix::{MatMut, MatRef};

use crate::engine::capability::{CpuCapability, get_cpu_capability};
use kernel::Kernel;
use vector::VectorKernel;
use std::ops::{Add, AddAssign, Mul};
use torch2rust_c10::{Result, torch_check};

/// The vector length of the matrix unit, for which the kernels are written.
pub const STREAMING_VECTOR_BYTES: usize = 64;

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// `f32` or `f64`, the types that have fast kernels.
pub trait Float:
    Copy
    + PartialEq
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Mul<Output = Self>
    + private::Sealed
    + 'static
{
    const ZERO: Self;
    const ONE: Self;

    /// The kernels of a level that the processor has, for a product of this many multiplications.
    #[doc(hidden)]
    fn kernel(capability: CpuCapability, work: usize) -> &'static Kernel<Self>;

    #[doc(hidden)]
    fn vector_kernel(capability: CpuCapability) -> &'static VectorKernel<Self>;
}

macro_rules! float {
    ($ty:ty, $name:ident, $vector_name:ident) => {
        impl Float for $ty {
            const ZERO: $ty = 0.0;
            const ONE: $ty = 1.0;

            fn kernel(capability: CpuCapability, work: usize) -> &'static Kernel<$ty> {
                static PORTABLE: Kernel<$ty> = portable::kernel();
                match capability {
                    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
                    CpuCapability::Sme2 if work >= tuning::SME2_MIN_WORK && sme2::is_za_free() => {
                        &sme2::$name
                    }
                    #[cfg(target_arch = "aarch64")]
                    CpuCapability::Neon | CpuCapability::Sme2 => &neon::$name,
                    _ => &PORTABLE,
                }
            }

            fn vector_kernel(capability: CpuCapability) -> &'static VectorKernel<$ty> {
                static PORTABLE: VectorKernel<$ty> = portable::vector_kernel();
                match capability {
                    #[cfg(target_arch = "aarch64")]
                    CpuCapability::Neon | CpuCapability::Sme2 => &neon::$vector_name,
                    _ => &PORTABLE,
                }
            }
        }
    };
}

float!(f32, KERNEL_F32, VECTOR_KERNEL_F32);
float!(f64, KERNEL_F64, VECTOR_KERNEL_F64);

pub fn gemm<T: Float>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatMut<'_, T>,
) -> Result<()> {
    gemm_with(get_cpu_capability(), alpha, a, b, beta, c)
}

pub fn gemm_with<T: Float>(
    capability: CpuCapability,
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatMut<'_, T>,
) -> Result<()> {
    torch_check!(capability.is_available(), "no {}", capability.name());
    torch_check!(
        a.columns() == b.rows() && a.rows() == c.rows() && b.columns() == c.columns(),
        "mat1 and mat2 shapes cannot be multiplied ({}x{} and {}x{})",
        a.rows(),
        a.columns(),
        b.rows(),
        b.columns()
    );
    driver::product(capability, alpha, a, b, beta, c)
}
