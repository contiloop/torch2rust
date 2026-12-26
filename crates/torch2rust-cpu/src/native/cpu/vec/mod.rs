// SPDX-License-Identifier: BSD-3-Clause

//! Vectors of `f32` and `f64`, and the choice of the instructions for them.
//!
//! A kernel is a type that implements [`Kernel`]. Its function is generic over the instructions
//! ([`Isa`]) and is compiled once for each kind. [`with_isa`] calls the one that suits the processor:
//!
//! ```
//! use torch2rust_cpu::native::cpu::vec::{Isa, Kernel, Vectorized, with_isa};
//!
//! /// Replaces each number by its exponential.
//! struct Exp<'a>(&'a mut [f32]);
//!
//! impl Kernel for Exp<'_> {
//!     type Output = ();
//!
//!     #[inline(always)]
//!     fn run<I: Isa>(self) {
//!         for part in self.0.chunks_mut(I::F32::SIZE) {
//!             // SAFETY: the count is the length of the part.
//!             unsafe {
//!                 let x = I::F32::loadu_first(part.as_ptr(), part.len());
//!                 x.exp().storeu_first(part.as_mut_ptr(), part.len());
//!             }
//!         }
//!     }
//! }
//!
//! let mut numbers = [0.0, 1.0, -1.0, f32::NEG_INFINITY, 0.5];
//! with_isa(Exp(&mut numbers));
//! assert_eq!(numbers[..2], [1.0, std::f32::consts::E]);
//! ```
//!
//! Elementwise kernels need not do this themselves; [`super::loops`] has the loops for them.
//!
//! Everything between `run` and the instructions must be `#[inline(always)]`. Otherwise it is
//! compiled without the special instructions and calls each of them as a function. That holds for
//! closures too, which `functional::inlined` marks, and for functions of the standard library that take
//! closures, such as `std::array::from_fn`.

pub(crate) mod complex;
pub(super) mod elementary;
pub mod functional;
mod portable;
pub(crate) mod reduced;
#[cfg(target_arch = "x86_64")]
mod twice;
#[cfg(target_arch = "aarch64")]
#[path = "vec128/vec128.rs"]
mod vec128;
#[cfg(target_arch = "x86_64")]
#[path = "vec256/vec256.rs"]
mod vec256;
mod vec_base;

pub use portable::Portable;
pub use vec_base::{Bits, Isa, MAX_SIZE, Real, Vectorized};
#[cfg(target_arch = "aarch64")]
pub use vec128::Neon;
#[cfg(target_arch = "x86_64")]
pub use vec256::Avx2;

use crate::engine::capability::{CpuCapability, get_cpu_capability};
use torch2rust_c10::{Result, torch_check};

/// Code that is compiled for each kind of vector instructions.
pub trait Kernel {
    type Output;

    /// Mark it `#[inline(always)]`.
    fn run<I: Isa>(self) -> Self::Output;
}

/// Runs a kernel with the instructions of the level that is in use.
#[inline(always)]
pub fn with_isa<K: Kernel>(kernel: K) -> K::Output {
    // SAFETY: the level in use is one that the processor has.
    unsafe { run_on(get_cpu_capability(), kernel) }
}

/// [`with_isa`] for a given level, for tests and measurements. Fails if the processor does not have
/// it.
pub fn with_capability<K: Kernel>(capability: CpuCapability, kernel: K) -> Result<K::Output> {
    torch_check!(
        capability.is_available(),
        "this processor does not have the capability `{}`",
        capability.name()
    );
    // SAFETY: checked above.
    Ok(unsafe { run_on(capability, kernel) })
}

/// # Safety
/// The processor has the capability.
#[inline(always)]
unsafe fn run_on<K: Kernel>(capability: CpuCapability, kernel: K) -> K::Output {
    match capability {
        #[cfg(target_arch = "aarch64")]
        CpuCapability::Neon | CpuCapability::Sme2 => kernel.run::<Neon>(),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the caller vouches for the instructions.
        CpuCapability::Avx2 | CpuCapability::Avx512 => unsafe { run_avx2(kernel) },
        _ => kernel.run::<Portable>(),
    }
}

/// # Safety
/// The processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2<K: Kernel>(kernel: K) -> K::Output {
    kernel.run::<Avx2>()
}

#[cfg(all(test, target_arch = "x86_64", unix))]
mod tests {
    use std::process::Command;

    /// An instruction is a function of the standard library, which only code that is compiled for the
    /// same instructions can inline. One that is left as a function in this program shows that some
    /// code of a kernel is not inlined into [`super::run_avx2`]. It would still be right, but several
    /// times slower.
    #[test]
    fn no_instruction_is_a_function() {
        // So that the program contains every kernel.
        crate::register();
        let program = std::env::current_exe().expect("the system knows this program");
        let Ok(symbols) = Command::new("nm").arg(program).output() else {
            return println!("skipped, because this machine has no `nm`");
        };
        assert!(symbols.status.success(), "{}", String::from_utf8_lossy(&symbols.stderr));
        let symbols = String::from_utf8_lossy(&symbols.stdout);
        // Where tests are compiled with checks, a few loads and stores remain functions. The crate
        // `half` uses those of F16C for single numbers.
        let is_instruction = |line: &&str| {
            line.contains("core_arch")
                && line.contains("_mm")
                && !["load", "store", "f16c"].iter().any(|word| line.contains(word))
        };
        let found: Vec<&str> = symbols.lines().filter(is_instruction).collect();
        assert!(symbols.contains("run_avx2") && found.is_empty(), "{found:#?}");
    }
}
