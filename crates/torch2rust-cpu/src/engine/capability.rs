// SPDX-License-Identifier: BSD-3-Clause

//! Which special instructions the processor has. This is the only place that asks.
//!
//! It plays the role of `compute_cpu_capability` in `aten/src/ATen/native/DispatchStub.cpp`.

use std::sync::OnceLock;

/// Selects a lower level than the processor offers, as `ATEN_CPU_CAPABILITY` does in PyTorch:
/// `default`, `neon`, `sme2` or `avx2`.
pub const CAPABILITY_VARIABLE: &str = "TORCH2RUST_CPU_CAPABILITY";

/// A set of instructions for which there are kernels. The levels of one processor family are
/// ordered; each includes the ones before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuCapability {
    /// No special instructions. It works on every processor.
    Default,
    /// The 128-bit vectors that every 64-bit Arm processor has.
    Neon,
    /// The matrix unit of Apple's M4 and later, with streaming vectors of 512 bits.
    Sme2,
    /// 256-bit vectors with fused multiply-add on x86.
    Avx2,
}

impl CpuCapability {
    pub const ALL: [CpuCapability; 4] =
        [CpuCapability::Default, CpuCapability::Neon, CpuCapability::Sme2, CpuCapability::Avx2];

    /// The name that [`CAPABILITY_VARIABLE`] takes.
    pub const fn name(self) -> &'static str {
        match self {
            CpuCapability::Default => "default",
            CpuCapability::Neon => "neon",
            CpuCapability::Sme2 => "sme2",
            CpuCapability::Avx2 => "avx2",
        }
    }

    /// Whether this processor can run kernels of this level.
    pub fn is_available(self) -> bool {
        static AVAILABLE: OnceLock<[bool; 4]> = OnceLock::new();
        AVAILABLE.get_or_init(|| CpuCapability::ALL.map(detect))[self as usize]
    }
}

fn detect(capability: CpuCapability) -> bool {
    match capability {
        CpuCapability::Default => true,
        CpuCapability::Neon => cfg!(target_arch = "aarch64"),
        CpuCapability::Sme2 => has_sme2(),
        CpuCapability::Avx2 => has_avx2(),
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn has_sme2() -> bool {
    if super::parallel::sysctl_i32(c"hw.optional.arm.FEAT_SME2") != Some(1)
        || super::parallel::sysctl_i32(c"hw.optional.arm.FEAT_SME_F64F64") != Some(1)
    {
        return false;
    }
    let bytes: usize;
    // SAFETY: the processor has SME, which includes `rdsvl`. It only reads the vector length.
    unsafe {
        std::arch::asm!(
            ".arch_extension sme",
            "rdsvl {bytes}, #1",
            bytes = out(reg) bytes,
            options(nomem, nostack, preserves_flags),
        );
    }
    bytes == crate::gemm::STREAMING_VECTOR_BYTES
}

#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
fn has_sme2() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
fn has_avx2() -> bool {
    false
}

/// The level whose kernels are used: the best one of this processor, unless
/// [`CAPABILITY_VARIABLE`] names another one that the processor has. It is decided once.
pub fn get_cpu_capability() -> CpuCapability {
    static CAPABILITY: OnceLock<CpuCapability> = OnceLock::new();
    *CAPABILITY.get_or_init(|| {
        let best = [CpuCapability::Sme2, CpuCapability::Avx2, CpuCapability::Neon]
            .into_iter()
            .find(|capability| capability.is_available())
            .unwrap_or(CpuCapability::Default);
        let Some(value) = std::env::var_os(CAPABILITY_VARIABLE) else { return best };
        let named = CpuCapability::ALL.into_iter().find(|c| value == c.name());
        match named.filter(|capability| capability.is_available()) {
            Some(capability) => capability,
            None => {
                eprintln!(
                    "warning: ignoring {CAPABILITY_VARIABLE}={}, which this processor does not have",
                    value.display()
                );
                best
            }
        }
    })
}
