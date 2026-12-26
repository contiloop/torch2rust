// SPDX-License-Identifier: BSD-3-Clause

//! Conversions for rows of reduced floats. Input and output have the same length.
//! Strided rows are gathered before conversion, so a tail never needs padding.

use crate::engine::{CpuCapability, get_cpu_capability};
use torch2rust_c10::{bf16, f16};

pub fn widen(input: &[u16], output: &mut [f32], bfloat: bool) {
    assert_eq!(input.len(), output.len());
    if bfloat {
        for (x, y) in input.iter().zip(output) {
            *y = f32::from_bits(u32::from(*x) << 16);
        }
        return;
    }
    let n = blocks::<true>(input.as_ptr().cast_mut(), output.as_mut_ptr(), input.len());
    for (x, y) in input[n..].iter().zip(&mut output[n..]) {
        *y = f16::from_bits(*x).to_f32();
    }
}

pub fn narrow(input: &[f32], output: &mut [u16], bfloat: bool) {
    assert_eq!(input.len(), output.len());
    if bfloat {
        for (x, y) in input.iter().zip(output) {
            *y = bf16::from_f32(*x).to_bits();
        }
        return;
    }
    let n = blocks::<false>(output.as_mut_ptr(), input.as_ptr().cast_mut(), input.len());
    for (x, y) in input[n..].iter().zip(&mut output[n..]) {
        *y = f16::from_f32(*x).to_bits();
    }
}

// The const direction selects the only writable pointer. Both slices have len elements.
fn blocks<const LOAD: bool>(half: *mut u16, float: *mut f32, len: usize) -> usize {
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    if matches!(get_cpu_capability(), CpuCapability::Neon | CpuCapability::Sme2) {
        while i + 4 <= len {
            // SAFETY: ARM64 NEON provides both conversions. A block has four elements
            // in each disjoint slice, and only the destination is written.
            unsafe {
                if LOAD {
                    std::arch::asm!("ldr d0, [{src}]", "fcvtl v0.4s, v0.4h", "str q0, [{dst}]",
                        src = in(reg) half.add(i), dst = in(reg) float.add(i), out("v0") _, options(nostack, preserves_flags));
                } else {
                    std::arch::asm!("ldr q0, [{src}]", "fcvtn v0.4h, v0.4s", "str d0, [{dst}]",
                        src = in(reg) float.add(i), dst = in(reg) half.add(i), out("v0") _, options(nostack, preserves_flags));
                }
            }
            i += 4;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let capability = get_cpu_capability();
        if capability == CpuCapability::Avx512 {
            while i + 16 <= len {
                // SAFETY: the selected CPU has AVX-512F. Both slices have 16 elements here.
                unsafe {
                    if LOAD {
                        _mm512_storeu_ps(
                            float.add(i),
                            _mm512_cvtph_ps(_mm256_loadu_si256(half.add(i).cast())),
                        );
                    } else {
                        _mm256_storeu_si256(
                            half.add(i).cast(),
                            _mm512_cvtps_ph::<0>(_mm512_loadu_ps(float.add(i))),
                        );
                    }
                }
                i += 16;
            }
        }
        if matches!(capability, CpuCapability::Avx2 | CpuCapability::Avx512)
            && is_x86_feature_detected!("f16c")
        {
            while i + 8 <= len {
                // SAFETY: AVX and F16C were detected. Both slices have eight elements here.
                unsafe {
                    if LOAD {
                        _mm256_storeu_ps(
                            float.add(i),
                            _mm256_cvtph_ps(_mm_loadu_si128(half.add(i).cast())),
                        );
                    } else {
                        _mm_storeu_si128(
                            half.add(i).cast(),
                            _mm256_cvtps_ph::<0>(_mm256_loadu_ps(float.add(i))),
                        );
                    }
                }
                i += 8;
            }
        }
    }
    i
}
