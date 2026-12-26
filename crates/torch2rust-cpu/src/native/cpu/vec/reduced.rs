// SPDX-License-Identifier: BSD-3-Clause

//! Conversions for rows of reduced floats. Input and output have the same length.
//! Strided rows are gathered before conversion, so a tail never needs padding.

use crate::engine::{CpuCapability, get_cpu_capability};
use torch2rust_c10::{bf16, f16};

pub fn widen(input: &[u16], output: &mut [f32], bfloat: bool) {
    assert_eq!(input.len(), output.len());
    let n = blocks::<true>(input.as_ptr().cast_mut(), output.as_mut_ptr(), input.len(), bfloat);
    for (x, y) in input[n..].iter().zip(&mut output[n..]) {
        *y = if bfloat { bf16::from_bits(*x).to_f32() } else { f16::from_bits(*x).to_f32() };
    }
}

pub fn narrow(input: &[f32], output: &mut [u16], bfloat: bool) {
    assert_eq!(input.len(), output.len());
    let n = blocks::<false>(output.as_mut_ptr(), input.as_ptr().cast_mut(), input.len(), bfloat);
    for (x, y) in input[n..].iter().zip(&mut output[n..]) {
        *y = if bfloat { bf16::from_f32(*x).to_bits() } else { f16::from_f32(*x).to_bits() };
    }
}

// For bfloat16 add 0x7fff plus the low bit of the retained word before
// truncation (round to nearest even). Quiet NaNs before truncating them,
// otherwise a payload entirely in the discarded bits can become infinity.
// The const direction selects the only writable pointer. Both slices have len elements.
fn blocks<const LOAD: bool>(half: *mut u16, float: *mut f32, len: usize, bfloat: bool) -> usize {
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    if matches!(get_cpu_capability(), CpuCapability::Neon | CpuCapability::Sme2) {
        while i + 4 <= len {
            // SAFETY: ARM64 NEON provides both conversions. A block has four elements
            // in each disjoint slice, and only the destination is written.
            unsafe {
                use std::arch::aarch64::*;
                if bfloat && LOAD {
                    let lanes = vmovl_u16(vld1_u16(half.add(i)));
                    vst1q_u32(float.add(i).cast(), vshlq_n_u32::<16>(lanes));
                } else if bfloat {
                    let bits = vld1q_u32(float.add(i).cast());
                    let nan = vcgtq_u32(
                        vandq_u32(bits, vdupq_n_u32(0x7fffffff)),
                        vdupq_n_u32(0x7f800000),
                    );
                    let odd = vandq_u32(vshrq_n_u32::<16>(bits), vdupq_n_u32(1));
                    let rounded = vaddq_u32(bits, vaddq_u32(odd, vdupq_n_u32(0x7fff)));
                    let quiet = vorrq_u32(bits, vdupq_n_u32(0x400000));
                    vst1_u16(half.add(i), vshrn_n_u32::<16>(vbslq_u32(nan, quiet, rounded)));
                } else if LOAD {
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
        let capability = get_cpu_capability();
        if capability == CpuCapability::Avx512 {
            // SAFETY: the engine checks AVX-512F. Each block fits both slices.
            i = unsafe { avx512::<LOAD>(half, float, len, bfloat) };
        }
        if matches!(capability, CpuCapability::Avx2 | CpuCapability::Avx512)
            && is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C are available. Continue after complete blocks.
            i += unsafe { avx2::<LOAD>(half.add(i), float.add(i), len - i, bfloat) };
        }
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512<const LOAD: bool>(
    half: *mut u16,
    float: *mut f32,
    len: usize,
    bfloat: bool,
) -> usize {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 16 <= len {
        // SAFETY: the selected CPU has AVX-512F. Both slices have 16 elements here.
        unsafe {
            if bfloat && LOAD {
                let lanes = _mm512_cvtepu16_epi32(_mm256_loadu_si256(half.add(i).cast()));
                _mm512_storeu_si512(float.add(i).cast(), _mm512_slli_epi32::<16>(lanes));
            } else if bfloat {
                let bits = _mm512_loadu_si512(float.add(i).cast());
                let abs = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff));
                let nan = _mm512_cmpgt_epi32_mask(abs, _mm512_set1_epi32(0x7f800000));
                let odd = _mm512_and_si512(_mm512_srli_epi32::<16>(bits), _mm512_set1_epi32(1));
                let rounded =
                    _mm512_add_epi32(bits, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff)));
                let quiet = _mm512_or_si512(bits, _mm512_set1_epi32(0x400000));
                let words = _mm512_srli_epi32::<16>(_mm512_mask_blend_epi32(nan, rounded, quiet));
                _mm256_storeu_si256(half.add(i).cast(), _mm512_cvtepi32_epi16(words));
            } else if LOAD {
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
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn avx2<const LOAD: bool>(
    half: *mut u16,
    float: *mut f32,
    len: usize,
    bfloat: bool,
) -> usize {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: AVX2 and, for half, F16C were detected. Both slices have eight elements here.
        unsafe {
            if bfloat && LOAD {
                let lanes = _mm256_cvtepu16_epi32(_mm_loadu_si128(half.add(i).cast()));
                _mm256_storeu_si256(float.add(i).cast(), _mm256_slli_epi32::<16>(lanes));
            } else if bfloat {
                let bits = _mm256_loadu_si256(float.add(i).cast());
                let abs = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
                let nan = _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f800000));
                let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
                let rounded =
                    _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff)));
                let quiet = _mm256_or_si256(bits, _mm256_set1_epi32(0x400000));
                let words = _mm256_srli_epi32::<16>(_mm256_blendv_epi8(rounded, quiet, nan));
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(words),
                    _mm256_extracti128_si256::<1>(words),
                );
                _mm_storeu_si128(half.add(i).cast(), packed);
            } else if LOAD {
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
    i
}
