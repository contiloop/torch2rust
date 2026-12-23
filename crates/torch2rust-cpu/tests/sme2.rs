// SPDX-License-Identifier: BSD-3-Clause

//! The matrix unit under the conditions in which its state could get lost. The registers that the
//! assembly must preserve are checked next to it in `src/gemm/sme2.rs`.
#![cfg(all(target_arch = "aarch64", target_os = "macos"))]

mod common;

use common::{Layout, Matrix, Random, Threads, check_product};
use std::arch::{asm, naked_asm};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use torch2rust_cpu::engine::CpuCapability;

fn has_sme2() -> bool {
    let has_it = CpuCapability::Sme2.is_available();
    if !has_it {
        eprintln!("skipped: this processor has no SME2");
    }
    has_it
}

/// Four times as many threads as cores enter streaming mode, so the system interrupts them in the
/// middle of products and moves them between cores. Each checks every result, and some use the
/// vector registers between products.
#[test]
fn survives_context_switches() {
    if !has_sme2() {
        return;
    }
    let _threads = Threads::set(1);
    let cores = std::thread::available_parallelism().unwrap().get();
    let products = AtomicUsize::new(0);
    let start = Instant::now();
    std::thread::scope(|scope| {
        for user in 0..4 * cores as u64 {
            let products = &products;
            scope.spawn(move || {
                let mut random = Random::new(user);
                let (m, n, k) = (60 + random.below(40), 60 + random.below(80), 200);
                let mut values = |_, _| random.below(9) as f64 - 4.0;
                let a = Matrix::<f32>::new(Layout::Rows, m, k, f32::NAN, &mut values);
                let b = Matrix::<f32>::new(Layout::Columns, k, n, f32::NAN, &mut values);
                let c = Matrix::<f32>::new(Layout::Rows, m, n, f32::NAN, &mut values);
                while start.elapsed() < Duration::from_secs(3) {
                    let context = format!("thread {user}");
                    let scales = (2.0, 1.0);
                    check_product(CpuCapability::Sme2, [&a, &b, &c], scales, true, &context);
                    products.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    let products = products.into_inner();
    assert!(products > 8 * cores, "only {products} products");
}

/// Turns `ZA` on, fills it, and announces in `TPIDR2_EL0` that it holds values, as a C function does
/// before it calls another one (the lazy saving scheme of Arm's procedure call standard). Then calls
/// `function` and returns whether `ZA` is still on and unchanged.
///
/// # Safety
/// The processor has SME with vectors of 64 bytes, and `block` points to a block as the standard
/// describes it: the address of 4096 bytes, and the number of slices to save.
#[unsafe(naked)]
unsafe extern "C" fn call_with_za(function: extern "C" fn(), block: *const [u64; 2]) -> bool {
    naked_asm!(
        r"
        .arch_extension sme
        stp x29, x30, [sp, #-96]!
        stp d8, d9, [sp, #16]
        stp d10, d11, [sp, #32]
        stp d12, d13, [sp, #48]
        stp d14, d15, [sp, #64]
        str x1, [sp, #80]
        mov x9, x0
        smstart
        ptrue p0.b
        mov w12, #0
        mov z0.b, #77
    1:
        mov za0h.b[w12, #0], p0/m, z0.b
        add w12, w12, #1
        cmp w12, #64
        b.ne 1b
        smstop sm
        msr S3_3_C13_C0_5, x1
        blr x9
        msr S3_3_C13_C0_5, xzr
        mrs x9, S3_3_C4_C2_2
        mov w0, #0
        cmp x9, #2
        b.ne 3f
        smstart sm
        ptrue p0.b
        mov w12, #0
    2:
        mov z0.b, p0/m, za0h.b[w12, #0]
        cmpne p1.b, p0/z, z0.b, #0
        mov z1.b, #77
        cmpne p2.b, p0/z, z0.b, z1.b
        b.any 4f
        add w12, w12, #1
        cmp w12, #64
        b.ne 2b
        mov w0, #1
    4:
        smstop
    3:
        ldp d8, d9, [sp, #16]
        ldp d10, d11, [sp, #32]
        ldp d12, d13, [sp, #48]
        ldp d14, d15, [sp, #64]
        ldp x29, x30, [sp], #96
        ret
        "
    )
}

/// C code may call us while it keeps values in `ZA`. They must still be there afterwards, and the
/// product must be right.
#[test]
fn leaves_za_to_a_caller_that_uses_it() {
    extern "C" fn product() {
        let mut random = Random::new(1);
        let mut values = |_, _| random.below(9) as f64 - 4.0;
        let a = Matrix::<f32>::new(Layout::Rows, 70, 80, f32::NAN, &mut values);
        let b = Matrix::<f32>::new(Layout::Rows, 80, 90, f32::NAN, &mut values);
        let c = Matrix::<f32>::new(Layout::Rows, 70, 90, f32::NAN, &mut values);
        check_product(CpuCapability::Sme2, [&a, &b, &c], (1.0, 1.0), true, "with ZA in use");
    }
    if !has_sme2() {
        return;
    }
    let _threads = Threads::set(1);
    let mut save_area = vec![0u8; 64 * 64];
    let block = [save_area.as_mut_ptr() as u64, 64];
    // SAFETY: the processor has the unit, and the block describes the save area.
    assert!(unsafe { call_with_za(product, &block) });
    let state: u64;
    // SAFETY: reading the register changes nothing.
    unsafe { asm!("mrs {}, S3_3_C4_C2_2", out(reg) state) };
    assert_eq!(state, 0);
}
