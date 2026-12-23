// SPDX-License-Identifier: BSD-3-Clause

//! Block kernels for Arm's Scalable Matrix Extension 2, with a streaming vector length of 512 bits.
//!
//! The outer product instruction `fmopa` adds column times row to a square tile of the `ZA`
//! storage. On Apple's M4 it has a latency of four cycles and one starts every cycle, so a kernel
//! must keep four tiles busy to reach the peak. The same four tiles serve three shapes, measured
//! in vectors of rows and columns: 1x4, 2x2 and 4x1. The first is the usual one, because the
//! packed layouts it needs are written with whole registers. The others take the last columns of a
//! block, where a 1x4 kernel would leave tiles empty. A block that fits into one tile uses the four
//! for successive values of `k`.
//!
//! What the unit does well shaped the rest (measured on an M4 Pro at 3.9 GHz):
//! - It loads four vectors in one cycle but stores one vector per cycle. So a tile is written once
//!   per block of `k`, and operands that can be read in place are not packed.
//! - Arithmetic on ordinary vectors is slow (one instruction per four cycles), while the
//!   instructions that accumulate into a group of four `ZA` vectors handle four vectors per cycle.
//!   Adding the old `C` and scaling by `alpha` therefore happen inside `ZA`.
//! - Entering and leaving streaming mode costs 9 ns together, so one call computes a whole block.
//!
//! `smstart` and `smstop` clear every vector and predicate register. The functions save `d8` to
//! `d15`, which belong to the caller, and everything between the two instructions is one piece of
//! assembly, because the compiler must not place its own vector code there.
//!
//! Loads fill the lanes that a predicate leaves out with zeros, and the products of those lanes
//! land in parts of `ZA` that are never stored. So the outer products need no predicate, and a NaN
//! that they produce there does no harm.

use super::kernel::{Block, Kernel, Pack, pack_any, padded_k};
use super::tuning::{SME2_F32, SME2_F64};
use super::vector::{DotProduct, MatrixUnit, VectorProduct};
use std::arch::naked_asm;

/// Bytes of a vector in streaming mode. The kernels are written for this length only.
pub const STREAMING_VECTOR_BYTES: usize = 64;

/// Bytes between lanes up to which `transpose_wide` is faster than `transpose`. It reads from all
/// lanes of a panel in turn, and with 4 KiB between them they compete for the same places in the
/// cache.
const MAX_WIDE_STRIDE: usize = 4096;

/// `enter` saves what the caller owns, `leave` ends streaming mode, restores and returns.
macro_rules! frame_macros {
    () => {
        r"
        .arch_extension sme2
        .arch_extension sme-f64f64
        .macro enter
        stp d8, d9, [sp, #-160]!
        stp d10, d11, [sp, #16]
        stp d12, d13, [sp, #32]
        stp d14, d15, [sp, #48]
        stp x19, x20, [sp, #64]
        stp x21, x22, [sp, #80]
        stp x23, x24, [sp, #96]
        stp x25, x26, [sp, #112]
        stp x27, x28, [sp, #128]
        stp x29, x30, [sp, #144]
        .endm
        .macro leave
        smstop
        ldp d10, d11, [sp, #16]
        ldp d12, d13, [sp, #32]
        ldp d14, d15, [sp, #48]
        ldp x19, x20, [sp, #64]
        ldp x21, x22, [sp, #80]
        ldp x23, x24, [sp, #96]
        ldp x25, x26, [sp, #112]
        ldp x27, x28, [sp, #128]
        ldp x29, x30, [sp, #144]
        ldp d8, d9, [sp], #160
        ret
        .endm
        "
    };
}

/// The assembly of the block kernel. `T` is the element suffix, `L` the logarithm of the element
/// size, `VL` the elements per vector, which is also the number of rows of a tile, `TILES` the
/// number of tiles of this type, which is also the distance in `ZA` between two rows of a tile,
/// and `G` a quarter of `VL`.
///
/// `za.T[w8, t, vgx4]` with `w8 = i * TILES` names the rows `i`, `i + G`, `i + 2G` and `i + 3G` of
/// tile `t`. `za0h.b[w12, 0:3]` with `w12 = i * TILES` names row `i` of the tiles 0 to 3.
macro_rules! block_macros {
    () => {
        r"
        // Multiplies the whole ZA storage by alpha, unless alpha is 1.
        .macro scale T
        cbz x23, 1f
        mov z15.d, z31.d
        mov w8, #0
    2:
        .irp v, 0, 1, 2, 3, 4, 5, 6, 7
        mov {{z4.d-z7.d}}, za.d[w8, \v, vgx4]
        mov za.d[w8, \v, vgx4], {{z24.d-z27.d}}
        fmla za.\T[w8, \v, vgx4], {{z4.\T-z7.\T}}, z15.\T
        .endr
        add w8, w8, #8
        cmp w8, #16
        b.ne 2b
    1:
        .endm

        // Starts the walk over the rows i, i + G, i + 2G, ... of C, where i is x14.
        .macro first_row done
        madd x15, x14, x21, x26
        mov x13, x14
        cmp x13, x24
        b.hs \done
        .endm

        // Goes to the next row of the walk, or to `done` past the last row of C. The registers
        // that are not loaded then add old values to rows of ZA that are never stored.
        .macro next_row G, done
        add x13, x13, #\G
        add x15, x15, x27
        cmp x13, x24
        b.hs \done
        .endm

        .macro load_c2 T, W, first, second, G, done
        ld1\W {{z\first\().\T, z\second\().\T}}, pn9/z, [x15]
        next_row \G, \done
        .endm

        .macro load_c1 T, W, first, G, done
        ld1\W {{z\first\().\T}}, p5/z, [x15]
        next_row \G, \done
        .endm

        // Stores tile t of a 4x1 kernel and goes to `done` after the last row of C.
        .macro store_tile t, T, W, VL, done
        mov w12, #0
    1:
        mov {{z0.\T-z3.\T}}, za\t\()h.\T[w12, 0:3]
        store_row 0, \T, \W, \done
        store_row 1, \T, \W, \done
        store_row 2, \T, \W, \done
        store_row 3, \T, \W, \done
        add w12, w12, #4
        cmp w12, #\VL
        b.ne 1b
        .endm

        .macro store_row v, T, W, done
        st1\W {{z\v\().\T}}, p5, [x26]
        add x26, x26, x21
        subs x24, x24, #1
        b.eq \done
        .endm

        // Fetches the rows of C below the current tile, which the next tile updates. Computing a tile
        // takes long enough for them to arrive.
        .macro fetch_next_tile VL
        ldr x13, [x0, #120]
        cbz x13, 2f
        madd x14, x28, x21, x26
        mov x13, #\VL
    1:
        prfm pstl2keep, [x14]
        prfm pstl2keep, [x14, #128]
        prfm pstl2keep, [x14, #248]
        add x14, x14, x21
        subs x13, x13, #1
        b.ne 1b
    2:
        .endm

        // Loads a row of B and a column of A and goes to the next k.
        .macro load_pair b, a, T, W
        ld1\W {{z\b\().\T}}, p5/z, [x11]
        ld1\W {{z\a\().\T}}, p1/z, [x10]
        add x11, x11, x9
        add x10, x10, x5
        .endm

        // Sets x13 to the number of rows that the first tile holds.
        .macro rows_of_tile VL
        cmp x24, #\VL
        csel x13, x24, x28, lo
        .endm

        .macro block T, W, L, VL, TILES, G
        // x1 rows, x2 columns left, x3 k, x4 A, x5 bytes per k in A, x6 elements per panel of A
        // (x16 two, x17 three panels), x7 B, x9 bytes per k in B, x19 bytes per panel of B, x20 C,
        // x21 bytes per row of C, x22 whether to add to C, x23 whether alpha differs from 1.
        // Per tile: x24 rows left, x25 its panel of A, x26 its first row of C.
        ldp x1, x2, [x0]
        ldp x3, x4, [x0, #16]
        ldp x5, x6, [x0, #32]
        ldp x7, x9, [x0, #48]
        ldp x19, x20, [x0, #64]
        ldp x21, x22, [x0, #80]
        ldr x23, [x0, #96]
        lsl x5, x5, #\L
        lsl x9, x9, #\L
        lsl x19, x19, #\L
        lsl x21, x21, #\L
        lsl x16, x6, #1
        add x17, x16, x6
        lsl x27, x21, #(2 - (\L - 2))
        mov x28, #\VL
        lsl x29, x28, #1
        add x30, x29, x28
        smstart
        ptrue p0.\T
        ld1r\W {{z31.\T}}, p0/z, [x0, #104]
        mov z24.d, #0
        mov z25.d, #0
        mov z26.d, #0
        mov z27.d, #0

    100:
        mov x24, x1
        mov x25, x4
        mov x26, x20
        cmp x2, #\VL
        b.hi 110f
        cmp x1, #\VL
        b.hi 400f
        b 600f
    110:
        cmp x2, #(3 * \VL)
        b.ls 300f

        // 1x4: tile t holds the columns of vector t.
        whilelt pn9.\T, xzr, x2, vlx4
    200:
        fetch_next_tile \VL
        whilelt p1.\T, xzr, x24
        mov x10, x25
        mov x11, x7
        mov x13, x3
        zero {{za}}
    210:
        ld1\W {{z0.\T-z3.\T}}, pn9/z, [x11]
        ld1\W {{z4.\T}}, p1/z, [x10]
        add x11, x11, x9
        add x10, x10, x5
        fmopa za0.\T, p0/m, p0/m, z4.\T, z0.\T
        fmopa za1.\T, p0/m, p0/m, z4.\T, z1.\T
        fmopa za2.\T, p0/m, p0/m, z4.\T, z2.\T
        fmopa za3.\T, p0/m, p0/m, z4.\T, z3.\T
        subs x13, x13, #1
        b.ne 210b
        scale \T
        cbz x22, 250f
        mov x14, #0
        mov w8, #0
    230:
        first_row 240f
        ld1\W {{z0.\T, z4.\T, z8.\T, z12.\T}}, pn9/z, [x15]
        next_row \G, 240f
        ld1\W {{z1.\T, z5.\T, z9.\T, z13.\T}}, pn9/z, [x15]
        next_row \G, 240f
        ld1\W {{z2.\T, z6.\T, z10.\T, z14.\T}}, pn9/z, [x15]
        next_row \G, 240f
        ld1\W {{z3.\T, z7.\T, z11.\T, z15.\T}}, pn9/z, [x15]
    240:
        fadd za.\T[w8, 0, vgx4], {{z0.\T-z3.\T}}
        fadd za.\T[w8, 1, vgx4], {{z4.\T-z7.\T}}
        fadd za.\T[w8, 2, vgx4], {{z8.\T-z11.\T}}
        fadd za.\T[w8, 3, vgx4], {{z12.\T-z15.\T}}
        add w8, w8, #\TILES
        add x14, x14, #1
        cmp x14, #\G
        b.ne 230b
    250:
        rows_of_tile \VL
        mov w12, #0
    260:
        mov {{z0.b-z3.b}}, za0h.b[w12, 0:3]
        st1\W {{z0.\T-z3.\T}}, pn9, [x26]
        add x26, x26, x21
        add w12, w12, #\TILES
        subs x13, x13, #1
        b.ne 260b
        add x25, x25, x6, lsl #\L
        subs x24, x24, #\VL
        b.hi 200b
        b 500f

        // 2x2: tiles 0 and 1 hold the first vector of rows, tiles 2 and 3 the second. A third vector
        // of columns is left to a 4x1 kernel.
    300:
        whilelt pn9.\T, xzr, x2, vlx2
    305:
        whilelt p1.\T, xzr, x24
        whilelt p2.\T, x28, x24
        mov x10, x25
        mov x11, x7
        mov x13, x3
        zero {{za}}
    310:
        ld1\W {{z0.\T-z1.\T}}, pn9/z, [x11]
        ld1\W {{z4.\T}}, p1/z, [x10]
        ld1\W {{z5.\T}}, p2/z, [x10, x6, lsl #\L]
        add x11, x11, x9
        add x10, x10, x5
        fmopa za0.\T, p0/m, p0/m, z4.\T, z0.\T
        fmopa za1.\T, p0/m, p0/m, z4.\T, z1.\T
        fmopa za2.\T, p0/m, p0/m, z5.\T, z0.\T
        fmopa za3.\T, p0/m, p0/m, z5.\T, z1.\T
        subs x13, x13, #1
        b.ne 310b
        scale \T
        cbz x22, 350f
        mov x14, #0
        mov w8, #0
    330:
        first_row 340f
        load_c2 \T, \W, 0, 8, \G, 340f
        load_c2 \T, \W, 1, 9, \G, 340f
        load_c2 \T, \W, 2, 10, \G, 340f
        load_c2 \T, \W, 3, 11, \G, 340f
        load_c2 \T, \W, 4, 12, \G, 340f
        load_c2 \T, \W, 5, 13, \G, 340f
        load_c2 \T, \W, 6, 14, \G, 340f
        load_c2 \T, \W, 7, 15, \G, 340f
    340:
        fadd za.\T[w8, 0, vgx4], {{z0.\T-z3.\T}}
        fadd za.\T[w8, 1, vgx4], {{z8.\T-z11.\T}}
        fadd za.\T[w8, 2, vgx4], {{z4.\T-z7.\T}}
        fadd za.\T[w8, 3, vgx4], {{z12.\T-z15.\T}}
        add w8, w8, #\TILES
        add x14, x14, #1
        cmp x14, #\G
        b.ne 330b
    350:
        rows_of_tile \VL
        subs x14, x24, #\VL
        csel x14, x14, xzr, hi
        madd x15, x28, x21, x26
        mov w12, #0
    360:
        mov {{z0.b-z3.b}}, za0h.b[w12, 0:3]
        st1\W {{z0.\T-z1.\T}}, pn9, [x26]
        add x26, x26, x21
        cbz x14, 365f
        st1\W {{z2.\T-z3.\T}}, pn9, [x15]
        add x15, x15, x21
        sub x14, x14, #1
    365:
        add w12, w12, #\TILES
        subs x13, x13, #1
        b.ne 360b
        madd x26, x28, x21, x26
        add x25, x25, x16, lsl #\L
        subs x24, x24, #(2 * \VL)
        b.hi 305b
        cmp x2, #(2 * \VL)
        b.ls 500f
        add x7, x7, #128
        add x20, x20, #128
        sub x2, x2, #(2 * \VL)
        b 100b

        // 4x1: tile t holds the rows of vector t.
    400:
        whilelt p5.\T, xzr, x2
    405:
        whilelt p1.\T, xzr, x24
        whilelt p2.\T, x28, x24
        whilelt p3.\T, x29, x24
        whilelt p4.\T, x30, x24
        mov x10, x25
        mov x11, x7
        mov x13, x3
        zero {{za}}
    410:
        ld1\W {{z0.\T}}, p5/z, [x11]
        ld1\W {{z4.\T}}, p1/z, [x10]
        ld1\W {{z5.\T}}, p2/z, [x10, x6, lsl #\L]
        ld1\W {{z6.\T}}, p3/z, [x10, x16, lsl #\L]
        ld1\W {{z7.\T}}, p4/z, [x10, x17, lsl #\L]
        add x11, x11, x9
        add x10, x10, x5
        fmopa za0.\T, p0/m, p0/m, z4.\T, z0.\T
        fmopa za1.\T, p0/m, p0/m, z5.\T, z0.\T
        fmopa za2.\T, p0/m, p0/m, z6.\T, z0.\T
        fmopa za3.\T, p0/m, p0/m, z7.\T, z0.\T
        subs x13, x13, #1
        b.ne 410b
    420:
        scale \T
        cbz x22, 450f
        mov x14, #0
        mov w8, #0
    430:
        first_row 440f
        load_c1 \T, \W, 0, \G, 440f
        load_c1 \T, \W, 1, \G, 440f
        load_c1 \T, \W, 2, \G, 440f
        load_c1 \T, \W, 3, \G, 440f
        load_c1 \T, \W, 4, \G, 440f
        load_c1 \T, \W, 5, \G, 440f
        load_c1 \T, \W, 6, \G, 440f
        load_c1 \T, \W, 7, \G, 440f
        load_c1 \T, \W, 8, \G, 440f
        load_c1 \T, \W, 9, \G, 440f
        load_c1 \T, \W, 10, \G, 440f
        load_c1 \T, \W, 11, \G, 440f
        load_c1 \T, \W, 12, \G, 440f
        load_c1 \T, \W, 13, \G, 440f
        load_c1 \T, \W, 14, \G, 440f
        load_c1 \T, \W, 15, \G, 440f
    440:
        fadd za.\T[w8, 0, vgx4], {{z0.\T-z3.\T}}
        fadd za.\T[w8, 1, vgx4], {{z4.\T-z7.\T}}
        fadd za.\T[w8, 2, vgx4], {{z8.\T-z11.\T}}
        fadd za.\T[w8, 3, vgx4], {{z12.\T-z15.\T}}
        add w8, w8, #\TILES
        add x14, x14, #1
        cmp x14, #\G
        b.ne 430b
    450:
        store_tile 0, \T, \W, \VL, 500f
        store_tile 1, \T, \W, \VL, 500f
        store_tile 2, \T, \W, \VL, 500f
        store_tile 3, \T, \W, \VL, 500f
        add x25, x25, x16, lsl #(\L + 1)
        b 405b

        // 1x1: a single tile would wait for the last product to finish. So each of four successive
        // values of k has its own tile, and the tiles are added in the end.
    600:
        whilelt p5.\T, xzr, x2
        whilelt p1.\T, xzr, x24
        mov x10, x25
        mov x11, x7
        zero {{za}}
        subs x13, x3, #4
        b.lo 620f
    610:
        load_pair 0, 4, \T, \W
        load_pair 1, 5, \T, \W
        load_pair 2, 6, \T, \W
        load_pair 3, 7, \T, \W
        fmopa za0.\T, p0/m, p0/m, z4.\T, z0.\T
        fmopa za1.\T, p0/m, p0/m, z5.\T, z1.\T
        fmopa za2.\T, p0/m, p0/m, z6.\T, z2.\T
        fmopa za3.\T, p0/m, p0/m, z7.\T, z3.\T
        subs x13, x13, #4
        b.hs 610b
    620:
        adds x13, x13, #4
        b.eq 640f
    630:
        load_pair 0, 4, \T, \W
        fmopa za0.\T, p0/m, p0/m, z4.\T, z0.\T
        subs x13, x13, #1
        b.ne 630b
    640:
        mov w8, #0
    650:
        mov {{z4.d-z7.d}}, za.d[w8, 1, vgx4]
        mov {{z8.d-z11.d}}, za.d[w8, 2, vgx4]
        mov {{z12.d-z15.d}}, za.d[w8, 3, vgx4]
        fadd za.\T[w8, 0, vgx4], {{z4.\T-z7.\T}}
        fadd za.\T[w8, 0, vgx4], {{z8.\T-z11.\T}}
        fadd za.\T[w8, 0, vgx4], {{z12.\T-z15.\T}}
        add w8, w8, #\TILES
        cmp w8, #16
        b.ne 650b
        // From here on it is a 4x1 kernel whose only rows are in tile 0.
        b 420b

    500:
        add x7, x7, x19
        add x20, x20, x28, lsl #(2 + \L)
        subs x2, x2, x28, lsl #2
        b.hi 100b
        .endm
        "
    };
}

/// The assembly of the packing functions, with the parameters of the block kernel.
macro_rules! pack_macros {
    () => {
        r"
        .macro load_lane q0, q1, q2, q3, T, W
        ld1\W {{z\q0\().\T, z\q1\().\T, z\q2\().\T, z\q3\().\T}}, pn9/z, [x13]
        subs x14, x14, #1
        csel x15, x2, xzr, gt
        add x13, x13, x15
        .endm

        // Writes the columns of tile t, each of which holds all lanes for one k. The last four may
        // reach past the last k, for which the destination has room.
        .macro store_square t, T, W, VL, done
        mov w12, #0
    1:
        mov {{z0.\T-z3.\T}}, za\t\()v.\T[w12, 0:3]
        cmp x6, #64
        b.ne 2f
        st1\W {{z0.\T-z3.\T}}, pn8, [x11]
        add x11, x11, x6, lsl #2
        b 3f
    2:
        st1\W {{z0.\T}}, p0, [x11]
        add x11, x11, x6
        st1\W {{z1.\T}}, p0, [x11]
        add x11, x11, x6
        st1\W {{z2.\T}}, p0, [x11]
        add x11, x11, x6
        st1\W {{z3.\T}}, p0, [x11]
        add x11, x11, x6
    3:
        subs x9, x9, #4
        b.ls \done
        add w12, w12, #4
        cmp w12, #\VL
        b.ne 1b
        .endm

        // Loads the lanes v to v + 3 of each tile t, which start at x10, x11, x13 and x14.
        .macro load_lanes T, W, base, z0, z1, z2, z3
        ld1\W {{z\z0\().\T}}, p1/z, [\base]
        add x15, \base, x2
        ld1\W {{z\z1\().\T}}, p1/z, [x15]
        add x15, \base, x16
        ld1\W {{z\z2\().\T}}, p1/z, [x15]
        add x15, \base, x17
        ld1\W {{z\z3\().\T}}, p1/z, [x15]
        add \base, \base, x2, lsl #2
        .endm

        // Packs one panel of four vectors of lanes, one vector of k at a time. Every store fills
        // four whole vectors, unlike in `transpose`, but the loads take turns in 4 * VL lanes. x1
        // source, x2 bytes between lanes, x4 k, x5 destination.
        .macro transpose_wide T, W, L, VL, TILES, G
        ldp x1, x2, [x0]
        ldp x3, x4, [x0, #16]
        ldr x5, [x0, #32]
        lsl x2, x2, #\L
        lsl x16, x2, #1
        add x17, x16, x2
        mov x7, #\VL
        mul x7, x7, x2
        smstart
        ptrue p0.\T
        ptrue pn8.\T
    100:
        whilelt p1.\T, xzr, x4
        mov x10, x1
        add x11, x1, x7
        add x13, x11, x7
        add x14, x13, x7
        mov w12, #0
    110:
        load_lanes \T, \W, x10, 0, 1, 2, 3
        load_lanes \T, \W, x11, 4, 5, 6, 7
        load_lanes \T, \W, x13, 16, 17, 18, 19
        load_lanes \T, \W, x14, 20, 21, 22, 23
        mov za0h.\T[w12, 0:3], {{z0.\T-z3.\T}}
        mov za1h.\T[w12, 0:3], {{z4.\T-z7.\T}}
        mov za2h.\T[w12, 0:3], {{z16.\T-z19.\T}}
        mov za3h.\T[w12, 0:3], {{z20.\T-z23.\T}}
        add w12, w12, #4
        cmp w12, #\VL
        b.ne 110b
        add x1, x1, #64
        mov w12, #0
    120:
        mov {{z0.\T-z3.\T}}, za0v.\T[w12, 0:3]
        mov {{z4.\T-z7.\T}}, za1v.\T[w12, 0:3]
        mov {{z8.\T-z11.\T}}, za2v.\T[w12, 0:3]
        mov {{z12.\T-z15.\T}}, za3v.\T[w12, 0:3]
        st1\W {{z0.\T, z4.\T, z8.\T, z12.\T}}, pn8, [x5]
        st1\W {{z1.\T, z5.\T, z9.\T, z13.\T}}, pn8, [x5, #4, mul vl]
        st1\W {{z2.\T, z6.\T, z10.\T, z14.\T}}, pn8, [x5, #8, mul vl]
        st1\W {{z3.\T, z7.\T, z11.\T, z15.\T}}, pn8, [x5, #12, mul vl]
        add x5, x5, #1024
        subs x4, x4, #4
        b.ls 190f
        add w12, w12, #4
        cmp w12, #\VL
        b.ne 120b
        b 100b
    190:
        .endm

        // x1 source, x2 bytes between lanes, x3 lanes left, x4 k, x5 destination, x6 bytes per k
        // in the destination, x7 bytes per vector of lanes in the destination.
        .macro transpose T, W, L, VL, TILES, G
        ldp x1, x2, [x0]
        ldp x3, x4, [x0, #16]
        ldp x5, x6, [x0, #32]
        ldr x7, [x0, #48]
        lsl x2, x2, #\L
        lsl x6, x6, #\L
        lsl x7, x7, #\L
        smstart
        ptrue p0.\T
        ptrue pn8.\T
    100:
        mov x9, x4
        mov x10, x1
        mov x11, x5
    110:
        // A square of tiles: VL lanes by four vectors of k. A lane goes to one row of each tile.
        whilelt pn9.\T, xzr, x9, vlx4
        mov x13, x10
        mov x14, x3
        mov w12, #0
    120:
        // Past the last lane, the last one is read again. Nothing uses the copies.
        load_lane 0, 4, 8, 12, \T, \W
        load_lane 1, 5, 9, 13, \T, \W
        load_lane 2, 6, 10, 14, \T, \W
        load_lane 3, 7, 11, 15, \T, \W
        mov za0h.\T[w12, 0:3], {{z0.\T-z3.\T}}
        mov za1h.\T[w12, 0:3], {{z4.\T-z7.\T}}
        mov za2h.\T[w12, 0:3], {{z8.\T-z11.\T}}
        mov za3h.\T[w12, 0:3], {{z12.\T-z15.\T}}
        add w12, w12, #4
        cmp w12, #\VL
        b.ne 120b
        add x10, x10, #256
        store_square 0, \T, \W, \VL, 190f
        store_square 1, \T, \W, \VL, 190f
        store_square 2, \T, \W, \VL, 190f
        store_square 3, \T, \W, \VL, 190f
        b 110b
    190:
        mov x15, #\VL
        madd x1, x15, x2, x1
        add x5, x5, x7
        subs x3, x3, #\VL
        b.hi 100b
        .endm
        "
    };
}

/// The assembly that copies lanes which are adjacent in the source into panels.
macro_rules! copy_macros {
    () => {
        r"
        // x1 source, x2 bytes per k in the source, x3 lanes left, x4 k, x5 destination, x6 bytes
        // per panel.
        .macro copy_start T, L
        ldp x1, x2, [x0]
        ldp x3, x4, [x0, #16]
        ldp x5, x6, [x0, #32]
        lsl x2, x2, #\L
        lsl x6, x6, #\L
        smstart sm
        ptrue pn8.\T
        .endm

        // Panels of four vectors.
        .macro copy_wide T, W, L, VL, TILES, G
        copy_start \T, \L
    100:
        whilelt pn9.\T, xzr, x3, vlx4
        mov x9, x4
        mov x10, x1
        mov x11, x5
    110:
        ld1\W {{z0.\T-z3.\T}}, pn9/z, [x10]
        st1\W {{z0.\T-z3.\T}}, pn8, [x11]
        add x10, x10, x2
        add x11, x11, #256
        subs x9, x9, #1
        b.ne 110b
        add x1, x1, #256
        add x5, x5, x6
        subs x3, x3, #(4 * \VL)
        b.hi 100b
        .endm

        // Panels of one vector, written four values of k at a time. Past the last k, the last one
        // is read again. Nothing uses the copies.
        .macro copy_narrow T, W, L, VL, TILES, G
        copy_start \T, \L
    100:
        whilelt p1.\T, xzr, x3
        mov x9, x4
        mov x10, x1
        mov x11, x5
    110:
        copy_k 0, \T, \W
        copy_k 1, \T, \W
        copy_k 2, \T, \W
        copy_k 3, \T, \W
        st1\W {{z0.\T-z3.\T}}, pn8, [x11]
        add x11, x11, #256
        cmp x9, #0
        b.gt 110b
        add x1, x1, #64
        add x5, x5, x6
        subs x3, x3, #\VL
        b.hi 100b
        .endm

        .macro copy_k v, T, W
        ld1\W {{z\v\().\T}}, p1/z, [x10]
        subs x9, x9, #1
        csel x13, x2, xzr, gt
        add x10, x10, x13
        .endm
        "
    };
}

/// The assembly for products with a vector. The instruction `fmla` that adds the products of four
/// vectors to four vectors of `ZA` starts every cycle if one factor is the same for all lanes, and
/// every other cycle if not. Either way it is several times faster than ordinary vectors.
macro_rules! vector_macros {
    () => {
        r"
        // x1 rows left, x2 n, x3 A, x4 bytes between rows or columns of A, x5 x, x6 result,
        // x7 whether to add to the result.
        .macro vector_start T, L
        ldp x1, x2, [x0]
        ldp x3, x4, [x0, #16]
        ldp x5, x6, [x0, #32]
        ldr x7, [x0, #48]
        lsl x4, x4, #\L
        smstart
        ptrue p0.\T
        mov w8, #0
        .endm

        // Sixteen vectors of the result at a time, in four groups of ZA. Each column of A is
        // multiplied by one value of x.
        .macro add_columns T, W, L, VL, TILES, G
        vector_start \T, \L
        mov x13, #(4 * \VL)
        mov x14, #(8 * \VL)
        mov x15, #(12 * \VL)
    100:
        whilelt pn8.\T, xzr, x1, vlx4
        whilelt pn9.\T, x13, x1, vlx4
        whilelt pn10.\T, x14, x1, vlx4
        whilelt pn11.\T, x15, x1, vlx4
        mov x9, x2
        mov x10, x3
        mov x11, x5
        zero {{za}}
    110:
        ld1r\W {{z15.\T}}, p0/z, [x11]
        ld1\W {{z16.\T-z19.\T}}, pn8/z, [x10]
        ld1\W {{z20.\T-z23.\T}}, pn9/z, [x10, #4, mul vl]
        ld1\W {{z24.\T-z27.\T}}, pn10/z, [x10, #8, mul vl]
        ld1\W {{z28.\T-z31.\T}}, pn11/z, [x10, #12, mul vl]
        fmla za.\T[w8, 0, vgx4], {{z16.\T-z19.\T}}, z15.\T
        fmla za.\T[w8, 1, vgx4], {{z20.\T-z23.\T}}, z15.\T
        fmla za.\T[w8, 2, vgx4], {{z24.\T-z27.\T}}, z15.\T
        fmla za.\T[w8, 3, vgx4], {{z28.\T-z31.\T}}, z15.\T
        add x10, x10, x4
        add x11, x11, #(1 << \L)
        subs x9, x9, #1
        b.ne 110b
        cbz x7, 120f
        ld1\W {{z16.\T-z19.\T}}, pn8/z, [x6]
        ld1\W {{z20.\T-z23.\T}}, pn9/z, [x6, #4, mul vl]
        ld1\W {{z24.\T-z27.\T}}, pn10/z, [x6, #8, mul vl]
        ld1\W {{z28.\T-z31.\T}}, pn11/z, [x6, #12, mul vl]
        fadd za.\T[w8, 0, vgx4], {{z16.\T-z19.\T}}
        fadd za.\T[w8, 1, vgx4], {{z20.\T-z23.\T}}
        fadd za.\T[w8, 2, vgx4], {{z24.\T-z27.\T}}
        fadd za.\T[w8, 3, vgx4], {{z28.\T-z31.\T}}
    120:
        mov {{z16.d-z19.d}}, za.d[w8, 0, vgx4]
        mov {{z20.d-z23.d}}, za.d[w8, 1, vgx4]
        mov {{z24.d-z27.d}}, za.d[w8, 2, vgx4]
        mov {{z28.d-z31.d}}, za.d[w8, 3, vgx4]
        st1\W {{z16.\T-z19.\T}}, pn8, [x6]
        st1\W {{z20.\T-z23.\T}}, pn9, [x6, #4, mul vl]
        st1\W {{z24.\T-z27.\T}}, pn10, [x6, #8, mul vl]
        st1\W {{z28.\T-z31.\T}}, pn11, [x6, #12, mul vl]
        add x3, x3, #1024
        add x6, x6, #1024
        subs x1, x1, #(16 * \VL)
        b.hi 100b
        .endm

        // The inner product of two vectors with x1 values, which start at x2 and x3. It writes four
        // vectors to x4, whose lanes the caller adds up.
        .macro dot T, W, L, VL, TILES, G
        ldp x1, x2, [x0]
        ldp x3, x4, [x0, #16]
        smstart
        ptrue pn8.\T
        mov w8, #0
        zero {{za}}
        subs x1, x1, #(16 * \VL)
        b.lo 120f
    110:
        ld1\W {{z0.\T-z3.\T}}, pn8/z, [x2]
        ld1\W {{z4.\T-z7.\T}}, pn8/z, [x2, #4, mul vl]
        ld1\W {{z8.\T-z11.\T}}, pn8/z, [x2, #8, mul vl]
        ld1\W {{z12.\T-z15.\T}}, pn8/z, [x2, #12, mul vl]
        ld1\W {{z16.\T-z19.\T}}, pn8/z, [x3]
        ld1\W {{z20.\T-z23.\T}}, pn8/z, [x3, #4, mul vl]
        ld1\W {{z24.\T-z27.\T}}, pn8/z, [x3, #8, mul vl]
        ld1\W {{z28.\T-z31.\T}}, pn8/z, [x3, #12, mul vl]
        fmla za.\T[w8, 0, vgx4], {{z0.\T-z3.\T}}, {{z16.\T-z19.\T}}
        fmla za.\T[w8, 1, vgx4], {{z4.\T-z7.\T}}, {{z20.\T-z23.\T}}
        fmla za.\T[w8, 2, vgx4], {{z8.\T-z11.\T}}, {{z24.\T-z27.\T}}
        fmla za.\T[w8, 3, vgx4], {{z12.\T-z15.\T}}, {{z28.\T-z31.\T}}
        add x2, x2, #1024
        add x3, x3, #1024
        subs x1, x1, #(16 * \VL)
        b.hs 110b
    120:
        adds x1, x1, #(16 * \VL)
        b.eq 140f
    130:
        whilelt pn9.\T, xzr, x1, vlx4
        ld1\W {{z0.\T-z3.\T}}, pn9/z, [x2]
        ld1\W {{z16.\T-z19.\T}}, pn9/z, [x3]
        fmla za.\T[w8, 0, vgx4], {{z0.\T-z3.\T}}, {{z16.\T-z19.\T}}
        add x2, x2, #256
        add x3, x3, #256
        subs x1, x1, #(4 * \VL)
        b.hi 130b
    140:
        mov {{z4.d-z7.d}}, za.d[w8, 1, vgx4]
        mov {{z8.d-z11.d}}, za.d[w8, 2, vgx4]
        mov {{z12.d-z15.d}}, za.d[w8, 3, vgx4]
        fadd za.\T[w8, 0, vgx4], {{z4.\T-z7.\T}}
        fadd za.\T[w8, 0, vgx4], {{z8.\T-z11.\T}}
        fadd za.\T[w8, 0, vgx4], {{z12.\T-z15.\T}}
        mov {{z0.d-z3.d}}, za.d[w8, 0, vgx4]
        st1\W {{z0.\T-z3.\T}}, pn8, [x4]
        .endm

        // Loads four vectors of the next row of A. Past the last row, the last one is read again, and
        // the sums that come from the copies are not used.
        .macro load_row z0, z1, z2, z3
        ld1w {{z\z0\().s, z\z1\().s, z\z2\().s, z\z3\().s}}, pn9/z, [x13]
        subs x14, x14, #1
        csel x15, x4, xzr, gt
        add x13, x13, x15
        .endm

        // Adds four vectors of four rows, each times a vector of x, to the groups v, v + 4, v + 8
        // and v + 12 of ZA.
        .macro add_four_rows v, w
        load_row 16, 20, 24, 28
        load_row 17, 21, 25, 29
        load_row 18, 22, 26, 30
        load_row 19, 23, 27, 31
        fmla za.s[w8, \v, vgx4], {{z16.s-z19.s}}, z0.s
        fmla za.s[w8, \w, vgx4], {{z20.s-z23.s}}, z1.s
        fmla za.s[w9, \v, vgx4], {{z24.s-z27.s}}, z2.s
        fmla za.s[w9, \w, vgx4], {{z28.s-z31.s}}, z3.s
        .endm

        // Adds four groups of ZA that start at `from` to the groups 0 to 3.
        .macro fold_groups from, v0, v1, v2, v3
        mov {{z0.d-z3.d}}, za.d[\from, \v0, vgx4]
        mov {{z4.d-z7.d}}, za.d[\from, \v1, vgx4]
        mov {{z8.d-z11.d}}, za.d[\from, \v2, vgx4]
        mov {{z12.d-z15.d}}, za.d[\from, \v3, vgx4]
        fadd za.s[w8, 0, vgx4], {{z0.s-z3.s}}
        fadd za.s[w8, 1, vgx4], {{z4.s-z7.s}}
        fadd za.s[w8, 2, vgx4], {{z8.s-z11.s}}
        fadd za.s[w8, 3, vgx4], {{z12.s-z15.s}}
        .endm

        // Sixteen rows at a time. Only for f32. The instruction multiplies vectors of four rows with
        // the same vector of x. The unit reads slowly when it jumps between rows, so it takes four
        // vectors from each row in turn, and the products of each go to a group of ZA of their own.
        //
        // Adding up the lanes of a vector is slow here, and so is leaving that to the core, which
        // waits long for data that this unit has written. So the sums become the rows of a tile,
        // whose columns can be added as whole vectors. Four values per row are left to the caller.
        .macro dot_rows
        vector_start s, 2
        ptrue pn8.s
        mov w12, #0
        mov w9, #8
    100:
        mov x7, x2
        mov x10, x3
        mov x11, x5
        zero {{za}}
    110:
        whilelt pn9.s, xzr, x7, vlx4
        ld1w {{z0.s-z3.s}}, pn9/z, [x11]
        mov x13, x10
        mov x14, x1
        add_four_rows 0, 4
        add_four_rows 1, 5
        add_four_rows 2, 6
        add_four_rows 3, 7
        add x10, x10, #256
        add x11, x11, #256
        subs x7, x7, #64
        b.hi 110b

        fold_groups w8, 4, 5, 6, 7
        fold_groups w9, 0, 1, 2, 3
        fold_groups w9, 4, 5, 6, 7
        mov {{z0.d-z3.d}}, za.d[w8, 0, vgx4]
        mov {{z4.d-z7.d}}, za.d[w8, 1, vgx4]
        mov {{z8.d-z11.d}}, za.d[w8, 2, vgx4]
        mov {{z12.d-z15.d}}, za.d[w8, 3, vgx4]
        mov w13, #4
        mov w14, #8
        mov w15, #12
        mov za0h.s[w12, 0:3], {{z0.s-z3.s}}
        mov za0h.s[w13, 0:3], {{z4.s-z7.s}}
        mov za0h.s[w14, 0:3], {{z8.s-z11.s}}
        mov za0h.s[w15, 0:3], {{z12.s-z15.s}}
        mov {{z0.s-z3.s}}, za0v.s[w12, 0:3]
        mov {{z4.s-z7.s}}, za0v.s[w13, 0:3]
        mov {{z8.s-z11.s}}, za0v.s[w14, 0:3]
        mov {{z12.s-z15.s}}, za0v.s[w15, 0:3]
        mov za.d[w8, 1, vgx4], {{z0.d-z3.d}}
        fadd za.s[w8, 1, vgx4], {{z4.s-z7.s}}
        fadd za.s[w8, 1, vgx4], {{z8.s-z11.s}}
        fadd za.s[w8, 1, vgx4], {{z12.s-z15.s}}
        mov {{z0.d-z3.d}}, za.d[w8, 1, vgx4]
        st1w {{z0.s-z3.s}}, pn8, [x6]
        add x6, x6, #256
        add x3, x3, x4, lsl #4
        subs x1, x1, #16
        b.hi 100b
        .endm
        "
    };
}

/// Macros of the assembler live until the end of the file, which several functions share.
macro_rules! purge {
    ($($name:ident: $($macro:literal)*;)*) => {
        $(macro_rules! $name {
            () => { concat!(".purgem enter\n.purgem leave\n", $(".purgem ", $macro, "\n",)*) };
        })*
    };
}

purge! {
    purge_block_macros: "scale" "first_row" "next_row" "load_c2" "load_c1" "store_tile" "store_row"
        "fetch_next_tile" "load_pair" "rows_of_tile"
        "block";
    purge_pack_macros: "load_lane" "load_lanes" "store_square" "transpose" "transpose_wide";
    purge_vector_macros: "vector_start" "add_columns" "dot" "load_row" "add_four_rows"
        "fold_groups" "dot_rows";
    purge_copy_macros: "copy_start" "copy_wide" "copy_narrow" "copy_k";
}

/// What the packing functions in assembly read. Strides count elements.
#[repr(C)]
pub struct Transpose<T> {
    src: *const T,
    src_lane: isize,
    lanes: usize,
    k: usize,
    dst: *mut T,
    /// The distance between two values of `k` in the destination.
    dst_k: usize,
    /// The distance between two vectors of lanes in the destination.
    dst_vector: usize,
}

#[repr(C)]
pub struct Copy<T> {
    src: *const T,
    src_k: isize,
    lanes: usize,
    k: usize,
    dst: *mut T,
    /// The distance between two panels.
    dst_panel: usize,
}

/// Whether this thread may use the `ZA` storage. C code that keeps values in it can call us, and
/// then has announced in this register where they should be saved. Rather than saving them, the
/// caller of this function takes other kernels.
pub fn is_za_free() -> bool {
    let block: u64;
    // SAFETY: the processor has SME, which includes this register. Reading it changes nothing.
    unsafe {
        std::arch::asm!(
            "mrs {block}, S3_3_C13_C0_5", // TPIDR2_EL0
            block = out(reg) block,
            options(nomem, nostack, preserves_flags),
        );
    }
    block == 0
}

/// See [`MatrixUnit::dot_rows`].
///
/// # Safety
/// The requirements there hold, and the processor is as for `block`.
#[unsafe(naked)]
unsafe extern "C" fn dot_rows_f32(arguments: &VectorProduct<f32>) {
    naked_asm!(
        frame_macros!(),
        vector_macros!(),
        "enter",
        "dot_rows",
        "leave",
        purge_vector_macros!(),
    )
}

/// Defines the kernels for one element type. `$arguments` are those of the assembly macros.
macro_rules! sme2_kernels {
    (
        $name:ident, $vector_name:ident, $module:ident, $ty:ty, $tuning:expr, $dot_rows:expr,
        $arguments:literal
    ) => {
        mod $module {
            use super::*;

            const LANES: usize = STREAMING_VECTOR_BYTES / size_of::<$ty>();

            /// Computes a block with panels of one vector for `A` and four vectors for `B`.
            ///
            /// # Safety
            /// The requirements of [`Block`] hold with adjacent rows in the panels of `A`, and the
            /// processor has SME2 with vectors of [`STREAMING_VECTOR_BYTES`].
            #[unsafe(naked)]
            pub unsafe extern "C" fn block(block: &Block<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    block_macros!(),
                    "enter",
                    concat!("block ", $arguments),
                    "leave",
                    purge_block_macros!(),
                )
            }

            /// Packs lanes that are contiguous along `k`, four vectors of `k` at a time. It writes
            /// whole vectors of lanes for a multiple of four values of `k`.
            ///
            /// # Safety
            /// The places that the fields describe can be read or written, `lanes` and `k` are not
            /// 0, and the processor is as for `block`.
            #[unsafe(naked)]
            pub unsafe extern "C" fn transpose(arguments: &Transpose<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    pack_macros!(),
                    "enter",
                    concat!("transpose ", $arguments),
                    "leave",
                    purge_pack_macros!(),
                )
            }

            /// Packs one full panel of four vectors of lanes that are contiguous along `k`. `lanes`,
            /// `dst_k` and `dst_vector` are not read.
            ///
            /// # Safety
            /// As for `transpose`.
            #[unsafe(naked)]
            pub unsafe extern "C" fn transpose_wide(arguments: &Transpose<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    pack_macros!(),
                    "enter",
                    concat!("transpose_wide ", $arguments),
                    "leave",
                    purge_pack_macros!(),
                )
            }

            /// Packs adjacent lanes into panels of four vectors.
            ///
            /// # Safety
            /// As for `transpose`.
            #[unsafe(naked)]
            pub unsafe extern "C" fn copy_wide(arguments: &Copy<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    copy_macros!(),
                    "enter",
                    concat!("copy_wide ", $arguments),
                    "leave",
                    purge_copy_macros!(),
                )
            }

            /// Packs adjacent lanes into panels of one vector.
            ///
            /// # Safety
            /// As for `transpose`.
            #[unsafe(naked)]
            pub unsafe extern "C" fn copy_narrow(arguments: &Copy<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    copy_macros!(),
                    "enter",
                    concat!("copy_narrow ", $arguments),
                    "leave",
                    purge_copy_macros!(),
                )
            }

            /// See [`MatrixUnit::add_columns`].
            ///
            /// # Safety
            /// The requirements there hold, and the processor is as for `block`.
            #[unsafe(naked)]
            pub unsafe extern "C" fn add_columns(arguments: &VectorProduct<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    vector_macros!(),
                    "enter",
                    concat!("add_columns ", $arguments),
                    "leave",
                    purge_vector_macros!(),
                )
            }

            /// See [`MatrixUnit::dot`].
            ///
            /// # Safety
            /// The requirements there hold, and the processor is as for `block`.
            #[unsafe(naked)]
            pub unsafe extern "C" fn dot(arguments: &DotProduct<$ty>) {
                naked_asm!(
                    frame_macros!(),
                    vector_macros!(),
                    "enter",
                    concat!("dot ", $arguments),
                    "leave",
                    purge_vector_macros!(),
                )
            }

            /// # Safety
            /// The requirements of [`Pack`] hold, and the processor is as for `block`.
            pub unsafe fn pack_a(pack: &Pack<$ty>) {
                let &Pack { src, src_lane, src_k, lanes, k, dst } = pack;
                let dst_panel = LANES * padded_k(k);
                // SAFETY: the panels have room for whole vectors and four values of `k` at a time,
                // so all three functions stay within the places that the caller vouches for.
                unsafe {
                    if src_k == 1 {
                        let (dst_k, dst_vector) = (LANES, dst_panel);
                        transpose(&Transpose { src, src_lane, lanes, k, dst, dst_k, dst_vector });
                    } else if src_lane == 1 {
                        copy_narrow(&Copy { src, src_k, lanes, k, dst, dst_panel });
                    } else {
                        pack_any(pack, LANES);
                    }
                }
            }

            /// # Safety
            /// The requirements of [`Pack`] hold, and the processor is as for `block`.
            pub unsafe fn pack_b(pack: &Pack<$ty>) {
                const WIDTH: usize = 4 * LANES;
                let &Pack { src, src_lane, src_k, lanes, k, dst } = pack;
                let dst_panel = WIDTH * padded_k(k);
                // SAFETY: as in `pack_a`.
                unsafe {
                    if src_k == 1 {
                        let is_near = src_lane.unsigned_abs() * size_of::<$ty>() < MAX_WIDE_STRIDE;
                        for first in (0..lanes).step_by(WIDTH) {
                            let lanes = WIDTH.min(lanes - first);
                            let function =
                                if lanes == WIDTH && is_near { transpose_wide } else { transpose };
                            function(&Transpose {
                                src: src.offset(first as isize * src_lane),
                                src_lane,
                                lanes,
                                k,
                                dst: dst.add(first * padded_k(k)),
                                dst_k: WIDTH,
                                dst_vector: LANES,
                            });
                        }
                    } else if src_lane == 1 {
                        copy_wide(&Copy { src, src_k, lanes, k, dst, dst_panel });
                    } else {
                        pack_any(pack, WIDTH);
                    }
                }
            }
        }

        pub static $name: Kernel<$ty> = Kernel {
            rows: STREAMING_VECTOR_BYTES / size_of::<$ty>(),
            columns: 4 * STREAMING_VECTOR_BYTES / size_of::<$ty>(),
            reads_any_rows: false,
            block: $module::block,
            pack_a: $module::pack_a,
            pack_b: $module::pack_b,
            tuning: $tuning,
        };

        pub static $vector_name: MatrixUnit<$ty> = MatrixUnit {
            dot: $module::dot,
            dot_rows: $dot_rows,
            add_columns: $module::add_columns,
        };
    };
}

sme2_kernels!(
    KERNEL_F32,
    MATRIX_UNIT_F32,
    kernels_f32,
    f32,
    SME2_F32,
    Some(dot_rows_f32),
    "s, w, 2, 16, 4, 4"
);
sme2_kernels!(KERNEL_F64, MATRIX_UNIT_F64, kernels_f64, f64, SME2_F64, None, "d, d, 3, 8, 8, 2");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CpuCapability;

    /// Calls the function with `values` in `x19` to `x28` and `d8` to `d15`, which belong to the
    /// caller, and replaces them by what the registers hold afterwards.
    ///
    /// # Safety
    /// The function may be called with the argument.
    #[unsafe(naked)]
    unsafe extern "C" fn call_with_registers(
        function: *const (),
        argument: *const (),
        values: &mut [u64; 18],
    ) {
        naked_asm!(
            r"
            .macro all_registers operation, base, offset
            \operation x19, x20, [\base, #(\offset)]
            \operation x21, x22, [\base, #(\offset + 16)]
            \operation x23, x24, [\base, #(\offset + 32)]
            \operation x25, x26, [\base, #(\offset + 48)]
            \operation x27, x28, [\base, #(\offset + 64)]
            \operation d8, d9, [\base, #(\offset + 80)]
            \operation d10, d11, [\base, #(\offset + 96)]
            \operation d12, d13, [\base, #(\offset + 112)]
            \operation d14, d15, [\base, #(\offset + 128)]
            .endm
            stp x29, x30, [sp, #-176]!
            all_registers stp, sp, 16
            str x2, [sp, #160]
            mov x9, x0
            mov x0, x1
            all_registers ldp, x2, 0
            blr x9
            ldr x2, [sp, #160]
            all_registers stp, x2, 0
            all_registers ldp, sp, 16
            ldp x29, x30, [sp], #176
            ret
            .purgem all_registers
            "
        )
    }

    fn check_registers<A>(name: &str, function: unsafe extern "C" fn(&A), argument: &A) {
        let before: [u64; 18] = std::array::from_fn(|i| 0x4030_0000_0000_0000 + i as u64);
        let mut after = before;
        // SAFETY: the callers below pass arguments that the function may be called with.
        unsafe {
            call_with_registers(
                function as *const (),
                std::ptr::from_ref(argument).cast(),
                &mut after,
            );
        }
        assert_eq!(after, before, "{name}");
        let state: u64;
        // SAFETY: the processor has SME, and reading the register changes nothing.
        unsafe { std::arch::asm!("mrs {}, S3_3_C4_C2_2", out(reg) state) }; // SVCR
        assert_eq!(state, 0, "{name} leaves streaming mode or ZA on");
    }

    #[test]
    fn leaves_the_state_of_the_caller() {
        if !CpuCapability::Sme2.is_available() {
            eprintln!("skipped: this processor has no SME2");
            return;
        }
        macro_rules! check {
            ($module:ident, $unit:ident, $ty:ty) => {
                const WIDTH: usize = 4 * STREAMING_VECTOR_BYTES / size_of::<$ty>();
                let src = vec![1.0 as $ty; 4 * WIDTH * 4 * WIDTH];
                let mut dst = vec![0.0 as $ty; 4 * WIDTH * 4 * WIDTH];
                // The last columns take the tile shapes 1x4, 2x2 and 4x1, and the last block 1x1.
                for (m, n) in [
                    (WIDTH + 3, 2 * WIDTH),
                    (WIDTH + 3, WIDTH + WIDTH / 2),
                    (WIDTH + 3, WIDTH + WIDTH / 4),
                    (3, 5),
                ] {
                    let (stride, k) = (4 * WIDTH as isize, 9);
                    let block = Block {
                        m,
                        n,
                        k,
                        a: src.as_ptr(),
                        a_k: stride,
                        a_panel: WIDTH as isize / 4,
                        b: src.as_ptr(),
                        b_k: stride,
                        b_panel: WIDTH as isize,
                        c: dst.as_mut_ptr(),
                        c_row: stride,
                        accumulate: 1,
                        scale: 1,
                        alpha: 2.0,
                        a_lane: 1,
                        prefetch: 1,
                    };
                    check_registers("block", $module::block, &block);
                }
                let transpose = Transpose {
                    src: src.as_ptr(),
                    src_lane: 2 * WIDTH as isize,
                    lanes: WIDTH,
                    k: 2 * WIDTH,
                    dst: dst.as_mut_ptr(),
                    dst_k: WIDTH,
                    dst_vector: WIDTH / 4,
                };
                check_registers("transpose", $module::transpose, &transpose);
                check_registers("transpose_wide", $module::transpose_wide, &transpose);
                let copy = Copy {
                    src: src.as_ptr(),
                    src_k: 2 * WIDTH as isize,
                    lanes: WIDTH,
                    k: WIDTH,
                    dst: dst.as_mut_ptr(),
                    dst_panel: WIDTH * WIDTH,
                };
                let product = VectorProduct {
                    m: WIDTH + 3,
                    n: WIDTH + 5,
                    a: src.as_ptr(),
                    a_stride: 2 * WIDTH as isize,
                    x: src.as_ptr(),
                    y: dst.as_mut_ptr(),
                    is_added: 1,
                };
                check_registers("add_columns", $module::add_columns, &product);
                let dot = DotProduct {
                    n: 9 * WIDTH + 1,
                    x: src.as_ptr(),
                    y: src.as_ptr(),
                    sums: dst.as_mut_ptr(),
                };
                check_registers("dot", $module::dot, &dot);
                if let Some(dot_rows) = $unit.dot_rows {
                    check_registers("dot_rows", dot_rows, &product);
                }
                check_registers("copy_wide", $module::copy_wide, &copy);
                check_registers("copy_narrow", $module::copy_narrow, &copy);
            };
        }
        {
            check!(kernels_f32, MATRIX_UNIT_F32, f32);
        }
        {
            check!(kernels_f64, MATRIX_UNIT_F64, f64);
        }
    }
}
