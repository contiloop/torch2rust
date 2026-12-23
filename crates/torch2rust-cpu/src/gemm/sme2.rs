// SPDX-License-Identifier: BSD-3-Clause

//! Block kernels for Arm's Scalable Matrix Extension 2, with a streaming vector length of 512 bits.
//!
//! The outer product instruction `fmopa` adds column times row to a square tile of the `ZA`
//! storage. On Apple's M4 it has a latency of four cycles and one starts every cycle, so a kernel
//! must keep four tiles busy to reach the peak. The same four tiles serve three shapes, measured
//! in vectors of rows and columns: 1x4, 2x2 and 4x1. The first is the usual one, because the
//! packed layouts it needs are written with whole registers. The others take the last columns of a
//! block, where a 1x4 kernel would leave tiles empty.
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

use super::kernel::{Block, Pack};
use std::arch::naked_asm;

/// Bytes of a vector in streaming mode. The kernels are written for this length only.
pub const STREAMING_VECTOR_BYTES: usize = 64;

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
        b.ls 400f
        cmp x2, #(2 * \VL)
        b.ls 300f

        // 1x4: tile t holds the columns of vector t.
        whilelt pn9.\T, xzr, x2, vlx4
    200:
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

        // 2x2: tiles 0 and 1 hold the first vector of rows, tiles 2 and 3 the second.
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
        b 500f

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

/// Defines the functions for one element type.
macro_rules! sme2_kernels {
    ($ty:ty, $block:ident, $transpose:ident, $arguments:literal) => {
        /// Computes one block. A panel of `A` is one vector wide and a panel of `B` four.
        ///
        /// # Safety
        /// The requirements of [`Block`] hold, and the processor has SME2 with vectors of
        /// [`STREAMING_VECTOR_BYTES`].
        #[unsafe(naked)]
        pub unsafe extern "C" fn $block(block: &Block<$ty>) {
            naked_asm!(
                frame_macros!(),
                block_macros!(),
                "enter",
                concat!("block ", $arguments),
                "leave",
                ".purgem enter",
                ".purgem leave",
                ".purgem scale",
                ".purgem first_row",
                ".purgem next_row",
                ".purgem load_c2",
                ".purgem load_c1",
                ".purgem store_tile",
                ".purgem store_row",
                ".purgem rows_of_tile",
                ".purgem block",
            )
        }

        /// Packs lanes that are contiguous along `k`, four vectors of `k` at a time.
        ///
        /// # Safety
        /// The requirements of [`Pack`] hold, and the processor has SME2 with vectors of
        /// [`STREAMING_VECTOR_BYTES`].
        #[unsafe(naked)]
        pub unsafe extern "C" fn $transpose(pack: &Pack<$ty>) {
            naked_asm!(
                frame_macros!(),
                pack_macros!(),
                "enter",
                concat!("transpose ", $arguments),
                "leave",
                ".purgem enter",
                ".purgem leave",
                ".purgem load_lane",
                ".purgem store_square",
                ".purgem transpose",
            )
        }
    };
}

sme2_kernels!(f32, block_f32, transpose_f32, "s, w, 2, 16, 4, 4");
sme2_kernels!(f64, block_f64, transpose_f64, "d, d, 3, 8, 8, 2");
