// SPDX-License-Identifier: BSD-3-Clause

//! Every size at which the matrix product changes its method. Those for ARM were measured on an M4 Pro, and
//! those for x86 on the machines that [`AVX2_F32`] names.

use super::MatRef;

/// The sizes for one set of kernels. "Work" is a number of multiplications.
#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    /// The most values of `k` in a block. Longer blocks update `C` less often, and their panels
    /// need more of the cache.
    pub k_block: usize,
    /// The most rows of `A` and columns of `B` that are packed at a time. Both packed operands
    /// have to stay in the cache that the kernel reads from.
    pub m_block: usize,
    pub n_block: usize,
    /// The elements that a convolution packs at a time.
    pub packed_elements: usize,
    /// An operand that a kernel can read in place is packed when the values for the first and the
    /// last `k` of a block are farther apart than this.
    pub max_in_place_bytes: usize,
    /// The same for operands whose rows are a multiple of `conflicting_stride` bytes apart, on one
    /// thread and on several. Such rows fall into a few sets of the cache and evict each other.
    /// Several threads gain less from packing, because each of them uses the copy for a part of the
    /// product only.
    pub conflicting_stride: usize,
    pub max_conflicting_bytes: [usize; 2],
    /// Rows of `A` that are a multiple of this many bytes apart are packed, because the rows of a block
    /// evict each other from the second cache. Only if there are at least [`MIN_CONFLICTING_COLUMNS`] of
    /// `B`, for which they would be read again and again.
    pub conflicting_rows: usize,
    /// An operand is packed only if at least so many panels of the other one use the copy.
    pub min_uses: usize,
    /// A result that is larger is fetched ahead of its use, if the blocks have at least
    /// `min_prefetch_k` values of `k`. With fewer, a tile is finished before the next one arrives.
    pub max_cached_bytes: usize,
    pub min_prefetch_k: usize,
    /// Writing or copying an element takes as long as this many multiplications. It adds to the work
    /// by which the following sizes divide a product.
    pub element_work: usize,
    /// Products with less work stay on one thread.
    pub parallel_work: usize,
    /// Larger ones get one thread for each of these, at least two.
    pub work_per_thread: usize,
    /// The work of a task that a thread takes at a time.
    pub min_task_work: usize,
    pub max_task_work: usize,
    /// Whether threads that run on an efficiency core stay out. The matrix unit of those cores has
    /// a sixth of the speed, so everyone would wait for their last task.
    pub needs_performance_core: bool,
}

/// See [`Tuning::conflicting_rows`].
pub const MIN_CONFLICTING_COLUMNS: usize = 512;

impl Tuning {
    /// Whether an operand should be packed, because its values for successive `k` are so many bytes
    /// apart that the caches and the address translation suffer. `k` is the length of a block.
    pub fn is_far(&self, stride: usize, k: usize, is_parallel: bool) -> bool {
        let limit = if stride.is_multiple_of(self.conflicting_stride) {
            self.max_conflicting_bytes[usize::from(is_parallel)]
        } else {
            self.max_in_place_bytes
        };
        stride.saturating_mul(k.min(self.k_block)) > limit
    }
}

/// The matrix unit is so fast that one thread finishes a 192x192 product in 8 µs. Up to there a
/// second thread gains less than it costs, because it uses the unit of the other cluster, which
/// first has to fetch the operands from the caches of this one. The four cores of a cluster share
/// one unit. More than two threads still help large products: while one updates `C` or packs, the
/// other computes.
///
/// A 512x512 product of `f32`, whose rows are 2 KiB apart, ran a sixth slower in place than one of
/// 448x448.
pub const SME2_F32: Tuning = Tuning {
    k_block: 1024,
    m_block: 2048,
    n_block: 2048,
    packed_elements: 128 << 10,
    max_in_place_bytes: 6 << 20,
    conflicting_stride: 2048,
    max_conflicting_bytes: [256 << 10, 4 << 20],
    conflicting_rows: usize::MAX,
    min_uses: 4,
    max_cached_bytes: 4 << 20,
    min_prefetch_k: 128,
    element_work: 16,
    parallel_work: 9 << 20,
    work_per_thread: 8 << 20,
    min_task_work: 1 << 20,
    max_task_work: 16 << 20,
    needs_performance_core: true,
};

/// The unit computes a quarter as many `f64` products as `f32` products.
pub const SME2_F64: Tuning = Tuning {
    m_block: 1024,
    n_block: 1024,
    element_work: 8,
    parallel_work: 2 << 20,
    work_per_thread: 2 << 20,
    min_task_work: 1 << 18,
    max_task_work: 4 << 20,
    ..SME2_F32
};

pub const NEON_F32: Tuning = Tuning {
    k_block: 256,
    m_block: 1024,
    n_block: 3072,
    packed_elements: 128 << 10,
    max_in_place_bytes: 6 << 20,
    conflicting_stride: 2048,
    max_conflicting_bytes: [256 << 10, 4 << 20],
    conflicting_rows: usize::MAX,
    min_uses: 4,
    max_cached_bytes: 4 << 20,
    min_prefetch_k: 128,
    element_work: 2,
    parallel_work: 1 << 18,
    work_per_thread: 1 << 16,
    min_task_work: 1 << 16,
    max_task_work: 4 << 20,
    needs_performance_core: false,
};

pub const NEON_F64: Tuning = Tuning { n_block: 1536, ..NEON_F32 };

/// Measured with two threads on shared virtual machines with two cores: EPYC 7763, 9V74 and 9V45, and
/// Xeon 8573C, 6973P and 6975P. The tiles have 6 rows and 16 columns.
///
/// - `k_block`: 512 was faster than 256 in most products, by up to 15 %, and slower in a few, by up to
///   8 %. The strip of `B` that a row of tiles reads then fills the 32 KiB of the first cache of the older
///   EPYCs.
/// - `m_block`: 288 was up to 7 % faster than 144 on the Xeon 6975P and up to 3 % on the EPYC 9V45. With 960
///   and AVX-512, a 1000x1000 product was up to 9 % slower on the Xeon.
/// - `max_in_place_bytes`: on one thread of the Xeon 6975P, a 1000x1000 product was 7 % slower with 1 MiB,
///   because the rows of a block then lie on more pages than the processor keeps addresses for.
/// - `conflicting_stride`: a 256x256 product, whose rows are 1 KiB apart, was a sixth slower in place on the
///   EPYC 7763.
/// - `parallel_work`: a second thread made products with little more work than this up to 1.5 times as fast
///   on the EPYCs. On the Xeons it made one of them half as fast, because their cores take longer to
///   exchange data, but these have AVX-512 and so the sizes below.
#[cfg(target_arch = "x86_64")]
pub const AVX2_F32: Tuning = Tuning {
    k_block: 512,
    m_block: 288,
    packed_elements: 32 << 10,
    max_in_place_bytes: 256 << 10,
    conflicting_stride: 512,
    max_conflicting_bytes: [128 << 10; 2],
    conflicting_rows: 8192,
    min_uses: 2,
    max_cached_bytes: 1 << 20,
    parallel_work: 1 << 17,
    max_task_work: 1 << 20,
    ..NEON_F32
};

/// The sizes that count numbers are halved. They were not measured by themselves.
#[cfg(target_arch = "x86_64")]
pub const AVX2_F64: Tuning = Tuning { m_block: 144, n_block: 1536, ..AVX2_F32 };

/// Measured as [`AVX2_F32`], on the EPYC 9V45 and the Xeons. The tiles have 8 rows and 48 columns. Tiles of
/// 12 rows and 32 columns were slower in most products, by up to 13 %.
///
/// - `min_uses`: a gradient of the GPT example, 512x2048 by 2048x128 numbers, was 1.35 times as fast on the
///   Xeon 6975P when `A` was packed for the three panels of `B`.
/// - `parallel_work`: a second thread made a 64x64 product 1.4 times as fast on the EPYC 9V45 and 1.1 times
///   on the Xeon 6975P. With half of the work, two threads were slower than one on the Xeon.
#[cfg(target_arch = "x86_64")]
pub const AVX512_F32: Tuning = Tuning { parallel_work: 1 << 18, ..AVX2_F32 };

/// As for [`AVX2_F64`].
#[cfg(target_arch = "x86_64")]
pub const AVX512_F64: Tuning = Tuning { parallel_work: 1 << 17, ..AVX2_F64 };

pub const PORTABLE: Tuning = NEON_F32;

/// What decides how long a product takes on one thread. `C` is stored by rows.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// Whether the matrix unit would have to copy `A`, because its columns are not contiguous.
    pub copies_a: bool,
    /// Whether every kernel has to copy `B`, because its rows are not contiguous.
    pub copies_b: bool,
}

impl Shape {
    pub fn of<T>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Shape {
        Shape {
            m: a.rows(),
            n: b.columns(),
            k: a.columns(),
            copies_a: a.row_stride() != 1,
            copies_b: b.column_stride() != 1,
        }
    }

    /// The number of multiplications. Saturating, because expanded operands can have any size.
    pub const fn work(&self) -> usize {
        self.m.saturating_mul(self.n).saturating_mul(self.k)
    }

    /// Whether the matrix unit is faster than NEON. `LANES` is the number of values in a vector of
    /// the unit, 16 or 8.
    ///
    /// Both sides are estimates in nanoseconds, whose terms are the parts of the work: starting,
    /// multiplying, writing `C` and copying. The factors are least-squares fits to 1664 shapes of
    /// `f32` between 1 and 1024 on an M4 Pro. The choice was on average 2 % slower than the better one
    /// of the two. A limit for the number of multiplications was 19 % slower, because the unit is
    /// slow at writing many short rows, whatever the work.
    #[inline]
    pub fn suits_matrix_unit<const LANES: usize>(&self) -> bool {
        const { assert!(LANES == 16 || LANES == 8) };
        let (m, n, k) = (self.m, self.n, self.k);
        // Every fit is far from the limit here, and the estimate takes as long as the product.
        if self.work() < MIN_ESTIMATED_WORK {
            return false;
        }
        let neon_lanes = LANES / 4;
        let [rows, depth] = [m, k].map(|x| x as f32);
        let [m_vectors, n_vectors] = [m, n].map(|x| x.div_ceil(LANES) as f32);
        let quarters_of_k = k.div_ceil(4) as f32;

        let mut unit = 61.0 + 0.257 * depth * m_vectors * n_vectors + 0.195 * rows * n_vectors;
        if !n.is_multiple_of(LANES) {
            unit += 1.53 * rows;
        }
        if self.copies_a {
            unit += 41.0 + 1.7 * m_vectors * quarters_of_k;
        }
        if self.copies_b {
            unit += 38.0 + 1.65 * n_vectors * quarters_of_k;
        }

        let tiles = (m.div_ceil(8) * n.div_ceil(3 * neon_lanes)) as f32;
        let mut neon = 32.0
            + 0.028 / neon_lanes as f32 * rows * n as f32 * depth
            + 0.291 * rows * n.div_ceil(neon_lanes) as f32
            + 0.755 * tiles * depth;
        if self.copies_b {
            neon += 9.3 + 0.296 * n as f32 * depth;
        }
        unit < neon
    }
}

/// With fewer multiplications, the matrix unit is not worth the question.
const MIN_ESTIMATED_WORK: usize = 1024;

/// Results with at most this many rows or columns are computed as products with a vector each, if
/// the matrix unit handles those. It would use only a few rows of each tile otherwise.
pub const MAX_VECTORS: usize = 3;

/// The least work for which a product with a vector uses the matrix unit.
pub const SME2_MIN_VECTOR_WORK: usize = 8 << 10;

/// The least work for which two threads share a product of the matrix unit with a vector. The unit
/// is much faster when the columns of the matrix are contiguous, so that needs more.
pub const UNIT_PARALLEL_WORK: usize = 200 << 10;
pub const UNIT_PARALLEL_COLUMN_WORK: usize = 700 << 10;

/// Multiplications that are worth a thread in a product with a vector.
pub const VECTOR_WORK_PER_THREAD: usize = 32 << 10;

/// Elements that are worth a thread when a matrix is only scaled or copied.
pub const ELEMENTS_PER_THREAD: usize = 32 << 10;
