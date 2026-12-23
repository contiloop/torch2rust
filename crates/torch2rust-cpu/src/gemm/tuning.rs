// SPDX-License-Identifier: BSD-3-Clause

//! Every size at which the matrix product changes its method, measured on an M4 Pro.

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
    /// An operand that a kernel can read in place is packed when the values for the first and the
    /// last `k` of a block are farther apart than this.
    pub max_in_place_bytes: usize,
    /// The same for operands whose rows are a multiple of [`CONFLICTING_STRIDE`] apart, on one
    /// thread and on several. Several threads gain less from packing, because each of them uses
    /// the copy for a part of the product only.
    pub max_conflicting_bytes: [usize; 2],
    /// A result that is larger is fetched ahead of its use.
    pub max_cached_bytes: usize,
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

/// Rows that are a multiple of this many bytes apart fall into a few sets of the cache and evict each
/// other. A 512x512 product of `f32`, whose rows are 2 KiB apart, ran a sixth slower in place than
/// one of 448x448.
pub const CONFLICTING_STRIDE: usize = 2048;

/// The matrix unit is so fast that one thread finishes a 192x192 product in 8 µs. Up to there a
/// second thread gains less than it costs, because it uses the unit of the other cluster, which
/// first has to fetch the operands from the caches of this one. The four cores of a cluster share
/// one unit. More than two threads still help large products: while one updates `C` or packs, the
/// other computes.
pub const SME2_F32: Tuning = Tuning {
    k_block: 1024,
    m_block: 2048,
    n_block: 2048,
    max_in_place_bytes: 6 << 20,
    max_conflicting_bytes: [256 << 10, 4 << 20],
    max_cached_bytes: 4 << 20,
    parallel_work: 10 << 20,
    work_per_thread: 8 << 20,
    min_task_work: 1 << 20,
    max_task_work: 16 << 20,
    needs_performance_core: true,
};

/// The unit computes a quarter as many `f64` products as `f32` products.
pub const SME2_F64: Tuning = Tuning {
    m_block: 1024,
    n_block: 1024,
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
    max_in_place_bytes: 6 << 20,
    max_conflicting_bytes: [256 << 10, 4 << 20],
    max_cached_bytes: 4 << 20,
    parallel_work: 1 << 18,
    work_per_thread: 1 << 16,
    min_task_work: 1 << 16,
    max_task_work: 4 << 20,
    needs_performance_core: false,
};

pub const NEON_F64: Tuning = Tuning { n_block: 1536, ..NEON_F32 };

pub const PORTABLE: Tuning = NEON_F32;

/// Below this number of multiplications the matrix unit loses to ordinary vectors, because entering
/// streaming mode and moving the data to the unit cost more than the product.
pub const SME2_MIN_WORK: usize = 2048;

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
