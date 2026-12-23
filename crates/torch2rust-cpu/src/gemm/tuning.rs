// SPDX-License-Identifier: BSD-3-Clause

//! Every size at which the matrix product changes its method, measured on an M4 Pro.

/// The sizes for one set of kernels.
#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    /// The most values of `k` in a block. Longer blocks update `C` less often, and their panels
    /// need more of the cache.
    pub k_block: usize,
    /// The most rows of `A` and columns of `B` that are packed at a time. Both packed operands
    /// have to stay in the cache that the kernel reads from.
    pub m_block: usize,
    pub n_block: usize,
    /// Products with fewer multiplications stay on one thread.
    pub parallel_work: usize,
    /// Multiplications in a part of a product that one thread takes at a time.
    pub min_task_work: usize,
    pub max_task_work: usize,
}

pub const SME2_F32: Tuning = Tuning {
    k_block: 1024,
    m_block: 2048,
    n_block: 2048,
    parallel_work: 2 << 20,
    min_task_work: 1 << 20,
    max_task_work: 16 << 20,
};

pub const SME2_F64: Tuning = Tuning {
    k_block: 512,
    m_block: 1024,
    n_block: 1024,
    parallel_work: 1 << 19,
    min_task_work: 1 << 18,
    max_task_work: 4 << 20,
};

pub const NEON_F32: Tuning = Tuning {
    k_block: 256,
    m_block: 1024,
    n_block: 3072,
    parallel_work: 1 << 17,
    min_task_work: 1 << 16,
    max_task_work: 4 << 20,
};

pub const NEON_F64: Tuning = Tuning { n_block: 1536, ..NEON_F32 };

pub const PORTABLE: Tuning = NEON_F32;

/// Below this number of multiplications the matrix unit loses to ordinary vectors, because entering
/// streaming mode and moving the data to the unit cost more than the product.
pub const SME2_MIN_WORK: usize = 2048;
