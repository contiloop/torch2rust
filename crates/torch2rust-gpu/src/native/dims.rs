// SPDX-License-Identifier: BSD-3-Clause

//! The loops of kernels that do not treat all dimensions alike.
//!
//! [`Dims`] has sizes and, for every operand, strides in elements and a start in bytes. The
//! innermost dimension comes first, as in [`LoopNest`]. Kernels get sizes and strides as numbers,
//! and compile once for each count of dimensions. So few dimensions are better, and
//! [`Dims::simplify`] joins what can be joined.

use crate::command::Command;
use cubecl::prelude::*;
use smallvec::SmallVec;
use torch2rust_aten::LoopNest;
use torch2rust_c10::TensorMeta;

pub(crate) type Numbers = SmallVec<[i64; 6]>;

/// Where an operand is and how it moves with each dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Walk {
    /// Bytes from the start of the memory to the first element.
    pub start: usize,
    pub strides: Numbers,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Dims {
    pub sizes: Numbers,
    pub walks: SmallVec<[Walk; 4]>,
}

impl Dims {
    pub fn numel(&self) -> i64 {
        self.sizes.iter().product()
    }

    pub fn rank(&self) -> usize {
        self.sizes.len()
    }

    /// The loops of an iterator. Its strides must not be negative.
    pub fn from_nest(nest: &LoopNest) -> Dims {
        let walk = |arg: usize| Walk {
            start: nest.data_ptr(arg).get().addr(),
            strides: nest.strides(arg).iter().map(|s| s / nest.element_size(arg)).collect(),
        };
        Dims {
            sizes: nest.shape().iter().copied().collect(),
            walks: (0..nest.ntensors()).map(walk).collect(),
        }
    }

    /// Some dimensions of one shape, given by their numbers, for tensors of that rank.
    pub fn select(metas: &[&TensorMeta], sizes: &[i64], dims: &[usize]) -> Dims {
        let walk = |meta: &&TensorMeta| Walk {
            start: meta.storage_offset() as usize * meta.itemsize(),
            strides: dims.iter().map(|dim| meta.strides()[*dim]).collect(),
        };
        Dims {
            sizes: dims.iter().map(|dim| sizes[*dim]).collect(),
            walks: metas.iter().map(walk).collect(),
        }
    }

    /// Adds an operand whose elements are next to each other in the order of the loops.
    pub fn push_dense(&mut self) {
        let mut step = 1;
        let next = |size: &i64| {
            let stride = step;
            step *= size;
            stride
        };
        let strides = self.sizes.iter().map(next).collect();
        self.walks.push(Walk { start: 0, strides });
    }

    /// Splits off the dimensions from `count` on.
    pub fn split_off(&mut self, count: usize) -> Dims {
        let mut rest = self.clone();
        rest.sizes.drain(..count);
        self.sizes.truncate(count);
        for (walk, rest) in self.walks.iter_mut().zip(&mut rest.walks) {
            rest.strides.drain(..count);
            walk.strides.truncate(count);
        }
        rest
    }

    /// Drops dimensions of length one, and joins neighbours that every operand passes through
    /// without a jump. At least one dimension is left.
    pub fn simplify(mut self) -> Dims {
        let mut kept: usize = 0;
        for dim in 0..self.rank() {
            if self.sizes[dim] == 1 {
                continue;
            }
            let previous = kept.wrapping_sub(1);
            let is_joined = kept > 0
                && self
                    .walks
                    .iter()
                    .all(|walk| walk.strides[dim] == walk.strides[previous] * self.sizes[previous]);
            if is_joined {
                self.sizes[previous] *= self.sizes[dim];
                continue;
            }
            self.sizes[kept] = self.sizes[dim];
            for walk in &mut self.walks {
                walk.strides[kept] = walk.strides[dim];
            }
            kept += 1;
        }
        if kept == 0 {
            self.sizes = SmallVec::from_slice(&[1]);
            for walk in &mut self.walks {
                walk.strides = SmallVec::from_slice(&[0]);
            }
            return self;
        }
        self.sizes.truncate(kept);
        for walk in &mut self.walks {
            walk.strides.truncate(kept);
        }
        self
    }

    /// Whether the numbers of all elements and all places fit 32 bits.
    pub fn fits_32_bits(&self) -> bool {
        let max = i64::from(u32::MAX);
        let extent = |walk: &Walk| -> i64 {
            walk.strides.iter().zip(&self.sizes).map(|(stride, size)| stride * (size - 1)).sum()
        };
        self.numel() <= max && self.walks.iter().all(|walk| extent(walk) <= max)
    }
}

impl<'a> Command<'a> {
    /// Adds a list of sizes or strides, for an argument that is a [`Sequence`].
    pub fn dims(self, values: &[i64]) -> Command<'a> {
        self.u32s(values.iter().map(|value| *value as u32))
    }
}

/// The place of an element, from its number and the sizes and strides of some dimensions.
#[cube]
pub(crate) fn offset_of(index: u32, sizes: &Sequence<u32>, strides: &Sequence<u32>) -> u32 {
    let rank = sizes.len().comptime();
    let mut rest = index;
    let mut offset = 0u32;
    #[unroll]
    for dim in 0..rank {
        if comptime![dim + 1 == rank] {
            offset += rest * strides[dim];
        } else {
            let next = rest / sizes[dim];
            offset += (rest - next * sizes[dim]) * strides[dim];
            rest = next;
        }
    }
    offset
}

/// Reads an element as another type. A `bool` is a byte that is not 0.
#[cube]
pub(crate) fn load<E: Numeric, S: Numeric>(
    memory: &[E],
    place: u32,
    #[comptime] is_bool: bool,
) -> S {
    let value = memory[place as usize];
    if is_bool { S::cast_from(value != E::from_int(0)) } else { S::cast_from(value) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(sizes: &[i64], strides: &[&[i64]]) -> Dims {
        let walk = |strides: &&[i64]| Walk { start: 8, strides: SmallVec::from_slice(strides) };
        Dims { sizes: SmallVec::from_slice(sizes), walks: strides.iter().map(walk).collect() }
    }

    #[test]
    fn neighbours_are_joined() {
        assert_eq!(dims(&[2, 3, 4], &[&[1, 2, 6]]).simplify(), dims(&[24], &[&[1]]));
        assert_eq!(
            dims(&[2, 3], &[&[1, 2], &[0, 1]]).simplify(),
            dims(&[2, 3], &[&[1, 2], &[0, 1]])
        );
        assert_eq!(dims(&[1, 5, 1, 2], &[&[9, 1, 7, 5]]).simplify(), dims(&[10], &[&[1]]));
        assert_eq!(dims(&[1, 1], &[&[3, 4]]).simplify(), dims(&[1], &[&[0]]));
        assert_eq!(dims(&[], &[&[]]).simplify(), dims(&[1], &[&[0]]));
        assert_eq!(dims(&[4, 3], &[&[0, 0]]).simplify(), dims(&[12], &[&[0]]));
    }

    #[test]
    fn dense_operands_follow_the_loops() {
        let mut inner = dims(&[2, 3, 4], &[&[5, 6, 7]]);
        inner.push_dense();
        assert_eq!(inner.walks[1].strides.to_vec(), [1, 2, 6]);
        let outer = inner.split_off(1);
        assert_eq!((inner.sizes.to_vec(), outer.sizes.to_vec()), (vec![2], vec![3, 4]));
        assert_eq!(outer.walks[1].strides.to_vec(), [2, 6]);
    }
}
