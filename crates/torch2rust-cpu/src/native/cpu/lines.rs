// SPDX-License-Identifier: BSD-3-Clause

//! The lines of tensors along one dimension.
//!
//! Kernels such as `softmax`, `cumsum`, `sort` and `gather` do something to every line of their
//! operands along a dimension. The original runs a `TensorIterator` over the other dimensions, whose
//! kernel gets the start of each line. [`Lines`] gives runs of lines that start next to each other, so
//! that a kernel can handle many at once when a line itself has gaps but its neighbours do not.

use crate::engine::parallel_for_balanced;
use std::array::from_fn;
use std::ops::Range;
use torch2rust_c10::{DimVector, TensorMeta};

/// Lines that start at equal distances.
#[derive(Debug, Clone, Copy)]
pub struct Run<const N: usize> {
    /// Where the first line of each operand starts, in elements from the first element.
    pub offsets: [isize; N],
    /// How far the starts of neighbouring lines are apart.
    pub strides: [isize; N],
    pub count: usize,
}

/// The lines of `N` operands whose sizes agree in every other dimension.
#[derive(Debug, Clone)]
pub struct Lines<const N: usize> {
    /// The other dimensions, the innermost first, joined where that is possible.
    shape: DimVector,
    strides: [DimVector; N],
}

/// The sizes and strides of a tensor, where one without dimensions counts as one with a single one.
pub fn nonempty(meta: &TensorMeta) -> (DimVector, DimVector) {
    if meta.dim() == 0 {
        return (DimVector::from_elem(1, 1), DimVector::from_elem(1, 1));
    }
    (DimVector::from_slice(meta.sizes()), DimVector::from_slice(meta.strides()))
}

impl<const N: usize> Lines<N> {
    /// `sizes` are those of the other dimensions; the one of `dim` does not matter. The strides count
    /// elements.
    pub fn new(sizes: &[i64], dim: usize, strides: [&[i64]; N]) -> Lines<N> {
        let mut dims: DimVector = (0..sizes.len() as i64)
            .rev()
            .filter(|other| *other != dim as i64 && sizes[*other as usize] != 1)
            .collect();
        // The first operand decides about the order, and a dimension in which it does not move is
        // left where it is.
        dims.sort_by_key(|dim| strides[0][*dim as usize]);
        let mut lines = Lines { shape: DimVector::new(), strides: from_fn(|_| DimVector::new()) };
        for dim in dims {
            let (size, own) = (sizes[dim as usize], strides.map(|strides| strides[dim as usize]));
            if let Some(inner) = lines.shape.last_mut() {
                let follows = |arg: usize| {
                    lines.strides[arg].last().is_some_and(|stride| stride * *inner == own[arg])
                };
                if (0..N).all(follows) {
                    *inner *= size;
                    continue;
                }
            }
            lines.shape.push(size);
            for (strides, stride) in lines.strides.iter_mut().zip(own) {
                strides.push(stride);
            }
        }
        lines
    }

    pub fn count(&self) -> usize {
        self.shape.iter().product::<i64>() as usize
    }

    /// Whether all lines start at equal distances.
    pub fn is_one_run(&self) -> bool {
        self.shape.len() <= 1
    }

    /// Calls `f` with runs that together have the lines `range`.
    pub fn for_each(&self, range: Range<usize>, mut f: impl FnMut(Run<N>)) {
        let inner = self.shape.first().map_or(1, |size| *size as usize);
        let strides = from_fn(|arg| self.strides[arg].first().map_or(0, |stride| *stride as isize));
        let mut line = range.start;
        while line < range.end {
            let mut rest = line;
            let mut offsets = [0; N];
            for (dim, size) in self.shape.iter().enumerate() {
                let place = (rest % *size as usize) as isize;
                rest /= *size as usize;
                for (offset, strides) in offsets.iter_mut().zip(&self.strides) {
                    *offset += place * strides[dim] as isize;
                }
            }
            let count = (inner - line % inner).min(range.end - line);
            f(Run { offsets, strides, count });
            line += count;
        }
    }

    /// [`Lines::for_each`] for all lines, on several threads if there are more than `grain_size`.
    pub fn parallel_for_each(&self, grain_size: usize, f: impl Fn(Run<N>) + Sync) {
        parallel_for_balanced(0..self.count(), grain_size.max(1), |range| self.for_each(range, &f));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn starts(lines: &Lines<2>, range: Range<usize>) -> Vec<[isize; 2]> {
        let mut starts = Vec::new();
        lines.for_each(range, |run| {
            starts.extend(
                (0..run.count as isize)
                    .map(|i| [0, 1].map(|arg| run.offsets[arg] + i * run.strides[arg])),
            );
        });
        starts
    }

    #[test]
    fn every_line_appears_once() {
        // A contiguous tensor of 2x3x4 and one of 4x3x2 that was transposed.
        let (sizes, strides) = ([2, 3, 4], [&[12, 4, 1][..], &[1, 2, 6][..]]);
        for dim in 0..3 {
            let lines = Lines::new(&sizes, dim, strides);
            let others: Vec<usize> = (0..3).filter(|other| *other != dim).collect();
            let mut expected = Vec::new();
            for i in 0..sizes[others[0]] as isize {
                for j in 0..sizes[others[1]] as isize {
                    expected.push(
                        strides.map(|s| i * s[others[0]] as isize + j * s[others[1]] as isize),
                    );
                }
            }
            let mut actual = starts(&lines, 0..lines.count());
            for cut in 0..lines.count() {
                let parts = [starts(&lines, 0..cut), starts(&lines, cut..lines.count())];
                assert_eq!(parts.concat(), actual);
            }
            actual.sort();
            expected.sort();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn dimensions_without_gaps_are_joined() {
        let lines = Lines::new(&[5, 6, 7], 2, [&[42, 7, 1]]);
        assert_eq!((lines.shape.as_slice(), lines.count()), (&[30][..], 30));
        assert_eq!(Lines::new(&[9], 0, [&[1]]).count(), 1);
        assert_eq!(Lines::new(&[9, 1], 0, [&[1, 1]]).count(), 1);
    }
}
