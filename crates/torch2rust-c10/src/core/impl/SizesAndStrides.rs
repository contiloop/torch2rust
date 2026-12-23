// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/impl/SizesAndStrides.h
//   ported  c10/core/impl/SizesAndStrides.cpp

//! The sizes and strides of a tensor in one container.

/// Tensors with at most this many dimensions need no allocation.
pub const MAX_INLINE_SIZE: usize = 5;

/// As many strides as sizes. The strides start at `MAX_INLINE_SIZE` in the inline array and at
/// half of the length in the allocated one.
#[derive(Debug, Clone)]
pub struct SizesAndStrides(Repr);

#[derive(Debug, Clone)]
enum Repr {
    Inline { len: u8, values: [i64; 2 * MAX_INLINE_SIZE] },
    Outline(Box<[i64]>),
}

impl SizesAndStrides {
    /// Panics when the slices differ in length; the callers check it.
    #[inline]
    pub fn new(sizes: &[i64], strides: &[i64]) -> SizesAndStrides {
        assert_eq!(sizes.len(), strides.len());
        let len = sizes.len();
        if len <= MAX_INLINE_SIZE {
            let mut values = [0; 2 * MAX_INLINE_SIZE];
            values[..len].copy_from_slice(sizes);
            values[MAX_INLINE_SIZE..MAX_INLINE_SIZE + len].copy_from_slice(strides);
            SizesAndStrides(Repr::Inline { len: len as u8, values })
        } else {
            SizesAndStrides(Repr::Outline([sizes, strides].concat().into()))
        }
    }

    #[inline]
    pub fn sizes(&self) -> &[i64] {
        match &self.0 {
            Repr::Inline { len, values } => &values[..usize::from(*len)],
            Repr::Outline(values) => &values[..values.len() / 2],
        }
    }

    #[inline]
    pub fn strides(&self) -> &[i64] {
        match &self.0 {
            Repr::Inline { len, values } => &values[MAX_INLINE_SIZE..][..usize::from(*len)],
            Repr::Outline(values) => &values[values.len() / 2..],
        }
    }
}

/// One dimension of size zero, like a tensor that has just been created.
impl Default for SizesAndStrides {
    fn default() -> SizesAndStrides {
        SizesAndStrides::new(&[0], &[1])
    }
}

const _: () = assert!(size_of::<SizesAndStrides>() == 88);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_every_number_of_dimensions() {
        for len in 0..12 {
            let sizes: Vec<i64> = (0..len).collect();
            let strides: Vec<i64> = (100..100 + len).collect();
            let both = SizesAndStrides::new(&sizes, &strides);
            assert_eq!((both.sizes(), both.strides()), (&*sizes, &*strides));
            assert_eq!(matches!(both.0, Repr::Inline { .. }), len <= MAX_INLINE_SIZE as i64);
        }
    }
}
