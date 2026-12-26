// SPDX-License-Identifier: BSD-3-Clause

//! Two vectors hold a block of interleaved complex elements. Split them only for operations
//! that need both components, and use the existing portable, NEON and AVX2 dispatch.

use super::super::loops::{for_each, grain};
use super::{Isa, Kernel, Real, Vectorized, with_isa};
use torch2rust_aten::LoopNest;
use torch2rust_c10::{Complex, ScalarType};

#[derive(Clone, Copy)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Conj,
    Abs,
}

struct Row {
    out: *mut u8,
    x: *const u8,
    y: *const u8,
    len: usize,
    op: Op,
    dtype: ScalarType,
}

impl Kernel for Row {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self) {
        // SAFETY: rows() selects the corresponding component type and each row is locked.
        unsafe {
            match self.dtype {
                ScalarType::ComplexFloat => self.run_row::<I::F32>(),
                ScalarType::ComplexDouble => self.run_row::<I::F64>(),
                _ => unreachable!(),
            }
        }
    }
}

#[inline(always)]
unsafe fn load<V: Vectorized>(ptr: *const V::Element) -> [V; 2] {
    // SAFETY: the caller guarantees one full block of complex elements.
    unsafe { V::deinterleave2(V::loadu(ptr), V::loadu(ptr.add(V::SIZE))) }
}

impl Row {
    #[inline(always)]
    unsafe fn run_row<V: Vectorized>(self) {
        let out = self.out.cast::<V::Element>();
        let (x, y) = (self.x.cast::<V::Element>(), self.y.cast::<V::Element>());
        let mut i = 0;
        // SAFETY: pointers address contiguous rows of len elements. A magnitude result has
        // only one component. Load both operands before writing an in-place result.
        unsafe {
            while self.len - i >= V::SIZE {
                let [a, b] = load::<V>(x.add(2 * i));
                let mut pair = match self.op {
                    Op::Conj => [a, -b],
                    Op::Abs => {
                        let (a, b) = (a.abs(), b.abs());
                        let hi = a.maximum(b);
                        let lo = a.minimum(b);
                        let r = lo / hi;
                        let mag = hi * (V::one() + r * r).sqrt();
                        let inf = V::splat(V::Element::INFINITY);
                        let mag = V::select(hi.eq(V::zero()), V::zero(), mag);
                        V::select(a.eq(inf) | b.eq(inf), inf, mag).storeu(out.add(i));
                        i += V::SIZE;
                        continue;
                    }
                    op => {
                        let [c, d] = load::<V>(y.add(2 * i));
                        match op {
                            Op::Add => [a + c, b + d],
                            Op::Sub => [a - c, b - d],
                            _ => [a * c - b * d, a * d + b * c],
                        }
                    }
                };
                // Splitting the even and odd lanes rotates the lane-index bits by one.
                // Another log2(SIZE) rotations restore the interleaved order.
                for _ in 0..V::SIZE.trailing_zeros() {
                    pair = V::deinterleave2(pair[0], pair[1]);
                }
                pair[0].storeu(out.add(2 * i));
                pair[1].storeu(out.add(2 * i + V::SIZE));
                i += V::SIZE;
            }
            while i < self.len {
                let Complex { re: a, im: b } = x.cast::<Complex<V::Element>>().add(i).read();
                let z = match self.op {
                    Op::Conj => Complex::new(a, -b),
                    Op::Abs => {
                        out.add(i).write(V::Element::from_f64(a.to_f64().hypot(b.to_f64())));
                        i += 1;
                        continue;
                    }
                    op => {
                        let Complex { re: c, im: d } =
                            y.cast::<Complex<V::Element>>().add(i).read();
                        match op {
                            Op::Add => Complex::new(a + c, b + d),
                            Op::Sub => Complex::new(a - c, b - d),
                            _ => Complex::new(a * c - b * d, a * d + b * c),
                        }
                    }
                };
                out.cast::<Complex<V::Element>>().add(i).write(z);
                i += 1;
            }
        }
    }
}

pub(crate) fn rows(nest: &LoopNest, dtype: ScalarType, op: Op) -> bool {
    if !matches!(dtype, ScalarType::ComplexFloat | ScalarType::ComplexDouble)
        || !nest.has_contiguous_first_dim()
    {
        return false;
    }
    let binary = matches!(op, Op::Add | Op::Sub | Op::Mul);
    let width = dtype.element_size() as i64;
    if nest.ntensors() != if binary { 3 } else { 2 }
        || nest.element_size(0) != if matches!(op, Op::Abs) { width / 2 } else { width }
        || (1..nest.ntensors()).any(|j| nest.element_size(j) != width)
    {
        return false;
    }
    for_each(nest, grain::SIMPLE, &|ptrs, strides, len, count| {
        for j in 0..count {
            let at = |k: usize| ptrs[k].wrapping_offset((j * strides[ptrs.len() + k]) as isize);
            with_isa(Row {
                out: at(0),
                x: at(1),
                y: if binary { at(2) } else { at(1) },
                len: len as usize,
                dtype,
                op,
            });
        }
    });
    true
}
