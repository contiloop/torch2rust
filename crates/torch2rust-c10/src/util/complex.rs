// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/util/complex.h (missing: arithmetic of ComplexHalf, abs, arg, norm, polar)
//   partial torch/headeronly/util/complex.h (missing: operators with a real operand, complex literals)

//! Complex numbers as elements of tensors and as scalars.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number in the layout of C and NumPy: the real part, then the imaginary part.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

impl<T> Complex<T> {
    pub const fn new(re: T, im: T) -> Complex<T> {
        Complex { re, im }
    }
}

macro_rules! arithmetic {
    ($($real:ty),*) => { $(
        impl Complex<$real> {
            pub fn conj(self) -> Self {
                Self::new(self.re, -self.im)
            }

            /// The natural logarithm with an imaginary part between `-pi` and `pi`.
            pub fn ln(self) -> Self {
                Self::new(self.re.hypot(self.im).ln(), self.im.atan2(self.re))
            }
        }

        impl Neg for Complex<$real> {
            type Output = Self;
            fn neg(self) -> Self {
                Self::new(-self.re, -self.im)
            }
        }

        impl Add for Complex<$real> {
            type Output = Self;
            fn add(self, other: Self) -> Self {
                Self::new(self.re + other.re, self.im + other.im)
            }
        }

        impl Sub for Complex<$real> {
            type Output = Self;
            fn sub(self, other: Self) -> Self {
                Self::new(self.re - other.re, self.im - other.im)
            }
        }

        impl Mul for Complex<$real> {
            type Output = Self;
            fn mul(self, other: Self) -> Self {
                let (a, b, c, d) = (self.re, self.im, other.re, other.im);
                Self::new(a * c - b * d, a * d + b * c)
            }
        }

        impl Div for Complex<$real> {
            type Output = Self;
            /// Follows NumPy, which scales by the larger part of the divisor to avoid overflow.
            fn div(self, other: Self) -> Self {
                let (a, b, c, d) = (self.re, self.im, other.re, other.im);
                if c.abs() >= d.abs() {
                    if c == 0.0 && d == 0.0 {
                        return Self::new(a / c.abs(), b / d.abs());
                    }
                    let ratio = d / c;
                    let scale = 1.0 / (c + d * ratio);
                    Self::new((a + b * ratio) * scale, (b - a * ratio) * scale)
                } else {
                    let ratio = c / d;
                    let scale = 1.0 / (d + c * ratio);
                    Self::new((a * ratio + b) * scale, (b * ratio - a) * scale)
                }
            }
        }
    )* };
}

arithmetic!(f32, f64);
