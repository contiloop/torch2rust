// SPDX-License-Identifier: BSD-3-Clause

//! Sine and cosine of the same angle, with the bits that the original gets.
//!
//! Where C++ needs both, the compiler for Apple systems calls one function of the C library that
//! computes them together. In about one of forty angles, its last bit differs from `sin` and `cos`.
//! Rust does the same only in optimized builds, so random numbers would depend on the build.

pub trait SinCos: Sized {
    fn sin_cos_together(self) -> (Self, Self);
}

#[cfg(target_vendor = "apple")]
mod apple {
    #[repr(C)]
    pub struct Pair<T> {
        pub sin: T,
        pub cos: T,
    }

    // SAFETY: `math.h` of the system declares both like this, for its inline function `__sincos`. They
    // take and return numbers only, and accept every number.
    unsafe extern "C" {
        pub safe fn __sincosf_stret(angle: f32) -> Pair<f32>;
        pub safe fn __sincos_stret(angle: f64) -> Pair<f64>;
    }
}

macro_rules! sin_cos {
    ($($T:ident, $together:ident;)*) => { $(
        impl SinCos for $T {
            #[inline]
            fn sin_cos_together(self) -> ($T, $T) {
                #[cfg(target_vendor = "apple")]
                {
                    let apple::Pair { sin, cos } = apple::$together(self);
                    (sin, cos)
                }
                #[cfg(not(target_vendor = "apple"))]
                self.sin_cos()
            }
        }
    )* };
}

sin_cos! {
    f32, __sincosf_stret;
    f64, __sincos_stret;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_are_close_to_the_separate_functions() {
        for i in -1000..1000 {
            let angle = f64::from(i) * 0.013;
            let (sin, cos) = angle.sin_cos_together();
            assert!((sin - angle.sin()).abs() < 1e-15 && (cos - angle.cos()).abs() < 1e-15);
            let (sin, cos) = (angle as f32).sin_cos_together();
            assert!((f64::from(sin) - angle.sin()).abs() < 1e-6);
            assert!((f64::from(cos) - angle.cos()).abs() < 1e-6);
        }
    }
}
