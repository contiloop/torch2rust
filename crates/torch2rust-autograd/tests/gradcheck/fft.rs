// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const FOURIER: &[Case] = cases! {
    "one-sided real FFT" [&[2, 5]], |x| {
        ops::view_as_real::call(&ops::_fft_r2c::call(&x[0], &[0, 1], 1, true)?)
    };
    "full real FFT" [&[6]], |x| {
        ops::view_as_real::call(&ops::_fft_r2c::call(&x[0], &[0], 0, false)?)
    };
    "inverse complex FFT" [&[3, 2]], |x| {
        let z = ops::view_as_complex::call(&x[0])?;
        ops::view_as_real::call(&ops::_fft_c2c::call(&z, &[0], 2, false)?)
    };
    "odd inverse real FFT" [&[3, 2]], |x| {
        let z = ops::view_as_complex::call(&x[0])?;
        ops::_fft_c2r::call(&z, &[0], 1, 5)
    };
    "even inverse real FFT" [&[2, 3, 2]], |x| {
        let z = ops::view_as_complex::call(&x[0])?;
        ops::_fft_c2r::call(&z, &[0, 1], 2, 4)
    };
};

tests! { fourier FOURIER }

pub(super) const NOT_CHECKED: &[&str] = &[];
