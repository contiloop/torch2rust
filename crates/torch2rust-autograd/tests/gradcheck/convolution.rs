// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const IMAGES: &[Case] = cases! {
    "convolution" [IMAGE, &[4, 1, 2, 2], &[4]], |x| {
        let bias = Some(&x[2]);
        ops::convolution::call(
            &x[0], &x[1], bias, &[2, 1], &[1, 0], &[1, 2], false, &[0], 2,
        )
    };
    "_convolution over one dimension" [&[2, 2, 5], &[3, 2, 2]], |x| ops::_convolution::call(
        &x[0], &x[1], None, &[1], &[1], &[2], false, &[0], 1, false, false, true, true,
    );
    "convolution_overrideable" [&[1, 2, 3, 3], &[1, 2, 2, 2], &[1]], |x| {
        let bias = Some(&x[2]);
        ops::convolution_overrideable::call(
            &x[0], &x[1], bias, &[1, 1], &[0, 0], &[1, 1], false, &[0, 0], 1,
        )
    };
    "conv2d with the same size" [&[1, 1, 3, 4], &[1, 1, 2, 3]], |x| {
        ops::conv2d_padding::call(&x[0], &x[1], None, &[1], "same", &[1], 1)
    };
    "max_pool2d" [IMAGE], |x| ops::max_pool2d::call(&x[0], &[3, 2], &[1], &[1], &[1], false);
    "avg_pool2d" [IMAGE], |x| {
        ops::avg_pool2d::call(&x[0], &[2], &[1, 2], &[1, 0], true, false, None)
    };
    "adaptive_avg_pool2d" [IMAGE], |x| ops::adaptive_avg_pool2d::call(&x[0], &[3, 2]);
};

tests! { images IMAGES }

pub(super) const NOT_CHECKED: &[&str] = &[];
