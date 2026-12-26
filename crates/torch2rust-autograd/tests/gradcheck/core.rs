// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const CONVERSIONS: &[Case] = cases! {
    "to" [M], |x| x[0].try_to(ScalarType::Double)?.try_mul_scalar(2.0);
    "_to_copy" [M], |x| ops::_to_copy::call(&x[0], None, None, None, None, false, None);
};

tests! { conversions CONVERSIONS }

pub(super) const NOT_CHECKED: &[&str] = &[];
