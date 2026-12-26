// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const PRODUCTS: &[Case] = cases! {
    "mm" [&[2, 3], &[3, 2]], |x| ops::mm::call(&x[0], &x[1]);
    "mm of transposed matrices" [&[3, 2], &[2, 3]], |x| ops::mm::call(&x[0].t(), &x[1].t());
    "bmm" [&[2, 2, 3], &[2, 3, 1]], |x| ops::bmm::call(&x[0], &x[1]);
    "matmul with broadcasting" [&[2, 1, 2, 3], &[3, 2]], |x| x[0].try_matmul(&x[1]);
    "mv" [&[2, 3], &[3]], |x| ops::mv::call(&x[0], &x[1]);
    "dot" [&[3], &[3]], |x| ops::dot::call(&x[0], &x[1]);
    "outer" [&[3], &[2]], |x| ops::outer::call(&x[0], &x[1]);
    "addmm" [&[2], &[2, 3], &[3, 2]], |x| {
        ops::addmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "addmv" [&[2], &[2, 3], &[3]], |x| {
        ops::addmv::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "baddbmm" [&[2, 2, 2], &[2, 2, 3], &[2, 3, 2]], |x| {
        ops::baddbmm::call(&x[0], &x[1], &x[2], scalar(0.5), scalar(1.5))
    };
    "linear" [&[4, 3], &[2, 3], &[2]], |x| ops::linear::call(&x[0], &x[1], Some(&x[2]));
    "einsum" [&[2, 3], &[3, 2], &[2]], |x| ops::einsum::call("ij,jk,k->i", x, None);
};

tests! { products PRODUCTS }

pub(super) const NOT_CHECKED: &[&str] = &[];
