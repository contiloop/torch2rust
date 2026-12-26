// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/TensorOperators.h (missing: comparison operators)

//! `+`, `-`, `*`, `/`, `%` and the negation of tensors, with tensors and numbers on either side.
//!
//! They panic when the operands do not fit, like the methods without `try_`. A tensor on either side
//! can be given by value or by reference, which is the same because a tensor is a handle.

use crate::{Tensor, functions};
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};
use std::ops::{
    BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, ShlAssign, Shr,
    ShrAssign,
};
use torch2rust_c10::Scalar;

macro_rules! operator {
    ($trait:ident, $method:ident, $op:ident, $scalar_op:ident,
     $assign:ident, $assign_method:ident, $op_:ident, $scalar_op_:ident) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: &Tensor) -> Tensor {
                functions::$op(self, other)
            }
        }

        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: Tensor) -> Tensor {
                functions::$op(self, &other)
            }
        }

        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: &Tensor) -> Tensor {
                functions::$op(&self, other)
            }
        }

        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: Tensor) -> Tensor {
                functions::$op(&self, &other)
            }
        }

        impl<S: Into<Scalar>> $trait<S> for &Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: S) -> Tensor {
                functions::$scalar_op(self, other)
            }
        }

        impl<S: Into<Scalar>> $trait<S> for Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: S) -> Tensor {
                functions::$scalar_op(&self, other)
            }
        }

        /// Changes the tensor in place, and with it every other handle and view, as in Python.
        impl $assign<&Tensor> for Tensor {
            #[track_caller]
            fn $assign_method(&mut self, other: &Tensor) {
                self.$op_(other);
            }
        }

        impl $assign<Tensor> for Tensor {
            #[track_caller]
            fn $assign_method(&mut self, other: Tensor) {
                self.$op_(&other);
            }
        }

        impl<S: Into<Scalar>> $assign<S> for Tensor {
            #[track_caller]
            fn $assign_method(&mut self, other: S) {
                self.$scalar_op_(other);
            }
        }
    };
}

operator!(
    BitAnd,
    bitand,
    bitwise_and,
    bitwise_and_scalar,
    BitAndAssign,
    bitand_assign,
    bitwise_and_,
    bitwise_and__scalar
);
operator!(
    BitOr,
    bitor,
    bitwise_or,
    bitwise_or_scalar,
    BitOrAssign,
    bitor_assign,
    bitwise_or_,
    bitwise_or__scalar
);
operator!(
    BitXor,
    bitxor,
    bitwise_xor,
    bitwise_xor_scalar,
    BitXorAssign,
    bitxor_assign,
    bitwise_xor_,
    bitwise_xor__scalar
);
operator!(
    Shl,
    shl,
    bitwise_left_shift,
    bitwise_left_shift_tensor_scalar,
    ShlAssign,
    shl_assign,
    bitwise_left_shift_,
    bitwise_left_shift__tensor_scalar
);
operator!(
    Shr,
    shr,
    bitwise_right_shift,
    bitwise_right_shift_tensor_scalar,
    ShrAssign,
    shr_assign,
    bitwise_right_shift_,
    bitwise_right_shift__tensor_scalar
);
operator!(Add, add, add, add_scalar, AddAssign, add_assign, add_, add__scalar);
operator!(Sub, sub, sub, sub_scalar, SubAssign, sub_assign, sub_, sub__scalar);
operator!(Mul, mul, mul, mul_scalar, MulAssign, mul_assign, mul_, mul__scalar);
operator!(
    Rem,
    rem,
    remainder,
    remainder_scalar,
    RemAssign,
    rem_assign,
    remainder_,
    remainder__scalar
);
operator!(Div, div, div, div_scalar, DivAssign, div_assign, div_, div__scalar);

/// Defines the operators with a number on the left. With only one type of each kind, the compiler
/// knows what `(1.0 - &x).sum()` means; `f32` and `i32` as well would make the literal ambiguous.
macro_rules! number_first {
    ($($number:ty),*) => { $(
        number_first!(@$number, BitAnd,bitand,|x: Scalar,t:&Tensor|functions::bitwise_and_scalar_tensor(x,t));
        number_first!(@$number, BitOr,bitor,|x: Scalar,t:&Tensor|functions::bitwise_or_scalar_tensor(x,t));
        number_first!(@$number, BitXor,bitxor,|x: Scalar,t:&Tensor|functions::bitwise_xor_scalar_tensor(x,t));
        number_first!(@$number, Shl,shl,|x: Scalar,t:&Tensor|functions::bitwise_left_shift_scalar_tensor(x,t));
        number_first!(@$number, Shr,shr,|x: Scalar,t:&Tensor|functions::bitwise_right_shift_scalar_tensor(x,t));
        number_first!(@$number, Add, add, |x: Scalar, t: &Tensor| functions::add_scalar(t, x));
        number_first!(@$number, Mul, mul, |x: Scalar, t: &Tensor| functions::mul_scalar(t, x));
        number_first!(@$number, Sub, sub, |x: Scalar, t: &Tensor| functions::sub(&number(x, t), t));
        number_first!(@$number, Rem, rem, |x: Scalar, t: &Tensor| functions::remainder_scalar_tensor(x,t));
        number_first!(@$number, Div, div, |x: Scalar, t: &Tensor| functions::div(&number(x, t), t));
    )* };
    (@$number:ty, $trait:ident, $method:ident, $body:expr) => {
        impl $trait<&Tensor> for $number {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: &Tensor) -> Tensor {
                $body(self.into(), other)
            }
        }

        impl $trait<Tensor> for $number {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, other: Tensor) -> Tensor {
                $body(self.into(), &other)
            }
        }
    };
}

number_first!(
    f64,
    i64,
    torch2rust_c10::Complex<f64>,
    torch2rust_c10::Complex<f32>,
    torch2rust_c10::Complex<torch2rust_c10::f16>
);

#[track_caller]
fn number(value: Scalar, other: &Tensor) -> Tensor {
    let number = crate::scalar_ops::wrapped_scalar_tensor_for(value, other);
    number.unwrap_or_else(|error| panic!("{error}"))
}

impl Neg for &Tensor {
    type Output = Tensor;
    #[track_caller]
    fn neg(self) -> Tensor {
        functions::neg(self)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    #[track_caller]
    fn neg(self) -> Tensor {
        functions::neg(&self)
    }
}

impl Not for &Tensor {
    type Output = Tensor;
    #[track_caller]
    fn not(self) -> Tensor {
        self.bitwise_not()
    }
}
impl Not for Tensor {
    type Output = Tensor;
    #[track_caller]
    fn not(self) -> Tensor {
        self.bitwise_not()
    }
}
