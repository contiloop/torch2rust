// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/BinaryOpsKernel.cpp (missing: operators outside selection.rs)

//! Arithmetic, comparison and logic with two operands.

use super::loops::{Stored, binary_kernel, cpu_kernel_vec, grain};
use super::vec::{Real, Vectorized};
use crate::vec_op;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_aten::native::binary_ops::RoundingMode;
use torch2rust_aten::{
    TensorIterator, at_dispatch_integral_types, at_dispatch_opmath,
    at_dispatch_ordinary_and_complex, at_dispatch_ordinary_types, at_dispatch_stored_and_complex,
};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Element, Result, Scalar, ScalarType, torch_error};

/// Arithmetic of integers, which wraps around.
pub trait Integer: Stored + Ord {
    fn wrapping_add(self, other: Self) -> Self;
    fn wrapping_mul(self, other: Self) -> Self;
    fn wrapping_neg(self) -> Self;
    fn wrapping_div(self, other: Self) -> Self;
    fn wrapping_rem(self, other: Self) -> Self;
    fn is_negative(self) -> bool;
    fn to_i64(self) -> i64;
    const ZERO: Self;
    const ONE: Self;
}

macro_rules! integers {
    ($($T:ident $is_negative:expr;)*) => { $(
        impl Integer for $T {
            #[inline(always)]
            fn wrapping_add(self, other: $T) -> $T {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn wrapping_mul(self, other: $T) -> $T {
                self.wrapping_mul(other)
            }
            #[inline(always)]
            fn wrapping_neg(self) -> $T {
                self.wrapping_neg()
            }
            #[inline(always)]
            fn wrapping_div(self, other: $T) -> $T {
                self.wrapping_div(other)
            }
            #[inline(always)]
            fn wrapping_rem(self, other: $T) -> $T {
                self.wrapping_rem(other)
            }
            #[inline(always)]
            fn is_negative(self) -> bool {
                $is_negative(self)
            }
            #[inline(always)]
            fn to_i64(self) -> i64 {
                self.into()
            }
            const ZERO: $T = 0;
            const ONE: $T = 1;
        }
    )* };
}

integers! {
    u8 |_| false;
    i8 |x| x < 0;
    i16 |x| x < 0;
    i32 |x| x < 0;
    i64 |x| x < 0;
}

vec_op! {
    Add: |[a, b]| a + b;

    Sub: |[a, b]| a - b;
    Mul: |[a, b]| a * b;
    Scale { value }: |self, [a]| a * V::splat(self.value);
    DivideBy { value }: |self, [a]| a / V::splat(self.value);
    Div: |[a, b]| a / b;
    Fmod: long |[a,b]| a.map2(b, modulo::<_,false>);
    Remainder: long |[a,b]| a.map2(b, modulo::<_,true>);
    DivTrunc: |[a, b]| (a / b).trunc();
    DivFloor: long |[a, b]| div_floor_floating_vec(a, b);
    Fmax: |[a,b]| V::select(a.isnan(),b,V::select(b.isnan(),a,a.maximum(b)));
    Fmin: |[a,b]| V::select(a.isnan(),b,V::select(b.isnan(),a,a.minimum(b)));
    Atan2: long |[a,b]| a.map2(b,atan2_value);
    Hypot: long |[a,b]| a.map2(b,hypot);
    Maximum: |[a, b]| a.maximum(b);
    Minimum: |[a, b]| a.minimum(b);
    SquaredDifference: |[a, b]| {
        let difference = a - b;
        difference * difference
    };
    SigmoidBackward: |[grad, y]| grad * (V::one() - y) * y;
    TanhBackward: |[grad, y]| grad * y.neg_mul_add(y, V::one());
}

/// The largest integer that is not above `a / b`, as `//` in Python: the rest has the sign of `b`.
fn div_floor_floating<T: Real>(a: T, b: T) -> T {
    let [a, b] = [a, b].map(T::to_f64);
    if b == 0.0 {
        return T::from_f64(a / b);
    }
    let rest = a % b;
    let mut quotient = (a - rest) / b;
    if rest != 0.0 && (b < 0.0) != (rest < 0.0) {
        quotient -= 1.0;
    }
    if quotient == 0.0 {
        return T::from_f64(0f64.copysign(a / b));
    }
    let whole = quotient.floor();
    T::from_f64(if quotient - whole > 0.5 { whole + 1.0 } else { whole })
}

/// [`div_floor_floating`] for vectors. In `f64`, a quotient of two numbers of `f32` never rounds up to
/// an integer, so that rounding down is exact.
#[inline(always)]
fn div_floor_floating_vec<V: Vectorized>(a: V, b: V) -> V {
    if size_of::<V::Element>() == size_of::<f64>() {
        return a.map2(b, div_floor_floating);
    }
    let ([a0, a1], [b0, b1]) = (a.widen(), b.widen());
    let result = V::narrow([(a0 / b0).floor(), (a1 / b1).floor()]);
    let infinity = V::splat(V::Element::INFINITY);
    let is_simple = a.abs().lt(infinity) & b.abs().lt(infinity) & !b.eq(V::zero());
    if V::any(!is_simple) {
        return V::select(is_simple, result, a.map2(b, div_floor_floating));
    }
    result
}

#[derive(Clone, Copy)]
struct AddScaled<T> {
    alpha: T,
}

impl<T: Real> super::loops::VecOp<T, 2> for AddScaled<T> {
    #[inline(always)]
    fn call<V: Vectorized<Element = T>>(self, [a, b]: [V; 2]) -> V {
        V::splat(self.alpha).mul_add(b, a)
    }

    fn reduced_tail(self, [a, b]: &[[T; 128]; 2], out: &mut [T], bfloat: bool, contiguous: bool) {
        // ufunc/add.h uses fmadd for pairs of vectors. NEON BFloat16 and the
        // scalar loop round the product before adding the first operand.
        let block = if cfg!(target_arch = "aarch64") { 16 } else { 32 };
        let start = if contiguous && !(bfloat && cfg!(target_arch = "aarch64")) {
            out.len() / block * block
        } else {
            0
        };
        let dtype = if bfloat { ScalarType::BFloat16 } else { ScalarType::Half };
        for i in start..out.len() {
            out[i] = a[i] + super::opmath::round(self.alpha * b[i], dtype);
        }
    }
}

/// `a + alpha * b`. The original generates it from `ufunc/add.h`.
pub fn add_kernel(iter: &mut TensorIterator, alpha: Scalar) -> Result<()> {
    if iter.common_dtype().is_complex_type() {
        let alpha: torch2rust_c10::Complex<f64> = alpha.to()?;
        if alpha.im == 0. && alpha.re.abs() == 1. {
            use super::vec::complex::{Op, rows};
            let op = if alpha.re == 1. { Op::Add } else { Op::Sub };
            if rows(&*iter.lock()?, iter.common_dtype(), op) {
                return Ok(());
            }
        }
        if iter.common_dtype() == ScalarType::ComplexHalf {
            type H = torch2rust_c10::Complex<torch2rust_c10::f16>;
            return binary_kernel(iter, grain::SIMPLE, |x: H, y: H| {
                let (a, b): (super::complex_kernel::Z, super::complex_kernel::Z) =
                    (torch2rust_c10::convert(x), torch2rust_c10::convert(y));
                torch2rust_c10::convert::<H, _>(a + alpha * b)
            });
        }
        return super::complex_kernel::binary(iter, "add_kernel", |a, b| a + alpha * b);
    }
    let dtype = iter.dtype(0);
    if dtype == ScalarType::Bool {
        let alpha: bool = alpha.to()?;
        return binary_kernel(iter, grain::SIMPLE, move |a: bool, b: bool| a | (alpha & b));
    }
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "add_cpu", T => {
            let alpha: T = super::opmath::round(alpha.to()?, dtype);
            if alpha == T::ONE {
                cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, Add)
            } else if alpha == -T::ONE {
                cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, Sub)
            } else {
                cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, AddScaled { alpha })
            }
        });
    }
    at_dispatch_integral_types!(dtype, "add_cpu", T => {
        let alpha: T = alpha.to()?;
        if alpha == 1 {
            return binary_kernel(iter, grain::SIMPLE, |a: T, b: T| a.wrapping_add(b));
        }
        let scaled = move |a: T, b: T| a.wrapping_add(alpha.wrapping_mul(b));
        binary_kernel(iter, grain::SIMPLE, scaled)
    })
}

pub fn mul_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.common_dtype().is_complex_type()
        && super::vec::complex::rows(
            &*iter.lock()?,
            iter.common_dtype(),
            super::vec::complex::Op::Mul,
        )
    {
        return Ok(());
    }
    if iter.common_dtype().is_complex_type() {
        if iter.common_dtype() == ScalarType::ComplexHalf {
            type H = torch2rust_c10::Complex<torch2rust_c10::f16>;
            return binary_kernel(iter, grain::SIMPLE, |x: H, y: H| {
                let (a, b): (super::complex_kernel::Z, super::complex_kernel::Z) =
                    (torch2rust_c10::convert(x), torch2rust_c10::convert(y));
                torch2rust_c10::convert::<H, _>(a * b)
            });
        }
        return super::complex_kernel::binary(iter, "mul_kernel", |a, b| a * b);
    }
    if iter.common_dtype().is_reduced_floating_type()
        && let Some(original) = iter.original_cpu_scalar(2)?
    {
        let value: f32 = original.to()?;
        let locked = iter.lock()?;
        let mut row = locked.clone();
        row.remove_operand(2);
        super::loops::reduced_for_each::<f32, 1>(
            &row,
            grain::SIMPLE,
            Scale { value },
            iter.common_dtype() == ScalarType::BFloat16,
        );
        return Ok(());
    }
    let dtype = iter.common_dtype();
    if dtype == ScalarType::Bool {
        return binary_kernel(iter, grain::SIMPLE, |a: bool, b: bool| a & b);
    }
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "mul_cpu", T => {
            cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, Mul)
        });
    }
    at_dispatch_integral_types!(dtype, "mul_cpu", [UInt16: u16, UInt32: u32, UInt64: u64], T => {
        binary_kernel(iter, grain::SIMPLE, |a: T, b: T| a.wrapping_mul(b))
    })
}

pub fn div_kernel(iter: &mut TensorIterator, mode: RoundingMode) -> Result<()> {
    match mode {
        RoundingMode::True => div_true_kernel(iter),
        RoundingMode::Trunc => div_trunc_kernel(iter),
        RoundingMode::Floor => div_floor_kernel(iter),
    }
}

pub fn div_true_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.common_dtype().is_complex_type() {
        return super::complex_kernel::binary(iter, "div_true_kernel", |a, b| a / b);
    }
    if iter.common_dtype().is_reduced_floating_type()
        && let Some(original) = iter.original_cpu_scalar(2)?
    {
        let value: f32 = original.to()?;
        let locked = iter.lock()?;
        let mut row = locked.clone();
        row.remove_operand(2);
        super::loops::reduced_for_each::<f32, 1>(
            &row,
            grain::SIMPLE,
            DivideBy { value },
            iter.common_dtype() == ScalarType::BFloat16,
        );
        return Ok(());
    }
    at_dispatch_opmath!(iter.common_dtype(), "div_cpu", T => {
        cpu_kernel_vec::<T, 2>(iter, grain::DIVISION, Div)
    })
}

/// Runs a division of integers. Zero as a divisor is an error.
fn divide<T: Integer>(iter: &TensorIterator, f: impl Fn(T, T) -> T + Sync) -> Result<()> {
    let has_zero = AtomicBool::new(false);
    binary_kernel(iter, grain::DIVISION, |a: T, b: T| {
        if b == T::ZERO {
            has_zero.store(true, Ordering::Relaxed);
            return T::ZERO;
        }
        f(a, b)
    })?;
    if has_zero.into_inner() {
        return Err(torch_error!(Runtime, "ZeroDivisionError"));
    }
    Ok(())
}

fn modulo<T: Real, const FLOOR: bool>(a: T, b: T) -> T {
    let b = b.to_f64();
    let r = a.to_f64() % b;
    T::from_f64(if FLOOR && r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r })
}

pub fn remainder_kernel(iter: &mut TensorIterator, floor: bool) -> Result<()> {
    let dtype = iter.common_dtype();
    let name = if floor { "remainder_cpu" } else { "fmod_cpu" };
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype,name,T=>{
            divide(iter, |a:T,b:T| {
                let r=a.wrapping_rem(b);
                if floor && r!=T::ZERO && r.is_negative()!=b.is_negative(){r.wrapping_add(b)}else{r}
            })
        });
    }
    at_dispatch_opmath!(dtype,name,T=>{
        if floor {cpu_kernel_vec::<T,2>(iter,grain::FUNCTION,Remainder)}
        else {cpu_kernel_vec::<T,2>(iter,grain::FUNCTION,Fmod)}
    })
}

fn div_trunc_kernel(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.common_dtype();
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype, "div_trunc_cpu", T => {
            divide(iter, <T as Integer>::wrapping_div)
        });
    }
    at_dispatch_opmath!(dtype, "div_trunc_cpu", T => {
        cpu_kernel_vec::<T, 2>(iter, grain::DIVISION, DivTrunc)
    })
}

fn div_floor_integer<T: Integer>(a: T, b: T) -> T {
    let quotient = a.wrapping_div(b);
    let is_inexact = a.wrapping_rem(b) != T::ZERO;
    if is_inexact && a.is_negative() != b.is_negative() {
        return quotient.wrapping_add(T::ONE.wrapping_neg());
    }
    quotient
}

fn div_floor_kernel(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.common_dtype();
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype, "div_floor_cpu", T => {
            divide(iter, div_floor_integer::<T>)
        });
    }
    at_dispatch_opmath!(dtype, "div_floor_cpu", T => {
        cpu_kernel_vec::<T, 2>(iter, grain::FUNCTION, DivFloor)
    })
}

/// Comparisons and logic. The output is `bool`, or of the type of the inputs if the caller gave one
/// of another type.
macro_rules! comparisons {
    ($($kernel:ident, $dispatch:ident, $name:literal: |$a:ident, $b:ident| $holds:expr;)*) => { $(
        #[allow(clippy::bool_comparison, reason = "`bool` is one of several types")]
        pub fn $kernel(iter: &mut TensorIterator) -> Result<()> {
            if iter.common_dtype()==ScalarType::ComplexHalf && $name.starts_with("logical") {
                return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented($name,iter.common_dtype()));
            }
            let is_bool = iter.dtype(0) == ScalarType::Bool;
            $dispatch!(iter.common_dtype(), $name, T => {
                if is_bool {
                    return binary_kernel(iter, grain::SIMPLE, |$a: T, $b: T| $holds);
                }
                binary_kernel(iter, grain::SIMPLE, |$a: T, $b: T| T::from_scalar(Scalar::Bool($holds)))
            })
        }
    )* };
}

comparisons! {
    eq_kernel, at_dispatch_stored_and_complex, "eq_cpu": |a, b| a == b;
    ne_kernel, at_dispatch_stored_and_complex, "ne_cpu": |a, b| a != b;
    lt_kernel, at_dispatch_ordinary_types, "lt_cpu": |a, b| a < b;
    le_kernel, at_dispatch_ordinary_types, "le_cpu": |a, b| a <= b;
    gt_kernel, at_dispatch_ordinary_types, "gt_cpu": |a, b| a > b;
    ge_kernel, at_dispatch_ordinary_types, "ge_cpu": |a, b| a >= b;
    logical_and_kernel, at_dispatch_ordinary_and_complex, "logical_and_cpu": |a, b| truth(a) & truth(b);
    logical_xor_kernel, at_dispatch_ordinary_and_complex, "logical_xor_cpu": |a, b| truth(a) ^ truth(b);
    logical_or_kernel, at_dispatch_ordinary_and_complex, "logical_or_cpu": |a, b| truth(a) | truth(b);
}

/// Whether a number is not zero.
#[inline(always)]
pub fn truth<T: Element>(x: T) -> bool {
    x != T::from_scalar(Scalar::Bool(false))
}

macro_rules! extremes {
    ($($kernel:ident, $name:literal, $Op:ident, $of_integers:ident, $of_bools:expr;)*) => { $(
        pub fn $kernel(iter: &mut TensorIterator) -> Result<()> {
            let dtype = iter.dtype(0);
            if dtype == ScalarType::Bool {
                return binary_kernel(iter, grain::SIMPLE, $of_bools);
            }
            if dtype.is_integral_type(false) {
                return at_dispatch_integral_types!(dtype, $name, T => {
                    binary_kernel(iter, grain::SIMPLE, |a: T, b: T| a.$of_integers(b))
                });
            }
            at_dispatch_opmath!(dtype, $name, T => {
                cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, $Op)
            })
        }
    )* };
}

extremes! {
    fmax_kernel, "fmax_cpu", Fmax, max, |a: bool, b: bool| a | b;
    fmin_kernel, "fmin_cpu", Fmin, min, |a: bool, b: bool| a & b;
    maximum_kernel, "maximum_cpu", Maximum, max, |a: bool, b: bool| a | b;
    minimum_kernel, "minimum_cpu", Minimum, min, |a: bool, b: bool| a & b;
}

macro_rules! floating_kernels {
    ($($kernel:ident, $name:literal, $Op:ident;)*) => { $(
        pub fn $kernel(iter: &mut TensorIterator) -> Result<()> {
            if iter.common_dtype().is_complex_type() && matches!(stringify!($Op), "TanhBackward" | "SigmoidBackward") {
                use super::complex_kernel::{ONE,binary};
                return binary(iter,$name,|g,y| g * (if stringify!($Op)=="TanhBackward" { ONE-y*y } else { (ONE-y)*y }).conj());
            }
            at_dispatch_opmath!(iter.dtype(0), $name, T => {
                cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, $Op)
            })
        }
    )* };
}

floating_kernels! {
    mse_kernel, "mse_cpu", SquaredDifference;
    sigmoid_backward_opmath, "sigmoid_backward_cpu", SigmoidBackward;
    tanh_backward_kernel, "tanh_backward_cpu", TanhBackward;
}

// PyTorch's Half sigmoid backward rounds the subtraction and each
// multiplication in Half. BFloat16 and tanh backward use float opmath.
pub fn sigmoid_backward_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.common_dtype() == ScalarType::Half {
        use torch2rust_c10::f16;
        return binary_kernel(iter, grain::SIMPLE, |grad: f16, y: f16| grad * (f16::ONE - y) * y);
    }
    sigmoid_backward_opmath(iter)
}

#[derive(Clone, Copy)]
pub enum Polynomial {
    ChebyshevT,
    ChebyshevU,
    ChebyshevV,
    ChebyshevW,
    HermiteH,
    HermiteHe,
    LaguerreL,
    LegendreP,
    ShiftedChebyshevT,
    ShiftedChebyshevU,
    ShiftedChebyshevV,
    ShiftedChebyshevW,
}
macro_rules! bitwise {
    ($($kernel:ident $op:tt;)*) => {$(
        pub fn $kernel(iter:&mut TensorIterator)->Result<()> {
            at_dispatch_integral_types!(iter.common_dtype(),stringify!($kernel),
                [Bool:bool,UInt16:u16,UInt32:u32,UInt64:u64],T=>{
                binary_kernel(iter,grain::SIMPLE,|a:T,b:T|a $op b)
            })
        }
    )*};
}
bitwise! {
    bitwise_and_kernel &;
    bitwise_or_kernel |;
    bitwise_xor_kernel ^;
}

pub fn shift_kernel(iter: &mut TensorIterator, left: bool) -> Result<()> {
    at_dispatch_integral_types!(iter.common_dtype(),"shift_cpu",T=>{
        binary_kernel(iter,grain::SIMPLE,|a:T,b:T|{
            let shift=b as u64;
            if shift>=u64::from(T::BITS) {
                if !left && Integer::is_negative(a) { !0 } else {0}
            } else if left { a<<b } else { a>>b }
        })
    })
}

pub fn heaviside_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_ordinary_types!(iter.common_dtype(),"heaviside_cpu",T=>{
        binary_kernel(iter,grain::SIMPLE,|a:T,b:T|{
            let zero=T::from_scalar(Scalar::Long(0));
            if a==zero {b} else {T::from_scalar(Scalar::Bool(a.gt(&zero)))}
        })
    })
}

pub fn gcd_kernel(iter: &mut TensorIterator, lcm: bool) -> Result<()> {
    at_dispatch_integral_types!(iter.common_dtype(),"gcd_cpu",T=>{
        binary_kernel(iter,grain::DIVISION,|a:T,b:T|{
            let (mut x,mut y)=(Integer::to_i64(a).unsigned_abs(),Integer::to_i64(b).unsigned_abs());
            let (u,v)=(x,y);
            while y!=0 {(x,y)=(y,x%y);}
            if lcm && x!=0 {
                let product=(u/x).wrapping_mul(v) as T;
                if Integer::is_negative(product){product.wrapping_neg()}else{product}
            } else {x as T}
        })
    })
}

fn atan2_value<T: Real>(a: T, b: T) -> T {
    T::from_f64(a.to_f64().atan2(b.to_f64()))
}

pub fn atan2_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_opmath!(iter.common_dtype(),"atan2_cpu",T=>{
        cpu_kernel_vec::<T,2>(iter,grain::FUNCTION,Atan2)
    })
}

fn hypot<T: Real>(a: T, b: T) -> T {
    T::from_f64(a.to_f64().hypot(b.to_f64()))
}

pub fn hypot_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_opmath!(iter.common_dtype(),"hypot_cpu",T=>{
        cpu_kernel_vec::<T,2>(iter,grain::FUNCTION,Hypot)
    })
}

fn polynomial(mut x: f64, order: f64, kind: Polynomial, double: bool) -> f64 {
    use Polynomial::*;
    if !order.is_finite() || order.trunc() < 0. {
        return 0.;
    }
    let n = order as i64;
    if n == 0 {
        return 1.;
    }
    if matches!(kind, HermiteH | HermiteHe) && n > if double { 512 } else { 128 } {
        return f64::NAN;
    }
    if matches!(kind, ShiftedChebyshevT | ShiftedChebyshevU | ShiftedChebyshevV | ShiftedChebyshevW)
    {
        x = 2. * x - 1.;
    }
    let mut prev = 1.;
    let mut val = match kind {
        HermiteH | ChebyshevU | ShiftedChebyshevU => 2. * x,
        ChebyshevV | ShiftedChebyshevV => 2. * x - 1.,
        ChebyshevW | ShiftedChebyshevW => 2. * x + 1.,
        LaguerreL => 1. - x,
        _ => x,
    };
    if matches!(kind, ChebyshevT | ShiftedChebyshevT) && x.abs() <= 1. && n > 6 {
        return (n as f64 * x.acos()).cos();
    }
    for i in 1..n {
        let k = i as f64;
        let next = match kind {
            HermiteH => 2. * (x * val - k * prev),
            HermiteHe => x * val - k * prev,
            LaguerreL => ((2. * k + 1. - x) * val - k * prev) / (k + 1.),
            LegendreP => ((2. * k + 1.) * x * val - k * prev) / (k + 1.),
            _ => 2. * x * val - prev,
        };
        (prev, val) = (val, next);
        if val.is_nan() {
            break;
        }
    }
    val
}

pub fn polynomial_kernel(it: &mut TensorIterator, kind: Polynomial) -> Result<()> {
    torch2rust_aten::at_dispatch_floating_types!(it.common_dtype(),"polynomial_cpu",T=>{
        binary_kernel(it,grain::FUNCTION,|x:T,n:T|T::from_f64(polynomial(Real::to_f64(x),Real::to_f64(n),kind,size_of::<T>()==8)))
    })
}

fn logadd<T: Real, const TWO: bool>(a: T, b: T) -> T {
    let (a, b) = (a.to_f64(), b.to_f64());
    if a == b && !a.is_finite() {
        return T::from_f64(a);
    }
    let delta = -(a - b).abs();
    T::from_f64(
        a.max(b)
            + if TWO {
                delta.exp2().ln_1p() * std::f64::consts::LOG2_E
            } else {
                delta.exp().ln_1p()
            },
    )
}

fn xlog<T: Real, const ONE: bool>(a: T, b: T) -> T {
    let (a, b) = (a.to_f64(), b.to_f64());
    T::from_f64(if b.is_nan() {
        b
    } else if a == 0. {
        0.
    } else {
        a * if ONE { b.ln_1p() } else { b.ln() }
    })
}
fn copy_sign<T: Real>(a: T, b: T) -> T {
    T::from_f64(a.to_f64().copysign(b.to_f64()))
}
vec_op! {
    CopySign: |[a,b]| a.map2(b,copy_sign);
    LogAdd: long |[a,b]| a.map2(b,logadd::<_,false>);
    LogAdd2: long |[a,b]| a.map2(b,logadd::<_,true>);
    Xlog: long |[a,b]| a.map2(b,xlog::<_,false>);
    Xlog1p: long |[a,b]| a.map2(b,xlog::<_,true>);
    LogitBackward {eps}: |self,[g,x]|{
        let lo=V::splat(self.eps);
        let hi=V::one()-lo;
        let ratio=g/(x*(V::one()-x));
        if self.eps.to_f64()<0.0 {
            let nan=V::splat(V::Element::from_f64(f64::NAN));
            V::select(x.lt(V::zero()),nan,V::select(V::one().lt(x),nan,ratio))
        }else{
            V::select(x.lt(lo),V::zero(),V::select(hi.lt(x),V::zero(),ratio))
        }
    };
}
pub fn logit_backward_kernel(it: &mut TensorIterator, eps: Option<f64>) -> Result<()> {
    at_dispatch_opmath!(it.common_dtype(),"logit_backward_cpu",T=>{
        cpu_kernel_vec::<T,2>(it,grain::DIVISION,LogitBackward{eps:T::from_f64(eps.unwrap_or(-1.))})
    })
}
macro_rules! real_binary_ops{
    ($($f:ident,$op:ident;)*)=>{$(
        pub fn $f(it:&mut TensorIterator)->Result<()>{
            at_dispatch_opmath!(it.common_dtype(),stringify!($f),T=>{
                cpu_kernel_vec::<T,2>(it,grain::FUNCTION,$op)
            })
        }
    )*};
}
real_binary_ops! {
    copysign_kernel,CopySign;
    xlogy_opmath_kernel,Xlog;
    xlog1py_kernel,Xlog1p;
    logaddexp2_kernel,LogAdd2;
    logaddexp_real_kernel,LogAdd;
}
pub fn logaddexp_kernel(it: &mut TensorIterator) -> Result<()> {
    if it.common_dtype().is_complex_type() {
        use super::complex_kernel::{ONE, binary, exp};
        return binary(it, "logaddexp_cpu", |a, b| {
            let (high, low) = if a.re > b.re { (a, b) } else { (b, a) };
            high + (ONE + exp(low - high)).ln()
        });
    }
    logaddexp_real_kernel(it)
}

pub fn nextafter_kernel(it: &mut TensorIterator) -> Result<()> {
    use torch2rust_c10::{bf16, f16};
    torch2rust_aten::at_dispatch_floating_types!(it.common_dtype(),"nextafter_cpu",[Half:f16,BFloat16:bf16],T=>{
        binary_kernel(it,grain::SIMPLE,|a:T,b:T|{
            let zero=T::from_scalar(0.0.into());
            if a.is_nan()||b.is_nan(){return T::NAN;}
            if a==b{return b;}
            if a==zero{return T::from_bits((b.to_bits() & (-zero).to_bits())|1);}
            let bits=a.to_bits();
            T::from_bits(if (a<b)==(a>zero){bits+1}else{bits-1})
        })
    })
}

// The upstream scalar Half overload rounds log(y) before multiplying.
// In particular, xlogy is also used to compute its own forward tangent.
pub fn xlogy_kernel(it: &mut TensorIterator) -> Result<()> {
    if it.common_dtype() == ScalarType::Half {
        use torch2rust_c10::f16;
        return binary_kernel(it, grain::FUNCTION, |x: f16, y: f16| {
            if y.is_nan() {
                y
            } else if x == f16::ZERO {
                f16::ZERO
            } else {
                x * f16::from_f32(y.to_f32().ln())
            }
        });
    }
    xlogy_opmath_kernel(it)
}
