// SPDX-License-Identifier: BSD-3-Clause

//! Interleaved complex values. The two component operands share byte strides.
//! Both are read before either output is written, including for in-place calls.

use super::elem::Elem;
use super::loops::{Operand, Operation, T, V, run};
use crate::stream::Queue;
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::{LoopNest, TensorIterator};
use torch2rust_c10::{DataPtr, Result, ScalarType};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) struct Transform {
    neg: bool,
    conj: bool,
}

impl Transform {
    pub fn between(iter: &TensorIterator) -> Self {
        let (a, b) = (iter.meta(0), iter.meta(1));
        Self { neg: a.is_neg() != b.is_neg(), conj: a.is_conj() != b.is_conj() }
    }

    pub fn needed(self) -> bool {
        self.neg || self.conj
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CopyPair {
    transform: Transform,
    input_pair: bool,
    output_pair: bool,
    boolean: bool,
}

#[cube]
fn zero<F: Numeric>() -> F {
    F::from_int(0)
}

#[cube]
fn polar<F: Float>(r: F, theta: F) -> (F, F) {
    (r * theta.cos(), r * theta.sin())
}

#[cube]
fn negative<F: Numeric>(x: F) -> F {
    x * F::from_int(-1)
}

#[cube]
fn nonzero<F: Numeric>(x: F, y: F) -> F {
    F::cast_from(x != F::from_int(0) || y != F::from_int(0))
}

impl Operation for CopyPair {
    fn joinable(&self) -> bool {
        false
    }
    fn expand(&self, scope: &Scope, values: &[V]) -> SmallVec<[V; 2]> {
        let sign = |x, flip| if flip { negative::expand::<T>(scope, x) } else { x };
        if self.boolean && self.input_pair {
            return smallvec![nonzero::expand::<T>(scope, values[0], values[1])];
        }
        let mut out = smallvec![sign(values[0], self.transform.neg)];
        if self.output_pair {
            out.push(sign(values[1], self.transform.neg ^ self.transform.conj));
        }
        out
    }
}

pub(super) fn copy(
    queue: &mut Queue,
    nest: &LoopNest,
    memory: [&DataPtr; 2],
    dtypes: [ScalarType; 2],
    transform: Transform,
) -> Result<()> {
    let mut nest = nest.clone();
    let mut elems = Vec::new();
    let mut sources = Vec::new();
    for arg in (0..2).rev() {
        if dtypes[arg].is_complex_type() {
            nest.split_components(arg, dtypes[arg].to_real_value_type().element_size() as i64);
        }
    }
    for (dtype, mem) in dtypes.into_iter().zip(memory) {
        let elem = Elem::stored(dtype.to_real_value_type(), "copy_")?;
        for _ in 0..1 + usize::from(dtype.is_complex_type()) {
            elems.push(elem);
            sources.push(Operand::Memory(mem));
        }
    }
    let op = CopyPair {
        transform,
        input_pair: dtypes[1].is_complex_type(),
        output_pair: dtypes[0].is_complex_type(),
        boolean: dtypes[0] == ScalarType::Bool,
    };
    let zero = [torch2rust_c10::Scalar::Long(0)];
    let constants = if op.output_pair && !op.input_pair { &zero[..] } else { &[] };
    let compute = super::copy::passing_type(elems[nest.noutputs()]);
    run(queue, &nest, &elems, &sources, compute, &op, constants)
}

use crate::stream::queue;
use torch2rust_c10::Scalar;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Op {
    TanhHalf,
    LogicalNot,
    LogicalOr,
    Acos,
    Asin,
    Atan,
    Acosh,
    Asinh,
    Atanh,
    Sinh,
    Cosh,
    Tan,
    Exp2,
    Expm1,
    Log2,
    Log10,
    Sinc,
    TanHalf,
    Expm1Half,
    LogAddExp,
    LogicalXor,
    LogicalAnd,
    Silu,
    SigmoidBackward,
    TanhBackward,
    MaskedFill,
    Lerp,
    Addcmul,
    Addcdiv,
    Angle,
    Log,
    Log1p,
    Rsqrt,
    Tanh,
    Square,
    Pow,
    Scaled,
    Complex,
    Polar,
    Fill,
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Ne,
    Where,
    Neg,
    Abs,
    Sign,
    Exp,
    Sqrt,
    Reciprocal,
    ReciprocalCuda,
    Sin,
    Cos,
    Sigmoid,
}

#[cube]
pub(crate) fn mul<F: Float>(a: F, b: F, c: F, d: F) -> (F, F) {
    (a * c - b * d, a * d + b * c)
}

#[cube]
pub(crate) fn div<F: Float>(a: F, b: F, c: F, d: F) -> (F, F) {
    let real = c.abs() >= d.abs();
    let major = select(real, c, d);
    let minor = select(real, d, c);
    let ratio = minor / major;
    let denom = major + minor * ratio;
    let re = select(real, a + b * ratio, b + a * ratio) / denom;
    let im = select(real, b - a * ratio, b * ratio - a) / denom;
    (re, im)
}

#[cube]
pub(crate) fn magnitude<F: Float>(x: F, y: F) -> F {
    let a = x.abs().max(y.abs());
    let b = x.abs().min(y.abs());
    let ratio = b / a;
    let inf = F::new(f32::INFINITY);
    let length = select(a == F::from_int(0), a, a * (F::from_int(1) + ratio * ratio).sqrt());
    let nan = crate::native::elem::is_nan::<F>(x) || crate::native::elem::is_nan::<F>(y);
    select(nan, x + y, select(x.abs() == inf || y.abs() == inf, inf, length))
}

#[cube]
fn unary<F: Float>(x: F, y: F, #[comptime] op: Op) -> (F, F) {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let half = F::new(0.5_f32);
    if comptime!(op == Op::TanHalf) {
        let a = torch2rust_c10::f16::cast_from(x.tan());
        let b = torch2rust_c10::f16::cast_from(y.tanh());
        let c = -a * b;
        let d = torch2rust_c10::f16::from_int(1) + c * c;
        let ac = torch2rust_c10::f16::cast_from(F::cast_from(a) * F::cast_from(c));
        (F::cast_from((a + b * c) / d), F::cast_from((b - ac) / d))
    } else if comptime!(op == Op::Expm1Half) {
        let r = x.exp();
        let h = (half * y).sin();
        let real = F::cast_from(torch2rust_c10::f16::cast_from(r * y.cos())) - one;
        (
            select(x * x + y * y < F::new(0.0001_f32), x.exp_m1() * y.cos() - (h + h) * h, real),
            r * y.sin(),
        )
    } else if comptime!(op == Op::Log2 || op == Op::Log10) {
        let scale = if comptime!(op == Op::Log2) {
            F::cast_from(core::f64::consts::LOG2_E)
        } else {
            F::cast_from(core::f64::consts::LOG10_E)
        };
        (
            magnitude::<F>(x, y).ln() * scale,
            select(x == zero && y == zero, F::new(f32::NAN), y.atan2(x) * scale),
        )
    } else if comptime!(op == Op::Exp2) {
        let k = F::cast_from(core::f64::consts::LN_2);
        let r = (k * x).exp();
        (r * (k * y).cos(), r * (k * y).sin())
    } else if comptime!(op == Op::Expm1) {
        let h = (half * y).sin();
        (x.exp_m1() * y.cos() - (h + h) * h, x.exp() * y.sin())
    } else if comptime!(op == Op::Sinh) {
        (x.sinh() * y.cos(), x.cosh() * y.sin())
    } else if comptime!(op == Op::Cosh) {
        (x.cosh() * y.cos(), x.sinh() * y.sin())
    } else if comptime!(op == Op::Tan) {
        let r = (-(y.abs() + y.abs())).exp();
        let denom = one + r * r + (r + r) * (x + x).cos();
        let imag = (one - r * r) / denom;
        ((r + r) * (x + x).sin() / denom, select(y < zero, -imag, imag))
    } else if comptime!(op == Op::Sinc) {
        let pi = F::cast_from(core::f64::consts::PI);
        let a = pi * x;
        let b = pi * y;
        let (re, im) = div::<F>(a.sin() * b.cosh(), a.cos() * b.sinh(), a, b);
        let origin = x == zero && y == zero;
        (select(origin, one, re), select(origin, zero, im))
    } else if comptime!(op == Op::Atanh || op == Op::Atan) {
        let u = if comptime!(op == Op::Atan) { -y } else { x };
        let v = if comptime!(op == Op::Atan) { x } else { y };
        let re = half * (magnitude::<F>(u + one, v).ln() - magnitude::<F>(u - one, v).ln());
        let im = half * (v + v).atan2(one - u * u - v * v);
        if comptime!(op == Op::Atan) { (im, -re) } else { (re, im) }
    } else if comptime!(op == Op::Asin || op == Op::Acos || op == Op::Acosh || op == Op::Asinh) {
        let u = if comptime!(op == Op::Asinh) { -y } else { x };
        let v = if comptime!(op == Op::Asinh) { x } else { y };
        let radius = half * magnitude::<F>(u + one, v) + half * magnitude::<F>(u - one, v);
        let ratio = (u / radius).min(one).max(-one);
        let h = radius.max(one).acosh();
        let signed = select(v < zero, -h, h);
        if comptime!(op == Op::Asin) {
            (ratio.asin(), signed)
        } else if comptime!(op == Op::Acos) {
            (ratio.acos(), -signed)
        } else if comptime!(op == Op::Acosh) {
            (h, select(v < zero, -ratio.acos(), ratio.acos()))
        } else {
            (signed, -ratio.asin())
        }
    } else if comptime!(op == Op::TanhHalf) {
        // Metal forms the numerator and denominator pairs from float32,
        // then multiplies and subtracts the rounded half components.
        let a = x.tanh();
        let b = y.tan();
        let c = torch2rust_c10::f16::cast_from(a * b);
        let a = torch2rust_c10::f16::cast_from(a);
        let b = torch2rust_c10::f16::cast_from(b);
        let denom = torch2rust_c10::f16::from_int(1) + c * c;
        let ac = torch2rust_c10::f16::cast_from(F::cast_from(a) * F::cast_from(c));
        (F::cast_from((a + b * c) / denom), F::cast_from((b - ac) / denom))
    } else if comptime!(op == Op::LogicalNot) {
        (F::cast_from(x == zero && y == zero), zero)
    } else if comptime!(op == Op::Silu) {
        let r = (-x).exp();
        div::<F>(x, y, one + r * y.cos(), -r * y.sin())
    } else if comptime!(op == Op::Angle) {
        (y.atan2(x), zero)
    } else if comptime!(op == Op::Square) {
        mul::<F>(x, y, x, y)
    } else if comptime!(op == Op::Log) {
        (magnitude::<F>(x, y).ln(), y.atan2(x))
    } else if comptime!(op == Op::Log1p) {
        let a = one + x;
        let small = x.abs() < half && y.abs() < half;
        let log =
            select(small, half * (x * (x + one + one) + y * y).log1p(), magnitude::<F>(a, y).ln());
        (log, y.atan2(a))
    } else if comptime!(op == Op::Tanh) {
        let r = (-(x.abs() + x.abs())).exp();
        let denom = one + r * r + (r + r) * (y + y).cos();
        let a = (one - r * r) / denom;
        (select(x < zero, -a, a), (r + r) * (y + y).sin() / denom)
    } else if comptime!(op == Op::Neg) {
        (-x, -y)
    } else if comptime!(op == Op::Abs) {
        (magnitude::<F>(x, y), zero)
    } else if comptime!(op == Op::Sign) {
        let r = magnitude::<F>(x, y);
        let denom = select(r == zero, one, r);
        (x / denom, y / denom)
    } else if comptime!(op == Op::Exp) {
        let r = x.exp();
        (r * y.cos(), r * y.sin())
    } else if comptime!(op == Op::Sqrt || op == Op::Rsqrt) {
        let r = magnitude::<F>(x, y);
        let inf = F::new(f32::INFINITY);
        let t = (half * r + half * x.abs()).sqrt();
        let u = select(t == zero, zero, half * y.abs() / t);
        let im = select(x < zero, t, u);
        let a = select(r == inf, (half * r + half * x).sqrt(), select(x < zero, u, t));
        let mag = select(r == inf, (half * r - half * x).sqrt(), im);
        let b = select(y < zero || (y == zero && one / y < zero), -mag, mag);
        if comptime!(op == Op::Rsqrt) { div::<F>(one, zero, a, b) } else { (a, b) }
    } else if comptime!(op == Op::ReciprocalCuda) {
        // CUDA returns a complex zero for one infinite component and no NaNs.
        let inf = F::new(f32::INFINITY);
        let single = (x.abs() == inf && y.abs() < inf) || (y.abs() == inf && x.abs() < inf);
        let (a, b) = div::<F>(one, zero, x, y);
        let origin = x == zero && y == zero;
        (select(single, zero, select(origin, inf, a)), select(single, zero, b))
    } else if comptime!(op == Op::Reciprocal) {
        let (a, b) = div::<F>(one, zero, x, y);
        let infinite = x.abs() == F::new(f32::INFINITY) || y.abs() == F::new(f32::INFINITY);
        let nan = F::new(f32::NAN);
        (select(infinite, nan, a), select(infinite, nan, b))
    } else if comptime!(op == Op::Sigmoid) {
        let r = (-x).exp();
        div::<F>(one, zero, one + r * y.cos(), -r * y.sin())
    } else {
        let p = y.exp();
        let n = (-y).exp();
        let ch = half * (p + n);
        let sh = half * (p - n);
        if comptime!(op == Op::Sin) {
            (x.sin() * ch, x.cos() * sh)
        } else {
            (x.cos() * ch, -x.sin() * sh)
        }
    }
}

#[cube]
fn binary<F: Float>(a: F, b: F, c: F, d: F, #[comptime] op: Op) -> (F, F) {
    let zero = F::from_int(0);
    if comptime!(op == Op::LogAddExp) {
        let high = select(a > c, a, c);
        let x = (a - high).exp();
        let y = (c - high).exp();
        let re = x * b.cos() + y * d.cos();
        let im = x * b.sin() + y * d.sin();
        (high + magnitude::<F>(re, im).ln(), im.atan2(re))
    } else if comptime!(op == Op::LogicalXor) {
        (
            F::cast_from(
                ((a != zero || b != zero) && c == zero && d == zero)
                    || (a == zero && b == zero && (c != zero || d != zero)),
            ),
            zero,
        )
    } else if comptime!(op == Op::LogicalOr) {
        (F::cast_from(a != zero || b != zero || c != zero || d != zero), zero)
    } else if comptime!(op == Op::LogicalAnd) {
        (F::cast_from((a != zero || b != zero) && (c != zero || d != zero)), zero)
    } else if comptime!(op == Op::SigmoidBackward) {
        let (re, im) = mul::<F>(c, d, F::from_int(1) - c, -d);
        mul::<F>(a, b, re, -im)
    } else if comptime!(op == Op::TanhBackward) {
        let (re, im) = mul::<F>(c, d, c, d);
        mul::<F>(a, b, F::from_int(1) - re, im)
    } else if comptime!(op == Op::Add) {
        (a + c, b + d)
    } else if comptime!(op == Op::Sub) {
        (a - c, b - d)
    } else if comptime!(op == Op::Mul) {
        mul::<F>(a, b, c, d)
    } else if comptime!(op == Op::Pow) {
        let (x, y) = mul::<F>(magnitude::<F>(a, b).ln(), b.atan2(a), c, d);
        polar::<F>(x.exp(), y)
    } else if comptime!(op == Op::Div) {
        div::<F>(a, b, c, d)
    } else {
        let eq = a == c && b == d;
        (F::cast_from(if comptime!(op == Op::Eq) { eq } else { !eq }), F::from_int(0))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Pointwise {
    op: Op,
    pairs: Vec<bool>,
    output_pair: bool,
}

impl Operation for Pointwise {
    fn reads_outputs(&self) -> bool {
        self.op == Op::MaskedFill
    }
    fn joinable(&self) -> bool {
        false
    }
    fn expand(&self, scope: &Scope, values: &[V]) -> SmallVec<[V; 2]> {
        let mut values = values.iter().copied();
        let mut pairs = self.pairs.iter().map(|&pair| {
            let real = values.next().unwrap();
            let imag = if pair { values.next().unwrap() } else { zero::expand::<T>(scope) };
            (real, imag)
        });
        let (x, y) = pairs.next().unwrap();
        let (re, im) = match self.op {
            Op::Fill => (x, y),
            Op::Complex => (x, pairs.next().unwrap().0),
            Op::Polar => polar::expand::<T>(scope, x, pairs.next().unwrap().0),
            Op::MaskedFill => {
                let (mask, _) = pairs.next().unwrap();
                let (a, b) = pairs.next().unwrap();
                let choose = super::tensor_compare_kernels::choose::expand::<T>;
                (choose(scope, mask, a, x), choose(scope, mask, b, y))
            }
            Op::Lerp | Op::Addcmul | Op::Addcdiv => {
                let (a, b) = pairs.next().unwrap();
                let (c, d) = pairs.next().unwrap();
                let (u, v) = if self.op == Op::Lerp {
                    let (re, im) = binary::expand::<T>(scope, a, b, x, y, Op::Sub);
                    mul::expand::<T>(scope, re, im, c, d)
                } else {
                    let (p, q) = pairs.next().unwrap();
                    let (re, im) = if self.op == Op::Addcmul {
                        mul::expand::<T>(scope, a, b, c, d)
                    } else {
                        div::expand::<T>(scope, a, b, c, d)
                    };
                    mul::expand::<T>(scope, re, im, p, q)
                };
                binary::expand::<T>(scope, x, y, u, v, Op::Add)
            }
            Op::Where => {
                let (a, b) = pairs.next().unwrap();
                let (c, d) = pairs.next().unwrap();
                let choose = super::tensor_compare_kernels::choose::expand::<T>;
                (choose(scope, x, a, c), choose(scope, x, b, d))
            }
            Op::Scaled => {
                let (a, b) = pairs.next().unwrap();
                let (c, d) = pairs.next().unwrap();
                let (u, v) = mul::expand::<T>(scope, a, b, c, d);
                binary::expand::<T>(scope, x, y, u, v, Op::Add)
            }
            Op::LogicalAnd
            | Op::LogAddExp
            | Op::LogicalXor
            | Op::LogicalOr
            | Op::SigmoidBackward
            | Op::TanhBackward
            | Op::Pow
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Eq
            | Op::Ne => {
                let (a, b) = pairs.next().unwrap();
                binary::expand::<T>(scope, x, y, a, b, self.op)
            }
            _ => unary::expand::<T>(scope, x, y, self.op),
        };
        if self.output_pair { smallvec![re, im] } else { smallvec![re] }
    }
}

pub(super) fn pointwise(iter: &TensorIterator, op: Op, constant: Option<Scalar>) -> Result<()> {
    let device = iter.device(0);
    if device.is_cuda()
        && iter.dtype(0) == ScalarType::ComplexHalf
        && matches!(
            op,
            Op::Log1p | Op::Reciprocal | Op::Silu | Op::Polar | Op::Addcmul | Op::Addcdiv
        )
    {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "{} is not implemented for complex32 on {device}",
            format!("{op:?}").to_lowercase()
        ));
    }
    let op = if device.is_mps() && iter.dtype(0) == ScalarType::ComplexHalf {
        match op {
            Op::Tan => Op::TanHalf,
            Op::Expm1 => Op::Expm1Half,
            _ => op,
        }
    } else {
        op
    };
    let op = if device.is_cuda() && op == Op::Reciprocal {
        Op::ReciprocalCuda
    } else if op == Op::Tanh && iter.device(0).is_mps() && iter.dtype(0) == ScalarType::ComplexHalf
    {
        Op::TanhHalf
    } else {
        op
    };
    let mut numbers = Vec::new();
    for arg in 0..iter.ntensors() {
        numbers.push(if arg > 0 && iter.is_cpu_scalar(arg) {
            Some(iter.cpu_scalar(arg)?)
        } else {
            None
        });
    }
    let locked = iter.lock()?;
    let mut nest = (*locked).clone();
    let mut sources = Vec::new();
    let mut elems = Vec::new();
    let mut pairs = Vec::new();
    let mut compute = Elem::F32;
    for arg in (0..iter.ntensors()).rev() {
        let dtype = iter.dtype(arg);
        if dtype.is_complex_type() {
            nest.split_components(arg, dtype.to_real_value_type().element_size() as i64);
        }
        if numbers[arg].is_none() && dtype.to_real_value_type() == ScalarType::Double {
            compute = Elem::F64;
        }
    }
    for (arg, number) in numbers.into_iter().enumerate() {
        let dtype = iter.dtype(arg);
        if arg > 0 || op == Op::MaskedFill {
            pairs.push(dtype.is_complex_type());
        }
        if let Some(value) = number {
            for v in components(value).into_iter().take(1 + usize::from(dtype.is_complex_type())) {
                sources.push(Operand::Number(v));
                elems.push(compute);
            }
        } else {
            let mem = locked.guard().data_ptr(iter.meta(arg).storage()?)?;
            for _ in 0..1 + usize::from(dtype.is_complex_type()) {
                sources.push(Operand::Memory(mem));
                elems.push(Elem::stored(dtype.to_real_value_type(), "complex")?);
            }
        }
    }
    let constants = constant.map(components);
    if constant.is_some() {
        pairs.push(true);
    }
    let operation = Pointwise { op, pairs, output_pair: iter.dtype(0).is_complex_type() };
    run(
        &mut *queue(iter.common_device())?,
        &nest,
        &elems,
        &sources,
        compute,
        &operation,
        constants.as_ref().map_or(&[], |c| &c[..]),
    )
}

fn components(value: Scalar) -> [Scalar; 2] {
    match value {
        Scalar::ComplexDouble(z) => [Scalar::Double(z.re), Scalar::Double(z.im)],
        real => [real, Scalar::Long(0)],
    }
}
