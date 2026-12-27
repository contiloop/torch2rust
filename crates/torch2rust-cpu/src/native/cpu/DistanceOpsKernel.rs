// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/cpu/DistanceOpsKernel.cpp

//! Distances between the rows of matrices, and their gradients.

use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::parallel_for;
use torch2rust_aten::native::distance::DistanceKernels;
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_floating_types};
use torch2rust_c10::{Access, Result, SharedPtr};

/// The norms that need no powers, and the others.
#[derive(Clone, Copy, PartialEq)]
enum Order {
    Zero,
    One,
    Two,
    Infinity,
    Other,
}

impl Order {
    fn new(p: f64) -> Order {
        match p {
            0.0 => Order::Zero,
            1.0 => Order::One,
            2.0 => Order::Two,
            f64::INFINITY => Order::Infinity,
            _ => Order::Other,
        }
    }
}

/// How many distances of rows with `columns` elements are worth a thread.
fn grain(columns: usize) -> usize {
    (32_768 / (16 * columns.max(1))).max(1)
}

/// The distance of two rows.
struct Distance<'a, R> {
    a: &'a [R],
    b: &'a [R],
    p: R,
    order: Order,
}

impl<R: Real> Kernel for Distance<'_, R> {
    type Output = R;

    #[inline(always)]
    fn run<I: Isa>(self) -> R {
        let size = R::Vec::<I>::SIZE;
        let mut sum = R::Vec::<I>::zero();
        let p = R::Vec::<I>::splat(self.p);
        let mut i = 0;
        while i < self.a.len() {
            let count = size.min(self.a.len() - i);
            // SAFETY: both rows have the same length, and `count` elements are left. The other lanes are
            // 0 in both.
            let (a, b) = unsafe {
                (
                    R::Vec::<I>::loadu_first(self.a.as_ptr().add(i), count),
                    R::Vec::<I>::loadu_first(self.b.as_ptr().add(i), count),
                )
            };
            let difference = (a - b).abs();
            sum = match self.order {
                Order::Zero => sum + difference.ceil().minimum(R::Vec::<I>::one()),
                Order::One => sum + difference,
                Order::Two => difference.mul_add(difference, sum),
                Order::Infinity => sum.maximum(difference),
                Order::Other => {
                    // A power of 0 in the lanes that are left over may not be 0.
                    let is_zero = difference.eq(R::Vec::<I>::zero());
                    let power =
                        R::Vec::<I>::select(is_zero, R::Vec::<I>::zero(), difference.pow(p));
                    sum + power
                }
            };
            i += size;
        }
        match self.order {
            Order::Zero | Order::One => sum.sum(),
            Order::Two => sum.sum().sqrt(),
            Order::Infinity => sum.largest(),
            Order::Other => sum.sum().powf(R::ONE / self.p),
        }
    }
}

/// Adds the gradient of one distance for its first row.
struct Backward<'a, R> {
    out: &'a mut [R],
    a: &'a [R],
    b: &'a [R],
    grad: R,
    dist: R,
    p: R,
    order: Order,
}

impl<R: Real> Kernel for Backward<'_, R> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let (zero, one) = (R::Vec::<I>::zero(), R::Vec::<I>::one());
        let (grad, dist) = (R::Vec::<I>::splat(self.grad), R::Vec::<I>::splat(self.dist));
        let exponent = R::Vec::<I>::splat(self.p - R::ONE);
        let factor = match self.order {
            Order::Two => grad / dist,
            Order::Other => R::Vec::<I>::splat(self.grad / self.dist.powf(self.p - R::ONE)),
            _ => grad,
        };
        // Two equal rows have no direction.
        let is_equal = self.dist == R::ZERO;
        if is_equal && matches!(self.order, Order::Two | Order::Other) {
            return;
        }
        let size = R::Vec::<I>::SIZE;
        let mut i = 0;
        while i < self.out.len() {
            let count = size.min(self.out.len() - i);
            // SAFETY: the rows have the same length, and `count` elements are left.
            unsafe {
                let to = self.out.as_mut_ptr().add(i);
                let a = R::Vec::<I>::loadu_first(self.a.as_ptr().add(i), count);
                let b = R::Vec::<I>::loadu_first(self.b.as_ptr().add(i), count);
                let old = R::Vec::<I>::loadu_first(to, count);
                let difference = a - b;
                let distance = difference.abs();
                let is_zero = difference.eq(zero);
                let sign = R::Vec::<I>::select(is_zero, zero, one.copysign(difference));
                let change = match self.order {
                    Order::One => factor * sign,
                    Order::Two => factor * difference,
                    Order::Infinity => R::Vec::<I>::select(distance.eq(dist), factor * sign, zero),
                    _ => {
                        let power = sign * distance.pow(exponent) * factor;
                        R::Vec::<I>::select(is_zero, zero, power)
                    }
                };
                (old + change).storeu_first(to, count);
            }
            i += size;
        }
    }
}

/// The rows of a contiguous operand.
///
/// # Safety
/// The operand has this type and so many rows, and is locked. Rows that are written have one user.
unsafe fn row<'a, R>(data: SharedPtr, index: usize, columns: usize) -> &'a mut [R] {
    // SAFETY: passed on.
    unsafe { std::slice::from_raw_parts_mut(data.get().cast::<R>().add(index * columns), columns) }
}

/// The number of the first pair whose first row is `i`.
fn first_pair(i: usize, rows: usize) -> usize {
    i * rows - i * (i + 1) / 2
}

pub(in crate::native) struct Distances;

impl DistanceKernels for Distances {
    fn cdist(out: &Tensor, x1: &Tensor, x2: &Tensor, p: f64) -> Result<()> {
        let sizes = x1.sizes();
        let (rows1, columns) = (sizes[1] as usize, sizes[2] as usize);
        let rows2 = x2.sizes()[1] as usize;
        let operands =
            KernelOperands::new([(out, Access::Write), (x1, Access::Read), (x2, Access::Read)]);
        at_dispatch_floating_types!(out.dtype(), "cdist", R => {
            let locked = operands.lock()?;
            let [out, x1, x2] = [0, 1, 2].map(|arg| locked.ptr(arg));
            let (p, order) = (p as R, Order::new(p));
            let lines = sizes[0] as usize * rows1;
            parallel_for(0..lines, grain(columns * rows2), |part| {
                for line in part {
                    let first = line / rows1 * rows2;
                    // SAFETY: each thread has rows of the result of its own.
                    let (to, a) = unsafe { (row::<R>(out, line, rows2), row::<R>(x1, line, columns)) };
                    for (j, to) in to.iter_mut().enumerate() {
                        // SAFETY: it is only read.
                        let b = unsafe { row::<R>(x2, first + j, columns) };
                        *to = with_isa(Distance { a, b, p, order });
                    }
                }
            });
            Ok(())
        })
    }

    fn cdist_backward(
        out: &Tensor,
        grad: &Tensor,
        x1: &Tensor,
        x2: &Tensor,
        p: f64,
        dist: &Tensor,
    ) -> Result<()> {
        let sizes = x1.sizes();
        let (rows1, columns) = (sizes[1] as usize, sizes[2] as usize);
        let rows2 = x2.sizes()[1] as usize;
        let operands = KernelOperands::new([
            (out, Access::Write),
            (grad, Access::Read),
            (x1, Access::Read),
            (x2, Access::Read),
            (dist, Access::Read),
        ]);
        at_dispatch_floating_types!(out.dtype(), "cdist_backward", R => {
            let locked = operands.lock()?;
            let [out, grad, x1, x2, dist] = [0, 1, 2, 3, 4].map(|arg| locked.ptr(arg));
            let (p, order) = (p as R, Order::new(p));
            let lines = sizes[0] as usize * rows1;
            parallel_for(0..lines, grain(columns * rows2), |part| {
                for line in part {
                    let first = line / rows1 * rows2;
                    // SAFETY: each thread has rows of the result of its own, and the others are only read.
                    unsafe {
                        let (grads, dists) =
                            (row::<R>(grad, line, rows2), row::<R>(dist, line, rows2));
                        for j in 0..rows2 {
                            with_isa(Backward {
                                out: row(out, line, columns),
                                a: row(x1, line, columns),
                                b: row(x2, first + j, columns),
                                grad: grads[j],
                                dist: dists[j],
                                p,
                                order,
                            });
                        }
                    }
                }
            });
            Ok(())
        })
    }

    fn pdist(out: &Tensor, x: &Tensor, p: f64) -> Result<()> {
        let sizes = x.sizes();
        let (rows, columns) = (sizes[0] as usize, sizes[1] as usize);
        let operands = KernelOperands::new([(out, Access::Write), (x, Access::Read)]);
        at_dispatch_floating_types!(out.dtype(), "pdist", R => {
            let locked = operands.lock()?;
            let [out, x] = [0, 1].map(|arg| locked.ptr(arg));
            let (p, order) = (p as R, Order::new(p));
            parallel_for(0..rows, grain(columns * rows), |part| {
                for i in part {
                    for j in i + 1..rows {
                        // SAFETY: each pair has a number of its own in the result.
                        unsafe {
                            let to = first_pair(i, rows) + j - i - 1;
                            let (a, b) = (row::<R>(x, i, columns), row::<R>(x, j, columns));
                            row::<R>(out, to, 1)[0] = with_isa(Distance { a, b, p, order });
                        }
                    }
                }
            });
            Ok(())
        })
    }

    fn pdist_backward(
        out: &Tensor,
        grad: &Tensor,
        x: &Tensor,
        p: f64,
        dist: &Tensor,
    ) -> Result<()> {
        let sizes = x.sizes();
        let (rows, columns) = (sizes[0] as usize, sizes[1] as usize);
        let operands = KernelOperands::new([
            (out, Access::Write),
            (grad, Access::Read),
            (x, Access::Read),
            (dist, Access::Read),
        ]);
        at_dispatch_floating_types!(out.dtype(), "pdist_backward", R => {
            let locked = operands.lock()?;
            let [out, grad, x, dist] = [0, 1, 2, 3].map(|arg| locked.ptr(arg));
            let (p, order) = (p as R, Order::new(p));
            // Each pair is used twice, once for each of its rows, so that a row has one owner.
            parallel_for(0..rows, grain(columns * rows), |part| {
                for i in part {
                    for j in (0..rows).filter(|j| *j != i) {
                        let (low, high) = (i.min(j), i.max(j));
                        let pair = first_pair(low, rows) + high - low - 1;
                        // SAFETY: each thread has rows of the result of its own.
                        unsafe {
                            with_isa(Backward {
                                out: row(out, i, columns),
                                a: row(x, i, columns),
                                b: row(x, j, columns),
                                grad: row::<R>(grad, pair, 1)[0],
                                dist: row::<R>(dist, pair, 1)[0],
                                p,
                                order,
                            });
                        }
                    }
                }
            });
            Ok(())
        })
    }
}
