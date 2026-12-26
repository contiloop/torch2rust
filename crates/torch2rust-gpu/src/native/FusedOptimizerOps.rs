// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/kernels/FusedOptimizerOps.metal
//   replaced aten/src/ATen/native/mps/operations/FusedAdamAmsgradKernelImpl.h
//   replaced aten/src/ATen/native/mps/operations/FusedAdamAmsgradKernelImpl.mm
//   replaced aten/src/ATen/native/mps/operations/FusedAdamKernel.mm
//   replaced aten/src/ATen/native/mps/operations/FusedAdamKernelImpl.h
//   replaced aten/src/ATen/native/mps/operations/FusedAdamKernelImpl.mm
//   replaced aten/src/ATen/native/mps/operations/FusedAdamWAmsgradKernelImpl.h
//   replaced aten/src/ATen/native/mps/operations/FusedAdamWAmsgradKernelImpl.mm
//   replaced aten/src/ATen/native/mps/operations/FusedAdamWKernel.mm
//   replaced aten/src/ATen/native/mps/operations/FusedAdamWKernelImpl.h
//   replaced aten/src/ATen/native/mps/operations/FusedAdamWKernelImpl.mm
//   replaced aten/src/ATen/native/mps/operations/FusedSgdKernel.mm
//   replaced aten/src/ATen/native/cuda/FusedAdamKernel.cu
//   replaced aten/src/ATen/native/cuda/FusedAdamWKernel.cu
//   replaced aten/src/ATen/native/cuda/FusedSgdKernel.cu
//   replaced aten/src/ATen/native/cuda/fused_adam_amsgrad_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adam_amsgrad_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adam_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adam_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adam_utils.cuh
//   replaced aten/src/ATen/native/cuda/fused_adamw_amsgrad_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adamw_amsgrad_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adamw_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adamw_impl.cuh

//! The updates of SGD, Adam and AdamW, with one command for each parameter.

use super::binary_kernels::maximum;
use super::elem::Elem;
use super::loops::{Operand, Operation, T, V, run};
use crate::stream::{Together, gpu, queue};
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::native::fused_adam::{AdamMode, AdamStep, BiasCorrection};
use torch2rust_aten::native::fused_sgd::SgdStep;
use torch2rust_aten::{KernelOperands, LoopNest};
use torch2rust_c10::{Result, Scalar};

/// The values are the parameter, the buffer if there is momentum, the gradient, and the numbers of
/// `fused_sgd_kernel`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Sgd {
    maximize: bool,
    has_weight_decay: bool,
    has_momentum: bool,
    is_first_step: bool,
    nesterov: bool,
}

impl Operation for Sgd {
    fn reads_outputs(&self) -> bool {
        true
    }

    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        let states = 1 + usize::from(self.has_momentum);
        let (param, grad, numbers) = (x[0], x[states], &x[states + 1..]);
        let &[weight_decay, momentum, grad_weight, lr] = numbers else {
            unreachable!("the kernel passes four numbers")
        };
        let mut direction = grad;
        if self.maximize {
            direction = negative::expand::<T>(scope, direction);
        }
        if self.has_weight_decay {
            direction = add_scaled::expand::<T>(scope, direction, param, weight_decay);
        }
        if !self.has_momentum {
            return smallvec![subtract_scaled::expand::<T>(scope, param, direction, lr)];
        }
        let buffer = if self.is_first_step {
            direction
        } else {
            weighted_sum::expand::<T>(scope, x[1], momentum, direction, grad_weight)
        };
        direction = if self.nesterov {
            add_scaled::expand::<T>(scope, direction, buffer, momentum)
        } else {
            buffer
        };
        smallvec![subtract_scaled::expand::<T>(scope, param, direction, lr), buffer]
    }
}

/// The values are the parameter, the average of the gradient, that of its square, the maximum of the
/// latter if there is one, the gradient, and the numbers of `fused_adam_kernel`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Adam {
    maximize: bool,
    /// What weight decay changes, if there is any.
    decay: Option<AdamMode>,
    amsgrad: bool,
    /// Whether the average moves by less than half of the way to the gradient.
    lerps_from_average: bool,
}

impl Operation for Adam {
    fn reads_outputs(&self) -> bool {
        true
    }

    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        let states = 3 + usize::from(self.amsgrad);
        let (mut param, mut grad, numbers) = (x[0], x[states], &x[states + 1..]);
        let &[decay, lerp_weight, beta2, square_weight, root_scale, eps, step_size] = numbers
        else {
            unreachable!("the kernel passes seven numbers")
        };
        if self.maximize {
            grad = negative::expand::<T>(scope, grad);
        }
        match self.decay {
            None => {}
            Some(AdamMode::Original) => {
                grad = add_scaled::expand::<T>(scope, grad, param, decay);
            }
            Some(AdamMode::AdamW) => param = product::expand::<T>(scope, param, decay),
        }
        let exp_avg = if self.lerps_from_average {
            move_towards::expand::<T>(scope, x[1], grad, lerp_weight)
        } else {
            move_towards::expand::<T>(scope, grad, x[1], lerp_weight)
        };
        let square = product::expand::<T>(scope, grad, grad);
        let exp_avg_sq = weighted_sum::expand::<T>(scope, x[2], beta2, square, square_weight);
        let mut results = smallvec![param, exp_avg, exp_avg_sq];
        let mut limit = exp_avg_sq;
        if self.amsgrad {
            limit = maximum::expand::<T>(scope, x[3], exp_avg_sq);
            results.push(limit);
        }
        results[0] =
            adam_step::expand::<T>(scope, param, exp_avg, limit, root_scale, eps, step_size);
        results
    }
}

/// Divides gradients by the scale of the loss.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Unscale;

impl Operation for Unscale {
    fn reads_outputs(&self) -> bool {
        true
    }

    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        smallvec![quotient::expand::<T>(scope, x[0], x[1])]
    }
}

#[cube]
fn negative<F: Float>(x: F) -> F {
    -x
}

#[cube]
fn product<F: Float>(a: F, b: F) -> F {
    a * b
}

#[cube]
fn quotient<F: Float>(a: F, b: F) -> F {
    a / b
}

#[cube]
fn add_scaled<F: Float>(x: F, y: F, factor: F) -> F {
    x + factor * y
}

#[cube]
fn subtract_scaled<F: Float>(x: F, y: F, factor: F) -> F {
    x - factor * y
}

#[cube]
fn weighted_sum<F: Float>(a: F, a_weight: F, b: F, b_weight: F) -> F {
    a * a_weight + b_weight * b
}

#[cube]
fn move_towards<F: Float>(from: F, to: F, weight: F) -> F {
    from + weight * (to - from)
}

#[cube]
fn adam_step<F: Float>(param: F, exp_avg: F, limit: F, root_scale: F, eps: F, step_size: F) -> F {
    param - step_size * exp_avg / (limit.sqrt() / root_scale + eps)
}

/// Runs an operation on one parameter. Its outputs are the parameter and its state.
fn update(operands: &KernelOperands, operation: &impl Operation, numbers: &[f64]) -> Result<()> {
    // The gradient, which is the second operand, comes last.
    let count = operands.len();
    run_line(operands, [0].into_iter().chain(2..count).chain([1]), count - 1, operation, numbers)
}

fn unscale(operands: &KernelOperands, grad_scale: Option<f64>) -> Result<()> {
    let Some(scale) = grad_scale else { return Ok(()) };
    run_line(operands, [1].into_iter(), 1, &Unscale, &[scale])
}

fn run_line(
    operands: &KernelOperands,
    order: impl Iterator<Item = usize> + Clone,
    num_outputs: usize,
    operation: &impl Operation,
    numbers: &[f64],
) -> Result<()> {
    let param = operands.meta(0);
    let compute = Elem::real(param.dtype(), "fused optimizers")?;
    let locked = operands.lock()?;
    let line = order.clone().map(|arg| (locked.ptr(arg), compute.nbytes() as i64));
    let nest = LoopNest::line(line, num_outputs, param.numel());
    let mut memory: SmallVec<[Operand; 5]> = SmallVec::new();
    for arg in order {
        let storage = operands.meta(arg).storage()?;
        memory.push(Operand::Memory(locked.guard().data_ptr(storage)?));
    }
    let elems: SmallVec<[Elem; 5]> = SmallVec::from_elem(compute, memory.len());
    let numbers: SmallVec<[Scalar; 7]> = numbers.iter().map(|x| Scalar::Double(*x)).collect();
    let mut queue = queue(param.device())?;
    run(&mut queue, &nest, &elems, &memory, compute.opmath(), operation, &numbers)
}

/// Sends the commands for all parameters together.
fn together(operands: &[KernelOperands]) -> Result<Option<Together<'static>>> {
    let Some(first) = operands.first() else { return Ok(None) };
    gpu(first.meta(0).device().device_type()).map(|gpu| Some(gpu.together()))
}

pub(crate) fn fused_sgd_kernel(operands: &[KernelOperands], step: &SgdStep) -> Result<()> {
    let _together = together(operands)?;
    let operation = Sgd {
        maximize: step.maximize,
        has_weight_decay: step.weight_decay != 0.0,
        has_momentum: step.momentum != 0.0,
        is_first_step: step.is_first_step && step.momentum != 0.0,
        nesterov: step.nesterov && step.momentum != 0.0,
    };
    let numbers = [step.weight_decay, step.momentum, 1.0 - step.dampening, step.lr];
    for operands in operands {
        unscale(operands, step.grad_scale)?;
        update(operands, &operation, &numbers)?;
    }
    Ok(())
}

pub(crate) fn fused_adam_kernel(
    operands: &[KernelOperands],
    corrections: &[BiasCorrection],
    step: &AdamStep,
) -> Result<()> {
    let _together = together(operands)?;
    let grad_weight = 1.0 - step.beta1;
    let operation = Adam {
        maximize: step.maximize,
        decay: (step.weight_decay != 0.0).then_some(step.mode),
        amsgrad: step.amsgrad,
        lerps_from_average: grad_weight < 0.5,
    };
    let decay = match step.mode {
        AdamMode::Original => step.weight_decay,
        AdamMode::AdamW => 1.0 - step.lr * step.weight_decay,
    };
    let lerp_weight = if operation.lerps_from_average { grad_weight } else { step.beta1 };
    for (operands, correction) in operands.iter().zip(corrections) {
        let numbers = [
            decay,
            lerp_weight,
            step.beta2,
            1.0 - step.beta2,
            correction.bias_correction2_sqrt,
            step.eps,
            correction.step_size,
        ];
        unscale(operands, step.grad_scale)?;
        update(operands, &operation, &numbers)?;
    }
    Ok(())
}
