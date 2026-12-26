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
//   replaced aten/src/ATen/native/cuda/FusedAdagradKernel.cu
//   replaced aten/src/ATen/native/cuda/FusedAdamKernel.cu
//   replaced aten/src/ATen/native/cuda/FusedAdamWKernel.cu
//   replaced aten/src/ATen/native/cuda/FusedSgdKernel.cu
//   replaced aten/src/ATen/native/cuda/fused_adagrad_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adagrad_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adagrad_utils.cuh
//   replaced aten/src/ATen/native/cuda/fused_adam_amsgrad_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adam_amsgrad_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adam_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adam_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adam_utils.cuh
//   replaced aten/src/ATen/native/cuda/fused_adamw_amsgrad_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adamw_amsgrad_impl.cuh
//   replaced aten/src/ATen/native/cuda/fused_adamw_impl.cu
//   replaced aten/src/ATen/native/cuda/fused_adamw_impl.cuh

//! The updates of SGD, Adagrad, Adam and AdamW, with one command for each parameter.

use super::binary_kernels::maximum;
use super::elem::Elem;
use super::loops::{Operand, Operation, T, V, run};
use crate::stream::{Together, gpu, queue};
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::native::foreach_utils::Counts;
use torch2rust_aten::native::fused_adagrad::AdagradStep;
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

/// Which operands say how many steps a parameter has taken, and its learning rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CountOperands {
    /// The numbers of the kernel follow from them.
    None,
    Step,
    StepAndLr,
}

impl CountOperands {
    fn of<T>(counts: &Counts<T>) -> CountOperands {
        match counts {
            Counts::Numbers(_) => CountOperands::None,
            Counts::OnDevice { has_lr: false } => CountOperands::Step,
            Counts::OnDevice { has_lr: true } => CountOperands::StepAndLr,
        }
    }

    fn len(self) -> usize {
        match self {
            CountOperands::None => 0,
            CountOperands::Step => 1,
            CountOperands::StepAndLr => 2,
        }
    }
}

/// The values are the parameter, the average of the gradient, that of its square, the maximum of the
/// latter if there is one, the gradient, the count operands and the numbers of `fused_adam_kernel`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Adam {
    maximize: bool,
    /// What weight decay changes, if there is any.
    decay: Option<AdamMode>,
    amsgrad: bool,
    counts: CountOperands,
    /// Whether the average moves by less than half of the way to the gradient.
    lerps_from_average: bool,
}

impl Operation for Adam {
    fn reads_outputs(&self) -> bool {
        true
    }

    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        let states = 3 + usize::from(self.amsgrad);
        let (mut param, mut grad) = (x[0], x[states]);
        let (counts, numbers) = x[states + 1..].split_at(self.counts.len());
        let &[lerp_weight, beta2, square_weight, eps, decay, first, second, lr] = numbers else {
            unreachable!("the kernel passes eight numbers")
        };
        let (mut decay, mut step_size, mut root_scale) = (decay, first, second);
        if let Some(step) = counts.first() {
            let lr = counts.get(1).copied().unwrap_or(lr);
            step_size = corrected_lr::expand::<T>(scope, lr, *step, first);
            root_scale = corrected_root::expand::<T>(scope, *step, second);
            if self.decay == Some(AdamMode::AdamW) {
                decay = decay_factor::expand::<T>(scope, lr, decay);
            }
        }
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

/// The values are the parameter, the sum of the squares of its gradients, the gradient, the count
/// operands and the numbers of `fused_adagrad_kernel`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Adagrad {
    maximize: bool,
    has_weight_decay: bool,
    counts: CountOperands,
}

impl Operation for Adagrad {
    fn reads_outputs(&self) -> bool {
        true
    }

    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        let (param, mut grad) = (x[0], x[2]);
        let (counts, numbers) = x[3..].split_at(self.counts.len());
        let &[weight_decay, one, eps, lr_decay, mut lr] = numbers else {
            unreachable!("the kernel passes five numbers")
        };
        if let Some(step) = counts.first() {
            lr = counts.get(1).copied().unwrap_or(lr);
            lr = decayed_lr::expand::<T>(scope, lr, *step, lr_decay);
        }
        if self.maximize {
            grad = negative::expand::<T>(scope, grad);
        }
        if self.has_weight_decay {
            grad = add_scaled::expand::<T>(scope, grad, param, weight_decay);
        }
        let square = product::expand::<T>(scope, grad, grad);
        let state_sum = weighted_sum::expand::<T>(scope, x[1], one, square, one);
        smallvec![adagrad_step::expand::<T>(scope, param, grad, state_sum, eps, lr), state_sum]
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
fn adagrad_step<F: Float>(param: F, grad: F, state_sum: F, eps: F, lr: F) -> F {
    param - lr * grad / (state_sum.sqrt() + eps)
}

#[cube]
fn decayed_lr<F: Float>(lr: F, step: F, lr_decay: F) -> F {
    lr / (F::from_int(1) + (step - F::from_int(1)) * lr_decay)
}

/// `1 - exp(x)` for numbers below 0. The difference would lose the digits of a small one.
#[cube]
fn one_minus_exp<F: Float>(x: F) -> F {
    let one = F::from_int(1);
    let mut series = one + x / F::from_int(8);
    series = one + x / F::from_int(7) * series;
    series = one + x / F::from_int(6) * series;
    series = one + x / F::from_int(5) * series;
    series = one + x / F::from_int(4) * series;
    series = one + x / F::from_int(3) * series;
    series = one + x / F::from_int(2) * series;
    select(x > F::new(-0.1_f32), F::from_int(0) - x * series, one - x.exp())
}

#[cube]
fn corrected_lr<F: Float>(lr: F, step: F, log_beta1: F) -> F {
    lr / one_minus_exp::<F>(step * log_beta1)
}

#[cube]
fn corrected_root<F: Float>(step: F, log_beta2: F) -> F {
    one_minus_exp::<F>(step * log_beta2).sqrt()
}

#[cube]
fn decay_factor<F: Float>(lr: F, weight_decay: F) -> F {
    F::from_int(1) - lr * weight_decay
}

#[cube]
fn adam_step<F: Float>(param: F, exp_avg: F, limit: F, root_scale: F, eps: F, step_size: F) -> F {
    param - step_size * exp_avg / (limit.sqrt() / root_scale + eps)
}

/// Runs an operation on one parameter. Its outputs are the parameter and its state.
fn update(
    operands: &KernelOperands,
    counts: CountOperands,
    operation: &impl Operation,
    numbers: &[f64],
) -> Result<()> {
    // The gradient, which is the second operand, comes after the state.
    let count = operands.len() - counts.len();
    let order = [0].into_iter().chain(2..count).chain([1]).chain(count..operands.len());
    run_line(operands, order, count - 1, operation, numbers)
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
    let mut elems: SmallVec<[Elem; 5]> = SmallVec::new();
    let mut line: SmallVec<[_; 5]> = SmallVec::new();
    for arg in order.clone() {
        // A number for the whole parameter has no distance between its elements.
        let meta = operands.meta(arg);
        let elem = Elem::real(meta.dtype(), "fused optimizers")?;
        let is_number = meta.numel() == 1 && param.numel() != 1;
        elems.push(elem);
        line.push((locked.ptr(arg), if is_number { 0 } else { elem.nbytes() as i64 }));
    }
    let nest = LoopNest::line(line, num_outputs, param.numel());
    let mut memory: SmallVec<[Operand; 5]> = SmallVec::new();
    for arg in order {
        let storage = operands.meta(arg).storage()?;
        memory.push(Operand::Memory(locked.guard().data_ptr(storage)?));
    }
    let numbers: SmallVec<[Scalar; 8]> = numbers.iter().map(|x| Scalar::Double(*x)).collect();
    let mut queue = queue(param.device())?;
    run(&mut queue, &nest, &elems, &memory, compute.opmath(), operation, &numbers)
}

/// Sends the commands for all parameters together.
fn together(operands: &[KernelOperands]) -> Result<Option<Together<'static>>> {
    let Some(first) = operands.first() else { return Ok(None) };
    gpu(first.meta(0).device()).map(|gpu| Some(gpu.together()))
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
        update(operands, CountOperands::None, &operation, &numbers)?;
    }
    Ok(())
}

pub(crate) fn fused_adagrad_kernel(
    operands: &[KernelOperands],
    counts: Counts<f64>,
    step: &AdagradStep,
) -> Result<()> {
    let _together = together(operands)?;
    let count_operands = CountOperands::of(&counts);
    let operation = Adagrad {
        maximize: step.maximize,
        has_weight_decay: step.weight_decay != 0.0,
        counts: count_operands,
    };
    for (i, operands) in operands.iter().enumerate() {
        let lr = match counts {
            Counts::Numbers(lrs) => lrs[i],
            Counts::OnDevice { .. } => step.lr,
        };
        let numbers = [step.weight_decay, 1.0, step.eps, step.lr_decay, lr];
        unscale(operands, step.grad_scale)?;
        update(operands, count_operands, &operation, &numbers)?;
    }
    Ok(())
}

pub(crate) fn fused_adam_kernel(
    operands: &[KernelOperands],
    counts: Counts<BiasCorrection>,
    step: &AdamStep,
) -> Result<()> {
    let _together = together(operands)?;
    let count_operands = CountOperands::of(&counts);
    let grad_weight = 1.0 - step.beta1;
    let operation = Adam {
        maximize: step.maximize,
        decay: (step.weight_decay != 0.0).then_some(step.mode),
        amsgrad: step.amsgrad,
        counts: count_operands,
        lerps_from_average: grad_weight < 0.5,
    };
    let lerp_weight = if operation.lerps_from_average { grad_weight } else { step.beta1 };
    for (i, operands) in operands.iter().enumerate() {
        let (decay, first, second) = match (counts, step.mode) {
            (Counts::Numbers(corrections), mode) => {
                let BiasCorrection { step_size, bias_correction2_sqrt } = corrections[i];
                let decay = match mode {
                    AdamMode::Original => step.weight_decay,
                    AdamMode::AdamW => 1.0 - step.lr * step.weight_decay,
                };
                (decay, step_size, bias_correction2_sqrt)
            }
            // The logarithm of 0 is replaced by a number whose powers are 0 as well.
            (Counts::OnDevice { .. }, _) => {
                let log = |beta: f64| beta.ln().max(-1e4);
                (step.weight_decay, log(step.beta1), log(step.beta2))
            }
        };
        let square_weight = 1.0 - step.beta2;
        let numbers =
            [lerp_weight, step.beta2, square_weight, step.eps, decay, first, second, step.lr];
        unscale(operands, step.grad_scale)?;
        update(operands, count_operands, &operation, &numbers)?;
    }
    Ok(())
}
