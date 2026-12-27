// SPDX-License-Identifier: BSD-3-Clause

fn adagrad_number(tensor: &Tensor) -> Result<f64> {
    let values = numbers(tensor)?;
    torch_check!(values.len() == 1, "expected a scalar");
    Ok(values[0])
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
fn reference_adagrad(
    params: &[Tensor],
    grads: &[Tensor],
    sums: &[Tensor],
    steps: &[Tensor],
    lr: f64,
    lr_decay: f64,
    weight_decay: f64,
    eps: f64,
    maximize: bool,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    if found_inf.map(adagrad_number).transpose()? == Some(1.0) {
        return Ok(());
    }
    let scale = grad_scale.map(adagrad_number).transpose()?;
    let n = params.len();
    torch_check!(grads.len() == n && sums.len() == n && steps.len() == n);
    for i in 0..n {
        let rate = lr / (1.0 + (adagrad_number(&steps[i])? - 1.0) * lr_decay);
        let mut param = numbers(&params[i])?;
        let mut grad = numbers(&grads[i])?;
        let mut sum = numbers(&sums[i])?;
        torch_check!(param.len() == grad.len() && param.len() == sum.len());
        for ((p, g), s) in param.iter_mut().zip(&mut grad).zip(&mut sum) {
            *g /= scale.unwrap_or(1.0);
            let direction = if maximize { -*g } else { *g };
            let update = direction + weight_decay * *p;
            *s += update * update;
            *p -= rate * update / (s.sqrt() + eps);
        }
        write_numbers(&params[i], &param)?;
        write_numbers(&sums[i], &sum)?;
        if scale.is_some() {
            write_numbers(&grads[i], &grad)?;
        }
    }
    Ok(())
}

kernel_family! { optim
    CpuKernels {
        _fused_adagrad_: reference_adagrad,
        _fused_adagrad__tensor_lr: |p, g, sums, steps, lr, decay, wd, eps, maximize, scale, inf| {
            reference_adagrad(p, g, sums, steps, adagrad_number(lr)?, decay, wd, eps, maximize, scale, inf)
        },
        _fused_sgd_: CpuKernels::incomplete()._fused_sgd_,
        _fused_sgd__tensor_lr: CpuKernels::incomplete()._fused_sgd__tensor_lr,
        _fused_adam_: CpuKernels::incomplete()._fused_adam_,
        _fused_adam__tensor_lr: CpuKernels::incomplete()._fused_adam__tensor_lr,
        _fused_adamw_: CpuKernels::incomplete()._fused_adamw_,
        _fused_adamw__tensor_lr: CpuKernels::incomplete()._fused_adamw__tensor_lr,
    }
}
