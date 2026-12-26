// SPDX-License-Identifier: BSD-3-Clause

//! The operators behind the optimizers next to PyTorch, with the arguments that no optimizer here uses.
//! See `tests/parity/suites/optim_fused.py`.

#[path = "../../torch2rust-nn/tests/support/mod.rs"]
mod support;

use support::{CPU, devices, texts, tolerance, turn};
use torch2rust_aten::functions::{ones, zeros};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, ErrorKind, Result};
use torch2rust_parity::tensors::{assert_close, assert_fails, tensor};
use torch2rust_parity::{Case, Suite};

/// Makes the call of a case and returns the lists of tensors afterwards.
fn run(case: &Case, device: Device) -> Result<Vec<Tensor>> {
    let args = &case.args;
    let list = |index: usize| -> Result<Vec<Tensor>> {
        let (name, count) = (&args["lists"][index][0], args["lists"][index][1].as_u64().unwrap());
        let input = |i| tensor(&case.inputs[&format!("{}.{i}", name.as_str().unwrap())]);
        // Optimizers keep the steps on the CPU.
        let device = if name == "state_steps" { CPU } else { device };
        (0..count).map(|i| input(i).try_to(device)).collect()
    };
    let number = |name: &str| args["options"][name].as_f64().unwrap();
    let flag = |name: &str| args["options"][name].as_bool().unwrap();
    let names = texts(&args["tensors"]);
    let option = |name: &str| names.contains(&name).then(|| tensor(&case.inputs[name]));
    let (grad_scale, found_inf, lr) = (option("grad_scale"), option("found_inf"), option("lr"));
    let (grad_scale, found_inf) = (grad_scale.as_ref(), found_inf.as_ref());

    let lists: Vec<Vec<Tensor>> =
        (0..args["lists"].as_array().unwrap().len()).map(list).collect::<Result<_>>()?;
    if let [params, grads, buffers] = &lists[..] {
        let (decay, momentum) = (number("weight_decay"), number("momentum"));
        let (dampening, nesterov) = (number("dampening"), flag("nesterov"));
        let (maximize, is_first) = (flag("maximize"), flag("is_first_step"));
        macro_rules! call {
            ($op:ident, $lr:expr) => {
                ops::$op::call(
                    params, grads, buffers, decay, momentum, $lr, dampening, nesterov, maximize,
                    is_first, grad_scale, found_inf,
                )?
            };
        }
        match &lr {
            Some(lr) => call!(_fused_sgd__tensor_lr, lr),
            None => call!(_fused_sgd_, number("lr")),
        }
        return Ok(lists.concat());
    }
    let [params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, steps] = &lists[..] else {
        panic!("{}", case.name)
    };
    let (beta1, beta2) = (number("beta1"), number("beta2"));
    let (decay, eps) = (number("weight_decay"), number("eps"));
    let (amsgrad, maximize) = (flag("amsgrad"), flag("maximize"));
    macro_rules! call {
        ($op:ident, $lr:expr) => {
            ops::$op::call(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                steps,
                $lr,
                beta1,
                beta2,
                decay,
                eps,
                amsgrad,
                maximize,
                grad_scale,
                found_inf,
            )?
        };
    }
    match (case.op.as_str(), &lr) {
        ("_fused_adam_", Some(lr)) => call!(_fused_adam__tensor_lr, lr),
        ("_fused_adam_", None) => call!(_fused_adam_, number("lr")),
        ("_fused_adamw_", Some(lr)) => call!(_fused_adamw__tensor_lr, lr),
        ("_fused_adamw_", None) => call!(_fused_adamw_, number("lr")),
        (other, _) => panic!("no operator {other}"),
    }
    Ok(lists.concat())
}

/// PyTorch ignores `grad_scale` and `found_inf` on the GPU of a Mac. The reference ran on the CPU.
#[test]
fn the_operators_are_those_of_pytorch() {
    let _turn = turn();
    let suite = Suite::load("optim_fused");
    for device in devices() {
        for case in &suite.cases {
            if !device.is_cpu()
                && case
                    .inputs
                    .values()
                    .any(|input| matches!(input.dtype.as_str(), "float64" | "float16" | "bfloat16"))
            {
                continue;
            }
            let results = run(case, device);
            if case.error.is_some() {
                assert_fails(case, results);
                continue;
            }
            let results =
                results.unwrap_or_else(|error| panic!("{} on {device}: {error}", case.name));
            assert_eq!(results.len(), case.outputs.len());
            for (i, (actual, expected)) in results.iter().zip(&case.outputs).enumerate() {
                let name = format!("tensor {i} of {} on {device}", case.name);
                assert_close(&name, actual, expected, tolerance(device, &expected.dtype));
            }
        }
    }
}

fn sgd(param: &Tensor, grad: &Tensor) -> Result<()> {
    let (params, grads) = ([param.shallow_clone()], [grad.shallow_clone()]);
    ops::_fused_sgd_::call(
        &params,
        &grads,
        &[],
        0.0,
        0.0,
        1.0,
        0.0,
        false,
        false,
        false,
        None,
        None,
    )
}

/// The original reads the elements of both in the order of the memory, whatever their strides.
#[test]
fn a_gradient_may_have_other_strides_than_its_parameter() {
    let _turn = turn();
    for device in devices() {
        let grad = Tensor::from_slice(&[1f32, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]).to(device);
        let param = zeros([2, 3]).to(device);
        sgd(&param, &grad.t()).unwrap();
        assert_eq!(param.to_vec::<f32>(), [-1.0, -3.0, -5.0, -2.0, -4.0, -6.0]);

        // A parameter with gaps, which are left alone.
        let whole = zeros([2, 4]).to(device);
        sgd(&whole.narrow(1, 0, 3), &grad.t()).unwrap();
        assert_eq!(whole.to_vec::<f32>(), [-1.0, -3.0, -5.0, 0.0, -2.0, -4.0, -6.0, 0.0]);

        // The gradient is another part of the memory of the parameter.
        let line = Tensor::from_slice(&[0f32, 1.0, 2.0, 3.0], [4]).to(device);
        sgd(&line.narrow(0, 0, 3), &line.narrow(0, 1, 3)).unwrap();
        assert_eq!(line.to_vec::<f32>(), [-1.0, -1.0, -1.0, 3.0]);
    }
}

#[test]
fn tensors_that_do_not_belong_together_are_refused() {
    let _turn = turn();
    let kind = |result: Result<()>| result.unwrap_err().kind();
    assert_eq!(kind(sgd(&ones([2]), &ones([3]))), ErrorKind::Runtime);
    let double = ones([2]).to(torch2rust_c10::ScalarType::Double);
    assert_eq!(kind(sgd(&ones([2]), &double)), ErrorKind::Runtime);
    let half = ones([2]).to(torch2rust_c10::ScalarType::Half);
    sgd(&half, &half).unwrap();
    if let [_, gpu] = devices()[..] {
        assert_eq!(kind(sgd(&ones([2]), &ones([2]).to(gpu))), ErrorKind::Runtime);
    }
}
