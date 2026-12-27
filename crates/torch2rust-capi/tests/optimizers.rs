// SPDX-License-Identifier: BSD-3-Clause

//! The optimizers with their options, through the functions for C, next to PyTorch. See
//! `tests/parity/suites/optim_steps.py`.

mod support;

use serde_json::Value;
use std::collections::BTreeMap;
use std::ptr::{null, null_mut};
use support::check;
use torch2rust::{Result, Tensor};
use torch2rust_c::give::Give;
use torch2rust_c::optim::*;
use torch2rust_c::tensor::{t2r_tensor, t2r_tensor_free};
use torch2rust_c::types::t2r_bool;
use torch2rust_parity::tensors::{assert_close, assert_error, tensor};
use torch2rust_parity::{Case, Suite, Tolerance};

fn handles(tensors: &[&Tensor]) -> Vec<*mut t2r_tensor> {
    tensors.iter().map(|tensor| tensor.shallow_clone().give().unwrap()).collect()
}

/// A kind of optimizer, whose options come from the names in Python.
trait Kind {
    type Options: Copy;

    fn options(json: &Value) -> Self::Options;
    fn rate(options: &mut Self::Options) -> &mut f64;

    const NEW: unsafe extern "C" fn(
        *const *mut t2r_tensor,
        usize,
        *const Self::Options,
        *mut *mut t2r_optimizer,
    ) -> i32;
    const ADD: unsafe extern "C" fn(
        *mut t2r_optimizer,
        *const *mut t2r_tensor,
        usize,
        *const Self::Options,
    ) -> i32;
    const GET: unsafe extern "C" fn(*const t2r_optimizer, usize, *mut Self::Options) -> i32;
    const SET: unsafe extern "C" fn(*mut t2r_optimizer, usize, *const Self::Options) -> i32;
}

macro_rules! kinds {
    ($($kind:ident: $options:ident, $init:ident, $new:ident, $add:ident, $get:ident, $set:ident {
        $($number:ident)*; $($flag:ident)*
    })*) => { $(
        struct $kind;

        impl Kind for $kind {
            type Options = $options;

            fn options(json: &Value) -> $options {
                static FLAGS: [t2r_bool; 2] = [0, 1];
                let mut place = std::mem::MaybeUninit::uninit();
                // SAFETY: the function writes the whole structure.
                let mut options = unsafe {
                    check($init(place.as_mut_ptr())).unwrap();
                    place.assume_init()
                };
                for (name, value) in json.as_object().unwrap() {
                    match name.as_str() {
                        $(stringify!($number) => options.$number = value.as_f64().unwrap(),)*
                        $(stringify!($flag) => options.$flag = value.as_bool().unwrap().into(),)*
                        "foreach" => options.foreach = &FLAGS[usize::from(value.as_bool().unwrap())],
                        "fused" => options.fused = &FLAGS[usize::from(value.as_bool().unwrap())],
                        "betas" => set_betas(&mut options, value),
                        "params" => {}
                        other => panic!("no option {other}"),
                    }
                }
                options
            }

            fn rate(options: &mut $options) -> &mut f64 {
                &mut options.lr
            }

            const NEW: unsafe extern "C" fn(
                *const *mut t2r_tensor, usize, *const $options, *mut *mut t2r_optimizer,
            ) -> i32 = $new;
            const ADD: unsafe extern "C" fn(
                *mut t2r_optimizer, *const *mut t2r_tensor, usize, *const $options,
            ) -> i32 = $add;
            const GET: unsafe extern "C" fn(*const t2r_optimizer, usize, *mut $options) -> i32 = $get;
            const SET: unsafe extern "C" fn(*mut t2r_optimizer, usize, *const $options) -> i32 = $set;
        }
    )* };
}

trait Betas {
    fn betas(&mut self) -> &mut [f64; 2];
}

impl Betas for t2r_adam_options {
    fn betas(&mut self) -> &mut [f64; 2] {
        &mut self.betas
    }
}

impl Betas for t2r_adamw_options {
    fn betas(&mut self) -> &mut [f64; 2] {
        &mut self.betas
    }
}

impl Betas for t2r_sgd_options {
    fn betas(&mut self) -> &mut [f64; 2] {
        panic!("SGD has no betas")
    }
}

fn set_betas(options: &mut impl Betas, value: &Value) {
    *options.betas() = [0, 1].map(|i| value[i].as_f64().unwrap());
}

kinds! {
    Sgd: t2r_sgd_options, t2r_sgd_options_init, t2r_sgd_new, t2r_sgd_add_param_group,
        t2r_sgd_get_options, t2r_sgd_set_options {
        lr momentum dampening weight_decay; nesterov maximize differentiable
    }
    Adam: t2r_adam_options, t2r_adam_options_init, t2r_adam_new, t2r_adam_add_param_group,
        t2r_adam_get_options, t2r_adam_set_options {
        lr eps weight_decay; amsgrad maximize capturable differentiable decoupled_weight_decay
    }
    AdamW: t2r_adamw_options, t2r_adamw_options_init, t2r_adamw_new, t2r_adamw_add_param_group,
        t2r_adamw_get_options, t2r_adamw_set_options {
        lr eps weight_decay; amsgrad maximize capturable differentiable
    }
}

/// `train` in the suite. Returns the parameters.
fn train<K: Kind>(case: &Case, first: &[Tensor], slopes: &[Tensor]) -> Result<Vec<Tensor>> {
    let args = &case.args;
    let dtype = torch2rust::ScalarType::from_name(args["dtype"].as_str().unwrap()).unwrap();
    let mut params: Vec<(usize, Tensor)> = Vec::new();
    let mut optimizer = null_mut();
    let groups = args["groups"].as_array().unwrap();
    for (i, group) in groups.iter().enumerate() {
        let numbers = group["params"].as_array().unwrap().iter();
        let numbers: Vec<usize> = numbers.map(|n| n.as_u64().unwrap() as usize).collect();
        // The number 5 is a matrix that lies in memory column by column.
        let new = |n: &usize| match (*n, first[*n].to(dtype)) {
            (5, x) => x.t().contiguous().t().detach().requires_grad_(),
            (_, x) => x.clone().requires_grad_(),
        };
        let own: Vec<Tensor> = numbers.iter().map(new).collect();
        let given = handles(&own.iter().collect::<Vec<_>>());
        // Without options, NULL stands for the defaults.
        let has_options = group.as_object().unwrap().len() > 1;
        let options = K::options(group);
        let options = if has_options { &raw const options } else { null() };
        // SAFETY: the pointers are those of values that live until the end of the block.
        unsafe {
            if i == 0 {
                check(K::NEW(given.as_ptr(), given.len(), options, &mut optimizer))?;
            } else {
                check(K::ADD(optimizer, given.as_ptr(), given.len(), options))?;
            }
            given.into_iter().for_each(|handle| t2r_tensor_free(handle));
        }
        params.extend(numbers.into_iter().zip(own));
    }
    let decay = args["decay"].as_f64().unwrap();
    for step in 0..args["steps"].as_u64().unwrap() {
        // SAFETY: the optimizer is there until it is freed below, and has a structure for its options.
        unsafe {
            check(t2r_optimizer_zero_grad(optimizer, 1))?;
            for (n, param) in &params {
                if step >= args["late"][n.to_string()].as_u64().unwrap_or(0) {
                    let slope = slopes[*n].select(0, step as i64 % 10).to(dtype);
                    ((param * &slope).sum() + 0.05 * param.square().sum()).backward();
                }
            }
            check(t2r_optimizer_step(optimizer))?;
            for group in 0..groups.len() {
                let mut place = std::mem::MaybeUninit::uninit();
                check(K::GET(optimizer, group, place.as_mut_ptr()))?;
                let mut options = place.assume_init();
                *K::rate(&mut options) *= decay;
                check(K::SET(optimizer, group, &options))?;
            }
        }
    }
    // SAFETY: nobody uses it any more.
    unsafe { t2r_optimizer_free(optimizer) };
    Ok(params.into_iter().map(|(_, param)| param.detach()).collect())
}

fn run(case: &Case, first: &[Tensor], slopes: &[Tensor]) -> Result<Vec<Tensor>> {
    match case.args["name"].as_str().unwrap() {
        "SGD" => train::<Sgd>(case, first, slopes),
        "Adam" => train::<Adam>(case, first, slopes),
        "AdamW" => train::<AdamW>(case, first, slopes),
        name => panic!("no C optimizer for {name}"),
    }
}

/// Makes an optimizer with wrong options.
fn construct<K: Kind>(options: &Value) -> Result<()> {
    let param = Tensor::from_slice(&[1f32, 2.0], [2]).requires_grad_();
    let (params, options, mut optimizer) = (handles(&[&param]), K::options(options), null_mut());
    // SAFETY: the pointers are those of values that live until the end.
    unsafe {
        let result = check(K::NEW(params.as_ptr(), 1, &options, &mut optimizer));
        t2r_tensor_free(params[0]);
        t2r_optimizer_free(optimizer);
        result
    }
}

#[test]
fn optimizers_have_the_options_of_pytorch() {
    let suite = Suite::load("optim_steps");
    let data = suite.cases.iter().find(|case| case.op == "data").unwrap();
    let tensors: Vec<Tensor> = data.outputs.iter().map(tensor).collect();
    let (first, slopes) = tensors.split_at(tensors.len() / 2);
    const WITHOUT_C_OPTIMIZER: &[&str] = &[
        "Adagrad",
        "RMSprop",
        "Adadelta",
        "Adamax",
        "ASGD",
        "Rprop",
        "NAdam",
        "RAdam",
        "Adafactor",
        "Muon",
        "LBFGS",
    ];
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut compared: BTreeMap<&str, usize> = BTreeMap::new();
    for case in &suite.cases {
        // LBFGS uses a closure and has its own case format without a name field.
        let name = match (case.op.as_str(), case.args["name"].as_str()) {
            ("data", None) => continue,
            ("lbfgs", None) => "LBFGS",
            ("steps" | "error", Some(name)) => name,
            other => panic!("unknown optimizer case {other:?}"),
        };
        if WITHOUT_C_OPTIMIZER.contains(&name) {
            println!("skipped {}: no C optimizer constructor for {name}", case.name);
            continue;
        }
        match case.op.as_str() {
            "steps" => {
                let results = run(case, first, slopes);
                let results = results.unwrap_or_else(|error| panic!("{}: {error}", case.name));
                for (i, (actual, expected)) in results.iter().zip(&case.outputs).enumerate() {
                    let what = format!("parameter {i} of {}", case.name);
                    assert_close(&what, actual, expected, Tolerance::cpu(&expected.dtype));
                }
            }
            "error" => {
                let options = &case.args["options"];
                let result = match name {
                    "SGD" => construct::<Sgd>(options),
                    "Adam" => construct::<Adam>(options),
                    "AdamW" => construct::<AdamW>(options),
                    name => panic!("no C optimizer for {name}"),
                };
                assert_error(&case.name, result, case.error.as_deref().unwrap());
            }
            op => panic!("unhandled C optimizer case {op}"),
        }
        *compared.entry(name).or_default() += 1;
        *counts.entry(case.op.clone()).or_default() += 1;
    }
    println!("{counts:?} {compared:?}");
    assert_eq!(compared.len(), 3, "{compared:?}");
    assert!(counts["steps"] > 100 && counts["error"] > 10);
}
