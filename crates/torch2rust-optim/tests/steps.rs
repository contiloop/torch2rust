// SPDX-License-Identifier: BSD-3-Clause

//! Steps of every optimizer with its options next to PyTorch. See `tests/parity/suites/optim_steps.py`.

#[path = "../../torch2rust-nn/tests/support/mod.rs"]
mod support;

use serde_json::Value;
use std::collections::BTreeMap;
use support::{devices, text, tolerance, turn};
use torch2rust_aten::functions::ones;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Device, ErrorKind, MemoryFormat, Result, ScalarType};
use torch2rust_nn::{Module, Parameter};
use torch2rust_optim::{
    Adam, AdamOpts, AdamW, AdamWOpts, Algorithm, Optimizer, ParamGroup, SGD, SGDOpts,
};
use torch2rust_parity::tensors::{assert_close, assert_fails, tensor};
use torch2rust_parity::{Case, Suite, TensorData};

/// The options of a case, with the names of Python, on top of the defaults.
fn options<A: Algorithm>(given: &Value) -> Result<A> {
    let mut dict = A::default().to_dict();
    for (name, value) in given.as_object().unwrap() {
        let value: IValue = match value {
            _ if name == "params" => continue,
            Value::Bool(value) => (*value).into(),
            Value::Number(value) => value.as_f64().unwrap().into(),
            Value::Array(betas) => (betas[0].as_f64().unwrap(), betas[1].as_f64().unwrap()).into(),
            other => panic!("{other}"),
        };
        assert!(dict.insert(name.as_str(), value).is_some(), "{} has no option {name}", A::NAME);
    }
    A::from_dict(&dict)
}

/// Runs a case for the optimizer that it names.
macro_rules! with_algorithm {
    ($name:expr, $call:ident($($argument:expr),*)) => {
        match $name {
            "NAdam" => $call::<torch2rust_optim::NAdamOpts>($($argument),*),
            "RAdam" => $call::<torch2rust_optim::RAdamOpts>($($argument),*),
            "Adafactor" => $call::<torch2rust_optim::AdafactorOpts>($($argument),*),
            "Muon" => $call::<torch2rust_optim::MuonOpts>($($argument),*),
            "Adamax" => $call::<torch2rust_optim::AdamaxOpts>($($argument),*),
            "ASGD" => $call::<torch2rust_optim::ASGDOpts>($($argument),*),
            "Rprop" => $call::<torch2rust_optim::RpropOpts>($($argument),*),
            "Adagrad" => $call::<torch2rust_optim::AdagradOpts>($($argument),*),
            "Adadelta" => $call::<torch2rust_optim::AdadeltaOpts>($($argument),*),
            "RMSprop" => $call::<torch2rust_optim::RMSpropOpts>($($argument),*),
            "SGD" => $call::<SGDOpts>($($argument),*),
            "Adam" => $call::<AdamOpts>($($argument),*),
            "AdamW" => $call::<AdamWOpts>($($argument),*),
            other => panic!("no optimizer {other}"),
        }
    };
}

struct Data<'a> {
    first: &'a [TensorData],
    slopes: &'a [TensorData],
}

impl Data<'_> {
    fn parameter(&self, index: usize, dtype: ScalarType, device: Device) -> Result<Parameter> {
        let first = tensor(&self.first[index]).try_to((dtype, device))?;
        // `TRANSPOSED` in the suite.
        if index != 5 {
            return Parameter::try_new(first);
        }
        let transposed = ops::clone::call(&first.t(), Some(MemoryFormat::Contiguous))?.t();
        Parameter::try_new(transposed)
    }
}

/// What changes between the calls of [`train`] that must give the same results.
#[derive(Debug, Clone, Copy)]
struct Implementation {
    foreach: Option<bool>,
    fused: Option<bool>,
}

fn train<A: Algorithm>(
    case: &Case,
    data: &Data,
    device: Device,
    implementation: Implementation,
) -> Result<Vec<Tensor>> {
    let args = &case.args;
    let dtype = ScalarType::from_name(text(args, "dtype")).unwrap();
    let mut params = BTreeMap::new();
    let mut order = Vec::new();
    let mut groups = Vec::new();
    for group in args["groups"].as_array().unwrap() {
        let mut own = Vec::new();
        for index in group["params"].as_array().unwrap() {
            let index = index.as_u64().unwrap() as usize;
            let param = data.parameter(index, dtype, device)?;
            own.push(param.shallow_clone());
            order.push(index);
            params.insert(index, param);
        }
        let mut dict = options::<A>(group)?.to_dict();
        dict.insert("foreach", implementation.foreach);
        dict.insert("fused", implementation.fused);
        groups.push(ParamGroup::new(own, A::from_dict(&dict)?));
    }
    let mut optimizer = Optimizer::try_new(groups, A::default())?;

    let slopes: Vec<Tensor> = data
        .slopes
        .iter()
        .map(|slopes| tensor(slopes).try_to((dtype, device)))
        .collect::<Result<_>>()?;
    let decay = args["decay"].as_f64().unwrap();
    for step in 0..args["steps"].as_u64().unwrap() {
        optimizer.zero_grad();
        for (index, param) in &params {
            let from = args["late"].get(index.to_string()).map_or(0, |step| step.as_u64().unwrap());
            if step >= from {
                let slope = slopes[*index].select(0, step as i64 % 10);
                let loss = &(&**param * &slope).sum() + &(&param.square().sum() * 0.05);
                loss.try_backward()?;
            }
        }
        optimizer.try_step()?;
        for group in optimizer.param_groups_mut() {
            let mut dict = group.opts.to_dict();
            let lr = dict["lr"].to_double() * decay;
            dict.insert("lr", lr);
            group.opts = A::from_dict(&dict)?;
        }
    }

    let mut results: Vec<Tensor> =
        order.iter().map(|index| params[index].shallow_clone().into()).collect();
    let state_dict = optimizer.state_dict();
    let state = state_dict["state"].to_dict();
    let mut names = Vec::new();
    for (index, values) in state {
        for (name, value) in values.to_dict() {
            names.push(serde_json::json!([IValue::from(index.clone()).to_int(), name.to_str()]));
            results.push(value.to_tensor().shallow_clone());
        }
    }
    assert_eq!(Value::from(names), args["state"], "{}", case.name);
    Ok(results)
}

fn check(case: &Case, data: &Data, device: Device, implementation: Implementation) {
    let place = format!("{} on {device} with {implementation:?}", case.name);
    let results =
        with_algorithm!(text(&case.args, "name"), train(case, data, device, implementation));
    let results = results.unwrap_or_else(|error| panic!("{place}: {error}"));
    assert_eq!(results.len(), case.outputs.len(), "{place}");
    for (i, (actual, expected)) in results.iter().zip(&case.outputs).enumerate() {
        let name = format!("result {i} of {place}");
        assert_close(&name, actual, expected, tolerance(device, &expected.dtype));
    }
}

#[test]
fn parameters_and_state_are_those_of_pytorch() {
    let _turn = turn();
    let suite = Suite::load("optim_steps");
    let (first, slopes) = suite.cases[0].outputs.split_at(suite.cases[0].outputs.len() / 2);
    let data = Data { first, slopes };
    for device in devices() {
        let mut compared = 0;
        let reduced = (!device.is_cpu()).then(|| Suite::load("gpu_optim_steps"));
        let reference = |case: &Case| {
            reduced.as_ref().and_then(|gpu| gpu.cases.iter().find(|other| other.name == case.name))
        };
        for case in suite.cases.iter().filter(|case| case.op == "steps") {
            let case = reference(case).unwrap_or(case);
            if case.args["dtype"] == "float64" && !device.is_cpu() {
                continue;
            }
            check(case, &data, device, Implementation { foreach: None, fused: None });
            compared += 1;
        }
        // Whatever the flags say, the result is that of the default of PyTorch.
        for (index, case) in suite.cases.iter().filter(|case| case.op == "steps").enumerate() {
            if case.args["dtype"] == "float64" && !device.is_cpu() {
                continue;
            }
            if index % 9 != 0
                && !matches!(case.args["dtype"].as_str(), Some("float16" | "bfloat16"))
            {
                continue;
            }
            let case = reference(case).unwrap_or(case);
            for (foreach, fused) in [(true, false), (false, true), (false, false)] {
                let implementation = Implementation { foreach: Some(foreach), fused: Some(fused) };
                check(case, &data, device, implementation);
            }
        }
        println!("{device}: {compared} trainings compared");
        assert!(compared > 100);
    }
}

fn construct<A: Algorithm>(given: &Value) -> Result<()> {
    Optimizer::try_new([ones([2]).requires_grad_()], options::<A>(given)?).map(|_| ())
}

#[test]
fn wrong_options_fail_as_in_pytorch() {
    let _turn = turn();
    for case in Suite::load("optim_steps").cases.iter().filter(|case| case.op == "error") {
        let given = &case.args["options"];
        assert_fails(case, with_algorithm!(text(&case.args, "name"), construct(given)));
    }
}

#[test]
fn what_torch2rust_lacks_is_not_implemented() {
    let _turn = turn();
    let params = || [ones([2]).requires_grad_()];
    let kind = |result: Result<()>| result.unwrap_err().kind();
    let opts = SGDOpts { differentiable: true, ..Default::default() };
    assert_eq!(kind(SGD::try_new(params(), opts).map(|_| ())), ErrorKind::NotImplemented);
    for (capturable, differentiable) in [(true, false), (false, true)] {
        let opts = AdamOpts { capturable, differentiable, ..Default::default() };
        assert_eq!(kind(Adam::try_new(params(), opts).map(|_| ())), ErrorKind::NotImplemented);
        let opts = AdamWOpts::from(opts);
        assert_eq!(kind(AdamW::try_new(params(), opts).map(|_| ())), ErrorKind::NotImplemented);
        // Also when the option is changed later.
        let mut optimizer = AdamW::new(params(), AdamWOpts::default());
        optimizer.param_groups_mut()[0].opts = opts;
        optimizer.param_groups()[0].params()[0].set_grad(Some(&ones([2])));
        assert_eq!(kind(optimizer.try_step()), ErrorKind::NotImplemented);
    }
}

#[test]
fn groups_are_checked_as_in_pytorch() {
    let _turn = turn();
    let opts = SGDOpts::default();
    let leaf = || ones([2]).requires_grad_();
    let value = |result: Result<Optimizer<SGDOpts>>, part: &str| {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Value);
        assert!(error.message().contains(part), "{error}");
    };
    value(SGD::try_new(Vec::<Tensor>::new(), opts), "empty parameter list");
    value(SGD::try_new([leaf().mul_scalar(2.0)], opts), "non-leaf");
    let x = leaf();
    value(SGD::try_new([&x, &x], opts), "duplicate parameters");
    let groups = || [ParamGroup::new([&x], opts), ParamGroup::new([&x], opts)];
    value(SGD::try_new(groups(), opts), "more than one parameter group");
    let named = ParamGroup::named([("x", leaf())], opts);
    value(SGD::try_new([named, ParamGroup::new([leaf()], opts)], opts), "with/without names");
    // A result that keeps its gradient is allowed.
    let y = leaf().mul_scalar(2.0);
    y.retain_grad();
    assert!(SGD::try_new([y], opts).is_ok());
}

#[test]
fn a_step_counts_as_a_change_and_is_not_recorded() {
    let _turn = turn();
    let x = ones([3]).requires_grad_();
    let mut optimizer = SGD::new([&x], SGDOpts { lr: 0.5, ..Default::default() });
    let loss = x.square().sum();
    loss.backward_opts(torch2rust_aten::BackwardOpts {
        retain_graph: Some(true),
        ..Default::default()
    });
    let version = x.version();
    optimizer.step();
    assert!(x.version() > version && x.is_leaf() && x.requires_grad());
    assert_eq!(x.to_vec::<f32>(), [0.0; 3]);
    // The graph needs the values from before the step.
    assert_eq!(loss.try_backward().unwrap_err().kind(), ErrorKind::Runtime);
}

#[test]
fn a_closure_computes_the_gradients() {
    let _turn = turn();
    let x = ones([2]).requires_grad_();
    let mut optimizer = Adam::new([&x], AdamOpts::default());
    let _guard = torch2rust_autograd::no_grad();
    let loss = optimizer.step_closure(|optimizer| {
        optimizer.zero_grad();
        let loss = x.square().sum();
        loss.backward();
        loss
    });
    assert_eq!(loss.to_vec::<f32>(), [2.0]);
    assert!(x.to_vec::<f32>().iter().all(|x| (x - 0.999).abs() < 1e-6));
    let failed = optimizer.try_step_closure(|_| x.try_reshape([7]));
    assert_eq!(failed.unwrap_err().kind(), ErrorKind::Runtime);
}

/// The optimizer keeps the parameters that it was made with, also after the model has moved.
#[test]
fn an_optimizer_stays_valid_when_its_model_moves() {
    let _turn = turn();
    let model = torch2rust_nn::Linear::new(3, 2);
    let opts = SGDOpts { lr: 0.1, momentum: 0.9, ..Default::default() };
    for device in devices() {
        let mut optimizer = SGD::new(model.parameters(), opts);
        model.to(device);
        let before = model.weight.to_vec::<f32>();
        use torch2rust_nn::Forward;
        model.forward(&ones([1, 3]).to(device)).sum().backward();
        optimizer.step();
        assert_eq!(model.weight.device(), device);
        let after = model.weight.to_vec::<f32>();
        assert!(before.iter().zip(&after).all(|(a, b)| (a - 0.1 - b).abs() < 1e-6));
        let state: Dict = optimizer.state_dict()["state"].to_dict().clone();
        assert_eq!(state[0]["momentum_buffer"].to_tensor().device(), device);
        optimizer.zero_grad();
        assert!(model.weight.grad().is_none());
    }
}

#[test]
fn lbfgs_repeats_the_closure_and_restores_history() {
    use torch2rust_optim::{LBFGS, LBFGSOpts};
    let _turn = turn();
    let suite = Suite::load("optim_steps");
    let mut compared = 0;
    for case in suite.cases.iter().filter(|case| case.op == "lbfgs") {
        let args = &case.args;
        let opts = LBFGSOpts {
            lr: args["lr"].as_f64().unwrap(),
            max_iter: args["max_iter"].as_i64().unwrap(),
            history_size: args["history_size"].as_u64().unwrap() as usize,
            line_search_fn: args["line_search_fn"].as_str().map(str::to_owned),
            ..Default::default()
        };
        let p = Tensor::from_slice(&[1.25_f64, -0.75], [2]).requires_grad_();
        let mut opt = LBFGS::new([&p], opts);
        let mut calls = 0i64;
        assert_eq!(case.outputs.len(), 36);
        for (i, expected) in case.outputs.chunks_exact(3).enumerate() {
            let loss = opt.step(|| {
                calls += 1;
                p.set_grad(None);
                let loss = &p.select(0, 0).square() + &(&p.select(0, 1).square() * 3.0);
                loss.backward();
                loss
            });
            let saved = opt.state_dict();
            let state = &saved["state"][0];
            let counts = Tensor::from_slice(
                &[calls, state["func_evals"].to_int(), state["n_iter"].to_int()],
                [3],
            );
            for (actual, reference) in [&loss, &p, &counts].into_iter().zip(expected) {
                assert_close(
                    &format!("{} step {i}", case.name),
                    actual,
                    reference,
                    tolerance(p.device(), &reference.dtype),
                );
            }
            if i == 5 {
                opt = LBFGS::new([&p], LBFGSOpts::default());
                opt.load_state_dict(&saved);
            }
        }
        compared += 1;
    }
    assert_eq!(compared, 2);
}
