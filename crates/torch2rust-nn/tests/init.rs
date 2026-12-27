// SPDX-License-Identifier: BSD-3-Clause

//! `nn.init` and `clip_grad_norm_` next to PyTorch. See `tests/parity/suites/nn_init.py`.

mod support;

use serde_json::Value;
use support::{devices, text, tolerance, turn};
use torch2rust_aten::Generator;
use torch2rust_aten::functions::zeros;
use torch2rust_aten::options::ZerosOpts;
use torch2rust_aten::{Tensor, functions, manual_seed};
use torch2rust_c10::{Device, ErrorKind, Result, ScalarType};
use torch2rust_nn::init::*;
use torch2rust_nn::utils::{
    ClipGradNormOpts, try_clip_grad_norm__opts, try_clip_grad_value_, try_clip_grads_with_norm_,
    try_get_total_norm_opts,
};
use torch2rust_nn::{Linear, Parameter};
use torch2rust_parity::tensors::{assert_close, assert_fails, tensor};
use torch2rust_parity::{Case, Suite, Tolerance};

fn initialize(case: &Case, x: &Tensor, generator: Option<&Generator>) -> Result<Tensor> {
    let options = &case.args["options"];
    let number =
        |name: &str, default: f64| options.get(name).map_or(default, |v| v.as_f64().unwrap());
    let kaiming = || {
        let default = KaimingOpts::default();
        let name = |name: &str| options.get(name).map(|value| value.as_str().unwrap());
        KaimingOpts {
            a: number("a", default.a),
            mode: name("mode").map_or(default.mode, |mode| mode.parse().unwrap()),
            nonlinearity: name("nonlinearity")
                .map_or(default.nonlinearity, |name| name.parse().unwrap()),
            generator,
        }
    };
    let xavier = || XavierOpts { gain: number("gain", 1.0), generator };
    match text(&case.args, "name") {
        "uniform_" => {
            let opts = UniformOpts { a: number("a", 0.0), b: number("b", 1.0), generator };
            try_uniform__opts(x, opts)
        }
        "normal_" => {
            let opts = NormalOpts { mean: number("mean", 0.0), std: number("std", 1.0), generator };
            try_normal__opts(x, opts)
        }
        "eye_" => try_eye_(x),
        "dirac_" => {
            try_dirac__opts(x, DiracOpts { groups: options["groups"].as_i64().unwrap_or(1) })
        }
        "sparse_" => try_sparse__opts(
            x,
            number("sparsity", f64::NAN),
            SparseOpts { std: number("std", 0.01), generator },
        ),
        "trunc_normal_" => try_trunc_normal__opts(
            x,
            TruncNormalOpts {
                mean: number("mean", 0.0),
                std: number("std", 1.0),
                a: number("a", -2.0),
                b: number("b", 2.0),
                generator,
            },
        ),
        "ones_" => try_ones_(x),
        "zeros_" => try_zeros_(x),
        "constant_" => try_constant_(x, number("val", f64::NAN)),
        "xavier_uniform_" => try_xavier_uniform__opts(x, xavier()),
        "xavier_normal_" => try_xavier_normal__opts(x, xavier()),
        "kaiming_uniform_" => try_kaiming_uniform__opts(x, kaiming()),
        "kaiming_normal_" => try_kaiming_normal__opts(x, kaiming()),
        other => panic!("no function {other}"),
    }
}

#[test]
fn new_values_are_those_of_pytorch() {
    let _turn = turn();
    for case in Suite::load("nn_init").cases.iter().filter(|case| case.op == "init") {
        let size: Vec<i64> =
            case.args["size"].as_array().unwrap().iter().map(|n| n.as_i64().unwrap()).collect();
        let dtype = ScalarType::from_name(text(&case.args, "dtype"));
        let x = functions::zeros_opts(size, ZerosOpts { dtype, ..Default::default() });
        let parameter = Parameter::new(x.fill__scalar(2.0));
        manual_seed(7);
        let generator =
            (case.args["own_generator"] == true).then(|| Generator::new().manual_seed(9));
        let result = initialize(case, &parameter, generator.as_ref());
        if case.error.is_some() {
            assert_fails(case, result);
            continue;
        }
        let result = result.unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert!(result.is_same(&parameter) && result.is_leaf(), "{}", case.name);
        // Elsewhere, the compiler of PyTorch rounds some random numbers differently.
        let dtype = &case.outputs[0].dtype;
        let is_exact = cfg!(target_vendor = "apple");
        let tolerance = if is_exact { Tolerance::EXACT } else { Tolerance::cpu(dtype) };
        assert_close(&case.name, &result, &case.outputs[0], tolerance);
    }
}

#[test]
fn gains_are_those_of_pytorch() {
    let suite = Suite::load("nn_init");
    let case = suite.cases.iter().find(|case| case.op == "gains").unwrap();
    for gain in case.args["gains"].as_array().unwrap() {
        let nonlinearity: Nonlinearity = gain[0].as_str().unwrap().parse().unwrap();
        assert_eq!(nonlinearity.to_string(), gain[0]);
        assert_eq!(calculate_gain(nonlinearity, gain[1].as_f64()), gain[2].as_f64().unwrap());
    }
    assert_eq!("gelu".parse::<Nonlinearity>().unwrap_err().kind(), ErrorKind::Value);
    assert_eq!("fan".parse::<FanMode>().unwrap_err().kind(), ErrorKind::Value);
}

fn clip(case: &Case, device: Device) -> Result<Vec<Tensor>> {
    let args = &case.args;
    let mut parameters = Vec::new();
    // The names are the positions, and there are fewer than ten.
    for data in case.inputs.values() {
        let grad = tensor(data).try_to(device)?;
        let parameter = Parameter::try_new(functions::zeros_like(&grad))?;
        parameter.try_set_grad(Some(&grad))?;
        parameters.push(parameter);
    }
    for _ in 0..args["without"].as_u64().unwrap() {
        parameters.push(Parameter::try_new(zeros([2]).try_to(device)?)?);
    }
    let opts = ClipGradNormOpts {
        norm_type: text(args, "norm_type").parse().unwrap(),
        error_if_nonfinite: args["error_if_nonfinite"] == true,
        ..Default::default()
    };
    let max_norm = args["max_norm"].as_f64().unwrap();
    if let Some(value) = args["clip_value"].as_f64() {
        let grads = || parameters.iter().filter_map(|parameter| parameter.grad());
        let norm = try_get_total_norm_opts(grads(), opts)?;
        try_clip_grads_with_norm_(&parameters, max_norm, &norm)?;
        let mut results = vec![norm];
        for grad in grads() {
            results.push(grad.try_clone()?);
        }
        try_clip_grad_value_(&parameters, value)?;
        results.extend(grads());
        return Ok(results);
    }
    let norm = try_clip_grad_norm__opts(&parameters, max_norm, opts)?;
    let grads = parameters.iter().filter_map(|parameter| parameter.grad());
    Ok([norm].into_iter().chain(grads).collect())
}

#[test]
fn gradients_are_clipped_as_in_pytorch() {
    let _turn = turn();
    let suite = Suite::load("nn_init");
    for device in devices() {
        for case in suite.cases.iter().filter(|case| case.op == "clip") {
            let has_double = case.inputs.values().any(|input| input.dtype == "float64");
            if has_double && !device.is_cpu() {
                continue;
            }
            let results = clip(case, device);
            if case.error.is_some() {
                assert_fails(case, results);
                continue;
            }
            let results =
                results.unwrap_or_else(|error| panic!("{} on {device}: {error}", case.name));
            assert_eq!(results.len(), case.outputs.len());
            for (i, (actual, expected)) in results.iter().zip(&case.outputs).enumerate() {
                let name = format!("result {i} of {} on {device}", case.name);
                assert_close(&name, actual, expected, tolerance(device, &expected.dtype));
            }
        }
    }
}

/// The GPU has a generator of its own, whose numbers need not be those of PyTorch.
#[test]
fn a_seed_repeats_the_weights_on_every_device() {
    let _turn = turn();
    for device in devices() {
        let new = |seed| {
            manual_seed(seed);
            let opts = torch2rust_nn::LinearOpts { device: Some(device), ..Default::default() };
            Linear::new_opts(30, 20, opts).weight.to_vec::<f32>()
        };
        let weights = new(1);
        assert!(weights == new(1) && weights != new(2));
        let bound = 1.0 / 30f32.sqrt();
        assert!(weights.iter().all(|x| x.abs() <= bound));
        assert!(
            weights.iter().any(|x| *x > 0.9 * bound) && weights.iter().any(|x| *x < -0.9 * bound)
        );
        assert_ne!(Value::from(weights[0]), Value::from(weights[1]));
    }
}

#[test]
fn orthogonal_weights_match_pytorch() {
    let _turn = turn();
    let mut count = 0;
    for case in Suite::load("nn_init").cases.iter().filter(|case| case.op == "orthogonal") {
        let size: Vec<i64> =
            case.args["size"].as_array().unwrap().iter().map(|n| n.as_i64().unwrap()).collect();
        let dtype = ScalarType::from_name(text(&case.args, "dtype"));
        let x =
            functions::zeros_opts(size, ZerosOpts { dtype, ..Default::default() }).requires_grad_();
        let g = Generator::new().manual_seed(9);
        let result = try_orthogonal__opts(
            &x,
            OrthogonalOpts {
                gain: case.args["options"]["gain"].as_f64().unwrap(),
                generator: Some(&g),
            },
        );
        if case.error.is_some() {
            assert_fails(case, result);
            continue;
        }
        let result = result.unwrap();
        assert!(result.is_same(&x) && result.is_leaf());
        let expected = &case.outputs[0];
        assert_close(&case.name, &result, expected, Tolerance::cpu(&expected.dtype));
        count += 1;
    }
    assert!(count > 0);
}
