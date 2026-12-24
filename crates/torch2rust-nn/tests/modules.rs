// SPDX-License-Identifier: BSD-3-Clause

//! Every module and function with its options next to PyTorch. See `tests/parity/suites/nn_modules.py`.

mod support;

use serde_json::Value;
use std::collections::BTreeMap;
use support::{devices, text, texts, tolerance, turn};
use torch2rust_aten::{BackwardOpts, Reduction, Tensor, manual_seed, ops};
use torch2rust_c10::{Device, Result, ScalarType};
use torch2rust_nn::functional as F;
use torch2rust_nn::{
    BCEWithLogitsLoss, BCEWithLogitsLossOpts, CrossEntropyLoss, CrossEntropyLossOpts, Dropout,
    DropoutOpts, Flatten, FlattenOpts, Forward, GELU, GELUOpts, Identity, L1Loss, L1LossOpts,
    LeakyReLU, LeakyReLUOpts, Linear, LinearOpts, LogSoftmax, MSELoss, MSELossOpts, Module,
    NLLLoss, NLLLossOpts, ReLU, ReLUOpts, SiLU, SiLUOpts, Sigmoid, Softmax, Tanh,
};
use torch2rust_parity::tensors::{assert_close, assert_error, tensor};
use torch2rust_parity::{Case, Suite};

/// The options of a case.
struct Options<'a> {
    json: &'a Value,
    tensors: &'a BTreeMap<String, Tensor>,
}

impl Options<'_> {
    fn number(&self, name: &str, default: f64) -> f64 {
        self.json.get(name).map_or(default, |value| value.as_f64().unwrap())
    }

    fn integer(&self, name: &str) -> Option<i64> {
        self.json.get(name).and_then(Value::as_i64)
    }

    fn flag(&self, name: &str, default: bool) -> bool {
        self.json.get(name).map_or(default, |value| value.as_bool().unwrap())
    }

    fn text(&self, name: &str, default: &'static str) -> &str {
        self.json.get(name).map_or(default, |value| value.as_str().unwrap())
    }

    /// An input, which the suite names with a dollar sign.
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.json.get(name).map(|name| &self.tensors[&name.as_str().unwrap()[1..]])
    }

    fn reduction(&self) -> Reduction {
        match self.text("reduction", "mean") {
            "none" => Reduction::None,
            "sum" => Reduction::Sum,
            "mean" => Reduction::Mean,
            other => panic!("{other}"),
        }
    }

    fn dtype(&self) -> Option<ScalarType> {
        let name = self.json.get("dtype")?.as_str().unwrap();
        ScalarType::from_name(name.strip_prefix("torch.").unwrap())
    }
}

/// A module with its computation, whatever its inputs are.
trait AnyModule: Module {
    fn call(&self, inputs: &[Tensor]) -> Result<Tensor>;
}

macro_rules! any_modules {
    ($($name:ident)*; $($loss:ident)*) => {
        $(impl AnyModule for $name {
            fn call(&self, inputs: &[Tensor]) -> Result<Tensor> {
                self.try_forward(&inputs[0])
            }
        })*
        $(impl AnyModule for $loss {
            fn call(&self, inputs: &[Tensor]) -> Result<Tensor> {
                self.try_forward((&inputs[0], &inputs[1]))
            }
        })*
    };
}

any_modules! {
    Identity ReLU SiLU LeakyReLU GELU Sigmoid Tanh Softmax LogSoftmax Linear Flatten Dropout;
    L1Loss MSELoss NLLLoss CrossEntropyLoss BCEWithLogitsLoss
}

fn module(name: &str, options: &Options) -> Result<Box<dyn AnyModule>> {
    let inplace = options.flag("inplace", false);
    let reduction = options.reduction();
    let weight = options.tensor("weight").cloned();
    let ignore_index = options.integer("ignore_index").unwrap_or(-100);
    Ok(match name {
        "Identity" => Box::new(Identity::new()),
        "ReLU" => Box::new(ReLU::new_opts(ReLUOpts { inplace })),
        "SiLU" => Box::new(SiLU::new_opts(SiLUOpts { inplace })),
        "LeakyReLU" => {
            let default = LeakyReLUOpts::default();
            let negative_slope = options.number("negative_slope", default.negative_slope);
            Box::new(LeakyReLU::new_opts(LeakyReLUOpts { negative_slope, inplace }))
        }
        "GELU" => {
            let approximate = options.text("approximate", GELUOpts::default().approximate);
            Box::new(GELU::new_opts(GELUOpts { approximate }))
        }
        "Sigmoid" => Box::new(Sigmoid::new()),
        "Tanh" => Box::new(Tanh::new()),
        "Softmax" => Box::new(Softmax::new(options.integer("dim"))),
        "LogSoftmax" => Box::new(LogSoftmax::new(options.integer("dim"))),
        "Linear" => {
            let size = |name| options.integer(name).unwrap();
            let opts = LinearOpts { bias: options.flag("bias", true), ..Default::default() };
            Box::new(Linear::try_new_opts(size("in_features"), size("out_features"), opts)?)
        }
        "Flatten" => {
            let mut opts = FlattenOpts::default();
            opts.start_dim = options.integer("start_dim").unwrap_or(opts.start_dim);
            opts.end_dim = options.integer("end_dim").unwrap_or(opts.end_dim);
            Box::new(Flatten::new_opts(opts))
        }
        "Dropout" => {
            let p = options.number("p", DropoutOpts::default().p);
            Box::new(Dropout::try_new_opts(DropoutOpts { p, inplace })?)
        }
        "L1Loss" => Box::new(L1Loss::new_opts(L1LossOpts { reduction })),
        "MSELoss" => Box::new(MSELoss::new_opts(MSELossOpts { reduction })),
        "NLLLoss" => Box::new(NLLLoss::new_opts(NLLLossOpts { weight, ignore_index, reduction })),
        "CrossEntropyLoss" => {
            let label_smoothing = options.number("label_smoothing", 0.0);
            let opts = CrossEntropyLossOpts { weight, ignore_index, reduction, label_smoothing };
            Box::new(CrossEntropyLoss::new_opts(opts))
        }
        "BCEWithLogitsLoss" => {
            let pos_weight = options.tensor("pos_weight").cloned();
            let opts = BCEWithLogitsLossOpts { weight, pos_weight, reduction };
            Box::new(BCEWithLogitsLoss::new_opts(opts))
        }
        other => panic!("no module {other}"),
    })
}

fn functional(name: &str, options: &Options, inputs: &[Tensor]) -> Result<Tensor> {
    let x = &inputs[0];
    let inplace = options.flag("inplace", false);
    let (weight, reduction) = (options.tensor("weight"), options.reduction());
    let ignore_index = options.integer("ignore_index").unwrap_or(-100);
    let (dim, dtype) = (options.integer("dim"), options.dtype());
    match name {
        "relu" => F::try_relu_opts(x, F::InplaceOpts { inplace }),
        "silu" => F::try_silu_opts(x, F::InplaceOpts { inplace }),
        "leaky_relu" => {
            let negative_slope = options.number("negative_slope", 0.01);
            F::try_leaky_relu_opts(x, F::LeakyReluOpts { negative_slope, inplace })
        }
        "gelu" => {
            let approximate = options.text("approximate", "none");
            F::try_gelu_opts(x, F::GeluOpts { approximate })
        }
        "sigmoid" => F::try_sigmoid(x),
        "tanh" => F::try_tanh(x),
        "softmax" => F::try_softmax_opts(x, dim, F::SoftmaxOpts { dtype }),
        "log_softmax" => F::try_log_softmax_opts(x, dim, F::SoftmaxOpts { dtype }),
        "linear" => {
            F::try_linear_opts(x, &inputs[1], F::LinearOpts { bias: options.tensor("bias") })
        }
        "dropout" => {
            let default = F::DropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_dropout_opts(x, F::DropoutOpts { p, training, inplace })
        }
        "l1_loss" => F::try_l1_loss_opts(x, &inputs[1], F::LossOpts { reduction, weight }),
        "mse_loss" => F::try_mse_loss_opts(x, &inputs[1], F::LossOpts { reduction, weight }),
        "nll_loss" => {
            let opts = F::NllLossOpts { weight, ignore_index, reduction };
            F::try_nll_loss_opts(x, &inputs[1], opts)
        }
        "cross_entropy" => {
            let label_smoothing = options.number("label_smoothing", 0.0);
            let opts = F::CrossEntropyOpts { weight, ignore_index, reduction, label_smoothing };
            F::try_cross_entropy_opts(x, &inputs[1], opts)
        }
        "binary_cross_entropy_with_logits" => {
            let pos_weight = options.tensor("pos_weight");
            let opts = F::BinaryCrossEntropyWithLogitsOpts { weight, pos_weight, reduction };
            F::try_binary_cross_entropy_with_logits_opts(x, &inputs[1], opts)
        }
        other => panic!("no function {other}"),
    }
}

/// `cotangent` in `tests/parity/generate.py`.
fn cotangent(output: &Tensor) -> Tensor {
    let count = output.numel();
    let weights: Vec<f64> = (0..count).map(|i| i as f64 / count.max(1) as f64 + 0.5).collect();
    let weights = Tensor::from_slice(&weights, output.sizes().to_vec());
    weights.to((output.dtype(), output.device()))
}

/// Makes the call of a case and returns what the suite has as its outputs, with a name for each.
fn run(case: &Case, device: Device) -> Result<Vec<(String, Tensor)>> {
    let args = &case.args;
    let input_names = texts(&args["inputs"]);
    let mut tensors = BTreeMap::new();
    for (name, data) in &case.inputs {
        let leaf = tensor(data).try_to(device)?;
        if input_names.contains(&name.as_str()) && leaf.is_floating_point() {
            ops::requires_grad_::call(&leaf, true)?;
        }
        tensors.insert(name.clone(), leaf);
    }
    let options = Options { json: &args["options"], tensors: &tensors };
    let inplace = options.flag("inplace", false);
    // A leaf cannot be changed in place.
    let given = input_names.iter().map(|name| &tensors[*name]);
    let given: Vec<Tensor> =
        given.map(|leaf| if inplace { leaf.clone() } else { leaf.shallow_clone() }).collect();

    manual_seed(args["seed"].as_u64().unwrap())?;
    let mut parameters = Vec::new();
    let output = if case.op == "module" {
        let module = module(text(args, "name"), &options)?;
        module.train(args["training"].as_bool().unwrap());
        let dtype = given[0].dtype();
        module.try_apply_to_tensors(&mut |tensor| tensor.try_to((device, dtype)))?;
        if let Some(repr) = args.get("repr") {
            assert_eq!(module.repr(), repr.as_str().unwrap(), "{}", case.name);
        }
        parameters = module.named_parameters();
        module.call(&given)?
    } else {
        functional(text(args, "name"), &options, &given)?
    };
    if output.requires_grad() {
        let weights = cotangent(&output);
        output
            .try_backward_opts(BackwardOpts { gradient: Some(&weights), ..Default::default() })?;
    }
    if !args["error"].is_null() {
        // The caller expects an error, and there is nothing to compare.
        return Ok(Vec::new());
    }

    let mut results = vec![("result".to_owned(), output)];
    let parameters: BTreeMap<String, Tensor> =
        parameters.into_iter().map(|(name, parameter)| (name, parameter.into())).collect();
    for name in texts(&args["parameters"]) {
        results.push((name.to_owned(), parameters[name].shallow_clone()));
    }
    let grads = tensors.iter().chain(&parameters).filter_map(|(name, x)| Some((name, x.grad()?)));
    let mut grads: BTreeMap<&String, Tensor> = grads.collect();
    for name in texts(&args["grads"]) {
        let grad = grads.remove(&name.to_owned());
        let grad = grad.unwrap_or_else(|| panic!("{}: no gradient of {name}", case.name));
        results.push((format!("gradient of {name}"), grad));
    }
    assert!(grads.is_empty(), "{}: gradients of {:?}", case.name, grads.keys());
    if inplace {
        let changed = input_names.iter().zip(given);
        results.extend(changed.map(|(name, x)| (format!("{name} afterwards"), x)));
    }
    Ok(results)
}

#[test]
fn modules_and_functions_compute_what_pytorch_does() {
    let _turn = turn();
    let suite = Suite::load("nn_modules");
    for device in devices() {
        let (mut compared, mut skipped) = (0, 0);
        for case in &suite.cases {
            let args = &case.args;
            let on_gpu = !device.is_cpu();
            let has_double = case.inputs.values().any(|input| input.dtype == "float64")
                || args["options"].to_string().contains("float64");
            // The numbers of a generator depend on the device, and those of MKL on Intel.
            let is_random = text(args, "name").to_lowercase() == "dropout"
                && args["training"] == true
                && (on_gpu || args["from_mkl"] == true);
            if (on_gpu && has_double) || (is_random && args["error"].is_null()) {
                skipped += 1;
                continue;
            }
            compared += 1;
            if let Some(error) = args["error"].as_str() {
                let result = run(case, device).and_then(|results| {
                    // The GPU reports an index that is out of range when somebody waits for it.
                    torch2rust_aten::synchronize(device).map(|()| results)
                });
                assert_error(&format!("{} on {device}", case.name), result, error);
                continue;
            }
            let results = run(case, device)
                .unwrap_or_else(|error| panic!("{} on {device}: {error}", case.name));
            assert_eq!(results.len(), case.outputs.len(), "{}", case.name);
            for ((name, actual), expected) in results.iter().zip(&case.outputs) {
                let name = format!("{name} of {} on {device}", case.name);
                assert_close(&name, actual, expected, tolerance(device, &expected.dtype));
            }
        }
        println!("{device}: {compared} calls compared, {skipped} skipped");
        assert!(compared > 500);
    }
}

/// With the same seed, a new model is the same as in PyTorch. On other systems, the compiler of PyTorch
/// rounds some numbers differently, and the test above compares them with a tolerance.
#[cfg(target_vendor = "apple")]
#[test]
fn initial_weights_have_the_bits_of_pytorch() {
    let _turn = turn();
    let mut compared = 0;
    for case in &Suite::load("nn_modules").cases {
        let is_new = text(&case.args, "name") == "Linear" && case.args["error"].is_null();
        if !is_new || case.outputs[1].dtype != "float32" {
            continue;
        }
        for ((name, actual), expected) in
            run(case, support::CPU).unwrap().iter().zip(&case.outputs).skip(1)
        {
            if name.starts_with("gradient") {
                break;
            }
            let bytes = torch2rust_parity::tensors::data(actual).bytes;
            assert!(bytes == expected.bytes, "{name} of {}", case.name);
            compared += 1;
        }
    }
    assert!(compared > 10);
}
