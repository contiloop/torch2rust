// SPDX-License-Identifier: BSD-3-Clause

//! Every module and function with its options next to PyTorch. See `tests/parity/suites/nn_modules.py`.

mod support;

use serde_json::Value;
use std::collections::BTreeMap;
use support::{devices, text, texts, tolerance, turn};
use torch2rust_aten::{BackwardOpts, Reduction, Tensor, manual_seed, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, Result, ScalarType};
use torch2rust_nn::functional as F;
use torch2rust_nn::{
    BCEWithLogitsLoss, BCEWithLogitsLossOpts, CrossEntropyLoss, CrossEntropyLossOpts, Dropout,
    DropoutOpts, Embedding, EmbeddingFromPretrainedOpts, EmbeddingOpts, Flatten, FlattenOpts,
    Forward, GELU, GELUOpts, GroupNorm, GroupNormOpts, Identity, L1Loss, L1LossOpts, LayerNorm,
    LayerNormOpts, LeakyReLU, LeakyReLUOpts, Linear, LinearOpts, LogSoftmax, MSELoss, MSELossOpts,
    Module, MultiheadAttention, MultiheadAttentionForwardOpts, MultiheadAttentionOpts, NLLLoss,
    NLLLossOpts, ReLU, ReLUOpts, SiLU, SiLUOpts, Sigmoid, Softmax, Tanh, TransformerActivation,
    TransformerEncoder, TransformerEncoderForwardOpts, TransformerEncoderLayer,
    TransformerEncoderLayerForwardOpts, TransformerEncoderLayerOpts, TransformerEncoderOpts, layer,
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
        self.maybe_number(name).unwrap_or(default)
    }

    fn maybe_number(&self, name: &str) -> Option<f64> {
        let value = self.json.get(name)?;
        Some(if value == "inf" { f64::INFINITY } else { value.as_f64().unwrap() })
    }

    /// A list of integers, or one alone.
    fn integers(&self, name: &str) -> Vec<i64> {
        let value = &self.json[name];
        let list = value.as_array().cloned().unwrap_or_else(|| vec![value.clone()]);
        list.iter().map(|value| value.as_i64().unwrap()).collect()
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
        let name = self.json.get(name).filter(|name| !name.is_null())?;
        Some(&self.tensors[&name.as_str().unwrap()[1..]])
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

    /// With the optional arguments of `forward`. Returns all outputs.
    fn call_opts(&self, inputs: &[Tensor], _opts: &Options) -> Result<Vec<Tensor>> {
        Ok(vec![self.call(inputs)?])
    }
}

/// Modules whose `forward` has optional arguments.
macro_rules! with_masks {
    ($($name:ident, |$module:ident, $inputs:ident, $opts:ident| $body:expr;)*) => { $(
        impl AnyModule for $name {
            fn call(&self, _: &[Tensor]) -> Result<Tensor> {
                unreachable!()
            }

            fn call_opts(&self, $inputs: &[Tensor], $opts: &Options) -> Result<Vec<Tensor>> {
                let $module = self;
                $body
            }
        }
    )* };
}

with_masks! {
    MultiheadAttention, |attention, inputs, opts| {
        // The way in which a user calls it: the same tensor under one name.
        let [query, key, value] = [0, 1, 2].map(|i| &inputs[i]);
        let default = MultiheadAttentionForwardOpts::default();
        let opts = MultiheadAttentionForwardOpts {
            key_padding_mask: opts.tensor("key_padding_mask"),
            need_weights: opts.flag("need_weights", default.need_weights),
            attn_mask: opts.tensor("attn_mask"),
            average_attn_weights: opts.flag("average_attn_weights", default.average_attn_weights),
            is_causal: opts.flag("is_causal", default.is_causal),
        };
        let (output, weights) = attention.try_forward_opts(query, key, value, opts)?;
        Ok(std::iter::once(output).chain(weights).collect())
    };
    TransformerEncoderLayer, |layer, inputs, opts| {
        let opts = TransformerEncoderLayerForwardOpts {
            src_mask: opts.tensor("src_mask"),
            src_key_padding_mask: opts.tensor("src_key_padding_mask"),
            is_causal: opts.flag("is_causal", false),
        };
        Ok(vec![layer.try_forward_opts(&inputs[0], opts)?])
    };
    TransformerEncoder, |encoder, inputs, opts| {
        let opts = TransformerEncoderForwardOpts {
            mask: opts.tensor("mask"),
            src_key_padding_mask: opts.tensor("src_key_padding_mask"),
            is_causal: opts.json.get("is_causal").map(|value| value.as_bool().unwrap()),
        };
        Ok(vec![encoder.try_forward_opts(&inputs[0], opts)?])
    };
}

fn encoder_layer(options: &Options) -> Result<TransformerEncoderLayer> {
    let default = TransformerEncoderLayerOpts::default();
    let activation = match options.text("activation", "relu") {
        "$module GELU" => TransformerActivation::Layer(layer(GELU::new())),
        "$module Tanh" => TransformerActivation::Layer(layer(Tanh::new())),
        name => name.parse()?,
    };
    let opts = TransformerEncoderLayerOpts {
        dim_feedforward: options.integer("dim_feedforward").unwrap_or(default.dim_feedforward),
        dropout: options.number("dropout", default.dropout),
        activation,
        layer_norm_eps: options.number("layer_norm_eps", default.layer_norm_eps),
        batch_first: options.flag("batch_first", default.batch_first),
        norm_first: options.flag("norm_first", default.norm_first),
        bias: options.flag("bias", default.bias),
        ..default
    };
    let size = |name| options.integer(name).unwrap();
    TransformerEncoderLayer::try_new_opts(size("d_model"), size("nhead"), opts)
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
    Identity ReLU SiLU LeakyReLU GELU Sigmoid Tanh Softmax LogSoftmax Linear Flatten Dropout
    Embedding LayerNorm GroupNorm;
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
        "Embedding" => {
            let opts = EmbeddingOpts {
                padding_idx: options.integer("padding_idx"),
                max_norm: options.maybe_number("max_norm"),
                norm_type: options.number("norm_type", 2.0),
                scale_grad_by_freq: options.flag("scale_grad_by_freq", false),
                ..Default::default()
            };
            let size = |name| options.integer(name).unwrap();
            Box::new(Embedding::try_new_opts(size("num_embeddings"), size("embedding_dim"), opts)?)
        }
        "Embedding.from_pretrained" => {
            let default = EmbeddingFromPretrainedOpts::default();
            let opts = EmbeddingFromPretrainedOpts {
                freeze: options.flag("freeze", default.freeze),
                padding_idx: options.integer("padding_idx"),
                max_norm: options.maybe_number("max_norm"),
                ..default
            };
            Box::new(Embedding::try_from_pretrained_opts(
                options.tensor("embeddings").unwrap(),
                opts,
            )?)
        }
        "LayerNorm" => {
            let default = LayerNormOpts::default();
            let opts = LayerNormOpts {
                eps: options.number("eps", default.eps),
                elementwise_affine: options.flag("elementwise_affine", default.elementwise_affine),
                bias: options.flag("bias", default.bias),
                ..default
            };
            Box::new(LayerNorm::try_new_opts(options.integers("normalized_shape"), opts)?)
        }
        "GroupNorm" => {
            let default = GroupNormOpts::default();
            let opts = GroupNormOpts {
                eps: options.number("eps", default.eps),
                affine: options.flag("affine", default.affine),
                bias: options.flag("bias", default.bias),
                ..default
            };
            let size = |name| options.integer(name).unwrap();
            Box::new(GroupNorm::try_new_opts(size("num_groups"), size("num_channels"), opts)?)
        }
        "MultiheadAttention" => {
            let default = MultiheadAttentionOpts::default();
            let opts = MultiheadAttentionOpts {
                dropout: options.number("dropout", default.dropout),
                bias: options.flag("bias", default.bias),
                add_bias_kv: options.flag("add_bias_kv", default.add_bias_kv),
                add_zero_attn: options.flag("add_zero_attn", default.add_zero_attn),
                kdim: options.integer("kdim"),
                vdim: options.integer("vdim"),
                batch_first: options.flag("batch_first", default.batch_first),
                ..default
            };
            let size = |name| options.integer(name).unwrap();
            Box::new(MultiheadAttention::try_new_opts(size("embed_dim"), size("num_heads"), opts)?)
        }
        "TransformerEncoderLayer" => Box::new(encoder_layer(options)?),
        "TransformerEncoder" => {
            let default = TransformerEncoderOpts::default();
            let encoder_layer = encoder_layer(options)?;
            let norm = options.integer("norm").map(LayerNorm::try_new).transpose()?.map(layer);
            let enable = options.flag("enable_nested_tensor", default.enable_nested_tensor);
            let opts = TransformerEncoderOpts { norm, enable_nested_tensor: enable, ..default };
            let num_layers = options.integer("num_layers").unwrap() as usize;
            let encoder = TransformerEncoder::try_new_opts(&encoder_layer, num_layers, opts)?;
            encoder.try_requires_grad_(!options.flag("frozen", false))?;
            Box::new(encoder)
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
        "embedding" => {
            let opts = F::EmbeddingOpts {
                padding_idx: options.integer("padding_idx"),
                max_norm: options.maybe_number("max_norm"),
                norm_type: options.number("norm_type", 2.0),
                scale_grad_by_freq: options.flag("scale_grad_by_freq", false),
                sparse: false,
            };
            F::try_embedding_opts(x, &inputs[1], opts)
        }
        "layer_norm" | "group_norm" => {
            let bias = options.tensor("bias");
            let opts = F::NormOpts { weight, bias, eps: options.number("eps", 1e-5) };
            match options.integer("num_groups") {
                Some(num_groups) => F::try_group_norm_opts(x, num_groups, opts),
                None => F::try_layer_norm_opts(x, &options.integers("normalized_shape"), opts),
            }
        }
        other => panic!("no function {other}"),
    }
}

fn multi_head_attention(options: &Options, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    let default = F::MultiHeadAttentionForwardOpts::default();
    let opts = F::MultiHeadAttentionForwardOpts {
        in_proj_weight: options.tensor("in_proj_weight"),
        in_proj_bias: options.tensor("in_proj_bias"),
        bias_k: options.tensor("bias_k"),
        bias_v: options.tensor("bias_v"),
        add_zero_attn: options.flag("add_zero_attn", default.add_zero_attn),
        dropout_p: options.number("dropout_p", default.dropout_p),
        out_proj_bias: options.tensor("out_proj_bias"),
        training: options.flag("training", default.training),
        need_weights: options.flag("need_weights", default.need_weights),
        use_separate_proj_weight: options
            .flag("use_separate_proj_weight", default.use_separate_proj_weight),
        q_proj_weight: options.tensor("q_proj_weight"),
        k_proj_weight: options.tensor("k_proj_weight"),
        v_proj_weight: options.tensor("v_proj_weight"),
        static_k: options.tensor("static_k"),
        static_v: options.tensor("static_v"),
        ..default
    };
    let size = |name| options.integer(name).unwrap();
    let (output, weights) = F::try_multi_head_attention_forward_opts(
        &inputs[0],
        &inputs[1],
        &inputs[2],
        size("embed_dim_to_check"),
        size("num_heads"),
        options.tensor("out_proj_weight").unwrap(),
        opts,
    )?;
    Ok(std::iter::once(output).chain(weights).collect())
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
    let is_frozen = args["options"]["frozen"] == true;
    let mut tensors = BTreeMap::new();
    for (name, data) in &case.inputs {
        let leaf = tensor(data).try_to(device)?;
        if input_names.contains(&name.as_str()) && leaf.is_floating_point() && !is_frozen {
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

    manual_seed(args["seed"].as_u64().unwrap());
    let (mut parameters, mut first) = (Vec::new(), Vec::new());
    let mut outputs = if case.op == "module" {
        let module = module(text(args, "name"), &options)?;
        module.train(args["training"].as_bool().unwrap());
        let is_real = given[0].is_floating_point();
        let dtype = if is_real { given[0].dtype() } else { ScalarType::Float };
        module.try_apply_to_tensors(&mut |tensor| tensor.try_to((device, dtype)))?;
        if let Some(repr) = args.get("repr") {
            assert_eq!(module.repr(), repr.as_str().unwrap(), "{}", case.name);
        }
        parameters = module.named_parameters();
        if args["error"].is_null() {
            first = begin_with_reference(case, &parameters)?;
        }
        let opts = Options { json: &args["call"], tensors: &tensors };
        module.call_opts(&given, &opts)?
    } else if text(args, "name") == "multi_head_attention_forward" {
        multi_head_attention(&options, &given)?
    } else {
        vec![functional(text(args, "name"), &options, &given)?]
    };
    let output = outputs.remove(0);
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
    assert_eq!(args["more"], outputs.len(), "{}", case.name);
    results.extend(outputs.into_iter().map(|output| ("second result".to_owned(), output)));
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
    results.extend(first);
    Ok(results)
}

/// Gives the parameters the values that they have in PyTorch before the call, and returns their own.
///
/// On other systems than macOS, the compiler of PyTorch rounds some first weights differently. That is
/// within the tolerance for `float32`, but not what follows from it in a module with `float64`.
fn begin_with_reference(
    case: &Case,
    parameters: &[(String, torch2rust_nn::Parameter)],
) -> Result<Vec<(String, Tensor)>> {
    let names = texts(&case.args["parameters"]);
    let expected = &case.outputs[case.outputs.len() - names.len()..];
    let _guard = no_grad();
    let mut own = Vec::new();
    for (name, expected) in names.iter().zip(expected) {
        let (_, parameter) = parameters.iter().find(|(other, _)| other == name).unwrap();
        own.push((format!("first {name}"), parameter.detach().clone()));
        parameter.try_copy_(&tensor(expected))?;
    }
    Ok(own)
}

/// Whether an error has the text of PyTorch, and not only its kind. A wrong index has another one with
/// `max_norm`, because the original finds it while it shortens the rows.
fn has_text_of_pytorch(args: &Value) -> bool {
    const NAMES: &[&str] = &[
        "Embedding",
        "Embedding.from_pretrained",
        "embedding",
        "LayerNorm",
        "layer_norm",
        "GroupNorm",
        "group_norm",
        "MultiheadAttention",
        "multi_head_attention_forward",
        "TransformerEncoderLayer",
        "TransformerEncoder",
    ];
    NAMES.contains(&text(args, "name")) && args["options"].get("max_norm").is_none()
}

/// Whether the module or function leaves out random elements.
fn has_dropout(args: &Value) -> bool {
    let default = match text(args, "name") {
        "Dropout" | "dropout" => return true,
        "MultiheadAttention" => MultiheadAttentionOpts::default().dropout,
        "TransformerEncoder" | "TransformerEncoderLayer" => {
            TransformerEncoderLayerOpts::default().dropout
        }
        "multi_head_attention_forward" => {
            return args["options"]["dropout_p"] != 0.0 && args["options"]["training"] != false;
        }
        _ => return false,
    };
    args["options"].get("dropout").map_or(default, |p| p.as_f64().unwrap()) > 0.0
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
            // The numbers of a generator depend on the device.
            let is_random = args["training"] == true && has_dropout(args);
            let is_for_other = match args.get("only_on").and_then(Value::as_str) {
                Some(kind) => (kind == "cpu") == on_gpu,
                None => false,
            };
            let is_unknown = on_gpu && (has_double || (is_random && args["error"].is_null()));
            if is_for_other || is_unknown {
                skipped += 1;
                continue;
            }
            compared += 1;
            if let Some(error) = args["error"].as_str() {
                let result = run(case, device).and_then(|results| {
                    // The GPU reports an index that is out of range when somebody waits for it.
                    torch2rust_aten::synchronize(device).map(|()| results)
                });
                if device.is_cpu() && has_text_of_pytorch(args) {
                    let actual = result.as_ref().err().map(|error| error.message());
                    assert_eq!(actual, args["message"].as_str(), "{}", case.name);
                }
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
    let suite = Suite::load("nn_modules");
    let mut compared = BTreeMap::new();
    for case in &suite.cases {
        let name = text(&case.args, "name");
        let names = [
            "Linear",
            "Embedding",
            "MultiheadAttention",
            "TransformerEncoderLayer",
            "TransformerEncoder",
        ];
        let is_new = names.contains(&name)
            && case.args["error"].is_null()
            && case.args.get("only_on").is_none();
        if !is_new || case.outputs[0].dtype != "float32" {
            continue;
        }
        let results = run(case, support::CPU).unwrap();
        for ((what, actual), expected) in results.iter().zip(&case.outputs) {
            if !what.starts_with("first ") {
                continue;
            }
            let bytes = torch2rust_parity::tensors::data(actual).bytes;
            assert!(bytes == expected.bytes, "{what} of {}", case.name);
            *compared.entry(name).or_insert(0) += 1;
        }
    }
    println!("{compared:?}");
    assert!(compared.len() == 5 && compared.values().all(|count| *count > 10));
}
