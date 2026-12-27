// SPDX-License-Identifier: BSD-3-Clause

//! Every module with its options, made through the functions for C, next to PyTorch. See
//! `tests/parity/suites/nn_modules.py`.
//!
//! What a module computes, and its gradients, are tested in `torch2rust-nn`. Here it matters that each setting
//! arrives where it belongs, which shows in how Python prints the module and in its output.

mod support;

use serde_json::Value;
use std::collections::BTreeMap;
use std::ffi::{CString, c_char};
use std::ptr::{null, null_mut};
use support::check;
use torch2rust::nn::{Module, Reduction};
use torch2rust::{Result, ScalarType, Tensor, no_grad};
use torch2rust_c::give::Give;
use torch2rust_c::layers::*;
use torch2rust_c::losses::*;
use torch2rust_c::module::*;
use torch2rust_c::tensor::{t2r_tensor, t2r_tensor_free};
use torch2rust_c::types::t2r_bool;
use torch2rust_parity::tensors::{assert_close, assert_error, tensor};
use torch2rust_parity::{Case, Suite, Tolerance};

/// The arguments of a case in Python, as C passes them. What a pointer points to stays until the test ends.
struct Options<'a> {
    json: &'a Value,
    tensors: &'a BTreeMap<String, Tensor>,
}

fn kept<T>(value: T) -> *const T {
    Box::leak(Box::new(value))
}

fn number(value: &Value) -> f64 {
    if value == "inf" { f64::INFINITY } else { value.as_f64().unwrap() }
}

impl Options<'_> {
    fn get(&self, name: &str) -> Option<&Value> {
        self.json.get(name)
    }

    fn integer(&self, name: &str) -> i64 {
        self.json[name].as_i64().unwrap_or_else(|| panic!("no {name} in {}", self.json))
    }

    /// Changes a setting if the case has it.
    fn set_integer(&self, name: &str, setting: &mut i64) {
        *setting = self.get(name).map_or(*setting, |value| value.as_i64().unwrap());
    }

    fn set_number(&self, name: &str, setting: &mut f64) {
        *setting = self.get(name).map_or(*setting, number);
    }

    fn set_flag(&self, name: &str, setting: &mut t2r_bool) {
        *setting = self.get(name).map_or(*setting, |value| value.as_bool().unwrap().into());
    }

    fn set_pair(&self, name: &str, setting: &mut [i64; 2]) {
        *setting = self.get(name).map_or(*setting, pair);
    }

    fn flag(&self, name: &str, default: bool) -> t2r_bool {
        self.get(name).map_or(default, |value| value.as_bool().unwrap()).into()
    }

    /// NULL for None and for what is missing.
    fn optional_integer(&self, name: &str) -> *const i64 {
        self.get(name).and_then(Value::as_i64).map_or(null(), kept)
    }

    fn optional_number(&self, name: &str) -> *const f64 {
        self.get(name).filter(|value| !value.is_null()).map_or(null(), |value| kept(number(value)))
    }

    fn optional_pair(&self, name: &str) -> *const i64 {
        self.get(name).map_or(null(), |value| kept(pair(value)).cast())
    }

    fn text(&self, name: &str, default: &str) -> *const c_char {
        let text = self.get(name).map_or(default, |value| value.as_str().unwrap());
        CString::new(text).unwrap().into_raw()
    }

    /// An input, which the suite names with a dollar sign.
    fn tensor(&self, name: &str) -> *mut t2r_tensor {
        let name = self.get(name).and_then(Value::as_str);
        name.map_or(null_mut(), |name| handle(&self.tensors[&name[1..]]))
    }

    fn reduction(&self) -> i64 {
        (match self.get("reduction").map_or("mean", |value| value.as_str().unwrap()) {
            "none" => Reduction::None,
            "sum" => Reduction::Sum,
            _ => Reduction::Mean,
        })
        .into()
    }

    fn sides<const N: usize>(&self) -> [i64; N] {
        let padding = self.get("padding").unwrap();
        std::array::from_fn(|i| padding.as_i64().unwrap_or_else(|| padding[i].as_i64().unwrap()))
    }

    fn padding(&self) -> ([i64; 2], t2r_bool) {
        match self.get("padding") {
            Some(Value::String(name)) => ([0; 2], (name == "same").into()),
            Some(padding) => (pair(padding), 0),
            None => ([0; 2], 0),
        }
    }

    fn padding_mode(&self) -> i32 {
        match self.get("padding_mode").map_or("zeros", |value| value.as_str().unwrap()) {
            "zeros" => T2R_PADDING_ZEROS,
            "reflect" => T2R_PADDING_REFLECT,
            "replicate" => T2R_PADDING_REPLICATE,
            _ => T2R_PADDING_CIRCULAR,
        }
    }
}

/// One number stands for both, and -1 for None.
fn pair(value: &Value) -> [i64; 2] {
    match value {
        Value::Array(items) => {
            [0, 1].map(|i| items.get(i).unwrap_or(&items[0]).as_i64().unwrap_or(-1))
        }
        one => [one.as_i64().unwrap(); 2],
    }
}

/// A new handle, which stays until the test ends.
fn handle(tensor: &Tensor) -> *mut t2r_tensor {
    tensor.shallow_clone().give().unwrap()
}

/// Makes the options with their defaults and changes them.
macro_rules! options {
    ($init:ident, |$options:ident| $change:block) => {{
        let mut place = std::mem::MaybeUninit::uninit();
        check($init(place.as_mut_ptr())).unwrap();
        let mut $options = place.assume_init();
        $change
        $options
    }};
}

/// Makes the module of a case with the function for it.
///
/// # Safety
///
/// None of the pointers here is wrong.
unsafe fn new_module(name: &str, o: &Options, to: *mut *mut t2r_module) -> i32 {
    let inplace = o.flag("inplace", false);
    // SAFETY: every pointer comes from a value that stays.
    unsafe {
        match name {
            "Identity" => t2r_identity_new(to),
            "ReLU" => t2r_relu_new(inplace, to),
            "SiLU" => t2r_silu_new(inplace, to),
            "LeakyReLU" => {
                let mut slope = 0.01;
                o.set_number("negative_slope", &mut slope);
                t2r_leaky_relu_new(slope, inplace, to)
            }
            "GELU" => t2r_gelu_new(o.text("approximate", "none"), to),
            "Sigmoid" => t2r_sigmoid_new(to),
            "Tanh" => t2r_tanh_new(to),
            "Softmax" => t2r_softmax_new(o.optional_integer("dim"), to),
            "LogSoftmax" => t2r_log_softmax_new(o.optional_integer("dim"), to),
            "Linear" => {
                let (inputs, outputs) = (o.integer("in_features"), o.integer("out_features"));
                t2r_linear_new(inputs, outputs, o.flag("bias", true), null(), null(), to)
            }
            "ConstantPad1d" => {
                t2r_constant_pad1d_new(&o.sides(), number(o.get("value").unwrap()), to)
            }
            "ReflectionPad1d" => t2r_reflection_pad1d_new(&o.sides(), to),
            "ReplicationPad1d" => t2r_replication_pad1d_new(&o.sides(), to),
            "CircularPad1d" => t2r_circular_pad1d_new(&o.sides(), to),
            "ZeroPad1d" => t2r_zero_pad1d_new(&o.sides(), to),
            "ConstantPad2d" => {
                t2r_constant_pad2d_new(&o.sides(), number(o.get("value").unwrap()), to)
            }
            "ReflectionPad2d" => t2r_reflection_pad2d_new(&o.sides(), to),
            "ReplicationPad2d" => t2r_replication_pad2d_new(&o.sides(), to),
            "CircularPad2d" => t2r_circular_pad2d_new(&o.sides(), to),
            "ZeroPad2d" => t2r_zero_pad2d_new(&o.sides(), to),
            "ConstantPad3d" => {
                t2r_constant_pad3d_new(&o.sides(), number(o.get("value").unwrap()), to)
            }
            "ReflectionPad3d" => t2r_reflection_pad3d_new(&o.sides(), to),
            "ReplicationPad3d" => t2r_replication_pad3d_new(&o.sides(), to),
            "CircularPad3d" => t2r_circular_pad3d_new(&o.sides(), to),
            "ZeroPad3d" => t2r_zero_pad3d_new(&o.sides(), to),
            "Flatten" => {
                let (mut start, mut end) = (1, -1);
                o.set_integer("start_dim", &mut start);
                o.set_integer("end_dim", &mut end);
                t2r_flatten_new(start, end, to)
            }
            "Dropout" => {
                let mut p = 0.5;
                o.set_number("p", &mut p);
                t2r_dropout_new(p, inplace, to)
            }
            "Conv1d" => {
                let options = options!(t2r_conv1d_options_init, |options| {
                    let one = |name: &str, setting: &mut i64| {
                        *setting = o.get(name).map_or(*setting, |value| pair(value)[0]);
                    };
                    one("stride", &mut options.stride);
                    one("dilation", &mut options.dilation);
                    o.set_integer("groups", &mut options.groups);
                    o.set_flag("bias", &mut options.bias);
                    ([options.padding, _], options.same_padding) = o.padding();
                    options.padding_mode = o.padding_mode();
                });
                let size = pair(&o.json["kernel_size"])[0];
                t2r_conv1d_new(
                    o.integer("in_channels"),
                    o.integer("out_channels"),
                    size,
                    &options,
                    to,
                )
            }
            "Conv2d" => {
                let options = options!(t2r_conv2d_options_init, |options| {
                    o.set_pair("stride", &mut options.stride);
                    o.set_pair("dilation", &mut options.dilation);
                    o.set_integer("groups", &mut options.groups);
                    o.set_flag("bias", &mut options.bias);
                    (options.padding, options.same_padding) = o.padding();
                    options.padding_mode = o.padding_mode();
                });
                let size = pair(&o.json["kernel_size"]);
                t2r_conv2d_new(
                    o.integer("in_channels"),
                    o.integer("out_channels"),
                    &size,
                    &options,
                    to,
                )
            }
            "MaxPool2d" => {
                let options = options!(t2r_max_pool2d_options_init, |options| {
                    options.stride = o.optional_pair("stride");
                    o.set_pair("padding", &mut options.padding);
                    o.set_pair("dilation", &mut options.dilation);
                    o.set_flag("ceil_mode", &mut options.ceil_mode);
                });
                t2r_max_pool2d_new(&pair(&o.json["kernel_size"]), &options, to)
            }
            "AvgPool2d" => {
                let options = options!(t2r_avg_pool2d_options_init, |options| {
                    options.stride = o.optional_pair("stride");
                    o.set_pair("padding", &mut options.padding);
                    o.set_flag("ceil_mode", &mut options.ceil_mode);
                    o.set_flag("count_include_pad", &mut options.count_include_pad);
                    options.divisor_override = o.optional_integer("divisor_override");
                });
                t2r_avg_pool2d_new(&pair(&o.json["kernel_size"]), &options, to)
            }
            "AdaptiveAvgPool2d" => t2r_adaptive_avg_pool2d_new(&pair(&o.json["output_size"]), to),
            "BatchNorm1d" | "BatchNorm2d" => {
                let options = options!(t2r_batch_norm_options_init, |options| {
                    o.set_number("eps", &mut options.eps);
                    if o.get("momentum").is_some() {
                        options.momentum = o.optional_number("momentum");
                    }
                    o.set_flag("affine", &mut options.affine);
                    o.set_flag("track_running_stats", &mut options.track_running_stats);
                    o.set_flag("bias", &mut options.bias);
                });
                let new =
                    if name == "BatchNorm1d" { t2r_batch_norm1d_new } else { t2r_batch_norm2d_new };
                new(o.integer("num_features"), &options, to)
            }
            "LayerNorm" => {
                let options = options!(t2r_layer_norm_options_init, |options| {
                    o.set_number("eps", &mut options.eps);
                    o.set_flag("elementwise_affine", &mut options.elementwise_affine);
                    o.set_flag("bias", &mut options.bias);
                });
                let shape = &o.json["normalized_shape"];
                let shape: Vec<i64> = match shape.as_array() {
                    Some(sizes) => sizes.iter().map(|size| size.as_i64().unwrap()).collect(),
                    None => vec![shape.as_i64().unwrap()],
                };
                t2r_layer_norm_new(shape.as_ptr(), shape.len(), &options, to)
            }
            "GroupNorm" => {
                let options = options!(t2r_group_norm_options_init, |options| {
                    o.set_number("eps", &mut options.eps);
                    o.set_flag("affine", &mut options.affine);
                    o.set_flag("bias", &mut options.bias);
                });
                t2r_group_norm_new(o.integer("num_groups"), o.integer("num_channels"), &options, to)
            }
            "Embedding" => {
                let options = options!(t2r_embedding_options_init, |options| {
                    options.padding_idx = o.optional_integer("padding_idx");
                    options.max_norm = o.optional_number("max_norm");
                    o.set_number("norm_type", &mut options.norm_type);
                    o.set_flag("scale_grad_by_freq", &mut options.scale_grad_by_freq);
                    o.set_flag("sparse", &mut options.sparse);
                });
                let (count, dim) = (o.integer("num_embeddings"), o.integer("embedding_dim"));
                t2r_embedding_new(count, dim, &options, to)
            }
            "MultiheadAttention" => {
                let options = options!(t2r_multihead_attention_options_init, |options| {
                    o.set_number("dropout", &mut options.dropout);
                    o.set_flag("bias", &mut options.bias);
                    o.set_flag("add_bias_kv", &mut options.add_bias_kv);
                    o.set_flag("add_zero_attn", &mut options.add_zero_attn);
                    o.set_flag("batch_first", &mut options.batch_first);
                    options.kdim = o.optional_integer("kdim");
                    options.vdim = o.optional_integer("vdim");
                });
                t2r_multihead_attention_new(
                    o.integer("embed_dim"),
                    o.integer("num_heads"),
                    &options,
                    to,
                )
            }
            "TransformerEncoderLayer" => new_encoder_layer(o, to),
            "TransformerEncoder" => {
                let (mut layer, mut norm) = (null_mut(), null_mut());
                let status = new_encoder_layer(o, &mut layer);
                if status != 0 {
                    return status;
                }
                if let Some(size) = o.get("norm") {
                    let size = size.as_i64().unwrap();
                    check(t2r_layer_norm_new(&size, 1, null(), &mut norm)).unwrap();
                }
                let nested = o.flag("enable_nested_tensor", true);
                let status = t2r_transformer_encoder_new(
                    layer,
                    o.integer("num_layers"),
                    norm,
                    nested,
                    1,
                    to,
                );
                t2r_module_free(layer);
                t2r_module_free(norm);
                if status == 0 {
                    check(t2r_module_requires_grad_(*to, 1 - o.flag("frozen", false))).unwrap();
                }
                status
            }
            "L1Loss" => t2r_l1_loss_new(o.reduction(), to),
            "MSELoss" => t2r_mse_loss_new(o.reduction(), to),
            "NLLLoss" | "CrossEntropyLoss" => {
                let (mut ignored, mut smoothing) = (-100, 0.0);
                o.set_integer("ignore_index", &mut ignored);
                o.set_number("label_smoothing", &mut smoothing);
                let (weight, reduction) = (o.tensor("weight"), o.reduction());
                if name == "NLLLoss" {
                    t2r_nll_loss_new(weight, ignored, reduction, to)
                } else {
                    t2r_cross_entropy_loss_new(weight, ignored, reduction, smoothing, to)
                }
            }
            "BCEWithLogitsLoss" => {
                let (weight, pos_weight) = (o.tensor("weight"), o.tensor("pos_weight"));
                t2r_bce_with_logits_loss_new(weight, pos_weight, o.reduction(), to)
            }
            other => panic!("no module {other}"),
        }
    }
}

/// # Safety
///
/// As [`new_module`].
unsafe fn new_encoder_layer(o: &Options, to: *mut *mut t2r_module) -> i32 {
    // SAFETY: as there.
    unsafe {
        let mut other = null_mut();
        let options = options!(t2r_transformer_encoder_layer_options_init, |options| {
            o.set_integer("dim_feedforward", &mut options.dim_feedforward);
            o.set_number("dropout", &mut options.dropout);
            match o.get("activation").and_then(Value::as_str) {
                Some("$module GELU") => check(t2r_gelu_new(c"none".as_ptr(), &mut other)).unwrap(),
                Some("$module Tanh") => check(t2r_tanh_new(&mut other)).unwrap(),
                Some(_) => options.activation = o.text("activation", ""),
                None => {}
            }
            options.activation_module = other;
            o.set_number("layer_norm_eps", &mut options.layer_norm_eps);
            o.set_flag("batch_first", &mut options.batch_first);
            o.set_flag("norm_first", &mut options.norm_first);
            o.set_flag("bias", &mut options.bias);
        });
        let status = t2r_transformer_encoder_layer_new(
            o.integer("d_model"),
            o.integer("nhead"),
            &options,
            to,
        );
        // The layer has it now.
        t2r_module_free(other);
        status
    }
}

/// Calls the module with the function for its inputs, and returns its outputs.
///
/// # Safety
///
/// As [`new_module`].
unsafe fn forward(
    name: &str,
    module: *mut t2r_module,
    inputs: &[*mut t2r_tensor],
    o: &Options,
) -> Result<Vec<Tensor>> {
    let mut outputs = [null_mut(); 2];
    let [first, second] = &mut outputs;
    let mask = |name: &str| o.tensor(name);
    // SAFETY: as there.
    unsafe {
        check(match name {
            "MultiheadAttention" => t2r_multihead_attention_forward(
                module,
                inputs[0],
                inputs[1],
                inputs[2],
                mask("key_padding_mask"),
                o.flag("need_weights", true),
                mask("attn_mask"),
                o.flag("average_attn_weights", true),
                o.flag("is_causal", false),
                first,
                second,
            ),
            "TransformerEncoderLayer" => t2r_transformer_encoder_layer_forward(
                module,
                inputs[0],
                mask("src_mask"),
                mask("src_key_padding_mask"),
                o.flag("is_causal", false),
                first,
            ),
            "TransformerEncoder" => {
                let is_causal = o.get("is_causal").map(|value| value.as_bool().unwrap().into());
                let is_causal = is_causal.map_or(null(), kept);
                let padding = mask("src_key_padding_mask");
                t2r_transformer_encoder_forward(
                    module,
                    inputs[0],
                    mask("mask"),
                    padding,
                    is_causal,
                    first,
                )
            }
            _ if inputs.len() == 2 => t2r_loss_forward(module, inputs[0], inputs[1], first),
            _ => t2r_module_forward(module, inputs[0], first),
        })?;
        let outputs = outputs.into_iter().filter(|output| !output.is_null()).map(|output| {
            let tensor = (*output).get().shallow_clone();
            t2r_tensor_free(output);
            tensor
        });
        Ok(outputs.collect())
    }
}

/// C passes two numbers where Python can print one, and has no word for a padding of 0.
fn normalized(repr: &str) -> String {
    let mut repr = repr.replace(", padding=valid", "");
    for number in 0..10 {
        repr = repr.replace(&format!("({number}, {number})"), &number.to_string());
    }
    repr
}

/// Makes and calls the module of a case, and compares it.
fn run(case: &Case) -> Result<()> {
    let args = &case.args;
    let name = args["name"].as_str().unwrap();
    let tensors: BTreeMap<String, Tensor> =
        case.inputs.iter().map(|(name, data)| (name.clone(), tensor(data))).collect();
    let names = |key: &str| {
        let names = args[key].as_array().cloned().unwrap_or_default();
        names.iter().map(|name| name.as_str().unwrap().to_owned()).collect::<Vec<_>>()
    };
    let inputs = names("inputs");
    let input = &tensors[&inputs[0]];
    let options = Options { json: &args["options"], tensors: &tensors };
    let mut module = null_mut();
    // SAFETY: the pointers are those of values that stay.
    unsafe {
        let seed = args["seed"].as_u64().unwrap();
        check(torch2rust_c::random::t2r_manual_seed(seed)).unwrap();
        check(new_module(name, &options, &mut module))?;
        check(t2r_module_train(module, args["training"].as_bool().unwrap().into())).unwrap();
        if input.is_floating_point() {
            let dtype = input.dtype() as i32;
            check(t2r_module_to(module, null(), &dtype, 0, null())).unwrap();
        }
        let content = (*module).as_arc();
        if let Some(repr) = args.get("repr") {
            let repr = normalized(repr.as_str().unwrap());
            assert_eq!(normalized(&content.repr()), repr, "{}", case.name);
        }
        if args["error"].is_null() {
            // On other systems, the first weights of PyTorch differ in the last bits.
            let parameters: BTreeMap<_, _> = content.named_parameters().into_iter().collect();
            let expected = names("parameters");
            assert_eq!(parameters.len(), expected.len(), "{}", case.name);
            let _guard = no_grad();
            let first = &case.outputs[case.outputs.len() - expected.len()..];
            for (parameter, expected) in expected.iter().zip(first) {
                let what = format!("{parameter} of {}", case.name);
                let parameter = &parameters[parameter];
                assert_close(&what, parameter, expected, Tolerance::cpu("float32"));
                parameter.copy_(&tensor(expected));
            }
        }
        let inputs: Vec<_> = inputs.iter().map(|name| handle(&tensors[name])).collect();
        let call = Options { json: &args["call"], tensors: &tensors };
        let is_frozen = args["options"]["frozen"] == true;
        // Without gradients, the encoder takes another way.
        for input in &inputs {
            let tensor = (**input).get();
            if tensor.is_floating_point() && !is_frozen && args["options"]["inplace"] != true {
                tensor.requires_grad_();
            }
        }
        let outputs = forward(name, module, &inputs, &call);
        t2r_module_free(module);
        for (i, output) in outputs?.iter().enumerate() {
            let expected = &case.outputs[i];
            let what = format!("output {i} of {}", case.name);
            assert_close(&what, output, expected, Tolerance::cpu(&expected.dtype));
        }
        inputs.into_iter().for_each(|input| t2r_tensor_free(input));
    }
    Ok(())
}

#[test]
fn modules_have_the_settings_of_pytorch() {
    let suite = Suite::load("nn_modules");
    // Only these constructors in the shared Rust and Python suite are absent from the C API.
    const WITHOUT_C_MODULE: &[&str] = &[
        "Embedding.from_pretrained",
        "RReLU",
        "Dropout1d",
        "Dropout2d",
        "Dropout3d",
        "AlphaDropout",
        "FeatureAlphaDropout",
        "MaxPool1d",
        "MaxPool3d",
        "AvgPool1d",
        "AvgPool3d",
        "AdaptiveMaxPool1d",
        "AdaptiveMaxPool2d",
        "AdaptiveMaxPool3d",
        "AdaptiveAvgPool1d",
        "AdaptiveAvgPool3d",
        "LPPool1d",
        "LPPool2d",
        "LPPool3d",
        "BatchNorm3d",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
        "RMSNorm",
        "LocalResponseNorm",
        "Fold",
        "Unfold",
        "Upsample",
        "UpsamplingNearest2d",
        "UpsamplingBilinear2d",
    ];
    let mut compared: BTreeMap<&str, usize> = BTreeMap::new();
    let mut mps_variants = Vec::new();
    for case in suite.cases.iter().filter(|case| case.op == "module") {
        let name = case.args["name"].as_str().unwrap();
        if WITHOUT_C_MODULE.contains(&name) {
            println!("skipped {}: no C module constructor for {name}", case.name);
            continue;
        }
        if case.args["only_on"] == "mps" {
            mps_variants.push(name);
            println!("skipped {}: MPS reference for {name} in CPU test", case.name);
            continue;
        }
        match case.args["error"].as_str() {
            Some(error) => assert_error(&case.name, run(case), error),
            None => run(case).unwrap_or_else(|error| panic!("{}: {error}", case.name)),
        }
        *compared.entry(name).or_default() += 1;
    }
    for name in mps_variants {
        assert!(compared.contains_key(name), "no CPU comparison for {name}");
    }
    println!("{compared:?}");
    assert_eq!(compared.len(), 45, "{compared:?}");
}

/// The options that the suite leaves out.
#[test]
fn layers_go_where_they_are_wanted() {
    let device = torch2rust_c::types::t2r_device { r#type: 14, index: -1 };
    let dtype = ScalarType::Double as i32;
    // SAFETY: the pointers are those of values that stay.
    unsafe {
        let mut modules = [null_mut(); 8];
        let [linear, conv1d, conv2d, batch, layer, group, embedding, encoder] = &mut modules;
        check(t2r_linear_new(2, 3, 1, &device, &dtype, linear)).unwrap();
        macro_rules! with {
            ($init:ident) => {
                options!($init, |options| {
                    options.device = &device;
                    options.dtype = &dtype;
                })
            };
        }
        check(t2r_conv1d_new(1, 2, 3, &with!(t2r_conv1d_options_init), conv1d)).unwrap();
        check(t2r_conv2d_new(1, 2, &[3, 4], &with!(t2r_conv2d_options_init), conv2d)).unwrap();
        check(t2r_batch_norm1d_new(3, &with!(t2r_batch_norm_options_init), batch)).unwrap();
        check(t2r_layer_norm_new(&3, 1, &with!(t2r_layer_norm_options_init), layer)).unwrap();
        check(t2r_group_norm_new(1, 3, &with!(t2r_group_norm_options_init), group)).unwrap();
        check(t2r_embedding_new(4, 3, &with!(t2r_embedding_options_init), embedding)).unwrap();
        let options = with!(t2r_transformer_encoder_layer_options_init);
        check(t2r_transformer_encoder_layer_new(4, 2, &options, encoder)).unwrap();
        for module in modules {
            let content = (*module).as_arc();
            for (name, parameter) in content.named_parameters() {
                let what = format!("{name} of {}", content.module_name());
                assert!(parameter.is_meta() && parameter.dtype() == ScalarType::Double, "{what}");
            }
            t2r_module_free(module);
        }
    }
}
