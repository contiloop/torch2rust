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
use torch2rust_nn::modules::padding::*;
use torch2rust_nn::{
    AdaptiveAvgPool1d, AdaptiveAvgPool3d, AdaptiveMaxPool1d, AdaptiveMaxPool2d, AdaptiveMaxPool3d,
    AvgPool1d, AvgPool3d, LPPool1d, LPPool2d, LPPool3d, MaxPool1d, MaxPool3d,
};
use torch2rust_nn::{
    AdaptiveAvgPool2d, AlphaDropout, AvgPool2d, AvgPool2dOpts, BCEWithLogitsLoss,
    BCEWithLogitsLossOpts, BatchNorm1d, BatchNorm2d, BatchNorm3d, BatchNormOpts, Conv1d,
    Conv1dOpts, Conv2d, Conv2dOpts, CrossEntropyLoss, CrossEntropyLossOpts, Dropout, Dropout1d,
    Dropout2d, Dropout3d, DropoutOpts, Embedding, EmbeddingFromPretrainedOpts, EmbeddingOpts,
    FeatureAlphaDropout, Flatten, FlattenOpts, Fold, FoldOpts, Forward, GELU, GELUOpts, GroupNorm,
    GroupNormOpts, Identity, InstanceNorm1d, InstanceNorm2d, InstanceNorm3d, InstanceNormOpts,
    L1Loss, L1LossOpts, LayerNorm, LayerNormOpts, LeakyReLU, LeakyReLUOpts, Linear, LinearOpts,
    LocalResponseNorm, LogSoftmax, MSELoss, MSELossOpts, MaxPool2d, MaxPool2dOpts, Module,
    MultiheadAttention, MultiheadAttentionForwardOpts, MultiheadAttentionOpts, NLLLoss,
    NLLLossOpts, OutputSize, Padding, PaddingMode, RMSNorm, RMSNormOpts, RReLU, RReLUOpts, ReLU,
    ReLUOpts, SiLU, SiLUOpts, Sigmoid, Size, Softmax, Tanh, TransformerActivation,
    TransformerEncoder, TransformerEncoderForwardOpts, TransformerEncoderLayer,
    TransformerEncoderLayerForwardOpts, TransformerEncoderLayerOpts, TransformerEncoderOpts,
    Unfold, layer,
};
use torch2rust_nn::{Upsample, UpsampleOpts, UpsamplingBilinear2d, UpsamplingNearest2d};
use torch2rust_parity::tensors::{assert_close, assert_error, tensor};
use torch2rust_parity::{Case, Suite};

/// The options of a case.
struct Options<'a> {
    json: &'a Value,
    tensors: &'a BTreeMap<String, Tensor>,
}

impl Options<'_> {
    fn interpolation(&self) -> UpsampleOpts {
        UpsampleOpts {
            size: self
                .json
                .get("size")
                .map(|_| F::InterpolateSize::Multiple(self.integers("size"))),
            scale_factor: self.maybe_number("scale_factor").map(Into::into),
            mode: F::InterpolateMode::parse(self.text("mode", "nearest")).unwrap(),
            align_corners: self.json["align_corners"].as_bool(),
            recompute_scale_factor: self.json["recompute_scale_factor"].as_bool(),
        }
    }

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

    /// An integer or a list of them.
    fn size<const N: usize>(&self, name: &str) -> Option<Size<N>> {
        let value = self.json.get(name)?;
        let list = value.as_array().map(|list| list.iter().map(|size| size.as_i64().unwrap()));
        Some(match list {
            Some(list) => Size::Each(list.collect::<Vec<_>>().try_into().unwrap()),
            None => Size::All(value.as_i64().unwrap()),
        })
    }

    fn padding<const N: usize>(&self) -> Padding<N> {
        match self.json.get("padding").and_then(Value::as_str) {
            Some("same") => Padding::Same,
            Some(_) => Padding::Valid,
            None => Padding::Each(self.size("padding").unwrap_or(Size::All(0)).each()),
        }
    }

    fn padding_mode(&self) -> PaddingMode {
        match self.text("padding_mode", "zeros") {
            "zeros" => PaddingMode::Zeros,
            "reflect" => PaddingMode::Reflect,
            "replicate" => PaddingMode::Replicate,
            _ => PaddingMode::Circular,
        }
    }

    fn output_size(&self) -> OutputSize {
        match &self.json["output_size"] {
            Value::Array(sizes) => OutputSize::Each([sizes[0].as_i64(), sizes[1].as_i64()]),
            size => size.as_i64().unwrap().into(),
        }
    }

    fn batch_norm(&self) -> BatchNormOpts {
        let default = BatchNormOpts::default();
        let momentum = self.json.get("momentum").map_or(default.momentum, Value::as_f64);
        BatchNormOpts {
            eps: self.number("eps", default.eps),
            momentum,
            affine: self.flag("affine", true),
            track_running_stats: self.flag("track_running_stats", true),
            bias: self.flag("bias", true),
            ..default
        }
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
    ConstantPad1d ReflectionPad1d ReplicationPad1d CircularPad1d ZeroPad1d ConstantPad2d ReflectionPad2d ReplicationPad2d CircularPad2d ZeroPad2d ConstantPad3d ReflectionPad3d ReplicationPad3d CircularPad3d ZeroPad3d
    Identity ReLU SiLU LeakyReLU RReLU GELU Sigmoid Tanh Softmax LogSoftmax Linear Flatten Fold Unfold Dropout Dropout1d Dropout2d Dropout3d AlphaDropout FeatureAlphaDropout
    LPPool1d LPPool2d LPPool3d
    AvgPool1d AvgPool3d MaxPool1d MaxPool3d AdaptiveAvgPool1d AdaptiveAvgPool3d AdaptiveMaxPool1d AdaptiveMaxPool2d AdaptiveMaxPool3d
    Embedding LayerNorm GroupNorm Conv1d Conv2d MaxPool2d AvgPool2d AdaptiveAvgPool2d BatchNorm1d
    InstanceNorm1d InstanceNorm2d InstanceNorm3d RMSNorm LocalResponseNorm
    BatchNorm2d BatchNorm3d Upsample UpsamplingBilinear2d UpsamplingNearest2d;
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
        "RReLU" => {
            let default = RReLUOpts::default();
            let lower = options.number("lower", default.lower);
            let upper = options.number("upper", default.upper);
            Box::new(RReLU::new_opts(RReLUOpts { lower, upper, inplace }))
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
        "Conv1d" => {
            let opts = Conv1dOpts {
                stride: options.size("stride").unwrap_or(Size::All(1)),
                padding: options.padding(),
                dilation: options.size("dilation").unwrap_or(Size::All(1)),
                groups: options.integer("groups").unwrap_or(1),
                bias: options.flag("bias", true),
                padding_mode: options.padding_mode(),
                ..Default::default()
            };
            let size = options.size("kernel_size").unwrap();
            let channels = |name| options.integer(name).unwrap();
            let (inputs, outputs) = (channels("in_channels"), channels("out_channels"));
            Box::new(Conv1d::try_new_opts(inputs, outputs, size, opts)?)
        }
        "Conv2d" => {
            let opts = Conv2dOpts {
                stride: options.size("stride").unwrap_or(Size::All(1)),
                padding: options.padding(),
                dilation: options.size("dilation").unwrap_or(Size::All(1)),
                groups: options.integer("groups").unwrap_or(1),
                bias: options.flag("bias", true),
                padding_mode: options.padding_mode(),
                ..Default::default()
            };
            let size = options.size("kernel_size").unwrap();
            let channels = |name| options.integer(name).unwrap();
            let (inputs, outputs) = (channels("in_channels"), channels("out_channels"));
            Box::new(Conv2d::try_new_opts(inputs, outputs, size, opts)?)
        }
        "LPPool1d" => Box::new(LPPool1d::new(
            options.json["norm_type"].as_f64().unwrap(),
            options.integer("kernel_size").unwrap(),
        )),
        "LPPool2d" => Box::new(LPPool2d::new(
            options.json["norm_type"].as_f64().unwrap(),
            options.integer("kernel_size").unwrap(),
        )),
        "LPPool3d" => Box::new(LPPool3d::new(
            options.json["norm_type"].as_f64().unwrap(),
            options.integer("kernel_size").unwrap(),
        )),
        "AvgPool1d" => Box::new(AvgPool1d::new(options.integer("kernel_size").unwrap())),
        "AvgPool3d" => Box::new(AvgPool3d::new(options.integer("kernel_size").unwrap())),
        "MaxPool1d" => Box::new(MaxPool1d::new(options.integer("kernel_size").unwrap())),
        "MaxPool3d" => Box::new(MaxPool3d::new(options.integer("kernel_size").unwrap())),
        "AdaptiveAvgPool1d" => {
            Box::new(AdaptiveAvgPool1d::new(options.integer("output_size").unwrap()))
        }
        "AdaptiveAvgPool3d" => {
            Box::new(AdaptiveAvgPool3d::new(options.integer("output_size").unwrap()))
        }
        "AdaptiveMaxPool1d" => {
            Box::new(AdaptiveMaxPool1d::new(options.integer("output_size").unwrap()))
        }
        "AdaptiveMaxPool2d" => {
            Box::new(AdaptiveMaxPool2d::new(options.integer("output_size").unwrap()))
        }
        "AdaptiveMaxPool3d" => {
            Box::new(AdaptiveMaxPool3d::new(options.integer("output_size").unwrap()))
        }
        "MaxPool2d" => {
            let default = MaxPool2dOpts::default();
            let opts = MaxPool2dOpts {
                stride: options.size("stride"),
                padding: options.size("padding").unwrap_or(default.padding),
                dilation: options.size("dilation").unwrap_or(default.dilation),
                ceil_mode: options.flag("ceil_mode", default.ceil_mode),
            };
            Box::new(MaxPool2d::new_opts(options.size("kernel_size").unwrap(), opts))
        }
        "AvgPool2d" => {
            let default = AvgPool2dOpts::default();
            let opts = AvgPool2dOpts {
                stride: options.size("stride"),
                padding: options.size("padding").unwrap_or(default.padding),
                ceil_mode: options.flag("ceil_mode", default.ceil_mode),
                count_include_pad: options.flag("count_include_pad", default.count_include_pad),
                divisor_override: options.integer("divisor_override"),
            };
            Box::new(AvgPool2d::new_opts(options.size("kernel_size").unwrap(), opts))
        }
        "Upsample" => Box::new(Upsample::new(options.interpolation())),
        "UpsamplingNearest2d" => {
            Box::new(UpsamplingNearest2d::new(options.interpolation().size, None))
        }
        "UpsamplingBilinear2d" => {
            Box::new(UpsamplingBilinear2d::new(options.interpolation().size, None))
        }
        "AdaptiveAvgPool2d" => Box::new(AdaptiveAvgPool2d::new(options.output_size())),
        "BatchNorm1d" => {
            let channels = options.integer("num_features").unwrap();
            Box::new(BatchNorm1d::try_new_opts(channels, options.batch_norm())?)
        }
        "BatchNorm2d" => {
            let channels = options.integer("num_features").unwrap();
            Box::new(BatchNorm2d::try_new_opts(channels, options.batch_norm())?)
        }
        "BatchNorm3d" => {
            let channels = options.integer("num_features").unwrap();
            Box::new(BatchNorm3d::try_new_opts(channels, options.batch_norm())?)
        }
        "ConstantPad1d" => Box::new(ConstantPad1d::new(
            options.size::<2>("padding").unwrap(),
            options.number("value", 0.0),
        )),
        "ReflectionPad1d" => Box::new(ReflectionPad1d::new(options.size::<2>("padding").unwrap())),
        "ReplicationPad1d" => {
            Box::new(ReplicationPad1d::new(options.size::<2>("padding").unwrap()))
        }
        "CircularPad1d" => Box::new(CircularPad1d::new(options.size::<2>("padding").unwrap())),
        "ZeroPad1d" => Box::new(ZeroPad1d::new(options.size::<2>("padding").unwrap())),
        "ConstantPad2d" => Box::new(ConstantPad2d::new(
            options.size::<4>("padding").unwrap(),
            options.number("value", 0.0),
        )),
        "ReflectionPad2d" => Box::new(ReflectionPad2d::new(options.size::<4>("padding").unwrap())),
        "ReplicationPad2d" => {
            Box::new(ReplicationPad2d::new(options.size::<4>("padding").unwrap()))
        }
        "CircularPad2d" => Box::new(CircularPad2d::new(options.size::<4>("padding").unwrap())),
        "ZeroPad2d" => Box::new(ZeroPad2d::new(options.size::<4>("padding").unwrap())),
        "ConstantPad3d" => Box::new(ConstantPad3d::new(
            options.size::<6>("padding").unwrap(),
            options.number("value", 0.0),
        )),
        "ReflectionPad3d" => Box::new(ReflectionPad3d::new(options.size::<6>("padding").unwrap())),
        "ReplicationPad3d" => {
            Box::new(ReplicationPad3d::new(options.size::<6>("padding").unwrap()))
        }
        "CircularPad3d" => Box::new(CircularPad3d::new(options.size::<6>("padding").unwrap())),
        "ZeroPad3d" => Box::new(ZeroPad3d::new(options.size::<6>("padding").unwrap())),
        "Fold" | "Unfold" => {
            let default = FoldOpts::default();
            let opts = FoldOpts {
                dilation: options.size("dilation").unwrap_or(default.dilation),
                padding: options.size("padding").unwrap_or(default.padding),
                stride: options.size("stride").unwrap_or(default.stride),
            };
            let kernel = options.size::<2>("kernel_size").unwrap();
            if name == "Fold" {
                Box::new(Fold::new_opts(options.size::<2>("output_size").unwrap(), kernel, opts))
            } else {
                Box::new(Unfold::new_opts(kernel, opts))
            }
        }
        "Flatten" => {
            let mut opts = FlattenOpts::default();
            opts.start_dim = options.integer("start_dim").unwrap_or(opts.start_dim);
            opts.end_dim = options.integer("end_dim").unwrap_or(opts.end_dim);
            Box::new(Flatten::new_opts(opts))
        }
        "Dropout1d" => Box::new(Dropout1d::try_new_opts(DropoutOpts {
            p: options.number("p", DropoutOpts::default().p),
            inplace,
        })?),
        "Dropout2d" => Box::new(Dropout2d::try_new_opts(DropoutOpts {
            p: options.number("p", DropoutOpts::default().p),
            inplace,
        })?),
        "Dropout3d" => Box::new(Dropout3d::try_new_opts(DropoutOpts {
            p: options.number("p", DropoutOpts::default().p),
            inplace,
        })?),
        "AlphaDropout" => Box::new(AlphaDropout::try_new_opts(DropoutOpts {
            p: options.number("p", DropoutOpts::default().p),
            inplace,
        })?),
        "FeatureAlphaDropout" => Box::new(FeatureAlphaDropout::try_new_opts(DropoutOpts {
            p: options.number("p", DropoutOpts::default().p),
            inplace,
        })?),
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
        "InstanceNorm1d" | "InstanceNorm2d" | "InstanceNorm3d" => {
            let channels = options.integer("num_features").unwrap();
            let default = InstanceNormOpts::default();
            let opts = InstanceNormOpts {
                affine: options.flag("affine", default.affine),
                bias: options.flag("bias", default.bias),
                track_running_stats: options
                    .flag("track_running_stats", default.track_running_stats),
                ..default
            };
            match name {
                "InstanceNorm1d" => Box::new(InstanceNorm1d::try_new_opts(channels, opts)?),
                "InstanceNorm2d" => Box::new(InstanceNorm2d::try_new_opts(channels, opts)?),
                _ => Box::new(InstanceNorm3d::try_new_opts(channels, opts)?),
            }
        }
        "RMSNorm" => {
            let default = RMSNormOpts::default();
            let opts = RMSNormOpts {
                eps: options.maybe_number("eps"),
                elementwise_affine: options.flag("elementwise_affine", default.elementwise_affine),
                ..default
            };
            Box::new(RMSNorm::try_new_opts(options.integers("normalized_shape"), opts)?)
        }
        "LocalResponseNorm" => Box::new(LocalResponseNorm::new(options.integer("size").unwrap())),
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
        "normalize" => {
            let defaults = F::NormalizeOpts::default();
            let dims = options.json.get("dim").map(|_| options.integers("dim"));
            if options.json["p"] == "nuc" {
                let eps = options.number("eps", defaults.eps);
                return F::try_normalize_str(x, "nuc", dims.as_deref(), eps, None);
            }
            let opts = F::NormalizeOpts {
                p: options.number("p", defaults.p),
                dim: dims.as_deref().unwrap_or(defaults.dim),
                eps: options.number("eps", defaults.eps),
                out: None,
            };
            F::try_normalize_opts(x, opts)
        }
        "relu" => F::try_relu_opts(x, F::InplaceOpts { inplace }),
        "silu" => F::try_silu_opts(x, F::InplaceOpts { inplace }),
        "leaky_relu" => {
            let negative_slope = options.number("negative_slope", 0.01);
            F::try_leaky_relu_opts(x, F::LeakyReluOpts { negative_slope, inplace })
        }
        "rrelu" => {
            let default = F::RReLUOpts::default();
            let lower = options.number("lower", default.lower);
            let upper = options.number("upper", default.upper);
            let training = options.flag("training", default.training);
            F::try_rrelu_opts(x, F::RReLUOpts { lower, upper, training, inplace })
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
        "dropout1d" => {
            let default = F::DropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_dropout1d_opts(x, F::DropoutOpts { p, training, inplace })
        }
        "dropout2d" => {
            let default = F::DropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_dropout2d_opts(x, F::DropoutOpts { p, training, inplace })
        }
        "dropout3d" => {
            let default = F::DropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_dropout3d_opts(x, F::DropoutOpts { p, training, inplace })
        }
        "alpha_dropout" => {
            let default = F::AlphaDropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_alpha_dropout_opts(x, F::AlphaDropoutOpts { p, training, inplace })
        }
        "feature_alpha_dropout" => {
            let default = F::AlphaDropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_feature_alpha_dropout_opts(x, F::AlphaDropoutOpts { p, training, inplace })
        }
        "dropout" => {
            let default = F::DropoutOpts::default();
            let training = options.flag("training", default.training);
            let p = options.number("p", default.p);
            F::try_dropout_opts(x, F::DropoutOpts { p, training, inplace })
        }
        "conv1d" => {
            let opts = F::Conv1dOpts {
                bias: options.tensor("bias"),
                stride: options.size("stride").unwrap_or(Size::All(1)),
                padding: options.padding(),
                dilation: options.size("dilation").unwrap_or(Size::All(1)),
                groups: options.integer("groups").unwrap_or(1),
            };
            F::try_conv1d_opts(x, &inputs[1], opts)
        }
        "conv2d" => {
            let opts = F::Conv2dOpts {
                bias: options.tensor("bias"),
                stride: options.size("stride").unwrap_or(Size::All(1)),
                padding: options.padding(),
                dilation: options.size("dilation").unwrap_or(Size::All(1)),
                groups: options.integer("groups").unwrap_or(1),
            };
            F::try_conv2d_opts(x, &inputs[1], opts)
        }
        "max_pool2d" => {
            let mut opts = F::MaxPool2dOpts {
                ceil_mode: options.flag("ceil_mode", false),
                ..Default::default()
            };
            if let Some(stride) = options.size::<2>("stride") {
                opts.stride = stride.each().into();
            }
            if let Some(padding) = options.size::<2>("padding") {
                opts.padding = padding.each().into();
            }
            if let Some(dilation) = options.size::<2>("dilation") {
                opts.dilation = dilation.each().into();
            }
            F::try_max_pool2d_opts(x, options.size::<2>("kernel_size").unwrap().each(), opts)
        }
        "avg_pool2d" => {
            let mut opts = F::AvgPool2dOpts {
                ceil_mode: options.flag("ceil_mode", false),
                count_include_pad: options.flag("count_include_pad", true),
                divisor_override: options.integer("divisor_override"),
                ..Default::default()
            };
            if let Some(stride) = options.size::<2>("stride") {
                opts.stride = stride.each().into();
            }
            if let Some(padding) = options.size::<2>("padding") {
                opts.padding = padding.each().into();
            }
            F::try_avg_pool2d_opts(x, options.size::<2>("kernel_size").unwrap().each(), opts)
        }
        "interpolate" => {
            let UpsampleOpts { size, scale_factor, mode, align_corners, recompute_scale_factor } =
                options.interpolation();
            F::try_interpolate(
                x,
                F::InterpolateOpts {
                    size,
                    scale_factor,
                    mode,
                    align_corners,
                    recompute_scale_factor,
                    antialias: options.flag("antialias", false),
                },
            )
        }
        "adaptive_avg_pool2d" => F::try_adaptive_avg_pool2d(x, options.output_size()),
        "batch_norm" => {
            let default = F::BatchNormOpts::default();
            let opts = F::BatchNormOpts {
                weight,
                bias: options.tensor("bias"),
                training: options.flag("training", default.training),
                momentum: options.number("momentum", default.momentum),
                eps: options.number("eps", default.eps),
            };
            let (mean, var) = (options.tensor("running_mean"), options.tensor("running_var"));
            F::try_batch_norm_opts(x, mean, var, opts)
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
    let (mut parameters, mut buffers, mut first) = (Vec::new(), Vec::new(), Vec::new());
    let mut outputs = if case.op == "module" {
        let module = module(text(args, "name"), &options)?;
        module.train(args["training"].as_bool().unwrap());
        let is_real = given[0].is_floating_point();
        let dtype = if is_real { given[0].dtype() } else { ScalarType::Float };
        module.try_apply_to_tensors(&mut |tensor| {
            // Integers keep their type, as in `Module::to`.
            let dtype = if tensor.is_floating_point() { dtype } else { tensor.dtype() };
            tensor.try_to((device, dtype))
        })?;
        if let Some(repr) = args.get("repr") {
            assert_eq!(module.repr(), repr.as_str().unwrap(), "{}", case.name);
        }
        parameters = module.named_parameters();
        if args["error"].is_null() {
            first = begin_with_reference(case, &parameters)?;
        }
        let opts = Options { json: &args["call"], tensors: &tensors };
        let outputs = module.call_opts(&given, &opts)?;
        buffers = module.named_buffers();
        outputs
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
    let names: Vec<&str> = buffers.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, texts(&args["buffers"]), "{}", case.name);
    results.extend(buffers);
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
        "Dropout1d"
        | "Dropout2d"
        | "Dropout3d"
        | "AlphaDropout"
        | "FeatureAlphaDropout"
        | "dropout1d"
        | "dropout2d"
        | "dropout3d"
        | "alpha_dropout"
        | "feature_alpha_dropout"
        | "Dropout"
        | "dropout" => return true,
        "RReLU" => return args["training"] != false,
        "rrelu" => return args["options"]["training"] == true,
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
            "Conv1d",
            "Conv2d",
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
    assert!(compared.len() == 7 && compared.values().all(|count| *count > 10));
}
