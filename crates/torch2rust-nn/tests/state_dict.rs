// SPDX-License-Identifier: BSD-3-Clause

//! The members of nested models and their `state_dict` next to PyTorch. See
//! `tests/parity/suites/nn_state_dict.py`, which has the same models.

mod support;

use serde_json::{Value, json};
use std::sync::Arc;
use support::{devices, register, text, texts, turn};
use torch2rust_aten::functions::{arange, ones, randn, zeros};
use torch2rust_aten::{Dict, IValue, Tensor, manual_seed, ops};
use torch2rust_c10::{DeviceType, ErrorKind, Result, ScalarType};
use torch2rust_nn::{
    BatchNorm1d, BatchNorm2d, BatchNormOpts, Buffer, BufferOpts, Conv2d, CrossEntropyLoss,
    CrossEntropyLossOpts, Dropout, Embedding, EmbeddingOpts, Flatten, Forward, GELU, GELUOpts,
    GroupNorm, GroupNormOpts, LayerNorm, LayerNormOpts, Linear, LinearOpts, LoadStateDictOpts,
    MaxPool2d, Module, ModuleDict, ModuleList, MultiheadAttention, MultiheadAttentionOpts,
    NamedOpts, Parameter, ReLU, Sequential, StateDictOpts, Tanh, Training, TransformerActivation,
    TransformerEncoder, TransformerEncoderLayer, TransformerEncoderLayerOpts,
    TransformerEncoderOpts, ZeroGradOpts, layer,
};
use torch2rust_parity::tensors::{assert_close, data};
use torch2rust_parity::{Case, Suite, Tolerance};

#[derive(Module)]
struct Block {
    linear: Linear,
    mean: Buffer,
    scale: Parameter,
    cache: Buffer,
    shift: Option<Parameter>,
    mask: Option<Buffer>,
    act: ReLU,
    count: Buffer,
}

impl Block {
    fn new(size: i64, bias: bool) -> Block {
        Block {
            linear: Linear::new_opts(size, size, LinearOpts { bias, ..Default::default() }),
            mean: Buffer::new(arange(size as f64).mul_scalar(0.5)),
            scale: Parameter::new(randn([size])),
            cache: Buffer::new_opts(zeros([3]), BufferOpts { persistent: false }),
            shift: None,
            mask: None,
            act: ReLU::new(),
            count: Buffer::new(Tensor::from_slice(&[3i64], [])),
        }
    }
}

#[derive(Module)]
#[module(version = 2)]
struct Versioned {
    weight: Parameter,
}

#[derive(Module)]
struct Nested {
    embedding: Parameter,
    blocks: Vec<Block>,
    shared: Arc<Linear>,
    again: Arc<Linear>,
    tied: Linear,
    heads: ModuleDict,
    scales: Vec<Parameter>,
    versioned: Versioned,
    loss: CrossEntropyLoss,
}

impl Nested {
    fn new() -> Nested {
        let embedding = Parameter::new(randn([5, 4]));
        let blocks = vec![Block::new(4, true), Block::new(4, false)];
        let shared = Arc::new(Linear::new(4, 4));
        let mut tied = Linear::new_opts(4, 5, LinearOpts { bias: false, ..Default::default() });
        tied.weight = embedding.shallow_clone();
        let heads = ModuleDict::new([
            ("b", layer(Linear::new(4, 2))),
            ("a", layer(Sequential::new((Dropout::new(0.1), Linear::new(4, 3))))),
        ]);
        let weight = Some(Tensor::from_slice(&[1f32, 2.0], [2]));
        Nested {
            embedding,
            blocks,
            again: shared.clone(),
            shared,
            tied,
            heads,
            scales: vec![Parameter::new(ones([2])), Parameter::new(zeros([1, 2]))],
            versioned: Versioned { weight: Parameter::new(ones([2, 1])) },
            loss: CrossEntropyLoss::new_opts(CrossEntropyLossOpts { weight, ..Default::default() }),
        }
    }
}

fn language() -> ModuleDict {
    let options = TransformerEncoderLayerOpts {
        dim_feedforward: 6,
        dropout: 0.2,
        batch_first: true,
        ..Default::default()
    };
    let plain = TransformerEncoderLayer::new_opts(4, 2, options.clone());
    let other = TransformerEncoderLayerOpts {
        activation: TransformerActivation::Layer(layer(GELU::new())),
        norm_first: true,
        bias: false,
        ..options
    };
    let other = TransformerEncoderLayer::new_opts(4, 1, other);
    let tokens = EmbeddingOpts {
        padding_idx: Some(1),
        max_norm: Some(2.0),
        norm_type: 1.0,
        scale_grad_by_freq: true,
        ..Default::default()
    };
    let with_norm = TransformerEncoderOpts {
        norm: Some(layer(LayerNorm::new(4))),
        enable_nested_tensor: false,
        ..Default::default()
    };
    let norm = LayerNormOpts { bias: false, ..Default::default() };
    ModuleDict::new([
        ("tokens", layer(Embedding::new_opts(7, 4, tokens))),
        ("plain", layer(TransformerEncoder::new(&plain, 2))),
        ("other", layer(TransformerEncoder::new_opts(&other, 1, with_norm))),
        (
            "norm",
            layer(GroupNorm::new_opts(2, 4, GroupNormOpts { eps: 1e-12, ..Default::default() })),
        ),
        ("head", layer(Sequential::new((LayerNorm::new_opts([4], norm), Linear::new(4, 7))))),
    ])
}

fn attentions() -> Vec<MultiheadAttention> {
    let wide = MultiheadAttentionOpts {
        bias: false,
        kdim: Some(3),
        vdim: Some(5),
        add_bias_kv: true,
        ..Default::default()
    };
    vec![MultiheadAttention::new(4, 2), MultiheadAttention::new_opts(4, 2, wide)]
}

fn make(name: &str, seed: u64) -> Box<dyn Module> {
    manual_seed(seed);
    match name {
        "Linear" => Box::new(Linear::new(3, 2)),
        "Block" => Box::new(Block::new(3, true)),
        "Nested" => Box::new(Nested::new()),
        "network" => Box::new(Sequential::new((
            Flatten::new(),
            Linear::new(6, 5),
            ReLU::new(),
            Linear::new(5, 2),
        ))),
        "images" => {
            let plain = BatchNormOpts { affine: false, ..Default::default() };
            let without_statistics =
                BatchNormOpts { track_running_stats: false, ..Default::default() };
            Box::new(Sequential::new((
                Conv2d::new(1, 2, 3),
                BatchNorm2d::new(2),
                Sequential::new((MaxPool2d::new(2), BatchNorm2d::new_opts(2, plain))),
                BatchNorm1d::new_opts(2, without_statistics),
            )))
        }
        "named" => Box::new(Sequential::new((
            ("first", Linear::new(2, 3)),
            ("act", GELU::new_opts(GELUOpts { approximate: "tanh" })),
            ("rest", Sequential::new((Linear::new(3, 1), Tanh::new()))),
        ))),
        "language" => Box::new(language()),
        "attentions" => Box::new(attentions()),
        "empty" => Box::new(Sequential::default()),
        "list" => {
            let list: ModuleList = vec![
                layer(ReLU::new()),
                layer(ReLU::new()),
                layer(Linear::new(1, 1)),
                layer(ReLU::new()),
            ];
            Box::new(list)
        }
        other => panic!("no model {other}"),
    }
}

fn keys(dict: &Dict) -> Vec<&str> {
    dict.keys().map(|key| key.to_str()).collect()
}

fn check_values(case: &Case, state: &Dict) {
    assert_eq!(state.len(), case.outputs.len(), "{}", case.name);
    for ((key, value), expected) in state.iter().zip(&case.outputs) {
        let name = format!("{} of {}", key.to_str(), case.name);
        // Elsewhere, the compiler of PyTorch rounds some random numbers differently.
        let is_float = expected.dtype.starts_with("float");
        let is_exact = cfg!(target_vendor = "apple") || !is_float;
        let tolerance = if is_exact { Tolerance::EXACT } else { Tolerance::cpu(&expected.dtype) };
        assert_close(&name, value.to_tensor(), expected, tolerance);
    }
}

#[test]
fn members_have_the_names_and_the_order_of_pytorch() {
    let _turn = turn();
    for case in Suite::load("nn_state_dict").cases.iter().filter(|case| case.op == "model") {
        let args = &case.args;
        let model = make(text(args, "model"), 1);
        let state = model.state_dict();
        check_values(case, &state);
        assert_eq!(model.repr(), text(args, "repr"));
        assert_eq!(keys(&state), texts(&args["keys"]));
        let metadata = state.metadata().unwrap().iter();
        let metadata: Vec<Value> = metadata
            .map(|(name, entry)| json!([name.to_str(), {"version": entry["version"].to_int()}]))
            .collect();
        assert_eq!(Value::from(metadata), args["metadata"]);
        let prefixed =
            model.state_dict_opts(StateDictOpts { prefix: "model.", ..Default::default() });
        assert_eq!(keys(&prefixed), texts(&args["prefixed"]));
        assert_eq!(keys(prefixed.metadata().unwrap()), texts(&args["prefixed_metadata"]));

        let children: Vec<String> =
            model.named_children().into_iter().map(|(name, _)| name).collect();
        assert_eq!(children, texts(&args["children"]));
        let mut applied = Vec::new();
        model.apply(&mut |module| applied.push(module.module_name().to_owned()));
        assert_eq!(applied, texts(&args["applied"]));

        for expected in args["names"].as_array().unwrap() {
            let (default, options) = (NamedOpts::default(), &expected["options"]);
            let flag = |name: &str, default| options[name].as_bool().unwrap_or(default);
            let opts = NamedOpts {
                prefix: options["prefix"].as_str().unwrap_or(default.prefix),
                recurse: flag("recurse", default.recurse),
                remove_duplicate: flag("remove_duplicate", default.remove_duplicate),
            };
            let parameters = model.named_parameters_opts(opts).into_iter();
            let parameters: Vec<String> = parameters.map(|(name, _)| name).collect();
            assert_eq!(parameters, texts(&expected["parameters"]), "{options}");
            let buffers = model.named_buffers_opts(opts).into_iter();
            let buffers: Vec<String> = buffers.map(|(name, _)| name).collect();
            assert_eq!(buffers, texts(&expected["buffers"]), "{options}");
            if !expected["modules"].is_null() {
                let modules = model.named_modules_opts(opts).into_iter();
                let modules: Vec<Value> =
                    modules.map(|(name, module)| json!([name, module.module_name()])).collect();
                assert_eq!(Value::from(modules), expected["modules"], "{options}");
            }
        }
    }
}

fn change(state: &mut Dict, change: &Value) {
    if change.get("metadata").is_some() {
        state.set_metadata(None);
        return;
    }
    if let Some(version) = change["version"].as_i64() {
        let mut metadata = state.metadata().unwrap().clone();
        metadata.insert(text(change, "module"), Dict::from([("version", version)]));
        state.set_metadata(Some(metadata));
        return;
    }
    let key = text(change, "key");
    if !change["remove"].is_null() {
        state.remove(key).unwrap();
        return;
    }
    let value = match change.get("value") {
        Some(Value::Number(number)) => number.as_i64().unwrap().into(),
        Some(Value::String(text)) => text.as_str().into(),
        Some(Value::Array(_)) => IValue::from(vec![1.0]),
        Some(other) => panic!("{other}"),
        None => {
            let size: Vec<i64> =
                change["size"].as_array().unwrap().iter().map(|n| n.as_i64().unwrap()).collect();
            let dtype = change["dtype"].as_str().unwrap_or("float32");
            let tensor = ones(size).mul_scalar(7.0);
            tensor.to(ScalarType::from_name(dtype).unwrap()).into()
        }
    };
    state.insert(key, value);
}

#[test]
fn load_state_dict_says_what_pytorch_says() {
    let _turn = turn();
    for case in Suite::load("nn_state_dict").cases.iter().filter(|case| case.op == "load") {
        let args = &case.args;
        let mut state = make(text(args, "model"), 1).state_dict();
        args["changes"].as_array().unwrap().iter().for_each(|c| change(&mut state, c));
        let model = make(text(args, "model"), 2);
        let strict = args["strict"].as_bool().unwrap();
        let result = model.try_load_state_dict_opts(&state, LoadStateDictOpts { strict });
        match (result, args["message"].as_str()) {
            (Ok(keys), None) => {
                assert_eq!(keys.missing_keys, texts(&args["missing"]), "{}", case.name);
                assert_eq!(keys.unexpected_keys, texts(&args["unexpected"]), "{}", case.name);
            }
            (Err(error), Some(message)) => {
                assert_eq!(error.message(), message, "{}", case.name);
                assert_eq!(error.kind(), ErrorKind::Runtime);
            }
            (result, message) => panic!("{}: {result:?} instead of {message:?}", case.name),
        }
        check_values(case, &model.state_dict());
    }
}

/// A `state_dict` shares its memory with the model, and one that comes from a file does not.
#[test]
fn a_state_dict_is_the_model_until_it_is_saved() {
    let _turn = turn();
    let model = Nested::new();
    let state = model.state_dict();
    assert!(state["embedding"].to_tensor().is_alias_of(&model.embedding));
    assert!(!state["embedding"].to_tensor().requires_grad());
    let kept = model.state_dict_opts(StateDictOpts { keep_vars: true, ..Default::default() });
    assert!(kept["embedding"].to_tensor().is_same(&model.embedding));

    let mut file = Vec::new();
    torch2rust_serialize::save_to(state, &mut file);
    let loaded = torch2rust_serialize::load_from(std::io::Cursor::new(file)).into_dict();
    let other = Nested::new();
    assert!(data(&other.embedding).bytes != data(&model.embedding).bytes);
    let keys = other.load_state_dict(&loaded);
    assert!(keys.missing_keys.is_empty() && keys.unexpected_keys.is_empty());
    for ((_, a), (_, b)) in model.state_dict().iter().zip(&other.state_dict()) {
        assert_eq!(data(a.to_tensor()).bytes, data(b.to_tensor()).bytes);
    }
    assert!(other.embedding.requires_grad() && other.tied.weight.is_same(&other.embedding));
}

#[test]
fn a_moved_module_keeps_its_parameters() {
    let _turn = turn();
    for device in devices() {
        let model = Nested::new();
        let before = model.parameters();
        let old_buffer = model.blocks[0].mean.get();
        model.shared.forward(&randn([2, 4])).sum().backward();
        let grad = model.shared.weight.grad().unwrap();
        let expected = data(&grad);

        model.to(device);
        assert!(model.buffers().iter().all(|buffer| buffer.device() == device));
        for (old, new) in before.iter().zip(model.parameters()) {
            assert!(old.is_same(&new) && new.device() == device && new.is_leaf());
            assert!(new.requires_grad());
        }
        let moved = model.shared.weight.grad().unwrap();
        assert!(moved.is_same(&grad) && moved.device() == device);
        assert_eq!(data(&moved).bytes, expected.bytes);
        assert_eq!(old_buffer.is_same(&model.blocks[0].mean.get()), device.is_cpu());
        assert!(model.tied.weight.is_same(&model.embedding));

        // The next pass adds to the gradient that was moved.
        model.shared.forward(&ones([1, 4]).to(device)).sum().backward();
        assert_eq!(model.shared.weight.grad().unwrap().device(), device);

        model.to(DeviceType::CPU);
        model.to(ScalarType::Double);
        assert_eq!(model.embedding.dtype(), ScalarType::Double);
        assert_eq!(model.shared.weight.grad().unwrap().dtype(), ScalarType::Double);
        assert_eq!(model.blocks[0].count.get().dtype(), ScalarType::Long);
        assert_eq!(model.try_to(ScalarType::Long).unwrap_err().kind(), ErrorKind::Type);
    }
}

#[test]
fn flags_reach_every_module() {
    let _turn = turn();
    #[derive(Module)]
    struct Net {
        dropouts: Vec<Dropout>,
        training: Training,
        inner: Option<Box<Net>>,
        weight: Parameter,
    }
    let net = |inner| Net {
        dropouts: vec![Dropout::new(0.5)],
        training: Training::default(),
        inner,
        weight: Parameter::new(ones([2])),
    };
    let model = net(Some(Box::new(net(None))));
    let modes = |model: &Net| -> Vec<bool> {
        model.modules().iter().filter_map(|module| module.training()).collect()
    };
    assert_eq!(modes(&model), [true; 4]);
    model.eval();
    assert_eq!(modes(&model), [false; 4]);
    model.inner.as_ref().unwrap().train(true);
    assert_eq!(modes(&model), [false, false, true, true]);
    assert_eq!(Linear::new(1, 1).training(), None);

    model.requires_grad_(false);
    assert!(model.parameters().iter().all(|parameter| !parameter.requires_grad()));
    model.requires_grad_(true);
    let run = || model.weight.mul(&model.inner.as_ref().unwrap().weight).sum().backward();
    run();
    model.zero_grad_opts(ZeroGradOpts { set_to_none: false });
    assert_eq!(model.weight.grad().unwrap().to_vec::<f32>(), [0.0; 2]);
    run();
    model.zero_grad();
    assert!(model.parameters().iter().all(|parameter| parameter.grad().is_none()));
}

#[test]
fn containers_have_the_errors_of_pytorch() {
    let _turn = turn();
    let kind = |result: Result<Sequential>| result.err().unwrap().kind();
    assert_eq!(kind(Sequential::try_new((("a.b", ReLU::new()),))), ErrorKind::Key);
    assert_eq!(kind(Sequential::try_new((("", ReLU::new()),))), ErrorKind::Key);

    let mut net = Sequential::new((Linear::new(2, 3), ReLU::new()));
    net.append(Linear::new(3, 4));
    assert_eq!(net.len(), 3);
    assert_eq!(net[2].forward(&ones([3])).shape()[..], [4]);
    assert_eq!(net["2"].module_name(), "Linear");
    let last = net.try_get(-1).unwrap();
    assert_eq!(last.downcast_ref::<Linear>().unwrap().out_features, 4);
    assert!(last.downcast_ref::<ReLU>().is_none() && net[1].is::<ReLU>());
    for index in [3, -4] {
        assert_eq!(net.try_get(index).err().unwrap().kind(), ErrorKind::Index);
    }

    let mut dict = ModuleDict::new([("x", ReLU::new()), ("y", ReLU::new())]);
    assert!(dict.insert("x", ReLU::new()).is_some());
    assert_eq!(dict.keys().collect::<Vec<_>>(), ["x", "y"]);
    assert_eq!(dict.try_get("z").err().unwrap().kind(), ErrorKind::Key);
    assert!(dict.remove("x").is_some() && !dict.contains_key("x"));
}

#[test]
fn models_can_be_used_by_several_threads() {
    let _turn = turn();
    fn check<T: Send + Sync>(_: &T) {}
    let model = Arc::new(Sequential::new((Linear::new(8, 8), Dropout::new(0.5), Tanh::new())));
    check(&model);
    model.eval();
    let x = randn([4, 8]);
    let expected = data(&model.forward(&x));
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let (model, x) = (model.clone(), x.shallow_clone());
            std::thread::spawn(move || data(&model.forward(&x)))
        })
        .collect();
    for thread in threads {
        assert_eq!(thread.join().unwrap().bytes, expected.bytes);
    }
}

/// A parameter may share the memory of a tensor, but not its history.
#[test]
fn a_parameter_is_a_leaf() {
    register();
    let x = ones([2]).requires_grad_();
    let y = x.mul_scalar(2.0);
    let parameter = Parameter::new(&y);
    assert!(parameter.is_leaf() && parameter.is_alias_of(&y));
    let copy = parameter.clone();
    assert!(!copy.is_alias_of(&parameter) && copy.requires_grad());
    let kind = Parameter::try_new(Tensor::from_slice(&[1i64], [1])).unwrap_err().kind();
    assert_eq!(kind, ErrorKind::Runtime);
    assert!(ops::detach::call(&parameter).is_ok());
}

#[test]
fn named_containers_register_their_contents() {
    let _turn = turn();
    let mut params = torch2rust_nn::ParameterDict::new([
        ("z", Parameter::new(ones([2, 3]))),
        ("a", Parameter::new(zeros([2]))),
    ]);
    let copy = params.copy();
    assert!(params["z"].is_same(&copy["z"]));
    params.remove("a");
    assert_eq!(keys(&params.state_dict()), ["z"]);
    assert_eq!(keys(&copy.state_dict()), ["z", "a"]);
    let container = torch2rust_nn::Container::new([("first", Linear::new(2, 3))]);
    assert_eq!(keys(&container.state_dict()), ["first.weight", "first.bias"]);
}
