// SPDX-License-Identifier: BSD-3-Clause

//! What the parts of a transformer do over several calls. `modules.rs` compares single calls with
//! PyTorch.

mod support;

use support::{devices, turn};
use torch2rust_aten::Tensor;
use torch2rust_aten::functions::randn;
use torch2rust_c10::{ErrorKind, Result};
use torch2rust_nn::functional as F;
use torch2rust_nn::{
    Embedding, EmbeddingFromPretrainedOpts, EmbeddingOpts, Forward, Linear, Module, Parameter,
    TransformerActivation, TransformerEncoder, TransformerEncoderForwardOpts,
    TransformerEncoderLayer, TransformerEncoderLayerOpts, layer,
};

fn message<T>(result: Result<T>, kind: ErrorKind) -> String {
    let error = result.err().expect("an error");
    assert_eq!(error.kind(), kind, "{error}");
    error.message().to_owned()
}

fn small_layer(opts: TransformerEncoderLayerOpts) -> TransformerEncoderLayer {
    let opts = TransformerEncoderLayerOpts { dim_feedforward: 6, batch_first: true, ..opts };
    TransformerEncoderLayer::new_opts(4, 2, opts)
}

#[test]
fn sparse_gradients_are_refused_at_once() {
    let _turn = turn();
    let weight = randn([3, 2]);
    let index = Tensor::from_slice(&[1i64], [1]);
    let errors = [
        Embedding::try_new_opts(3, 2, EmbeddingOpts { sparse: true, ..Default::default() }).err(),
        Embedding::try_from_pretrained_opts(
            &weight,
            EmbeddingFromPretrainedOpts { sparse: true, ..Default::default() },
        )
        .err(),
        F::try_embedding_opts(
            &index,
            &weight,
            F::EmbeddingOpts { sparse: true, ..Default::default() },
        )
        .err(),
    ];
    for error in errors {
        let text = message::<()>(Err(error.unwrap()), ErrorKind::NotImplemented);
        assert!(text.contains("sparse=False"), "{text}");
    }
}

/// `max_norm` changes the table in place, which a computation that keeps the table must not miss. This
/// is the example in the documentation of `torch.nn.Embedding`.
#[test]
fn max_norm_changes_the_table() {
    let _turn = turn();
    for device in devices() {
        let opts =
            EmbeddingOpts { max_norm: Some(1.0), device: Some(device), ..Default::default() };
        let embedding = Embedding::new_opts(3, 5, opts);
        embedding.weight.detach().mul__scalar(10.0);
        let w = randn([7, 5]).to(device).requires_grad_();
        let index = Tensor::from_slice(&[1i64, 2], [2]).to(device);
        let lengths = || embedding.weight.detach().square().sum_dim_intlist([1]).sqrt();
        let before = lengths().to_vec::<f32>();

        let product = |weight: &Tensor| {
            let a = weight.matmul(&w.t());
            let b = embedding.forward(&index).matmul(&w.t());
            (a.unsqueeze(0) + b.unsqueeze(1)).sigmoid().sum()
        };
        product(&embedding.weight.clone()).backward();
        let after = lengths().to_vec::<f32>();
        assert_eq!(after[0], before[0], "nobody asked for the first row");
        assert!(after[1..].iter().all(|length| (length - 1.0).abs() < 1e-5), "{after:?}");

        embedding.weight.detach().mul__scalar(10.0);
        let text = message(product(&embedding.weight).try_backward(), ErrorKind::Runtime);
        assert!(text.contains("modified by an inplace operation"), "{text}");
    }
}

/// Python finds the last layer of an attention by `isinstance(module, nn.Linear)`.
#[test]
fn every_linear_layer_is_found() {
    let _turn = turn();
    let encoder = TransformerEncoder::new(&small_layer(Default::default()), 2);
    let mut names = Vec::new();
    for (name, module) in encoder.named_modules() {
        if let Some(linear) = module.downcast_ref::<Linear>() {
            assert_eq!(linear.weight.size(1), linear.in_features);
            names.push(name);
        }
    }
    let of =
        |i: usize| ["self_attn.out_proj", "linear1", "linear2"].map(|x| format!("layers.{i}.{x}"));
    assert_eq!(names, [of(0), of(1)].concat());
}

#[test]
fn the_layers_of_an_encoder_are_copies() {
    let _turn = turn();
    let first = small_layer(Default::default());
    first.linear1.requires_grad_(false);
    first.eval();
    let encoder = TransformerEncoder::new(&first, 2);
    for (index, copy) in encoder.layers.iter().enumerate() {
        assert_eq!(copy.training(), Some(false));
        assert_eq!(copy.dropout2.training(), Some(false));
        let pairs = copy.named_parameters().into_iter().zip(first.named_parameters());
        for ((name, copied), (other_name, original)) in pairs {
            assert_eq!(name, other_name);
            assert_eq!(copied.to_vec::<f32>(), original.to_vec::<f32>(), "{name}");
            assert_eq!(copied.requires_grad(), original.requires_grad(), "{name}");
            copied.detach().add__scalar(index as f64 + 1.0);
        }
    }
    let bias = |layer: &TransformerEncoderLayer| layer.norm1.bias.as_ref().unwrap().to_vec::<f32>();
    assert_eq!([bias(&first), bias(&encoder.layers[0])], [vec![0.0; 4], vec![1.0; 4]]);
    assert_eq!(bias(&encoder.layers[1]), [2.0; 4]);
}

#[derive(Module)]
struct Slope(Parameter);

impl Forward<&Tensor> for Slope {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        input.try_mul(&self.0)
    }
}

#[test]
fn an_activation_with_parameters_works_in_a_layer_but_cannot_be_copied() {
    let _turn = turn();
    let activation = TransformerActivation::Layer(layer(Slope(Parameter::new(randn([1])))));
    let layer = small_layer(TransformerEncoderLayerOpts { activation, ..Default::default() });
    let names: Vec<String> = layer.named_parameters().into_iter().map(|(name, _)| name).collect();
    assert_eq!(names.last().unwrap(), "activation.0");
    assert_eq!(layer.forward(&randn([2, 3, 4])).shape()[..], [2, 3, 4]);
    let text = message(TransformerEncoder::try_new(&layer, 2), ErrorKind::NotImplemented);
    assert!(text.contains("activation"), "{text}");
}

/// Both ways to say that a mask is causal give the same as the mask alone, with gradients.
#[test]
fn a_causal_mask_is_found() {
    let _turn = turn();
    for device in devices() {
        let opts = TransformerEncoderLayerOpts { dropout: 0.0, ..Default::default() };
        let encoder = TransformerEncoder::new(&small_layer(opts), 2);
        encoder.to(device);
        let x = randn([2, 40, 4]).to(device);
        let mask = torch2rust_aten::functions::full([40, 40], f64::NEG_INFINITY);
        let mask = mask.triu_opts(torch2rust_aten::options::TriuOpts { diagonal: 1 }).to(device);
        let results = [None, Some(true), Some(false)].map(|is_causal| {
            let opts = TransformerEncoderForwardOpts {
                mask: Some(&mask),
                is_causal,
                ..Default::default()
            };
            encoder.zero_grad();
            let output = encoder.forward_opts(&x, opts);
            output.square().sum().backward();
            let grad = encoder.layers[0].linear1.weight.grad().unwrap();
            [output.detach(), grad].map(|x| x.to(torch2rust_c10::DeviceType::CPU).to_vec::<f32>())
        });
        for other in &results[1..] {
            for (a, b) in results[0].iter().flatten().zip(other.iter().flatten()) {
                assert!((a - b).abs() < 1e-3 * (1.0 + a.abs()), "{a} and {b} on {device}");
            }
        }
    }
}

#[test]
fn an_index_of_another_type_is_named() {
    let _turn = turn();
    for (device, expected) in devices().into_iter().zip(["torch.FloatTensor", "MPSFloatType"]) {
        let embedding = Embedding::new(3, 2);
        embedding.to(device);
        let text = message(embedding.try_forward(&randn([2]).to(device)), ErrorKind::Runtime);
        assert!(text.contains(&format!("but got {expected} instead")), "{text}");
    }
}

#[test]
fn decoder_copies_weights_and_backpropagates_through_memory() {
    use torch2rust_nn::{
        TransformerDecoder, TransformerDecoderForwardOpts, TransformerDecoderLayer,
    };
    let _turn = turn();
    let layer = TransformerDecoderLayer::new_opts(
        4,
        2,
        TransformerEncoderLayerOpts {
            dropout: 0.0,
            dim_feedforward: 9,
            batch_first: true,
            ..Default::default()
        },
    );
    let decoder = TransformerDecoder::new(&layer, 2);
    let tgt = randn([2, 3, 4]).requires_grad_();
    let memory = randn([2, 5, 4]).requires_grad_();
    let mask = torch2rust_nn::Transformer::generate_square_subsequent_mask(3).ne_scalar(0);
    let opts = TransformerDecoderForwardOpts { tgt_mask: Some(&mask), ..Default::default() };
    let output = decoder.forward_opts(&tgt, &memory, opts);
    let first = layer.forward_opts(&tgt, &memory, opts);
    let second = layer.forward_opts(&first, &memory, opts);
    assert_eq!(output.to_vec::<f32>(), second.to_vec::<f32>());
    output.select(-1, 0).sum().backward();
    assert!(memory.grad().is_some() && tgt.grad().is_some());
    assert!(decoder.parameters().iter().all(|p| p.grad().is_some()));
    assert!(layer.parameters().iter().all(|p| p.grad().is_none()));
    assert_eq!(
        TransformerDecoder::new(&layer, 0).try_forward((&tgt, &memory)).unwrap_err().kind(),
        ErrorKind::Index
    );
}

#[test]
fn transformer_checks_batch_and_features_before_attention() {
    use torch2rust_nn::{Transformer, TransformerOpts};
    let _turn = turn();
    let net = Transformer::new_opts(TransformerOpts {
        d_model: 4,
        nhead: 2,
        num_encoder_layers: 1,
        num_decoder_layers: 2,
        batch_first: true,
        dim_feedforward: 9,
        ..Default::default()
    });
    let src = randn([2, 5, 4]);
    for (shape, word) in [([1, 3, 4], "batch"), ([2, 3, 6], "feature")] {
        assert!(message(net.try_forward((&src, &randn(shape))), ErrorKind::Runtime).contains(word));
    }
    let tgt = randn([2, 3, 4]);
    let mask = Transformer::generate_square_subsequent_mask(3);
    let opts =
        torch2rust_nn::TransformerForwardOpts { tgt_mask: Some(&mask), ..Default::default() };
    net.forward_opts(&src, &tgt, opts).select(-1, 0).sum().backward();
    assert!(net.parameters().iter().all(|p| p.grad().is_some()));
}
