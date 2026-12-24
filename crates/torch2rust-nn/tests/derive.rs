// SPDX-License-Identifier: BSD-3-Clause

//! What `#[derive(Module)]` accepts. What it refuses is in the documentation of `ModuleField` and in the
//! tests of `torch2rust-macros`.

mod support;

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;
use support::turn;
use torch2rust_aten::functions::{ones, randn};
use torch2rust_aten::{Reduction, Tensor};
use torch2rust_c10::{Device, Result, ScalarType};
use torch2rust_nn::{Buffer, Forward, Layer, Linear, Module, Parameter, ReLU, Sequential, layer};

fn names(module: &dyn Module) -> Vec<String> {
    module.state_dict().keys().map(|key| key.to_str().to_owned()).collect()
}

#[derive(Module)]
struct Settings {
    ratio: f64,
    size: i64,
    kernel: [usize; 2],
    betas: (f64, f64),
    widths: Vec<i64>,
    is_causal: bool,
    name: String,
    label: &'static str,
    limit: Option<f32>,
    device: Option<Device>,
    dtype: ScalarType,
    reduction: Reduction,
    marker: PhantomData<Tensor>,
    #[module(skip)]
    cache: HashMap<String, Tensor>,
    #[module(skip)]
    tensor: Tensor,
    r#type: Parameter,
}

#[test]
fn settings_and_skipped_fields_are_no_members() {
    let _turn = turn();
    let settings = Settings {
        ratio: 0.5,
        size: 3,
        kernel: [2, 2],
        betas: (0.9, 0.999),
        widths: vec![1, 2],
        is_causal: true,
        name: "a".to_owned(),
        label: "b",
        limit: None,
        device: None,
        dtype: ScalarType::Float,
        reduction: Reduction::Mean,
        marker: PhantomData,
        cache: HashMap::new(),
        tensor: ones([2]),
        r#type: Parameter::new(ones([1])),
    };
    assert_eq!(names(&settings), ["type"]);
    assert_eq!(settings.module_name(), "Settings");
    // The compiler would find fields that nobody reads.
    let Settings { ratio, size, kernel, betas, widths, is_causal, .. } = &settings;
    assert_eq!(betas.0, 0.9);
    assert_eq!((*ratio, *size, kernel[0], widths[1], *is_causal), (0.5, 3, 2, 2, true));
    let Settings { name, label, limit, .. } = &settings;
    assert_eq!((name.as_str(), *label, *limit), ("a", "b", None));
    let Settings { device, dtype, reduction, cache, tensor, .. } = &settings;
    assert_eq!((*device, *dtype, *reduction), (None, ScalarType::Float, Reduction::Mean));
    assert_eq!((cache.len(), tensor.numel()), (0, 2));
}

#[test]
fn members_can_be_in_lists_options_and_pointers() {
    let _turn = turn();
    #[derive(Module)]
    struct Net {
        list: Option<Vec<Linear>>,
        missing: Option<Vec<Linear>>,
        boxed: Box<Linear>,
        shared: Arc<dyn Layer>,
        any: Box<dyn Module>,
        parameters: Option<Vec<Parameter>>,
        buffer: Option<Buffer>,
    }
    let linear = || Linear::new(1, 1);
    let net = Net {
        list: Some(vec![linear()]),
        missing: None,
        boxed: Box::new(linear()),
        shared: layer(linear()),
        any: Box::new(Sequential::new((ReLU::new(), linear()))),
        parameters: Some(vec![Parameter::new(ones([1]))]),
        buffer: Some(Buffer::new(ones([1]))),
    };
    let expected = [
        "buffer",
        "list.0.weight",
        "list.0.bias",
        "boxed.weight",
        "boxed.bias",
        "shared.weight",
        "shared.bias",
        "any.1.weight",
        "any.1.bias",
        "parameters.0",
    ];
    assert_eq!(names(&net), expected);
    // Pointers do not hide the type of a module.
    let linears = net.modules().into_iter().filter(|module| module.is::<Linear>());
    assert_eq!(linears.count(), 4);
}

/// A structure may leave the bounds of its type parameters to the macro.
#[derive(Module)]
struct Residual<M, const REPEATS: usize> {
    inner: M,
    scale: Parameter,
}

impl<M: Layer, const REPEATS: usize> Forward<&Tensor> for Residual<M, REPEATS> {
    type Output = Tensor;

    fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.shallow_clone();
        for _ in 0..REPEATS {
            x = self.inner.try_forward(&x)?.try_mul(&self.scale)?.try_add(&x)?;
        }
        Ok(x)
    }
}

#[test]
fn structures_can_be_generic() {
    let _turn = turn();
    let net = Residual::<_, 2> { inner: Linear::new(3, 3), scale: Parameter::new(ones([3])) };
    assert_eq!(names(&net), ["scale", "inner.weight", "inner.bias"]);
    net.forward(&randn([2, 3])).sum().backward();
    assert!(net.parameters().iter().all(|parameter| parameter.grad().is_some()));
    // It is a layer like any other.
    let net = Sequential::new((net, ReLU::new()));
    assert_eq!(net.forward(&randn([2, 3])).shape()[..], [2, 3]);
}

#[test]
fn structures_without_names_count_their_fields() {
    let _turn = turn();
    #[derive(Module)]
    struct Pair(Linear, f64, Parameter);
    #[derive(Module)]
    struct Nothing;
    #[derive(Module)]
    struct Empty {}

    let pair = Pair(Linear::new(1, 1), 0.5, Parameter::new(ones([1])));
    assert_eq!(names(&pair), ["2", "0.weight", "0.bias"]);
    assert_eq!(pair.1, 0.5);
    assert_eq!((Nothing.repr(), Empty {}.repr()), ("Nothing()".to_owned(), "Empty()".to_owned()));
    assert_eq!(Nothing.version(), 1);
}
