// SPDX-License-Identifier: BSD-3-Clause

//! Runs the generated code with the small runtime in `fixture`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use torch2rust_c10::{AutoGradMode, DispatchKey, ErrorKind};
use torch2rust_codegen_fixture::aten::options::*;
use torch2rust_codegen_fixture::aten::tensor::Tensor;
use torch2rust_codegen_fixture::aten::{functions, ops};
use torch2rust_codegen_fixture::autograd::engine::backward;
use torch2rust_codegen_fixture::autograd::kernels::register;

fn tensor(values: &[f64]) -> Tensor {
    register();
    Tensor::from_slice(values)
}

fn leaf(values: &[f64]) -> Tensor {
    let tensor = tensor(values);
    tensor.as_impl().set_requires_grad(true).unwrap();
    tensor
}

fn grad(tensor: &Tensor) -> Vec<f64> {
    Tensor::from_impl(tensor.as_impl().grad().expect("the tensor has a gradient")).to_vec()
}

fn assert_close(actual: &[f64], expected: impl IntoIterator<Item = f64>) {
    let expected: Vec<f64> = expected.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    let is_close = |(a, e): (&f64, &f64)| (a - e).abs() < 1e-12;
    assert!(actual.iter().zip(&expected).all(is_close), "{actual:?} instead of {expected:?}");
}

#[test]
fn every_form_of_a_function_calls_the_operator() {
    let (a, b) = (tensor(&[1.0, 2.0]), tensor(&[10.0, 20.0]));
    let double = || AddOpts { alpha: 2.into() };
    assert_eq!(a.add(&b).to_vec(), [11.0, 22.0]);
    assert_eq!(a.try_add(&b).unwrap().to_vec(), [11.0, 22.0]);
    assert_eq!(a.add_opts(&b, double()).to_vec(), [21.0, 42.0]);
    assert_eq!(a.try_add_opts(&b, double()).unwrap().to_vec(), [21.0, 42.0]);
    assert_eq!(functions::add(&a, &b).to_vec(), [11.0, 22.0]);
    assert_eq!(functions::try_add(&a, &b).unwrap().to_vec(), [11.0, 22.0]);
    assert_eq!(functions::add_opts(&a, &b, double()).to_vec(), [21.0, 42.0]);
    assert_eq!(functions::try_add_opts(&a, &b, double()).unwrap().to_vec(), [21.0, 42.0]);
}

#[test]
fn one_kernel_serves_the_three_variants_of_a_structured_operator() {
    let (a, b) = (tensor(&[1.0, 2.0]), tensor(&[3.0, 4.0]));
    let product = a.mul(&b);
    assert_eq!(product.to_vec(), [3.0, 8.0]);
    let out = tensor(&[0.0, 0.0]);
    let returned = functions::mul_out(&a, &b, &out);
    assert_eq!(out.to_vec(), [3.0, 8.0]);
    let is_same = |x: &Tensor, y: &Tensor| std::sync::Arc::ptr_eq(x.as_impl(), y.as_impl());
    assert!(is_same(&returned, &out));
    assert!(is_same(&a.mul_(&b), &a));
    assert_eq!(a.to_vec(), [3.0, 8.0]);
    let error = functions::try_mul_out(&a, &b, &tensor(&[0.0])).unwrap_err();
    assert!(error.message().contains("Out: the output has the shape"), "{error}");
}

#[test]
fn a_shape_function_hands_values_to_the_kernel() {
    let matrix = tensor(&[1.0, 5.0, 2.0, 9.0, 3.0, 4.0]).view([2, 3]);
    let (values, indices) = matrix.max_dim(-1);
    assert_eq!((values.to_vec(), indices.to_vec()), (vec![5.0, 9.0], vec![1.0, 0.0]));
    let (values, _) = matrix.max_dim_opts(1, MaxDimOpts { keepdim: true });
    assert_eq!(*values.sizes(), [2, 1]);
}

#[test]
fn numbers_and_lists_are_accepted_in_every_usual_form() {
    let a = tensor(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(a.mul_scalar(2).to_vec(), [2.0, 4.0, 6.0, 8.0]);
    assert_eq!(a.mul_scalar(0.5f32).to_vec(), [0.5, 1.0, 1.5, 2.0]);
    let (array, vector): (&[i64; 2], Vec<i64>) = (&[2, 2], vec![2, 2]);
    for view in [a.view([2, 2]), a.view(array), a.view(&vector), a.view(&vector[..])] {
        assert_eq!(*view.sizes(), [2, 2]);
    }
    assert_eq!(functions::full([3], 7).to_vec(), [7.0; 3]);

    // One integer stands for a list with the length in the definition.
    let opts = AvgPool2dOpts { stride: 3.into(), padding: [1, 2].into(), ..Default::default() };
    assert_eq!((&*opts.stride, &*opts.padding), (&[3, 3][..], &[1, 2][..]));
    assert!(opts.count_include_pad && opts.divisor_override.is_none());
    let opts = Conv2dOpts::default();
    assert_eq!((&*opts.stride, &*opts.padding), (&[1, 1][..], &[0, 0][..]));
    // These have no kernel here, so only the types of the arguments are checked.
    assert!(a.try_sum_dim_intlist(0).is_err());
    assert!(a.try_sum_dim_intlist([0, 1]).is_err());
    assert!(a.try_sum_dim_intlist(None::<i64>).is_err());
    assert!(functions::try_avg_pool2d(&a, 2).is_err());
    assert!(functions::try_avg_pool2d(&a, [2, 3]).is_err());
}

#[test]
fn a_new_tensor_goes_to_the_backend_of_its_options() {
    register();
    assert_eq!(functions::empty([2, 3]).numel(), 6);
    let options = EmptyOpts { device: Some("mps:0".parse().unwrap()), ..Default::default() };
    let error = functions::try_empty_opts([2], options).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    assert!(error.message().contains("aten::empty.memory_format"), "{error}");
    assert!(error.message().contains("'mps'"), "{error}");
}

#[test]
fn errors_are_returned_or_shown_at_the_call() {
    let (a, b) = (tensor(&[1.0]), tensor(&[1.0, 2.0]));
    assert_eq!(a.try_add(&b).unwrap_err().kind(), ErrorKind::Runtime);
    let place = std::sync::Arc::new(std::sync::Mutex::new(None));
    let seen = place.clone();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        *seen.lock().unwrap() = info.location().map(|l| (l.file().to_owned(), l.line()));
    }));
    let (line, panic) =
        (line!(), catch_unwind(AssertUnwindSafe(|| a.add(&b))).expect_err("the sizes differ"));
    std::panic::set_hook(previous);
    assert_eq!(panic.downcast_ref::<String>().unwrap(), "the fixture does not broadcast");
    assert_eq!(*place.lock().unwrap(), Some((file!().to_owned(), line)));

    let missing = a.try_sin().unwrap_err();
    assert_eq!(missing.kind(), ErrorKind::NotImplemented);
    assert!(missing.message().contains("aten::sin"), "{missing}");
    let dimname = a.try_softmax_dimname("N").unwrap_err();
    assert_eq!(dimname.kind(), ErrorKind::NotImplemented);
    assert!(dimname.message().contains("softmax.Dimname"), "{dimname}");
}

#[test]
fn the_catalogue_describes_every_operator() {
    let find = |name| ops::OPERATORS.iter().find(|info| info.name == name).unwrap();
    let add = find("add.out");
    assert_eq!(add.rust_name, "add_out");
    assert!(add.kernels.contains(&DispatchKey::CPU) && add.kernels.contains(&DispatchKey::CUDA));
    assert!(add.schema.starts_with("add.out(Tensor self, Tensor other, *, Scalar alpha=1"));
    assert!(find("add.Tensor").tags.contains(&"core"));
    assert!(!find("softmax.Dimname").is_supported);
    assert!(ops::OPERATORS.iter().filter(|info| !info.is_supported).count() >= 60);
}

#[test]
fn gradients_flow_through_the_generated_nodes() {
    let x = leaf(&[0.5, -1.0]);
    let y = x.mul(&x.exp());
    backward(&y, tensor(&[1.0, 1.0]), false).unwrap();
    assert_close(&grad(&x), [0.5f64, -1.0].map(|x| (1.0 + x) * x.exp()));

    // Two uses of one node, a composite operator and a scalar.
    let (a, b) = (leaf(&[2.0, 3.0]), leaf(&[5.0, 7.0]));
    let y = a.mul(&b).square().add_opts(&a, AddOpts { alpha: 3.into() });
    backward(&y, tensor(&[1.0, 1.0]), false).unwrap();
    assert_close(&grad(&a), [2.0 * 2.0 * 25.0 + 3.0, 2.0 * 3.0 * 49.0 + 3.0]);
    assert_close(&grad(&b), [2.0 * 4.0 * 5.0, 2.0 * 9.0 * 7.0]);

    let _no_grad = AutoGradMode::no_grad();
    assert!(!a.mul(&b).requires_grad());
}

#[test]
fn only_the_needed_gradients_are_computed() {
    // Of `a * b` with a constant `b`, only `b` has to be saved.
    let (a, b) = (leaf(&[2.0]), tensor(&[3.0]));
    let y = a.mul(&b);
    a.as_impl().bump_version().unwrap();
    backward(&y, tensor(&[1.0]), false).unwrap();
    assert_eq!(grad(&a), [3.0]);
}

#[test]
fn a_changed_or_released_tensor_stops_the_backward_pass() {
    let x = leaf(&[1.0, 2.0]);
    let y = x.exp();
    let z = y.mul(&y);
    y.mul_(&y);
    let error = backward(&z, tensor(&[1.0, 1.0]), false).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    assert!(error.message().contains("modified by an inplace operation"), "{error}");

    let y = x.exp();
    backward(&y, tensor(&[1.0, 1.0]), true).unwrap();
    backward(&y, tensor(&[1.0, 1.0]), false).unwrap();
    let error = backward(&y, tensor(&[1.0, 1.0]), false).unwrap_err();
    assert!(error.message().contains("a second time"), "{error}");
}

#[test]
fn changes_in_place_are_recorded_and_checked() {
    let x = leaf(&[1.0, 2.0]);
    let error = x.try_mul_(&x).unwrap_err();
    assert!(error.message().contains("a leaf Variable that requires grad"), "{error}");

    let factor = tensor(&[3.0, 4.0]);
    let y = x.exp();
    let version = y.as_impl().current_version().unwrap();
    // `exp` saved its result, which `add_` changes, so this uses a copy.
    let z = y.clone();
    z.mul_(&factor).add_(&x);
    assert_eq!(y.as_impl().current_version().unwrap(), version);
    assert_eq!(z.as_impl().current_version().unwrap(), 2);
    backward(&z, tensor(&[1.0, 1.0]), false).unwrap();
    assert_close(&grad(&x), [3.0 * 1f64.exp() + 1.0, 4.0 * 2f64.exp() + 1.0]);

    let out = tensor(&[0.0, 0.0]);
    let error = functions::try_mul_out(&x, &factor, &out).unwrap_err();
    assert!(error.message().contains("out=..."), "{error}");
}

#[test]
fn views_know_their_base_and_share_its_version() {
    use torch2rust_codegen_fixture::autograd::variable::{CreationMeta, autograd_meta};
    let x = leaf(&[1.0, 2.0, 3.0, 4.0]);
    let y = x.exp();
    let view = y.view([2, 2]);
    let origin = autograd_meta(&view).view().unwrap();
    assert!(std::sync::Arc::ptr_eq(origin.base.as_impl(), y.as_impl()));
    assert_eq!(origin.creation_meta, CreationMeta::Default);
    let repeated = origin.view_func.unwrap()(&tensor(&[0.0; 4])).unwrap();
    assert_eq!(*repeated.sizes(), [2, 2]);
    backward(&view, tensor(&[1.0; 4]).view([2, 2]), false).unwrap();
    assert_close(&grad(&x), [1.0f64, 2.0, 3.0, 4.0].map(f64::exp));
    view.as_impl().bump_version().unwrap();
    assert_eq!(y.as_impl().current_version().unwrap(), 1);

    let parts = y.split(3);
    let origin = autograd_meta(&parts[1]).view().unwrap();
    assert_eq!(origin.creation_meta, CreationMeta::MultiOutputNode);
    let repeated = origin.view_func.unwrap()(&tensor(&[5.0, 6.0, 7.0, 8.0])).unwrap();
    assert_eq!(repeated.to_vec(), [8.0]);
    let _no_grad = AutoGradMode::no_grad();
    let origin = autograd_meta(&y.view([2, 2])).view().unwrap();
    assert_eq!(origin.creation_meta, CreationMeta::NoGradMode);
}

#[test]
fn one_formula_gives_the_gradients_of_several_inputs() {
    let run = |min: &Tensor, max: &Tensor| {
        let x = leaf(&[0.0, 2.0, 9.0]);
        let opts = ClampTensorOpts { min: Some(min), max: Some(max) };
        let y = x.clamp_tensor_opts(opts);
        assert_eq!(y.to_vec(), [1.0, 2.0, 5.0]);
        backward(&y, tensor(&[1.0, 10.0, 100.0]), false).unwrap();
        assert_eq!(grad(&x), [0.0, 10.0, 0.0]);
    };
    let (min, max) = (leaf(&[1.0; 3]), leaf(&[5.0; 3]));
    run(&min, &max);
    assert_eq!((grad(&min), grad(&max)), (vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 100.0]));

    // Without a gradient for `min`, the formula is told not to compute it.
    let (min, max) = (tensor(&[1.0; 3]), leaf(&[5.0; 3]));
    run(&min, &max);
    assert!(min.as_impl().grad().is_none());
    assert_eq!(grad(&max), [0.0, 0.0, 100.0]);
}

#[test]
fn an_operator_without_a_formula_fails_when_a_gradient_arrives() {
    let y = leaf(&[0.0, 2.0]).bernoulli_p(0.5);
    assert!(y.requires_grad());
    let error = backward(&y, tensor(&[1.0, 1.0]), false).unwrap_err();
    assert_eq!(error.message(), "derivative for bernoulli is not implemented");
}
