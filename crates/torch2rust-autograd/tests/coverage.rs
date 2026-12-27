// SPDX-License-Identifier: BSD-3-Clause

//! Nothing is left out of the comparison with PyTorch without a reason that is written here.

mod common;
#[path = "common/mps_pooling.rs"]
mod mps_pooling;
use common::gradients::Setting;
use serde_json::Value;
use torch2rust_autograd::{GradOpts, forward_ad, try_grad_opts};
use torch2rust_parity::Tolerance;
struct Cpu;
impl Setting for Cpu {
    fn known_difference(&self, _: &Value, _: &Value) -> Option<&'static str> {
        None
    }
    fn tolerance(&self, _: &Value, dtype: &str) -> Tolerance {
        Tolerance::cpu(dtype)
    }
}
use std::collections::BTreeSet;
use torch2rust_codegen::rust::naming::takes_dimname;
use torch2rust_codegen::tools::autograd::gen_variable_type::Plan;
use torch2rust_codegen::torchgen::api::autograd::DEFAULT_KEY;
use torch2rust_codegen::{Codegen, Model, Selection};
use torch2rust_parity::Suite;

/// The arguments for whose gradient there is a formula, as `mul.Tensor: self`.
fn formulas() -> (BTreeSet<String>, BTreeSet<String>) {
    let model = Model::load().unwrap();
    let codegen = Codegen::new(&model, &Selection::stage1()).unwrap();
    let mut result = BTreeSet::new();
    let mut forward = BTreeSet::new();
    for operator in &codegen.operators {
        let func = &operator.f.func;
        if func.is_out_fn() || takes_dimname(func) {
            continue;
        }
        let plan = Plan::new(&codegen.differentiability[&func.name], DEFAULT_KEY).unwrap();
        if func.name.to_string() == "max_pool2d_backward" {
            // Hosts without MPS replay this exact auto_linear call. A change
            // to its arguments requires updating the recorded comparison.
            let derivatives = &plan.info.unwrap().forward_derivatives;
            assert_eq!(derivatives.len(), 1);
            assert_eq!(
                derivatives[0].formula,
                "at::max_pool2d_backward(grad_output_t, self_t, kernel_size, stride, padding, dilation, ceil_mode)"
            );
        }
        if plan.requires_derivative && plan.node().is_some() {
            if plan.info.is_some_and(|i| !i.forward_derivatives.is_empty()) {
                forward.insert(func.name.to_string());
            }
            let name = |argument: &str| format!("{}: {argument}", func.name);
            result.extend(plan.args_with_derivatives.iter().map(|(argument, _)| name(argument)));
        }
    }
    (result, forward)
}

/// The general coverage check can be satisfied by a single joint derivative.
/// Also require a real gradient from each input alone for every reduction.
fn check_loss_partials(calls: &[Value], records: &[Value]) {
    let mut checked = BTreeSet::new();
    for (call, record) in calls.iter().zip(records) {
        let Some([arg]) = call["requires_grad"].as_array().map(Vec::as_slice) else { continue };
        let op = call["op"].as_str().unwrap();
        let arg = arg.as_str().unwrap();
        let Some(reduction) = call["args"]["reduction"].as_i64() else { continue };
        if !record["first"][arg].is_array() || record["second"].get(arg).is_none() {
            continue;
        }
        let tangent = &record["tangents"];
        if matches!(op, "huber_loss_backward" | "soft_margin_loss_backward") {
            if tangent["error"] != "NotImplementedError" {
                continue;
            }
        } else if !tangent[0].is_array() {
            continue;
        }
        checked.insert((op.to_owned(), arg, reduction));
    }
    for name in ["binary_cross_entropy", "smooth_l1_loss", "huber_loss", "soft_margin_loss"] {
        for backward in [false, true] {
            let op = if backward { format!("{name}_backward") } else { name.to_owned() };
            let mut args = vec!["self"];
            if name != "soft_margin_loss" {
                args.push("target");
            }
            if backward {
                args.push("grad_output");
            }
            for arg in args {
                for reduction in 0..=2 {
                    assert!(
                        checked.contains(&(op.clone(), arg, reduction)),
                        "missing isolated derivative of {op} for {arg}, reduction={reduction}"
                    );
                }
            }
        }
    }
}

/// The arguments that got a gradient in the suite.
fn compared(
    rejected: &mut BTreeSet<String>,
) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
    let mut result = complex_gradients();
    result.extend(linear_gradients());
    let mut second: BTreeSet<_> =
        result.iter().map(|x| x.split_once(':').unwrap().0.to_owned()).collect();
    let mut forward = second.clone();
    let ctc = cuda_ctc_gradients();
    second.extend(ctc.iter().map(|x| x.split_once(':').unwrap().0.to_owned()));
    result.extend(ctc);
    let recurrent = recurrent_gradients();
    second.extend(recurrent.iter().map(|x| x.split_once(':').unwrap().0.to_owned()));
    result.extend(recurrent);
    let mut counts = [0usize; 3];
    for case in Suite::load("autograd_ops").cases {
        common::gradients::compare(&case, &Cpu);
        let records: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
        let calls = case.args["calls"].as_array().unwrap();
        if case.name == "losses" {
            check_loss_partials(calls, &records);
        }
        for (call, record) in calls.iter().zip(&records) {
            let op = call["op"].as_str().unwrap().trim_end_matches(".default");
            if common::gradients::known_difference(call, record).is_some()
                || (case.name == "variants" && !common::gradients::exists(call))
            {
                continue;
            }
            // The MPS family runs these same descriptors on Metal. The
            // macOS reference wheel also lacks the CPU MKLDNN entry point.
            if case.name == "backend_convolutions" && record.get("error").is_some() {
                let message = record["message"].as_str().unwrap();
                match op {
                    "_mps_convolution"
                    | "_mps_convolution_transpose"
                    | "mps_convolution_backward" => {
                        assert_eq!(record["error"], "NotImplementedError");
                        assert!(
                            message.contains(&format!("'aten::{op}'")) && message.contains("'CPU'")
                        );
                    }
                    "mkldnn_convolution" if cfg!(target_os = "macos") => {
                        assert_eq!(record["error"], "RuntimeError");
                        assert_eq!(
                            message,
                            "mkldnn_convolution_forward: ATen not compiled with MKLDNN support"
                        );
                    }
                    _ => panic!("unexpected CPU error in {op}: {message}"),
                }
                for name in call["requires_grad"].as_array().unwrap() {
                    rejected.insert(format!("{op}: {}", name.as_str().unwrap()));
                }
                continue;
            }
            // These names only dispatch on CUDA. The CPU comparison above
            // must reproduce PyTorch's rejection of this exact operator.
            // gpu_cuda.py requires numerical gradients for all the same
            // arguments before the GPU family can pass.
            if case.name == "vendor_convolutions" {
                assert_eq!(record["error"], "NotImplementedError");
                let message = record["message"].as_str().unwrap();
                assert!(message.contains(&format!("'aten::{op}'")) && message.contains("'CPU'"));
                for name in call["requires_grad"].as_array().unwrap() {
                    rejected.insert(format!("{op}: {}", name.as_str().unwrap()));
                }
                continue;
            }
            // Count an unsupported derivative only after comparing the actual
            // error with PyTorch for that argument alone. A missing case still fails.
            if matches!(
                op,
                "_cdist_backward"
                    | "_pdist_backward"
                    | "geqrf"
                    | "embedding_renorm_"
                    | "_embedding_bag_backward"
                    | "_embedding_bag_dense_backward"
            ) && record["first"]["error"] == "NotImplementedError"
                && record["first"]["message"]
                    == format!(
                        "the derivative for '{}' is not implemented.",
                        op.strip_suffix('_').unwrap_or(op)
                    )
                && let Some([arg]) = call["requires_grad"].as_array().map(Vec::as_slice)
            {
                rejected.insert(format!("{op}: {}", arg.as_str().unwrap()));
            }
            if record.get("second").is_some() {
                second.insert(op.to_owned());
            }
            let ts = record["tangents"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|t| t.is_array())
                .count();
            if ts > 0 {
                forward.insert(op.to_owned());
            }
            counts[2] += ts;
            for (i, key) in ["first", "second"].iter().enumerate() {
                counts[i] += record[*key]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter(|(_, v)| v.is_array())
                    .count();
            }
            let first = record["first"].as_object().into_iter().flatten();
            for (argument, _) in first.filter(|(_, grad)| grad.is_array()) {
                let argument = argument.split('.').next().unwrap();
                result.insert(format!("{op}: {argument}"));
            }
        }
    }
    println!("CPU tensors compared (first, second, forward): {counts:?}");
    mps_pooling::compare();
    result.insert("max_pool2d_backward: self".to_owned());
    rejected.insert("max_pool2d_backward: grad_output".to_owned());
    second.insert("max_pool2d_backward".to_owned());
    forward.insert("max_pool2d_backward".to_owned());
    (result, second, forward)
}

#[test]
fn every_formula_is_compared_with_pytorch() {
    let (formulas, required_forward) = formulas();
    let mut rejected = BTreeSet::new();
    let (compared, second, forward) = compared(&mut rejected);
    println!("Verified errors for unsupported derivatives: {rejected:?}");
    println!("{} formulas", formulas.len());
    let expected = [
        // These two formulas raise NotImplementedError. The distributions and dropout_variants
        // cases compare the errors, and test_gamma_second_derivative checks the whole graph.
        "_standard_gamma_grad: self",
        "native_dropout_backward: mask",
        // Native depthwise convolutions have no CPU kernels in PyTorch.
        // gpu_autograd_ops.native_convolutions carries these calls to CUDA.
        "_conv_depthwise2d: self",
        "_conv_depthwise2d: weight",
        "_conv_depthwise2d: bias",
        "conv_depthwise3d: self",
        "conv_depthwise3d: weight",
        "conv_depthwise3d: bias",
        // GPU-only. test_fused_dropout_gradients compares both derivatives for the realized mask.
        "_fused_dropout: self",
        // _conj_copy only accepts complex inputs and refuses autograd on
        // its complex output. test_conjugate_copy checks the actual error.
        "_conj_copy: self",
        // derivatives.yaml defines no derivative for the shape parameter
        // of either incomplete gamma function or the order of zeta.
        "igamma: self",
        "igamma_: self",
        "igammac_: self",
        "igammac: self",
        "special_zeta: self",
        "special_zeta.other_scalar: self",
        // PyTorch defines these in-place derivatives solely to raise an error.
        // test_inplace_inverse_hyperbolic compares that error on both implementations.
        // Both derivatives intentionally raise, checked by test_nextafter_backward.
        "nextafter_: self",
        "nextafter_: other",
        "nextafter: self",
        "nextafter: other",
        "acosh_: self",
        "asinh_: self",
        "atanh_: self",
        // PyTorch refuses reverse mode here. complex_gradients checks the error and tangent.
        "view_as_complex_copy: self",
        // PyTorch declares only not_implemented for these inputs. distinct_values
        // compares the backward errors and test_reduction_order.py checks the Python calls.
        "_unique: self",
        "_unique2: self",
        "unique_dim: self",
        "unique_consecutive: self",
        "unique_dim_consecutive: self",
        // These formulas only say that there is no gradient, or return none.
        "native_layer_norm_backward: bias",
        "native_layer_norm_backward: mean",
        "native_layer_norm_backward: rstd",
        "native_batch_norm_backward: save_mean",
        "native_batch_norm_backward: save_invstd",
        // PyTorch has no kernel for these, only an error for the backends from outside that do not bring
        // one. `gradcheck.rs` covers them.
        "convolution_overrideable: input",
        "convolution_overrideable: weight",
        "convolution_overrideable: bias",
        "convolution_backward_overrideable: grad_output",
        "convolution_backward_overrideable: input",
        "convolution_backward_overrideable: weight",
        // Only GPUs use this one, in `scaled_dot_product_attention`. `gpu.rs` compares it there.
        "_scaled_dot_product_efficient_attention: query",
        "_scaled_dot_product_efficient_attention: key",
        "_scaled_dot_product_efficient_attention: value",
        "_scaled_dot_product_efficient_attention: attn_bias",
    ];
    let missing: Vec<_> = formulas
        .difference(&compared)
        .filter(|x| !expected.contains(&x.as_str()) && !rejected.contains(*x))
        .collect();
    assert!(missing.is_empty(), "{} are missing: {missing:#?}", missing.len());
    let operators: BTreeSet<_> = formulas
        .iter()
        .filter(|arg| !expected.contains(&arg.as_str()) && !rejected.contains(*arg))
        .map(|x| x.split_once(':').unwrap().0.to_owned())
        .collect();
    let missing: Vec<_> = operators.difference(&second).collect();
    assert!(missing.is_empty(), "no second derivative comparison: {missing:?}");
    let missing: Vec<_> =
        required_forward.intersection(&operators).filter(|op| !forward.contains(*op)).collect();
    assert!(missing.is_empty(), "no forward derivative comparison: {missing:?}");
}

/// Check the formulas with independent real and imaginary cotangents. The same cases
/// contribute to coverage only after their gradients have passed.
fn complex_gradients() -> BTreeSet<String> {
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_parity::{
        Tolerance,
        tensors::{assert_close, tensor},
    };
    torch2rust_cpu::register();
    torch2rust_autograd::register();
    let mut checked = BTreeSet::new();
    for case in Suite::load("complex_grad").cases {
        let x = tensor(&case.inputs["x"]).requires_grad_();
        let direction = tensor(&case.inputs["direction"]);
        let apply = |x: &Tensor| {
            let z = ops::view_as_complex::call(x).unwrap();
            let result = match case.op.as_str() {
                "_fft_r2c" => ops::_fft_r2c::call(x, &[0, 1], 1, true).unwrap(),
                "_fft_c2c" => ops::_fft_c2c::call(&z, &[0], 2, false).unwrap(),
                "_fft_c2r" => ops::_fft_c2r::call(&z, &[0], 1, 3).unwrap(),
                "_conj" => z._conj(),
                "_neg_view" => z._neg_view(),
                "_conj_physical" => z._conj_physical(),
                "conj_physical_" => z.clone().conj_physical_(),
                "sgn_" => z.clone().sgn_(),
                "sgn" => z.sgn(),
                "angle" => z.angle(),
                "view_as_real" => ops::view_as_real::call(&z).unwrap(),
                "view_as_complex" => z,
                "view_as_real_copy" => ops::view_as_real_copy::call(&z).unwrap(),
                "view_as_complex_copy" => ops::view_as_complex_copy::call(x).unwrap(),
                "complex" => ops::complex::call(&x.select(1, 0), &x.select(1, 1)).unwrap(),
                "polar" => ops::polar::call(&x.select(1, 0), &x.select(1, 1)).unwrap(),
                other => panic!("{other}"),
            };
            if result.is_complex() {
                ops::view_as_real::call(&result.resolve_conj().resolve_neg()).unwrap()
            } else {
                result
            }
        };
        if case.op == "view_as_complex_copy" {
            let error = ops::view_as_complex_copy::call(&x).unwrap_err();
            assert!(error.message().contains("does not support automatic differentiation"));
            let _level = forward_ad::dual_level();
            let dual = forward_ad::make_dual(&x.detach(), &direction);
            let tangent = forward_ad::unpack_dual(&apply(&dual)).1.unwrap();
            assert_close(&case.name, &tangent, &case.outputs[0], Tolerance::cpu("float64"));
            continue;
        }
        let result = apply(&x);
        let n = result.numel();
        let weights: Vec<_> = (0..n).map(|i| i as f64 / n as f64 + 0.5).collect();
        let weights = Tensor::from_slice(&weights, &result.sizes()[..]);
        let loss = result.mul(&weights).sum();
        let inputs = std::slice::from_ref(&x);
        let first =
            try_grad_opts(&[loss], inputs, GradOpts { create_graph: true, ..Default::default() })
                .unwrap()
                .remove(0)
                .unwrap();
        let second = if first.requires_grad() {
            torch2rust_autograd::grad(&[first.mul(&direction).sum()], inputs).remove(0)
        } else {
            ops::zeros_like::call(&x, None, None, None, None, None).unwrap()
        };
        let _level = forward_ad::dual_level();
        let dual = forward_ad::make_dual(&x.detach(), &direction);
        let tangent = forward_ad::unpack_dual(&apply(&dual)).1.unwrap();
        for (v, reference) in [&first, &second, &tangent].into_iter().zip(&case.outputs) {
            assert_close(&case.name, v, reference, Tolerance::cpu("float64"));
        }
        // Each pair of real coordinates is one complex128 input.
        let eps = 1e-6;
        let step = direction.mul_scalar(eps);
        let numerical = apply(&x.add(&step)).sub(&apply(&x.sub(&step))).div_scalar(2. * eps);
        assert_close(&case.name, &numerical, &case.outputs[2], Tolerance::cpu("float64"));
        let args: &[&str] = match case.op.as_str() {
            "complex" => &["real", "imag"],
            "polar" => &["abs", "angle"],
            _ => &["self"],
        };
        for arg in args {
            checked.insert(format!("{}: {arg}", case.op));
        }
    }
    checked
}

/// Exercise the manual derivative of both CUDA-only schemas against the
/// normalized PyTorch CTC reference even when CUDA is unavailable.
fn cuda_ctc_gradients() -> BTreeSet<String> {
    use torch2rust_parity::tensors::{assert_close, tensor};
    torch2rust_cpu::register();
    torch2rust_autograd::register();
    let mut checked = BTreeSet::new();
    for case in Suite::load("cuda_ctc").cases {
        let grad = tensor(&case.inputs["grad"]).requires_grad_();
        let direction = tensor(&case.inputs["x"]);
        let labels = tensor(&case.inputs["labels"]);
        let times = tensor(&case.inputs["times"]);
        let sizes = tensor(&case.inputs["sizes"]);
        let (loss, raw) = torch2rust_aten::native::cuda_ctc::costs_and_gradient(
            &direction, &labels, &times, &sizes,
        )
        .unwrap();
        let tol = Tolerance::cpu("float32");
        assert_close("costs", &loss, &case.outputs[0], tol);
        assert_close("raw gradient", &raw, &case.outputs[1], tol);
        let result = torch2rust_autograd::functions_manual::_cudnn_ctc_loss_backward(
            &grad, &loss, &raw, false,
        )
        .unwrap();
        assert_close(&case.name, &result, &case.outputs[2], Tolerance::cpu("float32"));
        result.try_mul(&direction).unwrap().sum().backward();
        assert_close(
            &case.name,
            &grad.grad().unwrap(),
            &case.outputs[3],
            Tolerance::cpu("float32"),
        );
        let name = if case.name == "tensor" { "_cudnn_ctc_loss.Tensor" } else { "_cudnn_ctc_loss" };
        checked.insert(format!("{name}: log_probs"));
    }
    checked
}

/// Exercise the actual device formulas on CPU tensors, including the saved workspace.
/// Only the arithmetic is shared. Device dispatch is checked by the GPU suites.
fn recurrent_gradients() -> BTreeSet<String> {
    use torch2rust_aten::{
        Tensor,
        functions::ones_like,
        native::{rnn_cell as cell, rnn_ops as seq},
    };
    use torch2rust_parity::tensors::{assert_close, tensor};

    torch2rust_cpu::register();
    torch2rust_autograd::register();
    let mut checked = BTreeSet::new();
    for case in Suite::load("recurrent_grad").cases {
        let op = case.op.as_str();
        let n = case.outputs.len() / 3;
        let xs: Vec<_> = case.outputs[..n].iter().map(|t| tensor(t).requires_grad_()).collect();
        let (first, names): (Vec<Tensor>, &[&str]) = if op == "mkldnn_rnn_layer" {
            use torch2rust_aten::native::mkldnn_rnn::{
                mkldnn_rnn_layer, mkldnn_rnn_layer_backward,
            };
            let [x, w, r, bi, bh, h, c] = xs.as_slice() else {
                panic!("expected seven LSTM inputs")
            };
            let (y, hy, cy, workspace) = mkldnn_rnn_layer(
                x,
                w,
                r,
                bi,
                bh,
                h,
                c,
                true,
                &[],
                2,
                3,
                1,
                true,
                false,
                false,
                true,
            )
            .unwrap();
            let (dx, dw, dr, dbi, dbh, dh, dc) = mkldnn_rnn_layer_backward(
                x,
                w,
                r,
                bi,
                bh,
                h,
                c,
                &y,
                &hy,
                &cy,
                Some(&ones_like(&y)),
                Some(&ones_like(&hy)),
                Some(&ones_like(&cy)),
                true,
                2,
                3,
                1,
                true,
                true,
                false,
                &[],
                false,
                &workspace.unwrap(),
            )
            .unwrap();
            (
                [dx, dw, dr, dbi, dbh, dh, dc].into_iter().map(Option::unwrap).collect(),
                &["input", "weight0", "weight1", "weight2", "weight3", "hx_", "cx_"],
            )
        } else if op == "_lstm_mps" {
            let hx = &xs[1..3];
            let weights = &xs[3..];
            let (y, h, c, z, cs, inter) =
                seq::_lstm_mps(&xs[0], hx, weights, true, 2, 0.0, true, false, false).unwrap();
            let (dx, dh, dw) = seq::lstm_mps_backward(
                Some(&ones_like(&y)),
                Some(&ones_like(&h)),
                Some(&ones_like(&c)),
                &z,
                &cs,
                &xs[0],
                &inter,
                hx,
                weights,
                true,
                2,
                0.0,
                true,
                false,
                false,
            )
            .unwrap();
            (std::iter::once(dx).chain(dh).chain(dw).collect(), &["input", "hx", "params"])
        } else {
            let (x, h, s, bi, bh) = (&xs[0], &xs[1], &xs[2], Some(&xs[3]), Some(&xs[4]));
            let grad = ones_like(s);
            let (result, state) = if op == "_thnn_fused_lstm_cell" {
                let (_, cy, work) = cell::_thnn_fused_lstm_cell(x, h, s, bi, bh).unwrap();
                let (g, c, b) = cell::_thnn_fused_lstm_cell_backward_impl(
                    Some(&grad),
                    Some(&grad),
                    s,
                    &cy,
                    &work,
                    true,
                )
                .unwrap();
                ((g.clone(), g, c, b.clone(), b), "cx")
            } else {
                assert_eq!(op, "_thnn_fused_gru_cell");
                let (_, work) = cell::_thnn_fused_gru_cell(x, h, s, bi, bh).unwrap();
                (cell::_thnn_fused_gru_cell_backward(&grad, &work, true).unwrap(), "hx")
            };
            let (a, b, c, d, e) = result;
            let names: &[&str] = if state == "cx" {
                &["input_gates", "hidden_gates", "cx", "input_bias", "hidden_bias"]
            } else {
                &["input_gates", "hidden_gates", "hx", "input_bias", "hidden_bias"]
            };
            ([a, b, c, d, e].into_iter().map(Option::unwrap).collect(), names)
        };
        let sums: Vec<_> = first.iter().map(|g| g.sum()).collect();
        let second = try_grad_opts(&sums, &xs, GradOpts::default()).unwrap();
        assert_eq!(first.len(), n);
        assert_eq!(second.len(), n);
        for (actual, reference) in
            first.iter().chain(second.iter().map(|x| x.as_ref().unwrap())).zip(&case.outputs[n..])
        {
            assert_close(op, actual, reference, Tolerance::cpu("float64"));
        }
        checked.extend(names.iter().map(|name| format!("{op}: {name}")));
    }
    checked
}

/// Only MPS dispatches dense linear_backward. Run its tensor operations on
/// CPU here and compare with the derivatives of PyTorch CPU linear.
fn linear_gradients() -> BTreeSet<String> {
    use torch2rust_aten::{expand_utils::sum_to, native::linear::linear_backward};
    use torch2rust_autograd::{functions_manual::linear_double_backward, grad};
    use torch2rust_parity::tensors::{assert_close, tensor};
    torch2rust_cpu::register();
    torch2rust_autograd::register();
    let mut checked = BTreeSet::new();
    for case in Suite::load("linear_backward").cases {
        let [x, dy, w] = ["x", "dy", "w"].map(|k| tensor(&case.inputs[k]));
        let inputs = ["dx", "dw", "db"].map(|k| tensor(&case.inputs[k]).requires_grad_());
        let (dx, dw, db) = linear_backward(&x, &dy, &w, [true; 3]).unwrap();
        let grads = inputs.each_ref().map(|t| Some(t.shallow_clone()));
        let (gx, gy, gw) = linear_double_backward(&grads, &x, &dy, &w).unwrap();
        // The engine normally sums leading batch dimensions of a weight gradient.
        let gw = sum_to(&gw.unwrap(), &w.sizes()).unwrap();
        let second = [gx.unwrap(), gy.unwrap(), gw];
        let third = grad(&second.each_ref().map(|t| t.sum()), &inputs);
        let first = [dx.unwrap(), dw.unwrap(), db.unwrap()];
        let values = first.iter().chain(&second).chain(&third);
        assert_eq!(case.outputs.len(), 9);
        assert_eq!(third.len(), 3);
        for (value, expected) in values.zip(&case.outputs) {
            assert_close(&case.name, value, expected, Tolerance::cpu("float64"));
        }
        for arg in ["self", "grad_output", "weight"] {
            checked.insert(format!("linear_backward: {arg}"));
        }
    }
    checked
}
