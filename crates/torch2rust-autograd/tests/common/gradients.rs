// SPDX-License-Identifier: BSD-3-Clause

//! Computes the gradients of the calls in `tests/parity/suites/autograd_ops.py` and compares them with
//! those of PyTorch.

use super::grad_fn_name;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::{BackwardOpts, GradOpts, forward_ad, try_backward_opts, try_grad_opts};
use torch2rust_c10::{Device, DeviceType, Error, Result};
use torch2rust_parity::boxed::{Arguments, IValue, pattern};
use torch2rust_parity::calls::{call_operator, gives_nan_for_a_causal_mask, has_mixed_types};
use torch2rust_parity::tensors::data;
use torch2rust_parity::{Case, Tolerance};

/// Where the calls run and what counts as right.
pub trait Setting {
    fn device(&self) -> Device {
        DeviceType::CPU.into()
    }

    /// Why the result differs from PyTorch on purpose, if it does.
    fn known_difference(&self, call: &Value, expected: &Value) -> Option<&'static str>;

    /// Like [`Setting::known_difference`], when it depends on the error on this side.
    fn accepts(&self, _call: &Value, _error: &Error) -> bool {
        false
    }

    fn tolerance(&self, call: &Value, dtype: &str) -> Tolerance;
}

/// Differences that do not depend on the kernels.
pub fn known_difference(call: &Value, expected: &Value) -> Option<&'static str> {
    let message = |stage: &str| expected[stage]["message"].as_str().unwrap_or("");
    match call["op"].as_str().unwrap() {
        // The original combines two conditions in the memory of the first, which is too small when only
        // the second limit is broadcast. The gradient exists.
        "clamp.Tensor" if message("first").contains("doesn't match the broadcast shape") => {
            Some("the original fails to broadcast a condition")
        }
        // Without elements, the original gives the product the shape of `self`, and then its own
        // formula rejects that. Here the result has the shape of the product.
        "addmv" if call["args"]["mat"]["size"].as_array().unwrap().contains(&0.into()) => {
            Some("the result of the original has the wrong shape")
        }
        // Every other operator with an output refuses arguments that need a gradient. The original
        // fails only in the backward pass here.
        "silu_backward.grad_input" => Some("it fails before the backward pass"),
        // `batchnorm_double_backward` forgets that there can be a bias without a weight. It passes an
        // undefined tensor on, or returns it as the gradient.
        op if op.contains("batch_norm") && call["args"]["weight"].is_null() => {
            let is_undefined = |stage: &str| message(stage).contains("proper Tensor");
            let is_wrong = op == "native_batch_norm_backward"
                && call["args"]["output_mask"][2] == true
                && expected["first"]["grad_out"].is_null();
            (is_undefined("first") || is_undefined("second") || is_wrong)
                .then_some("the original forgets a bias without a weight")
        }
        // Only some paths of the original look at the types.
        op if op.contains("conv") && has_mixed_types(call) && expected.get("error").is_none() => {
            Some("a convolution takes tensors of one type")
        }
        // The original takes the weight as the model for the gradient of the bias, also if there is none.
        "group_norm" | "native_group_norm"
            if is_bias_alone(call) && expected["first"]["error"].is_string() =>
        {
            Some("the original has no gradient for a bias without a weight")
        }
        // The first derivative of this operator is the second one of layer norm; see `check`.
        "native_layer_norm_backward" if is_bias_alone(call) => {
            Some("the original forgets the bias if there is no weight")
        }
        _ if gives_nan_for_a_causal_mask(call) => Some("the original computes 0 * infinity"),
        _ => None,
    }
}

/// Whether the call normalizes with a bias but without a weight, which no module does.
fn is_bias_alone(call: &Value) -> bool {
    call["args"]["weight"].is_null() && !call["args"]["bias"].is_null()
}

/// Whether the second derivative of the original is of no use.
fn has_no_second_reference(call: &Value) -> bool {
    let op = call["op"].as_str().unwrap();
    let sizes = call["args"]["input"]["size"].as_array();
    // It only prepares the gradient of the bias if there is a weight. Then it fails, or leaves a part
    // out. `gradcheck.rs` compares ours with differences.
    (op.ends_with("layer_norm") && is_bias_alone(call))
        // Images without elements have a deviation of NaN. Whether that reaches a sum of nothing depends
        // on the order of the factors.
        || (op.ends_with("group_norm") && sizes.is_some_and(|sizes| sizes.contains(&0.into())))
}

/// Whether the same operators compute the result as in the original.
fn has_same_nodes(call: &Value, device: Device) -> bool {
    if call["op"] == "scaled_dot_product_attention" && !device.is_cpu() {
        // The original has a kernel for all of it only on CUDA.
        return false;
    }
    if device.is_cuda() && call["op"].as_str().unwrap().contains("batch_norm") {
        // The original has another operator there if cuDNN can compute it.
        return false;
    }
    // The first has a formula of its own here, which needs no look at the elements. The second has none,
    // and the original numbers its results without those that nobody wants.
    // Here the third uses the gradients of a convolution and no transposed ones.
    let others = ["cumprod_backward", "native_group_norm_backward", "_convolution_double_backward"];
    !others.contains(&call["op"].as_str().unwrap())
}

/// `weight` in the suite.
fn weight(output: &Tensor, period: usize) -> Tensor {
    let count = output.numel() as usize;
    let values = (0..count).map(|i| pattern(i, output.dtype(), period).to::<f64>().unwrap());
    let flat = Tensor::from_slice(&values.collect::<Vec<_>>(), [count as i64]);
    flat.reshape(&output.sizes()[..]).to((output.dtype(), output.device()))
}

type Leaves = BTreeMap<String, Tensor>;

/// Makes the call with leaves as its arguments. Returns the leaves and the results. The operator must
/// exist.
fn forward(call: &Value, device: Device) -> Result<(Leaves, Vec<Tensor>)> {
    evaluate(call, device, false)
}

fn evaluate(call: &Value, device: Device, dual: bool) -> Result<(Leaves, Vec<Tensor>)> {
    let name = call["op"].as_str().unwrap();
    let is_inplace = name.split('.').next().unwrap().ends_with('_');
    let wanted: Vec<&str> = call["requires_grad"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    let leaves = RefCell::new(Leaves::new());
    let prepare = |argument: &str, tensor: Tensor| {
        if argument == "tensor_indices_or_sections" {
            // They have to be on the CPU, wherever the other tensor is.
            return Ok(tensor.to(DeviceType::CPU));
        }
        if !wanted.contains(&argument) {
            return Ok(tensor);
        }
        if dual {
            return forward_ad::try_make_dual(&tensor, &weight(&tensor, 29));
        }
        let leaf = ops::requires_grad_::call(&tensor, true)?;
        leaves.borrow_mut().insert(argument.to_owned(), leaf.shallow_clone());
        if is_inplace && argument == "self" { ops::clone::call(&leaf, None) } else { Ok(leaf) }
    };
    let arguments = Arguments::new(&call["args"], device).with_prepare(&prepare);
    let results = {
        // The tests run at the same time and share the default generator. Between the seed and the
        // operator, no other test may draw from it.
        static TURN: Mutex<()> = Mutex::new(());
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        torch2rust_aten::manual_seed(1);
        call_operator(name, &arguments)
    };
    let results = results.unwrap_or_else(|| panic!("no operator {name}"))?;
    drop(arguments);
    let tensors = results.into_iter().filter_map(|result| match result {
        IValue::Tensor(tensor) => Some(tensor),
        _ => None,
    });
    let tensors = tensors.collect();
    Ok((leaves.into_inner(), tensors))
}

const ROOT_PERIOD: usize = 19;

fn roots_of(results: Vec<Tensor>) -> (Vec<Tensor>, Vec<Option<Tensor>>) {
    let roots: Vec<Tensor> = results.into_iter().filter(Tensor::requires_grad).collect();
    let weights = roots.iter().map(|root| Some(weight(root, ROOT_PERIOD))).collect();
    (roots, weights)
}

fn first(leaves: &Leaves, results: Vec<Tensor>) -> Result<Vec<Option<Tensor>>> {
    let (roots, weights) = roots_of(results);
    let opts = BackwardOpts { grad_tensors: Some(&weights), ..BackwardOpts::default() };
    try_backward_opts(&roots, opts)?;
    Ok(leaves.values().map(Tensor::grad).collect())
}

/// The gradients once more, and the gradients of them.
fn second(leaves: &Leaves, results: Vec<Tensor>) -> Result<[Vec<Option<Tensor>>; 2]> {
    let (roots, weights) = roots_of(results);
    let inputs: Vec<Tensor> = leaves.values().map(Tensor::shallow_clone).collect();
    let opts = GradOpts {
        grad_outputs: Some(&weights),
        create_graph: true,
        allow_unused: Some(true),
        ..GradOpts::default()
    };
    let first = try_grad_opts(&roots, &inputs, opts)?;
    let roots: Vec<Tensor> =
        first.iter().flatten().filter(|grad| grad.requires_grad()).cloned().collect();
    if roots.is_empty() {
        return Ok([first, vec![None; inputs.len()]]);
    }
    let weights: Vec<_> = roots.iter().map(|root| Some(weight(root, 23))).collect();
    let opts =
        GradOpts { grad_outputs: Some(&weights), allow_unused: Some(true), ..GradOpts::default() };
    let second = try_grad_opts(&roots, &inputs, opts)?;
    Ok([first, second])
}

/// What went wrong with a call.
struct Wrong {
    what: String,
    error: Option<Error>,
}

impl Wrong {
    fn new(what: impl Into<String>) -> Wrong {
        Wrong { what: what.into(), error: None }
    }
}

fn check_error<T>(
    stage: &str,
    result: Result<T>,
    record: &Value,
) -> std::result::Result<(), Wrong> {
    let expected = &record["error"];
    match result {
        Ok(_) => Err(Wrong::new(format!("{stage}: no {expected}"))),
        Err(error) if error.kind().python_name() == expected.as_str().unwrap() => Ok(()),
        Err(error) => {
            let what = format!("{stage}: {} instead of {expected}", error.kind().python_name());
            Err(Wrong { what, error: Some(error) })
        }
    }
}

fn succeed<T>(stage: &str, result: Result<T>) -> std::result::Result<T, Wrong> {
    result.map_err(|error| Wrong {
        what: format!("{stage}: unexpected {}", error.kind().python_name()),
        error: Some(error),
    })
}

/// Compares gradients with those of the record, which refers to the outputs of the case.
fn check_grads(
    stage: &str,
    case: &Case,
    call: &Value,
    grads: &[Option<Tensor>],
    expected: &Value,
    interpolation_root: Option<&Tensor>,
    setting: &dyn Setting,
) -> std::result::Result<(), Wrong> {
    let expected = expected.as_object().unwrap();
    for ((name, expected), grad) in expected.iter().zip(grads) {
        let place = format!("{stage} of {name}");
        let (grad, expected) = match (grad, expected.as_array()) {
            (None, None) => continue,
            (Some(grad), Some(expected)) => (grad, expected),
            (Some(grad), None) => {
                let zeros = data(grad).to_f64().iter().all(|x| *x == 0.0);
                let kind = if zeros { "zeros" } else { "a gradient" };
                return Err(Wrong::new(format!("{place}: {kind} instead of None")));
            }
            (None, Some(_)) => {
                return Err(Wrong::new(format!("{place}: None instead of a gradient")));
            }
        };
        let expected = &case.outputs[expected[0].as_u64().unwrap() as usize];
        let has_float32 = call["args"].to_string().contains("float32");
        // A computation is as exact as its least exact argument.
        let dtype = if has_float32 { "float32" } else { expected.dtype.as_str() };
        let actual = data(grad);
        let tolerance = setting.tolerance(call, dtype);
        if let Err(why) = actual.check(expected, tolerance) {
            if let Some(root) = interpolation_root
                && torch2rust_parity::interpolation::gradient(
                    call,
                    &data(&weight(root, ROOT_PERIOD)),
                    &actual,
                    expected,
                    tolerance,
                )
            {
                continue;
            }
            return Err(Wrong::new(format!("{place}: {why}")));
        }
    }
    Ok(())
}

fn check(
    case: &Case,
    call: &Value,
    expected: &Value,
    setting: &dyn Setting,
) -> std::result::Result<(), Wrong> {
    let device = setting.device();
    if let Some(reference) = expected.get("tangents") {
        static LEVEL: Mutex<()> = Mutex::new(());
        let _turn = LEVEL.lock().unwrap_or_else(PoisonError::into_inner);
        let _level = forward_ad::dual_level();
        let result = evaluate(call, device, true);
        if reference.is_object() {
            check_error("forward AD", result, reference)?;
        } else {
            let (_, outputs) = succeed("forward AD", result)?;
            let refs = reference.as_array().unwrap();
            if refs.len() != outputs.len() {
                return Err(Wrong::new("forward AD: different output count"));
            }
            for (i, (output, index)) in outputs.iter().zip(refs).enumerate() {
                let (_, tangent) = succeed("unpack", forward_ad::try_unpack_dual(output))?;
                match (tangent, index.as_array()) {
                    (None, None) => {}
                    (Some(t), Some(slot)) => {
                        let expected = &case.outputs[slot[0].as_u64().unwrap() as usize];
                        data(&t)
                            .check(expected, setting.tolerance(call, &expected.dtype))
                            .map_err(|e| Wrong::new(format!("forward AD output {i}: {e}")))?;
                    }
                    (Some(_), None) => {
                        return Err(Wrong::new(format!("forward AD output {i}: expected None")));
                    }
                    (None, Some(_)) => {
                        return Err(Wrong::new(format!("forward AD output {i}: missing tangent")));
                    }
                }
            }
        }
    }
    if expected.get("error").is_some() {
        let result = forward(call, device).and_then(|v| {
            torch2rust_aten::synchronize(device)?;
            Ok(v)
        });
        return check_error("forward", result, expected);
    }
    let (leaves, results) = succeed("forward", forward(call, device))?;
    let nodes: Vec<Value> = results
        .iter()
        .map(|result| {
            serde_json::json!([result.requires_grad(), grad_fn_name(result), result.output_nr()])
        })
        .collect();
    if has_same_nodes(call, device) && Value::from(nodes.clone()) != expected["outputs"] {
        return Err(Wrong::new(format!("nodes: {} differs", Value::from(nodes))));
    }
    let Some(expected_first) = expected.get("first") else { return Ok(()) };
    // Keep the root geometry for the independent check of the two first
    // derivatives. Second derivatives still use the ordinary comparison.
    let interpolation_root = match results.as_slice() {
        [root]
            if device.is_cuda()
                && call["op"].as_str().is_some_and(|op| op.starts_with("upsample_"))
                && root.dtype().is_reduced_floating_type() =>
        {
            Some(root.shallow_clone())
        }
        _ => None,
    };
    let grads = first(&leaves, results);
    if expected_first["error"].is_string() {
        // A device bounds check completes at synchronization. Consume the
        // error here so it cannot leak into the following case.
        let grads = grads.and_then(|v| {
            torch2rust_aten::synchronize(device)?;
            Ok(v)
        });
        // The CPU reference uses index_select's dim-1 fast path for
        // index_fill's value gradient. MPS reports the same bounds failure
        // at synchronization as an IndexError.
        if device.is_mps()
            && expected_first["message"]
                .as_str()
                .is_some_and(|s| s.starts_with("INDICES element is out of DATA bounds"))
            && grads.as_ref().is_err_and(|e| {
                e.kind() == torch2rust_c10::ErrorKind::Index
                    && e.message().contains("aten::index_select")
            })
        {
            return Ok(());
        }
        return check_error("first", grads, expected_first);
    }
    check_grads(
        "first",
        case,
        call,
        &succeed("first", grads)?,
        expected_first,
        interpolation_root.as_ref(),
        setting,
    )?;

    let (leaves, results) = succeed("forward", forward(call, device))?;
    let grads = second(&leaves, results);
    let expected_second = &expected["second"];
    // Of the kernels for an attention on CUDA, PyTorch chooses one without a second derivative. The other
    // way to compute it, which `_scaled_dot_product_attention_math` is, has one.
    let lacks_second = expected_second["message"]
        .as_str()
        .is_some_and(|text| text.contains("flash_attention_backward is not implemented"));
    if has_no_second_reference(call) || lacks_second {
        return succeed("second", grads).map(drop);
    }
    if expected_second["error"].is_string() {
        return check_error("second", grads, expected_second);
    }
    let [first, second] = succeed("second", grads)?;
    let graph_first = expected.get("graph_first").unwrap_or(expected_first);
    check_grads(
        "first with create_graph",
        case,
        call,
        &first,
        graph_first,
        interpolation_root.as_ref(),
        setting,
    )?;
    check_grads("second", case, call, &second, expected_second, None, setting)
}

/// Whether the operator is one of those that were selected.
pub fn exists(call: &Value) -> bool {
    use std::sync::OnceLock;
    use torch2rust_codegen::{Codegen, Model, Selection};
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let model = Model::load().unwrap();
        let codegen = Codegen::new(&model, &Selection::stage1()).unwrap();
        codegen.operators.iter().map(|operator| operator.f.func.name.to_string()).collect()
    });
    let name = call["op"].as_str().unwrap();
    names.iter().any(|other| other == name.trim_end_matches(".default"))
}

/// The arguments of a call that have a gradient in the reference, such as `mul.Tensor: self`. Only
/// gradients with elements count.
pub fn compared_arguments(call: &Value, expected: &Value) -> Vec<String> {
    let op = call["op"].as_str().unwrap().trim_end_matches(".default");
    let is_empty = |argument: &str| {
        let sizes = &call["args"][argument]["size"];
        sizes.as_array().is_some_and(|sizes| sizes.contains(&0.into()))
    };
    let first = expected["first"].as_object().into_iter().flatten();
    let first = first.filter(|(argument, grad)| grad.is_array() && !is_empty(argument));
    first.map(|(argument, _)| format!("{op}: {}", argument.split('.').next().unwrap())).collect()
}

/// The parameters of `group_norm` get the same gradients whether the input needs one or not, also with
/// channels last, where the original ends the program.
pub fn group_norm_of_a_frozen_input(device: Device) {
    use torch2rust_c10::{MemoryFormat, ScalarType};
    let numbers = |count: usize, period: usize| -> Vec<f32> {
        (0..count).map(|i| pattern(i, ScalarType::Float, period).to::<f32>().unwrap()).collect()
    };
    for format in [MemoryFormat::Contiguous, MemoryFormat::ChannelsLast] {
        let grads = |needs_input: bool| {
            let leaf = |sizes: &[i64], period: usize| {
                let count = sizes.iter().product::<i64>() as usize;
                Tensor::from_vec(numbers(count, period), sizes).to(device)
            };
            let x = ops::contiguous::call(&leaf(&[3, 4, 5, 2], 13), format).unwrap();
            let x = if needs_input { x.requires_grad_() } else { x };
            let [weight, bias] = [7, 5].map(|period| leaf(&[4], period).requires_grad_());
            let y = ops::group_norm::call(&x, 2, Some(&weight), Some(&bias), 1e-5, false).unwrap();
            (&y * &leaf(&[3, 4, 5, 2], 19)).sum().backward();
            assert_eq!(x.grad().is_some(), needs_input);
            [weight, bias].map(|leaf| leaf.grad().unwrap().to_vec::<f32>())
        };
        let (with, without) = (grads(true), grads(false));
        assert_eq!(with, without, "{format:?}");
        assert!(with.iter().flatten().any(|x| x.abs() > 0.1), "{with:?}");
    }
}

/// Makes the calls of a case. Panics with an example of each difference.
pub fn compare(case: &Case, setting: &dyn Setting) {
    let calls = case.args["calls"].as_array().unwrap();
    let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    assert_eq!(calls.len(), expected.len());
    let mut wrong: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    let (mut skipped, mut failed) = (0, 0);
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut leave_out = |call: &Value, reason: &str| {
        if setting.device().is_cuda() {
            println!("left out, {reason}: {call}");
            *reasons.entry(reason.to_owned()).or_default() += 1;
        }
    };
    for (call, expected) in calls.iter().zip(&expected) {
        // The suite finds the variants by itself, and so also those that nobody selected.
        let missing = (case.name == "variants" && !exists(call))
            .then_some("torch2rust does not have the operator yet");
        let known = expected["skipped"].as_str();
        let known = known.or_else(|| known_difference(call, expected));
        let known = known.or_else(|| setting.known_difference(call, expected)).or(missing);
        if let Some(reason) = known {
            leave_out(call, reason);
            skipped += 1;
            continue;
        }
        let Err(why) = check(case, call, expected, setting) else { continue };
        if why.error.as_ref().is_some_and(|error| setting.accepts(call, error)) {
            leave_out(call, "torch2rust has no kernel for GPUs yet");
            skipped += 1;
            continue;
        }
        if setting.device().is_cuda() {
            println!("different: {call}");
        }
        failed += 1;
        let stage = why.what.split(':').next().unwrap().to_owned();
        let error = why.error.map_or(String::new(), |error| format!("\n      {error}"));
        wrong
            .entry((call["op"].as_str().unwrap().to_owned(), stage))
            .or_default()
            .push(format!("    {}{error}\n      {call}\n      {expected}", why.what));
    }
    println!("{}: {} calls, {skipped} skipped, {failed} wrong", case.name, calls.len());
    for (reason, count) in reasons {
        println!("  {count} left out: {reason}");
    }
    if !wrong.is_empty() {
        let mut text = String::new();
        for ((op, stage), examples) in &wrong {
            text += &format!("  {op}: {stage} ({} calls)\n{}\n", examples.len(), examples[0]);
        }
        panic!("{failed} of {} calls in {} differ:\n{text}", calls.len(), case.name);
    }
}

/// Defines a test for each family of the suite. The other arguments register the backend, which returns
/// something to hold while the test runs, or `None` if it cannot, and give the [`Setting`]. A suite can
/// have more families, and cases for which the program has a test of its own.
#[macro_export]
macro_rules! gradient_tests {
    ($suite:literal, $register:expr, $setting:expr) => {
        $crate::gradient_tests! { $suite, $register, $setting, families [], others [] }
    };
    ($suite:literal, $register:expr, $setting:expr,
        families [$($more:ident)*], others [$($other:literal)*]
    ) => {
        torch2rust_parity::suite_cases! { autograd, $crate::gradient_tests,
            @families $suite, $register, $setting, [$($other)*], more variants $($more)*
        }
    };
    (@families $suite:literal, $register:expr, $setting:expr, [$($other:literal)*],
        $($name:ident)*
    ) => {
        $(#[test]
        fn $name() {
            let Some(_turn) = $register() else { return };
            let suite = torch2rust_parity::Suite::load($suite);
            let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
            common::gradients::compare(case, &$setting);
        })*

        #[test]
        fn every_family_has_a_test() {
            let names = [$(stringify!($name),)* $($other),*];
            let suite = torch2rust_parity::Suite::load($suite);
            assert!(suite.cases.iter().all(|case| names.contains(&case.name.as_str())));
        }
    };
}
