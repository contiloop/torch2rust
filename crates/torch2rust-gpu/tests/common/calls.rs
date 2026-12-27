// SPDX-License-Identifier: BSD-3-Clause

//! What counts as right for the calls of `gpu_aten_ops` and `gpu_ops`. See
//! `tests/parity/suites/gpu_aten_ops.py`. Only the tests that make these calls include this file.

#[path = "interpolation.rs"]
pub(crate) mod interpolation;

use parking_lot::Mutex;
use serde_json::{Value, json};
use torch2rust_c10::Device;
use torch2rust_parity::Case;
use torch2rust_parity::boxed::Arguments;
use torch2rust_parity::calls::{
    Setting, compare, cpu_tolerance, gives_nan_for_a_causal_mask, has_defined_strides,
    has_mixed_types, is_wrong_batch_norm, refuses_mixed_convolution,
};

/// CPU-specific implementations. GPU attention uses other operators.
const NOT_ON_GPU: &[&str] = &[
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_flash_attention_for_cpu_backward",
];

fn is_float_to_uint8(call: &Value) -> bool {
    let dtype = |name: &str| call["args"][name]["dtype"].as_str().unwrap_or("").to_owned();
    let is_float = ["self", "src"].iter().any(|name| dtype(name).contains("float"));
    is_float && ["dtype", "other", "self"].iter().any(|name| dtype(name) == "uint8")
}

/// Whether an output shares some memory with an input that has another layout, or with itself. What a
/// thread reads then depends on which others were faster.
fn has_partial_overlap(call: &Value, expected: &Value) -> bool {
    expected["results"].as_array().unwrap().iter().any(overlaps_input(call))
}

fn overlaps_input(call: &Value) -> impl Fn(&Value) -> bool + use<> {
    let numbers = |list: &Value| -> Vec<i64> {
        list.as_array().map_or(vec![], |list| list.iter().map(|x| x.as_i64().unwrap()).collect())
    };
    // The first and the last element, and the layout.
    let place = move |tensor: &Value| {
        let (sizes, strides) = (numbers(&tensor["size"]), numbers(&tensor["stride"]));
        let first = tensor["offset"].as_i64().unwrap_or(0);
        let length = |(size, stride): (&i64, &i64)| (size - 1) * stride;
        let last = first + sizes.iter().zip(&strides).map(length).sum::<i64>();
        (first, last, sizes, strides)
    };
    let arguments = call["args"].as_object().unwrap();
    // All tensors that share memory share that of `self`.
    let inputs = arguments
        .iter()
        .filter(|(name, value)| *name == "self" || (*name != "out" && !value["shares"].is_null()));
    let inputs: Vec<_> = inputs.map(|(_, value)| place(value)).collect();
    move |output| {
        if output["alias"].is_null() {
            return false;
        }
        let output = place(output);
        let overlaps_itself = output.1 - output.0 + 1 < output.2.iter().product();
        overlaps_itself
            || inputs
                .iter()
                .any(|input| input.0 <= output.1 && output.0 <= input.1 && *input != output)
    }
}

/// Why a call is not compared with PyTorch on `cuda`, whatever torch2rust returns.
fn difference_on_cuda(call: &Value, expected: &Value) -> Option<&'static str> {
    let name = call["op"].as_str().unwrap().split('.').next().unwrap().trim_end_matches('_');
    let is_error = expected.get("error").is_some();
    if NOT_ON_GPU.contains(&name) {
        return Some("torch2rust has no kernel for GPUs yet");
    }
    match name {
        "group_norm" | "native_group_norm" | "native_group_norm_backward" | "native_batch_norm"
            if expected["message"] == "CUDA error: invalid configuration argument"
                && call["args"]["input"]["size"]
                    .as_array()
                    .is_some_and(|s| s.contains(&json!(0))) =>
        {
            Some("PyTorch starts no threads for an input without elements, which is an error")
        }
        "rand_like" | "randn_like" | "dropout" if !is_error => Some("random numbers"),
        "scaled_dot_product_attention" if !is_error => {
            let p = call["args"]["dropout_p"].as_f64().unwrap_or(0.0);
            (p > 0.0 && p < 1.0).then_some("random numbers")
        }
        "empty_like" | "new_empty" if !is_error => Some("the elements are not set"),
        // `max_elementwise_cuda` compares the numbers after it has converted them to the type of the
        // output. So the smaller one of -8 and 1 is 1 in `uint8`. The CPU of PyTorch compares first.
        "maximum" | "minimum" | "max" | "min"
            if !is_error && is_integer(&call["args"]["out"]) && is_narrower(call) =>
        {
            Some("PyTorch compares the numbers in the type of the output, in which they are others")
        }
        _ => None,
    }
}

fn is_integer(tensor: &Value) -> bool {
    tensor["dtype"].as_str().is_some_and(|dtype| dtype.contains("int"))
}

/// Whether two integers are compared for an output of a smaller type.
fn is_narrower(call: &Value) -> bool {
    let bits = |name: &str| -> Option<u32> {
        let dtype = call["args"][name]["dtype"].as_str()?;
        if dtype == "bool" { Some(1) } else { dtype.rsplit("int").next()?.parse().ok() }
    };
    match (bits("self"), bits("other"), bits("out")) {
        (Some(a), Some(b), Some(out)) => a.max(b) > out,
        _ => false,
    }
}

/// Why a result of `cuda` that differs is right as well.
fn is_undefined_on_cuda(call: &Value, actual: &Value, expected: &Value) -> Option<&'static str> {
    let overlaps = overlaps_input(call);
    let shared_overlap = |output: &Value| {
        let owner = output["alias"].as_str().unwrap_or("");
        (owner == "self" || !call["args"][owner]["shares"].is_null()) && overlaps(output)
    };
    let results = expected["results"].as_array()?;
    if !results.iter().any(shared_overlap) {
        return None;
    }
    if actual.get("error").is_some() {
        return (actual["error"] == "RuntimeError"
            && actual["message"].as_str()?.contains("single memory location"))
        .then_some("an output overlaps an input, which is an error in torch2rust");
    }
    // Repeat the normal comparison, masking only values with an ambiguous writer.
    let mut checked = actual.clone();
    let outputs = checked["results"].as_array_mut()?;
    for (output, reference) in outputs.iter_mut().zip(results) {
        if output["stride"] != reference["stride"]
            || (reference["values"].is_array() && !output["values"].is_array())
        {
            return None;
        }
        if shared_overlap(reference) {
            let values = reference["values"].as_array()?;
            if output["values"].as_array()?.len() != values.len() {
                return None;
            }
            output["values"] = reference["values"].clone();
        }
    }
    torch2rust_parity::calls::difference(call, &checked, expected, &Gpu(torch2rust_gpu::cuda::CUDA))
        .is_none()
        .then_some("an output overlaps an input, and the order of the threads decides")
}

// PyTorch 2.12.1 provides these two operators only on CUDA. For the MPS extension,
// keep executing the same calls and require a repeatable draw with the specified
// shape, type and mask semantics. commands.rs checks their distributions separately.
fn checks_dropout_draw(device: Device, call: &Value, actual: &Value) -> bool {
    let input = &call["args"]["self"];
    let Some(results) = actual["results"].as_array() else { return false };
    let x = Arguments::new(&call["args"], device).get::<torch2rust_aten::Tensor>("self").unwrap();
    if results.iter().any(|r| {
        r["size"] != input["size"]
            || r["values"].as_array().is_none_or(|v| v.len() != x.numel() as usize)
    }) || torch2rust_parity::calls::run(call, device).as_ref() != Some(actual)
    {
        return false;
    }
    match (call["op"].as_str(), results.as_slice()) {
        (Some("_fill_mem_eff_dropout_mask_"), [out]) => {
            out["is_same"] == true
                && out["alias"] == "self"
                && out["dtype"] == input["dtype"]
                && out["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|v| v.as_f64().is_some_and(|x| x > 0.0 && x <= 1.0))
        }
        (Some("_fused_dropout"), [out, mask]) => {
            let scale = (1.0 / call["args"]["p"].as_f64().unwrap()) as f32;
            input["dtype"] == "float32"
                && out["dtype"] == input["dtype"]
                && mask["dtype"] == "uint8"
                && out["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(mask["values"].as_array().unwrap())
                    .zip(x.to_vec::<f32>())
                    .all(|((y, m), x)| match m.as_u64() {
                        Some(0) => y.as_f64() == Some(0.0),
                        Some(1) => y.as_f64() == Some(f64::from(x * scale)),
                        _ => false,
                    })
        }
        _ => false,
    }
}

/// The calls with all tensors on this GPU.
pub struct Gpu(pub Device);

impl Setting for Gpu {
    fn device(&self, _call: &Value) -> Device {
        self.0
    }

    fn is_known_difference(&self, _family: &str, call: &Value, expected: &Value) -> bool {
        if self.0.is_cuda() {
            return difference_on_cuda(call, expected).is_some();
        }
        let op = call["op"].as_str().unwrap();
        let name = op.split('.').next().unwrap();
        if NOT_ON_GPU.contains(&name.trim_end_matches('_')) || gives_nan_for_a_causal_mask(call) {
            return true;
        }
        match name.trim_end_matches('_') {
            "native_dropout"
                if !self.0.is_cuda()
                    && call["args"]["input"]["size"]
                        .as_array()
                        .is_some_and(|s| s.contains(&json!(0))) =>
            {
                // `native_dropout_cpu` returns `(input, empty_like(input))` for empty tensors,
                // whereas `native_dropout_cuda` (which our GPU follows) checks `train == false`
                // first and returns `(clone, ones_like(bool))`.
                expected.get("error").is_none()
            }
            "native_dropout" | "alpha_dropout" | "feature_dropout" | "feature_alpha_dropout"
                if call["args"]["train"] != false
                    && call["args"]["p"].as_f64().is_some_and(|p| p > 0. && p < 1.) =>
            {
                expected.get("error").is_none()
            }
            "rrelu" | "rrelu_with_noise" if call["args"]["training"] == true => {
                expected.get("error").is_none()
            }
            "_fused_dropout" | "_fill_mem_eff_dropout_mask" => expected.get("error").is_none(),
            // The elements are random, or whatever the memory held before.
            "rand_like" | "randn_like" | "dropout" | "empty_like" | "new_empty" => {
                expected.get("error").is_none()
            }
            "scaled_dot_product_attention" => {
                let p = call["args"]["dropout_p"].as_f64().unwrap_or(0.0);
                p > 0.0 && p < 1.0 && expected.get("error").is_none()
            }
            // A GPU has no error for a division of integers by zero.
            "div" => expected["message"] == "ZeroDivisionError",
            _ if is_wrong_batch_norm(call) => true,
            // The statistics of an empty batch are `float64` on the CPU, which the GPU does not have.
            "_batch_norm_impl_index" => {
                call["args"]["input"]["size"].as_array().unwrap().contains(&json!(0))
            }
            // C++ does not define this conversion for negative numbers, and PyTorch mixes two
            // results in one tensor. In torch2rust they wrap around on every device.
            "to" | "copy" => is_float_to_uint8(call),
            _ => false,
        }
    }

    fn accepts(&self, call: &Value, actual: &Value, expected: &Value) -> bool {
        let op = call["op"].as_str().unwrap();
        let is_float64 = self.0.is_mps()
            && actual["error"] == "TypeError"
            && actual["message"].as_str().unwrap().contains("float64");
        if is_float64 && call["args"].to_string().contains("float64") {
            return true;
        }
        // CPU and MPS exceptions below cannot excuse a disagreement with CUDA itself.
        if self.0.is_cuda() {
            return is_undefined_on_cuda(call, actual, expected).is_some();
        }
        if matches!(op, "_fused_dropout" | "_fill_mem_eff_dropout_mask_")
            && expected["error"] == "NotImplementedError"
        {
            return checks_dropout_draw(self.0, call, actual);
        }
        // The reference found the index before it wrote anything.
        let message = expected["message"].as_str().unwrap_or("");
        // Whether the kernels of PyTorch for GPUs return something else than the CPU. A machine without `mps`
        // cannot tell.
        let differs_on_gpus = expected["results"][0]["mps"] == "differs";
        // index_select on a contiguous CPU result has a dim-1 fast path
        // using RuntimeError. The device still must reject the invalid index.
        if op == "index_select"
            && actual["error"] == "IndexError"
            && message.contains("INDICES element is out of DATA bounds")
        {
            return true;
        }
        if actual["error"] == "IndexError" && message.contains("out of bounds") {
            return true;
        }
        if actual.get("error").is_none()
            && expected.get("error").is_none()
            && has_partial_overlap(call, expected)
        {
            return true;
        }
        if refuses_mixed_convolution(call, actual) {
            return true;
        }
        match op {
            // Without a gradient, the original ends the process on `mps`, and with one it gives this error.
            // Its kernel for the CPU applies both masks.
            "scaled_dot_product_attention" => {
                actual["error"] == "RuntimeError"
                    && call["args"]["is_causal"] == true
                    && !call["args"]["attn_mask"].is_null()
            }
            // An index that selects nothing is not looked at, because the program would have to wait.
            "embedding" => {
                message.contains("out of DATA bounds")
                    && actual["results"][0]["values"] == json!([])
            }
            // The original leaves out what is not in the table, as the forward operator has reported it. Here
            // the GPU reports it again.
            "embedding_backward" | "embedding_dense_backward" => actual["error"] == "IndexError",
            // The tensor is on the GPU and not where the call wants it.
            "to.device" => call["args"]["device"]["device"] == "cpu",
            // It takes indices only from the CPU, and says so before it checks anything else.
            "tensor_split.tensor_indices_or_sections" => actual["error"] == "RuntimeError",
            // Only the CPU looks at the classes before it writes.
            "one_hot" => {
                actual["error"] == "IndexError"
                    && expected["message"] == "Class values must be smaller than num_classes."
            }
            // PyTorch writes to elements that share memory on `mps`, but not on the CPU.
            "tril.out" | "triu.out" | "tril_" | "triu_" => {
                actual["message"].as_str().is_some_and(|text| text.contains("single memory"))
            }
            // The original gives the result the shape of the vector, which has no dimensions.
            "addmv" | "addmv_" | "addmv.out" => {
                call["args"]["mat"]["size"].as_array().unwrap().contains(&json!(0))
                    && differs_on_gpus
            }
            // Only without elements, the CPU of PyTorch accepts matrices of different types.
            "baddbmm" | "bmm" => has_mixed_types(call) && actual["error"] == "RuntimeError",
            // On a GPU, PyTorch too compares `alpha` with the type of the output, and on the CPU with
            // that of the sum.
            "add.out" => {
                actual["error"] == "RuntimeError"
                    && call["args"]["alpha"] == true
                    && call["args"]["out"]["dtype"] != "bool"
            }
            // Which of several values for one place wins is not defined, and the devices of PyTorch
            // disagree as well.
            "scatter.src" | "scatter.src_out" | "index_put" | "index_put_" => {
                actual.get("error").is_none() && differs_on_gpus
            }
            // The CPU of PyTorch turns 0.5 into a `uint8` first, which is false. `mps` does not.
            "all.out" | "any.out" => {
                call["args"]["out"]["dtype"] == "uint8"
                    && call["args"].to_string().contains("float")
            }
            // The CPU of PyTorch writes this result without the gaps that the output has.
            "_softmax_backward_data.out" => differs_on_gpus,
            _ => false,
        }
    }

    fn reason(&self, call: &Value, actual: Option<&Value>, expected: &Value) -> &'static str {
        let undefined = |actual| is_undefined_on_cuda(call, actual, expected);
        difference_on_cuda(call, expected).or(actual.and_then(undefined)).unwrap_or("float64")
    }

    fn synchronize(&self) -> torch2rust_c10::Result<()> {
        torch2rust_aten::synchronize(self.0)
    }

    /// The reference for strides ran on the CPU, where operands of another type are converted first
    /// and can get other strides. The kernels of the GPU convert while they compute.
    fn compares_strides(&self, call: &Value, expected: &Value) -> bool {
        if self.0.is_cuda() && has_partial_overlap(call, expected) {
            return true;
        }
        // Only on the CPU, group norm keeps the order of images with their channels last.
        !has_mixed_types(call)
            && has_defined_strides(call)
            && !call["op"].as_str().unwrap().contains("group_norm")
    }

    fn verified_values(
        &self,
        call: &Value,
        dtype: &str,
        actual: &[Value],
        expected: &[Value],
    ) -> bool {
        (self.0.is_mps() || self.0.is_cuda())
            && interpolation::verified(call, dtype, actual, expected, self.0.is_cuda())
    }

    /// The tolerance for a GPU in the requirements, 1e-4 for `float32`.
    fn tolerance(&self, _call: &Value, dtype: &str, expected: f64) -> f64 {
        if dtype == "complex32" {
            1e-5 + 1e-3 * expected.abs()
        } else if dtype == "complex64" {
            1e-4 + 1e-4 * expected.abs()
        } else if dtype == "complex128" {
            1e-7 + 1e-7 * expected.abs()
        } else if dtype == "float32" {
            1e-4 * expected.abs().max(1.0)
        } else {
            cpu_tolerance(dtype, expected)
        }
    }
}

/// The tests take turns, because an index outside a tensor is reported to whoever waits for the GPU next.
pub fn turn() -> parking_lot::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock()
}

/// Makes the calls of a family on a GPU and compares the results.
pub fn compare_on(device: Device, case: &Case) {
    compare(case, &Gpu(device));
}

/// Defines a test for each family of a suite. `$gpu` returns the device, or `None` to skip the test.
macro_rules! families {
    ($gpu:path, $module:ident, $($name:ident)*) => {
        mod $module {
            use crate::calls::{compare_on, turn};
            use torch2rust_parity::Suite;

            /// The names of the families.
            #[allow(dead_code)]
            pub const NAMES: &[&str] = &[$(stringify!($name)),*];

            $(#[test]
            fn $name() {
                let Some(device) = $gpu() else { return };
                let _alone = turn();
                let suite = Suite::load(stringify!($module));
                let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
                compare_on(device, case);
            })*
        }
    };
}
pub(crate) use families;
