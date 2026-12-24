// SPDX-License-Identifier: BSD-3-Clause

//! Makes the calls of `aten_ops` and `gpu_ops` with tensors on the GPU and compares the results with
//! PyTorch. See `tests/parity/suites/gpu_aten_ops.py` for what counts as right.

mod common;

use common::{MPS, has_gpu};
use parking_lot::Mutex;
use serde_json::{Value, json};
use torch2rust_c10::Device;
use torch2rust_parity::Suite;
use torch2rust_parity::calls::{
    Setting, compare, cpu_tolerance, gives_nan_for_a_causal_mask, has_defined_strides,
    has_mixed_types, is_wrong_batch_norm, refuses_mixed_convolution,
};

/// Operators that the requirements leave to the CPU, and those that consist of them. The last two are
/// for the CPU by name; `scaled_dot_product_attention` uses others on a GPU.
const NOT_ON_GPU: &[&str] = &[
    "cumprod",
    "cumprod_backward",
    "cumsum",
    "multinomial",
    "prod",
    "sort",
    "topk",
    "unfold",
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
    let numbers = |list: &Value| -> Vec<i64> {
        list.as_array().map_or(vec![], |list| list.iter().map(|x| x.as_i64().unwrap()).collect())
    };
    // The first and the last element, and the layout.
    let place = |tensor: &Value| {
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
    let mut outputs =
        expected["results"].as_array().unwrap().iter().filter(|x| !x["alias"].is_null());
    outputs.any(|output| {
        let output = place(output);
        let overlaps_itself = output.1 - output.0 + 1 < output.2.iter().product();
        overlaps_itself
            || inputs
                .iter()
                .any(|input| input.0 <= output.1 && output.0 <= input.1 && *input != output)
    })
}

struct Gpu;

impl Setting for Gpu {
    fn device(&self, _call: &Value) -> Device {
        MPS
    }

    fn is_known_difference(&self, _family: &str, call: &Value, expected: &Value) -> bool {
        let op = call["op"].as_str().unwrap();
        let name = op.split('.').next().unwrap();
        if NOT_ON_GPU.contains(&name.trim_end_matches('_')) || gives_nan_for_a_causal_mask(call) {
            return true;
        }
        match name.trim_end_matches('_') {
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
        let is_missing = actual["error"] == "NotImplementedError";
        // Numbers with half precision can be stored, moved and converted, but not computed with.
        if is_missing && call["args"].to_string().contains("float16") {
            return true;
        }
        // PyTorch says the same on `mps`. The reference ran on the CPU, which has the type, or found
        // another mistake in the call first.
        let is_float64 = actual["error"] == "TypeError"
            && actual["message"].as_str().unwrap().contains("float64");
        if is_float64 && call["args"].to_string().contains("float64") {
            return true;
        }
        // The reference found the index before it wrote anything.
        let message = expected["message"].as_str().unwrap_or("");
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
                    && expected["results"][0]["mps"] == "differs"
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
                actual.get("error").is_none() && expected["results"][0]["mps"] == "differs"
            }
            // The CPU of PyTorch turns 0.5 into a `uint8` first, which is false. `mps` does not.
            "all.out" | "any.out" => {
                call["args"]["out"]["dtype"] == "uint8"
                    && call["args"].to_string().contains("float")
            }
            // The CPU of PyTorch writes this result without the gaps that the output has.
            "_softmax_backward_data.out" => expected["results"][0]["mps"] == "differs",
            _ => false,
        }
    }

    fn synchronize(&self) -> torch2rust_c10::Result<()> {
        torch2rust_aten::synchronize(MPS)
    }

    /// The reference for strides ran on the CPU, where operands of another type are converted first
    /// and can get other strides. The kernels of the GPU convert while they compute.
    fn compares_strides(&self, call: &Value, _expected: &Value) -> bool {
        // Only on the CPU, group norm keeps the order of images with their channels last.
        !has_mixed_types(call)
            && has_defined_strides(call)
            && !call["op"].as_str().unwrap().contains("group_norm")
    }

    /// The tolerance for a GPU in the requirements, 1e-4 for `float32`.
    fn tolerance(&self, _call: &Value, dtype: &str) -> f64 {
        if dtype == "float32" { 1e-4 } else { cpu_tolerance(dtype) }
    }
}

/// One test for each family. They take turns, because an index outside a tensor is reported to
/// whoever waits for the GPU next.
macro_rules! families {
    ($module:ident, $($name:ident)*) => {
        mod $module {
            use super::*;

            $(#[test]
            fn $name() {
                if !has_gpu() {
                    return;
                }
                let _alone = turn();
                let suite = Suite::load(stringify!($module));
                let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
                compare(case, &Gpu);
            })*

            #[test]
            fn every_family_has_a_test() {
                let names = [$(stringify!($name)),*];
                let suite = Suite::load(stringify!($module));
                assert!(suite.cases.iter().all(|case| names.contains(&case.name.as_str())));
            }
        }
    };
}

fn turn() -> parking_lot::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock()
}

families! {
    gpu_aten_ops,
    binary unary clamps ternary reductions matrices einsums views concatenations indexing softmaxes
    losses sorting factories conversions backwards others
    overlaps normalizations embeddings attentions convolutions poolings batch_norms variants computed
}

families! {
    gpu_ops,
    elementwise reductions softmaxes losses products indexing shapes copies
    normalizations embeddings attentions convolutions poolings batch_norms
}
