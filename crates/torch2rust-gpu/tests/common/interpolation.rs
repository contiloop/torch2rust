// SPDX-License-Identifier: BSD-3-Clause

use serde_json::Value;
use torch2rust_aten::Tensor;
use torch2rust_c10::DeviceType;
use torch2rust_parity::{boxed::Arguments, interpolation, tensors::data};

pub(crate) fn supported(call: &Value, cuda: bool) -> bool {
    let Some(name) = call["op"].as_str() else { return false };
    let original = matches!(
        name,
        "upsample_bicubic2d_backward"
            | "upsample_trilinear3d_backward"
            | "upsample_trilinear3d_backward.grad_input"
    );
    let additional = cuda
        && matches!(
            name,
            "upsample_linear1d_backward"
                | "upsample_bilinear2d_backward"
                | "_upsample_bilinear2d_aa_backward"
                | "_upsample_bicubic2d_aa_backward"
        );
    original || additional
}

pub(super) fn verified(
    call: &Value,
    dtype: &str,
    actual: &[Value],
    expected: &[Value],
    cuda: bool,
) -> bool {
    let args = &call["args"];
    if !supported(call, cuda)
        || !matches!(dtype, "float16" | "bfloat16")
        || args["grad_output"]["dtype"] != dtype
    {
        return false;
    }
    let Ok(grad): Result<Tensor, _> =
        Arguments::new(args, DeviceType::CPU.into()).get("grad_output")
    else {
        return false;
    };
    interpolation::backward(call, &data(&grad), actual, expected)
}
