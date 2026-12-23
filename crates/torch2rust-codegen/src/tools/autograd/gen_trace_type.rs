// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_trace_type.py (missing: everything about tracing)

//! The operators whose autograd kernels are written by hand (`VariableTypeManual.cpp`).

/// These also have a kernel for the backend that is registered by hand.
const MANUAL_BACKEND: &[&str] = &[
    "options",
    "data",
    "set_data",
    "is_leaf",
    "output_nr",
    "_version",
    "retain_grad",
    "_backward",
    "requires_grad_",
];

pub const MANUAL_AUTOGRAD_AND_TRACER: &[&str] =
    &["resize_", "resize_as_", "detach", "detach_", "copy_", "_fw_primal", "_make_dual"];

/// Those of the above that also have a kernel for `ADInplaceOrView`.
pub const MANUAL_INPLACE_OR_VIEW: &[&str] =
    &["copy_", "detach", "resize_", "resize_as_", "_fw_primal", "_make_dual"];

pub fn is_manual_autograd(name: &str) -> bool {
    MANUAL_BACKEND.contains(&name) || MANUAL_AUTOGRAD_AND_TRACER.contains(&name)
}
