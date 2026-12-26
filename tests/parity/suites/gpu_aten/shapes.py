# SPDX-License-Identifier: BSD-3-Clause

from suites import aten_ops


def crashes(call):
    """``tril`` and ``triu`` on the CPU find the matrices of a batch by the stride of one dimension only.
    With several batch dimensions that are not contiguous, they write outside the memory."""
    tensors = [value for value in call["args"].values() if aten_ops.is_tensor(value)]
    is_scattered = any(len(t["size"]) > 3 and t["stride"] != aten_ops.strides_of(t["size"]) for t in tensors)
    return call["op"].startswith(("tril", "triu")) and is_scattered


def aborts_on_mps(call):
    # PyTorch 2.12.1 range.out_ calls the CPU range_out directly on a Metal
    # output. Copying the resulting buffer back crashes in MPSStream::copy.
    # Keep the CPU reference and compare the Rust Metal result against it.
    return call["op"] == "range.out_"
