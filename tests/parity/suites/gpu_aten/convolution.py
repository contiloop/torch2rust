# SPDX-License-Identifier: BSD-3-Clause

from suites import aten_ops


def aborts_on_mps(call):
    """MPSGraph gets the wrong layout for these single-channel or expanded gradients."""
    op, arguments = call["op"], call["args"]
    # PyTorch's CPU fallback dereferences tensor memory directly on the host.
    if op.partition(".")[0] in ("_grid_sampler_2d_cpu_fallback", "_grid_sampler_2d_cpu_fallback_backward"):
        return True
    if op == "avg_pool2d_backward":
        size, stride = arguments["self"]["size"], arguments["self"]["stride"]
        return 0 in arguments["grad_output"]["stride"] and stride != aten_ops.strides_of(size)
    if op == "convolution_backward":
        size, stride = arguments["grad_output"]["size"], arguments["grad_output"]["stride"]
        return size[1:2] == [1] and stride != aten_ops.strides_of(size)
    return False
