# SPDX-License-Identifier: BSD-3-Clause
"""The calls of ``aten_ops`` with all tensors on the GPU.

CUDA runs directly on PyTorch CUDA, including errors. On a Mac every call runs twice.
The run on the CPU says what the result looks like and which error a call gives, because the operators
of torch2rust share that between the devices, while the kernels of
PyTorch for ``mps`` differ from its other ones in many strides and errors. The elements are those of
the run on ``mps``.

There are two exceptions, for which the record has the elements of the CPU and says why:

- ``"mps": "error"``: PyTorch cannot make the call on ``mps``, or would end the process (``aborts_on_mps``).
- ``"mps": "differs"``: the elements differ by more than the tolerance for a GPU. In all of these calls
  the CPU is right. PyTorch 2.12.1 writes the results of many operators on ``mps`` to the wrong places
  if the output has gaps between its elements or overlaps with an input. It treats comparisons of
  ``uint8`` with ``int32`` as ones of ``uint8``, computes ``addcmul`` in the type of the first tensor,
  returns inputs or old memory for losses without reduction and for ``log_sigmoid``, and leaves out the
  copy in ``scatter`` with an empty index.

``float64`` does not exist on ``mps``, so tensors of that type become ``float32``. A call that asks for
``float64`` keeps the request, and the error of ``mps`` is expected.
"""

import copy
import json
import math
import warnings

import torch
from parity import Case
from suites import aten_ops, gpu_cuda, operators

# Depends on tests/parity/suites/gpu_aten

HAS_MPS = torch.backends.mps.is_available()
CRASHES = tuple(operators.contributions("gpu_aten", "crashes"))
ABORTS = tuple(operators.contributions("gpu_aten", "aborts_on_mps"))


def on_gpu(value):
    """The arguments of a call with ``float32`` instead of ``float64`` tensors, and with the GPU
    instead of ``meta`` where they name a device."""
    if aten_ops.is_tensor(value):
        return dict(value, dtype="float32") if value["dtype"] == "float64" and not gpu_cuda.HAS_DOUBLE else value
    if isinstance(value, list):
        return [on_gpu(item) for item in value]
    return {"device": gpu_cuda.DEVICE} if value == {"device": "meta"} else value


def on_cpu(value):
    return {"device": "cpu"} if value == {"device": "mps"} else value


def is_close(a, b):
    a, b = float(a), float(b)
    if a == b or (math.isnan(a) and math.isnan(b)):
        return True
    return math.isfinite(b) and abs(a - b) <= 1e-4 * max(1.0, abs(b))


def same_values(a, b):
    return len(a) == len(b) and all(map(is_close, a, b))


def device_dispatch(call):
    # MPS lacks the native slow and CUDA depthwise entry points. The ordinary
    # convolution operator uses a different implementation on that device.
    if call["op"].startswith(("_slow_conv2d_", "slow_conv3d", "slow_conv_dilated",
                              "slow_conv_transpose", "thnn_conv2d", "_conv_depthwise2d", "conv_depthwise3d")):
        return True
    # Only the native channel variant runs on MPS. Pixel layouts and empty
    # outputs also differ between the CPU and the device.
    if call["op"] in ("channel_shuffle", "native_channel_shuffle", "pixel_shuffle", "pixel_unshuffle"):
        return True
    # The raw CPU and MPS backward kernels choose different branches at a tie.
    if call["op"].partition(".")[0] in ("smooth_l1_loss", "smooth_l1_loss_backward") and call["args"].get("beta") == 0:
        return True
    # A tensor bound must stay on the CPU. Native dropout on an empty input
    # returns a separate result and a boolean mask on the GPU.
    if call["op"].startswith("randint_like.Tensor"):
        return True
    if call["op"] == "native_dropout" and 0 in call["args"]["input"]["size"]:
        return True
    # These schemas have CPU and CUDA implementations, but no MPS kernel.
    # Dispatch fails before argument checks, even for an invalid index or dtype.
    return call["op"].partition(".")[0] in ("take", "put", "put_") or call["op"] == "narrow_copy.out"


def mps_input_error(call):
    """Measure conversion before dispatch even when the CPU operator would accept the input."""
    for arg in call["args"].values():
        if aten_ops.is_tensor(arg) and arg["dtype"] == "complex128" and not arg.get("host"):
            try:
                aten_ops.make(arg, "mps")
            except TypeError as error:
                return {"error": "TypeError", "message": str(error)}
    return None


def run_call(call):
    aten_ops.check_reference_buffers(call)
    if HAS_MPS:
        if error := mps_input_error(call):
            return error
        # PocketFFT rejects half inputs that PyTorch can transform on Metal.
        if call["op"].partition(".")[0] == "_fft_r2c" and call["args"]["self"]["dtype"] == "float16":
            return aten_ops.run_on(dict(call, device="cpu"), "mps")
    # The CPU lacks several unsigned kernels that PyTorch provides on Metal.
    if HAS_MPS and (call.get("device_reference") or device_dispatch(call)):
        return aten_ops.run_on(dict(call, device="cpu"), "mps")
    arguments = {name: on_cpu(value) for name, value in call["args"].items()}
    cpu = aten_ops.run_on(dict(call, args=arguments, device="cpu"), "cpu")
    if "not implemented for" in cpu.get("message", ""):
        return {"skipped": cpu["message"]}
    if "error" in cpu or call.get("without_values") or not HAS_MPS:
        return cpu
    if aborts_on_mps(call):
        return cpu | {"mps": "error"}
    # `run_on` leaves the elements out unless the call says that it is for the CPU.
    try:
        gpu = aten_ops.run_on(dict(call, device="cpu"), "mps")
    except TypeError as error:
        # `view` accepts `float64`, but nothing can read the result.
        gpu = {"error": "TypeError", "message": str(error)}
    if gpu.get("error") == "TypeError" and "float64" in gpu["message"]:
        return gpu
    if "error" in gpu or len(gpu["results"]) != len(cpu["results"]):
        return cpu | {"mps": "error"}
    if call["op"] in ("unique_dim", "unique_dim_consecutive", "unique_consecutive") and "dim" in arguments:
        # CPU Unique.cpp may populate both unrequested results. CUDA Unique.cu
        # leaves them empty, as does MPS unique_dim. MPS consecutive instead
        # allocates unwritten scalars. Use the sorted device kernel for those
        # placeholders only, retaining every requested result of the actual call.
        for i, flag in enumerate(("return_inverse", "return_counts"), 1):
            if arguments.get(flag) is False:
                empty = gpu if call["op"] == "unique_dim" else aten_ops.run_on(
                    dict(call, op="unique_dim", device="cpu"), "mps"
                )
                cpu["results"][i] = gpu["results"][i] = empty["results"][i]
    for ours, theirs in zip(cpu["results"], gpu["results"]):
        key = "values" if "values" in ours else "value"
        a, b = (theirs[key], ours[key]) if key == "values" else ([theirs[key]], [ours[key]])
        is_same_kind = ours.get("dtype") == theirs.get("dtype") and ours.get("size") == theirs.get("size")
        # Reduced precision uses the device's own rounding, including in backward.
        reduced = ours.get("dtype") in ("float16", "bfloat16")
        # The MPS layer norm kernel reads a float32 weight through a half pointer.
        # For [0.75, 1.5, -2] the first three half words are [0, 1.8125, 0].
        if call["op"] == "layer_norm" and (call["args"].get("weight") or {}).get("dtype") == "float32":
            reduced = False
        if is_same_kind and (reduced or None in a or same_values(a, b)):
            ours[key] = theirs[key]
        else:
            ours["mps"] = "differs"
    return cpu


def aborts_on_mps(call):
    return any(aborts(call) for aborts in ABORTS)


def family(name, calls):
    calls = list(calls)
    for example in calls:
        aten_ops.check_reference_buffers(example)
    if gpu_cuda.ENABLED:
        return gpu_cuda.case(name, calls)

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = json.dumps([run_call(call) for call in calls]).encode()
        return torch.frombuffer(bytearray(text), dtype=torch.uint8)

    return Case(name, "calls", run, args={"calls": calls})


def cases():
    if prepared := gpu_cuda.prepared("gpu_aten_ops"):
        yield prepared
        return
    for case in aten_ops.cases(cpu=True):
        calls = [call for call in copy.deepcopy(case.args["calls"]) if not any(crashes(call) for crashes in CRASHES)]
        if case.name == "backend_convolutions":
            # NNPACK and MKLDNN consume CPU storage. Their real reference
            # calls stay in aten_ops, not the accelerator worker.
            calls = [c for c in calls if "mps_convolution" in c["op"]]
        for call in calls:
            call.pop("device")
            if case.name in ("vendor_convolutions", "backend_convolutions"):
                call["device_reference"] = True
            call["args"] = {name: on_gpu(value) for name, value in call["args"].items()}
        yield family(case.name, calls)
