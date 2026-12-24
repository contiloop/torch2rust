# SPDX-License-Identifier: BSD-3-Clause
"""The calls of ``aten_ops`` with all tensors on the GPU.

Every call runs twice. The run on the CPU says what the result looks like and which error a call
gives, because the operators of torch2rust share that between the devices, while the kernels of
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
from suites import aten_ops

HAS_MPS = torch.backends.mps.is_available()


def on_gpu(value):
    """The arguments of a call with ``float32`` instead of ``float64`` tensors, and with ``mps``
    instead of ``meta`` where they name a device."""
    if aten_ops.is_tensor(value):
        return dict(value, dtype="float32") if value["dtype"] == "float64" else value
    if isinstance(value, list):
        return [on_gpu(item) for item in value]
    return {"device": "mps"} if value == {"device": "meta"} else value


def on_cpu(value):
    return {"device": "cpu"} if value == {"device": "mps"} else value


def is_close(a, b):
    a, b = float(a), float(b)
    if a == b or (math.isnan(a) and math.isnan(b)):
        return True
    return math.isfinite(b) and abs(a - b) <= 1e-4 * max(1.0, abs(b))


def same_values(a, b):
    return len(a) == len(b) and all(map(is_close, a, b))


def run_call(call):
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
    for ours, theirs in zip(cpu["results"], gpu["results"]):
        key = "values" if "values" in ours else "value"
        a, b = (theirs[key], ours[key]) if key == "values" else ([theirs[key]], [ours[key]])
        is_same_kind = ours.get("dtype") == theirs.get("dtype") and ours.get("size") == theirs.get("size")
        if is_same_kind and (None in a or same_values(a, b)):
            ours[key] = theirs[key]
        else:
            ours["mps"] = "differs"
    return cpu


def crashes(call):
    """``tril`` and ``triu`` on the CPU find the matrices of a batch by the stride of one dimension only.
    With several batch dimensions that are not contiguous, they write outside the memory."""
    tensors = [value for value in call["args"].values() if aten_ops.is_tensor(value)]
    is_scattered = any(len(t["size"]) > 3 and t["stride"] != aten_ops.strides_of(t["size"]) for t in tensors)
    return call["op"].startswith(("tril", "triu")) and is_scattered


def aborts_on_mps(call):
    """Whether an assertion of Apple's libraries ends the process instead of an exception. This happens to

    - ``scaled_dot_product_attention`` with both kinds of masks, or with keys and values that have different
      numbers of heads,
    - ``native_batch_norm.out`` with an output of another size, which PyTorch does not change on ``mps``, and
    - some gradients of convolutions and means with a single channel or with repeated elements, which PyTorch
      gives to MPSGraph in the wrong layout."""
    op, arguments = call["op"], call["args"]
    if op == "scaled_dot_product_attention":
        has_both = arguments.get("is_causal") and arguments.get("attn_mask") is not None
        heads = [arguments[name]["size"][-3:-2] for name in ("key", "value")]
        return has_both or heads[0] != heads[1]
    if op == "native_batch_norm.out":
        return arguments["out"]["size"] != arguments["input"]["size"]
    if op == "avg_pool2d_backward":
        size, stride = arguments["self"]["size"], arguments["self"]["stride"]
        return 0 in arguments["grad_output"]["stride"] and stride != aten_ops.strides_of(size)
    if op == "convolution_backward":
        size, stride = arguments["grad_output"]["size"], arguments["grad_output"]["stride"]
        return size[1:2] == [1] and stride != aten_ops.strides_of(size)
    return False


def family(name, calls):
    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = json.dumps([run_call(call) for call in calls]).encode()
        return torch.frombuffer(bytearray(text), dtype=torch.uint8)

    return Case(name, "calls", run, args={"calls": calls})


def cases():
    for case in aten_ops.cases():
        calls = [call for call in copy.deepcopy(case.args["calls"]) if not crashes(call)]
        for call in calls:
            call.pop("device")
            call["args"] = {name: on_gpu(value) for name, value in call["args"].items()}
        yield family(case.name, calls)
