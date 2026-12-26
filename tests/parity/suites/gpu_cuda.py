# SPDX-License-Identifier: BSD-3-Clause
"""CUDA references never substitute a result or an error from another device."""
import json
import multiprocessing
import os
import warnings
from pathlib import Path

import torch
from parity import CUDA_REFERENCE as ENABLED, Case
from suites import aten_ops, autograd_ops

DEVICE = "cuda" if ENABLED else "mps"
# The bundle prepares arguments without touching a driver.
HAS_DOUBLE = ENABLED or os.environ.get("TORCH2RUST_PREPARE_CUDA") == "1"


def prepared(suite):
    """The bundle contains arguments only. A checkout makes the same calls from source."""
    family = os.environ.get("TORCH2RUST_TEST_FAMILY")
    if not ENABLED or not family or "TORCH2RUST_TEST_ROOT" not in os.environ:
        return None
    path = Path(os.environ["TORCH2RUST_TEST_ROOT"]) / "calls" / suite / f"{family}.json"
    return case(family, json.loads(path.read_text())["calls"], suite == "gpu_autograd_ops")


def logical_values(call, result):
    """Check layout-sensitive CUDA kernels against their contiguous CUDA path.

    Keep all output metadata and the original call's errors. Only the numerical
    oracle changes, and only for the documented PyTorch 2.12.1 layout bugs.
    """
    if "results" not in result:
        return result
    op, args = call["op"], call["args"]
    if op in ("nll_loss2d_forward", "nll_loss2d_forward.output") and args["reduction"] == 0:
        # NLLLoss2d.cu returns without writing total_weight. Passing 12 and 42
        # to the out variant returns 12 and 42 respectively. The equivalent
        # CUDA row loss initializes it, as does LossNLL2d.cpp. Check only that
        # scalar by this path, keeping the spatial loss and both layouts.
        x = aten_ops.convert(args["self"], "cuda")
        target = aten_ops.convert(args["target"], "cuda")
        weight = aten_ops.convert(args.get("weight"), "cuda")
        rows = x.movedim(1, -1).reshape(target.numel(), x.size(1))
        _, total = torch.ops.aten.nll_loss_forward(rows, target.flatten(), weight, 0, args.get("ignore_index", -100))
        result["results"][1]["values"] = aten_ops.describe(total, [], True)["values"]
        return result
    if op == "native_group_norm_backward":
        # Internal channel sums use raw pointers, while dX uses strided views.
        names = ("input", "grad_out")
    elif op == "avg_pool2d_backward" and any(args["padding"]):
        # The NHWC kernel selects output windows without adding the padding.
        names = ("self", "grad_output")
    elif op == "adaptive_avg_pool2d.out":
        # The 3D kernel writes consecutive addresses regardless of out.stride().
        names = ("out",)
    else:
        return result
    spec = args[names[0]]
    if len(spec["size"]) != (3 if op == "adaptive_avg_pool2d.out" else 4):
        return result
    if spec["stride"] == aten_ops.strides_of(spec["size"]) or 0 in spec["size"]:
        return result
    if op != "adaptive_avg_pool2d.out" and spec["stride"][1] != 1:
        return result
    arguments = {key: aten_ops.convert(value, "cuda") for key, value in args.items()}
    for name in names:
        arguments[name] = arguments[name].contiguous()
    name, _, overload = op.partition(".")
    outputs = getattr(getattr(torch.ops.aten, name), overload or "default")(**arguments)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    for original, output in zip(result["results"], outputs, strict=True):
        if "values" in original:
            assert original["size"] == list(output.size())
            original["values"] = aten_ops.describe(output, [], True)["values"]
    return result


def worker(pipe, gradients):
    # A device assertion (e.g. an invalid gather index) poisons this CUDA context. Synchronize
    # before answering and let the next call use a new process if the context is lost.
    warnings.simplefilter("ignore")
    torch.backends.mkldnn.set_flags(False)
    torch.cuda.init()
    while (request := pipe.recv()) is not None:
        call, offset = request
        arrays = []

        def store(grad):
            if grad is None:
                return None
            host = grad.detach().cpu().contiguous()
            # NumPy has no bfloat16. Preserve its bits across the worker pipe.
            bf16 = host.dtype == torch.bfloat16
            arrays.append(((host.view(torch.uint16) if bf16 else host).numpy(), bf16))
            return [offset + len(arrays), list(grad.stride())]

        try:
            if (not gradients and call["op"] == "scaled_dot_product_attention"
                    and call["args"]["value"]["dtype"] == "float32" and call["args"]["value"]["offset"] % 4):
                # PyTorch 2.12.1's efficient CUDA kernel faults on a value
                # pointer shifted by seven floats. A clone keeps every
                # logical element, the layout and dtype but aligns the base.
                # Our Rust call still uses the original unaligned storage.
                args = {k: aten_ops.convert(v, "cuda") for k, v in call["args"].items()}
                args["value"] = args["value"].clone()
                output = torch.ops.aten.scaled_dot_product_attention(**args)
                result = {"results": [aten_ops.describe(output, list(aten_ops.flat_tensors(args)), True)]}
            elif gradients:
                result = autograd_ops.gradients(call, store, device="cuda")
            else:
                # This flag asks describe() for elements. The execution device is the second argument.
                result = aten_ops.run_on(dict(call, device="cpu"), "cuda")
                result = logical_values(call, result)
        except (RuntimeError, TypeError, IndexError, ValueError) as error:
            result = autograd_ops.failure(error)
        try:
            torch.cuda.synchronize()
        except RuntimeError as error:
            pipe.send((autograd_ops.failure(error), [], True))
            return
        pipe.send((result, arrays, False))


def case(name, calls, gradients=False):
    def run():
        context = multiprocessing.get_context("spawn")
        process = None
        records, outputs = [], []
        try:
            for call in calls:
                if process is None:
                    pipe, child = context.Pipe()
                    process = context.Process(target=worker, args=(child, gradients), daemon=True)
                    process.start()
                    child.close()
                pipe.send((call, len(outputs)))
                try:
                    result, arrays, restart = pipe.recv()
                except (EOFError, ConnectionError) as error:
                    raise RuntimeError(f"CUDA reference crashed on {call}") from error
                records.append(result)
                for array, bf16 in arrays:
                    value = torch.from_numpy(array)
                    outputs.append(value.view(torch.bfloat16) if bf16 else value)
                if restart:
                    process.join()
                    process = None
        finally:
            if process is not None and process.is_alive():
                pipe.send(None)
                process.join()
        return [torch.frombuffer(bytearray(json.dumps(records).encode()), dtype=torch.uint8), *outputs]

    return Case(name, "calls", run, args={"calls": calls})
