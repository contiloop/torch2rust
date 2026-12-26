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
    if not ENABLED or not family:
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
            if gradients:
                result = autograd_ops.gradients(call, store, device="cuda")
            else:
                # This flag asks describe() for elements. The execution device is the second argument.
                # range.out_ invokes the CPU implementation on device memory
                # and crashes PyTorch 2.12.1. The CUDA overload with an explicit
                # unit step computes the same inclusive range safely.
                reference = call
                if call["op"] == "range.out_":
                    reference = dict(call, op="range.out", args=dict(call["args"], step=1))
                result = aten_ops.run_on(dict(reference, device="cpu"), "cuda")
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
    # PyTorch 2.12.1 RowwisePrune.cpp dereferences the CUDA mask from
    # host code. The reference process segfaults. Exercise the actual
    # device implementation against the CPU-checked path in gpu/tests/ops.rs.
    calls = [call for call in calls if call["op"] != "_rowwise_prune"]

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
