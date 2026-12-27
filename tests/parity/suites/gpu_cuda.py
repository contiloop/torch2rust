# SPDX-License-Identifier: BSD-3-Clause
"""CUDA references never substitute a result or an error from another device."""
import json
import multiprocessing
import os
import warnings
from pathlib import Path

import torch
from torch._prims_common import suggest_memory_format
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


def logical_values(call, result, *, device="cuda"):
    """Correct documented PyTorch CUDA defects while keeping the original metadata and errors."""
    if "results" not in result or call.get("without_values"):
        return result
    op, args = call["op"], call["args"]
    if any(aten_ops.is_tensor(x) and "shares" in x for x in args.values()):
        return result
    if op == "convolution_backward" and call.get("in_float64"):
        # Only the marked 70-to-72 channel weight sum has the integer proof
        # in gpu/convolution.py. Keep the input and bias gradients as returned.
        wide = {name: aten_ops.in_float64(value) for name, value in args.items()}
        exact = aten_ops.run_as_it_is(dict(call, args=wide, device="cpu"), device)
        if "results" not in exact:
            raise RuntimeError(f"Cannot calculate the marked weight gradient: {exact}")
        weight = result["results"][1]
        precise = exact["results"][1]
        if weight["size"] != precise["size"] or weight["dtype"] != "float32" or precise["dtype"] != "float64":
            raise ValueError("Unexpected weight gradient in the marked convolution")
        rounded = torch.tensor(precise["values"], dtype=torch.float32)
        weight["values"] = rounded.tolist()
        return result
    if op in ("nll_loss2d_forward", "nll_loss2d_forward.output") and args["reduction"] == 0:
        # NLLLoss2d.cu returns without writing total_weight. Passing 12 and 42
        # to the out variant returns 12 and 42 respectively. The equivalent
        # CUDA row loss initializes it, as does LossNLL2d.cpp. Check only that
        # scalar by this path, keeping the spatial loss and both layouts.
        x = aten_ops.convert(args["self"], device)
        target = aten_ops.convert(args["target"], device)
        weight = aten_ops.convert(args.get("weight"), device)
        rows = x.movedim(1, -1).reshape(target.numel(), x.size(1))
        _, total = torch.ops.aten.nll_loss_forward(rows, target.flatten(), weight, 0, args.get("ignore_index", -100))
        result["results"][1]["values"] = aten_ops.describe(total, [], True)["values"]
        return result
    return layout_values(op, args, result, device)


def layout(spec):
    return torch.empty_strided(spec["size"], spec["stride"], device="meta")


def row_copy(tensor):
    # contiguous() can keep singleton strides that still select the NHWC kernel.
    return torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device).copy_(tensor)


# SoftMax.cu writes gI in row order. AveragePool2d.cu and DilatedMaxPool2d.cu
# index output pointers in the input's chosen order. AdaptiveAveragePooling.cu
# also writes packed elements, even when resize_ retained a matching strided out.
PACKED_OUTPUTS = {
    "_softmax_backward_data.out": ("grad_input",),
    "avg_pool2d_backward.grad_input": ("grad_input",),
    "adaptive_avg_pool2d.out": ("out",),
    "max_pool2d_with_indices.out": ("out", "indices"),
    "max_pool2d_with_indices_backward.grad_input": ("grad_input",),
}


def needs_packed_output(spec, record, order):
    # A resize may already have discarded the destination strides.
    return (spec["size"] == record["size"] and 0 not in record["size"]
            and not layout(record).is_contiguous(memory_format=order))


def layout_values(op, args, result, device):
    records = result["results"]
    names = PACKED_OUTPUTS.get(op, ())
    inputs = ()
    if op == "native_group_norm_backward":
        # Internal channel sums use raw pointers, while dX uses strided views.
        x = layout(args["input"])
        if x.is_contiguous() or not x.is_contiguous(memory_format=torch.channels_last):
            return result
        inputs = ("input", "grad_out")
    elif not names and op != "avg_pool2d_backward":
        return result

    order = torch.contiguous_format
    if "pool2d" in op:
        order = suggest_memory_format(layout(args["self"]))
    if op in ("avg_pool2d_backward", "avg_pool2d_backward.grad_input"):
        # AveragePool2d.cu selects windows with h,w instead of h+padH,w+padW.
        if order == torch.channels_last and any(args.get("padding", ())):
            inputs = ("self", "grad_output")

    affected = set(range(len(records))) if inputs else set()
    for i, name in enumerate(names):
        if needs_packed_output(args[name], records[i], order):
            affected.add(i)
    if not affected:
        return result

    arguments = {key: aten_ops.convert(value, device) for key, value in args.items()}
    for name in inputs:
        arguments[name] = row_copy(arguments[name])
    for i, name in enumerate(names):
        if i in affected:
            arguments[name] = arguments[name].new_empty(0)
    name, _, overload = op.partition(".")
    outputs = getattr(getattr(torch.ops.aten, name), overload or "default")(**arguments)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    for i, (original, output) in enumerate(zip(records, outputs, strict=True)):
        if i in affected and "values" in original:
            if original["size"] != list(output.size()) or original["dtype"] != str(output.dtype).removeprefix("torch."):
                raise ValueError(f"{op} changed output shape or dtype in the contiguous reference")
            original["values"] = aten_ops.describe(output, [], True)["values"]
    return result


def exact_gradients(call, result, arrays, first, *, device="cuda"):
    """Keep the original metadata. See test_gpu_cuda.py for the exact sums and products."""
    if "error" in result or not result.get("first", {}).get("self"):
        return
    if call["op"] in ("reflection_pad2d", "reflection_pad3d", "replication_pad2d", "replication_pad3d", "avg_pool2d"):
        grad = spatial_gradient(call, device)
        if grad is not None:
            store_first(call, result, arrays, first, grad)
        return
    if call["op"] not in ("tanh", "tanh_"):
        return
    spec = call["args"]["self"]
    if spec["dtype"] not in ("float16", "bfloat16"):
        return
    # See python/tests/test_gradient_precision.py. BinaryMiscBackwardOpsKernels.cu
    # rounds the square before subtracting it from one.
    if spec != dict(aten_ops.T([2, 3, 1, 1], spec["dtype"]), stride=[1, 2, 1, 1]):
        return
    _, (output,) = autograd_ops.forward(call, True, device)
    saved = output.detach()
    weight = autograd_ops.weight(saved, 19)
    factor = 1 - saved.double().square()
    grad = weight * factor
    store_first(call, result, arrays, first, grad.to(output.dtype))

    place = result.get("second", {}).get("self")
    if saved.dtype != torch.float16 or not place:
        return
    index = place[0] - first - 1
    if not 0 <= index < len(arrays):
        raise IndexError(f"Missing second gradient for {call['op']}")
    # Preserve the half multiplies in tanh_backward's output derivative.
    # Only its final call to tanh_backward uses the more accurate product,
    # and only where the raw result exhibits exactly the staged rounding.
    incoming = autograd_ops.weight(saved, 23) * ((-2 * saved) * weight)
    staged = incoming * (1 - saved.square())
    exact = incoming * factor
    rounded = exact.half()
    raw = torch.from_numpy(arrays[index][0]).to(saved.device)
    closer = (rounded - exact).abs() < (raw - exact).abs()
    arrays[index] = as_array(torch.where((raw == staged) & closer, rounded, raw))


def spatial_gradient(call, device):
    args = call["args"]
    spec = args["self"]
    if call["op"] == "avg_pool2d":
        # AveragePool2d.cu NHWC omits the pad when selecting windows. As in
        # layout_values, run the same backward on a row-major CUDA tensor.
        if args != dict(self=aten_ops.T([3, 2, 7, 3], "float64", "channels_last"), kernel_size=[3, 2],
                        stride=[2, 2], padding=[0, 1], ceil_mode=False, count_include_pad=False, divisor_override=3):
            return None
        x = row_copy(aten_ops.make(spec, device))
    else:
        # At most 27 multiples of 2^-13 in [-2,2]. CUDA float atomic adds
        # are exact in any order. Promote the original weights after rounding.
        dims = int(call["op"][-2])
        if spec["dtype"] not in ("float16", "bfloat16") or args != dict(
            self=aten_ops.T([2] + [4] * dims, spec["dtype"]), padding=[1, 2] * dims
        ):
            return None
        x = aten_ops.make(spec, device).float()
    op = getattr(torch.ops.aten, call["op"])
    original = op(**dict(args, self=aten_ops.make(spec, device)))
    output = op(**dict(args, self=x.requires_grad_()))
    (grad,) = torch.autograd.grad(output, x, autograd_ops.weight(original, 19).to(x.dtype))
    return grad.to(original.dtype)


def store_first(call, result, arrays, first, grad):
    for stage in ("first", "graph_first"):
        place = result.get(stage, {}).get("self")
        if place:
            index = place[0] - first - 1
            if not 0 <= index < len(arrays):
                raise IndexError(f"Missing {stage} gradient for {call['op']}")
            arrays[index] = as_array(grad)


def as_array(tensor):
    """NumPy has no bfloat16. This keeps its bits on the way through the pipe."""
    host = tensor.detach().cpu().contiguous()
    bf16 = host.dtype == torch.bfloat16
    return (host.view(torch.uint16) if bf16 else host).numpy(), bf16


def fault(call, message=""):
    """Why PyTorch leaves its memory in a call, which then has no result to compare with."""
    # GridSampler.cpp:594-596 and 763-767 dereference raw pointers in CPU
    # loops even for device tensors. Both forward and gradient workers call
    # fault before dispatch. Keep the record, never substitute a CUDA result.
    if call["op"].partition(".")[0] in ("_grid_sampler_2d_cpu_fallback", "_grid_sampler_2d_cpu_fallback_backward"):
        return "PyTorch 2.12.1 grid sampler CPU fallback dereferences CUDA addresses on the host"
    if call["op"] == "adaptive_avg_pool2d.out":
        # AdaptiveAveragePooling.cu skips resize_ for an already channels-last
        # destination but addresses it with the requested shape. One suite
        # call writes 2*1*2*3 elements into storage for only 2*3*1*1.
        args = call["args"]
        x, out, size = args["self"], args["out"], args["output_size"]
        if (
            len(size) == 2 and min(size) >= 0
            and out["size"] != x["size"][:2] + list(size)
            and x["dtype"] == out["dtype"] and not x.get("host") and not out.get("host")
            and suggest_memory_format(layout(x)) == torch.channels_last
            and layout(out).is_contiguous(memory_format=torch.channels_last)
        ):
            return "PyTorch CUDA skips resizing a wrong-sized channels-last adaptive pool output"
    if call["op"] not in ("embedding", "embedding_backward", "embedding_dense_backward"):
        return None
    if "illegal memory access" in message:
        # The kernels for the sums get no threads if the rows have no elements. The next step reads
        # what they should have written.
        return "PyTorch reads outside of its memory for rows without elements"
    args = call["args"]
    if call["op"] == "embedding" or args["indices"]["dtype"] not in ("int32", "int64"):
        return None
    indices = args["indices"].get("value") or []
    if any(i != args["padding_idx"] and not 0 <= i < args["num_weights"] for i in indices):
        # The sum for the row -1 goes to the memory in front of the table, without an error.
        return "PyTorch writes outside of the table for a wrong index"
    return None


def candidates(call, result):
    """Where an index names a place more than once, any of the values may win, in PyTorch as well.
    Adds the values of each such place."""
    op, args = call["op"].partition(".")[0], call["args"]
    if "results" not in result or any(aten_ops.is_tensor(x) and "shares" in x for x in args.values()):
        return
    if op.rstrip("_") == "scatter" and "src" in args and "reduce" not in args:
        source, places = "src", lambda x, a: x.gather(a["dim"], a["index"].long())
    elif op.rstrip("_") == "index_put" and not args.get("accumulate"):
        source, places = "values", lambda x, a: torch.ops.aten.index.Tensor(x, a["indices"])
    else:
        return
    a = {name: aten_ops.convert(value, "cpu") for name, value in args.items()}
    if a["index" if source == "src" else source].numel() == 0 or a[source].is_complex():
        return
    if a["self"].dim() == 0 or a["self"].numel() == 0:
        return
    places = places(torch.arange(a["self"].numel()).reshape(a["self"].size()), a)
    values = a[source]
    if source == "src":
        values = values[tuple(slice(size) for size in places.size())]
    found = {}
    for place, value in zip(places.flatten().tolist(), values.expand(places.size()).flatten().tolist(), strict=True):
        found.setdefault(place, []).append(aten_ops.json_number(int(value) if isinstance(value, bool) else value))
    result["results"][0]["candidates"] = {place: values for place, values in found.items() if len(values) > 1}


def safe_call(call):
    """Avoid two PyTorch 2.12.1 device faults before dispatch."""
    args = call["args"]
    if call["op"] == "range.out_":
        # The overload without a step invokes the CPU implementation on device memory.
        return dict(call, op="range.out", args=dict(args, step=1))
    if call["op"] == "scaled_dot_product_attention":
        spec = args["value"]
        if spec["dtype"] == "float32" and spec["offset"] % 4:
            # The efficient kernel loads four floats from a misaligned address.
            # Move the storage slice to an aligned base, keeping even non-dense strides.
            value = aten_ops.make(spec, "cpu")
            count = value.untyped_storage().nbytes() // value.element_size() - value.storage_offset()
            storage = value.as_strided((count,), (1,))
            aligned = dict(spec, offset=0, value=storage.tolist())
            return dict(call, args=dict(args, value=aligned))
    return call


def worker(pipe, gradients):
    # A device assertion (e.g. an invalid gather index) poisons this CUDA context. Synchronize
    # before answering and let the next call use a new process if the context is lost.
    warnings.simplefilter("ignore")
    torch.backends.mkldnn.set_flags(False)
    # cuDNN defaults to TF32 convolution. Request full float32 arithmetic
    # without overriding an explicit allow_tf32 argument on _convolution.
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.cuda.init()
    while (request := pipe.recv()) is not None:
        call, offset = request
        arrays = []

        def store(grad):
            if grad is None:
                return None
            arrays.append(as_array(grad))
            return [offset + len(arrays), list(grad.stride())]

        if reason := fault(call):
            pipe.send(({"skipped": reason}, [], False))
            continue
        reference = safe_call(call)
        try:
            if gradients:
                result = autograd_ops.gradients(reference, store, device="cuda")
            else:
                # "cpu" requests values in the record. The execution device is CUDA.
                result = aten_ops.run_as_it_is(dict(reference, device="cpu"), "cuda")
        except (RuntimeError, TypeError, IndexError, ValueError) as error:
            result = autograd_ops.failure(error)
        try:
            torch.cuda.synchronize()
        except RuntimeError as error:
            reason = fault(call, str(error))
            # CUDA assertions can persist after the failing backward pass.
            # Preserve its stage and retire the poisoned worker.
            if gradients and not reason and any(
                result.get(stage, {}).get("error") == type(error).__name__
                for stage in ("first", "second")
            ):
                pipe.send((result, arrays, True))
                return
            pipe.send(({"skipped": reason} if reason else autograd_ops.failure(error), [], True))
            return
        if reason := fault(call, result.get("message", "")):
            result = {"skipped": reason}
        # A failed numerical check is a broken reference, never an operator error.
        # Finish it before the next call so asynchronous failures cannot migrate.
        elif gradients:
            exact_gradients(call, result, arrays, offset)
        else:
            result = logical_values(call, result)
            candidates(call, result)
        torch.cuda.synchronize()
        pipe.send((result, arrays, False))


def case(name, calls, gradients=False):
    # PyTorch 2.12.1 RowwisePrune.cpp dereferences the CUDA mask from
    # host code. The reference process segfaults. Exercise the actual
    # device implementation against the CPU-checked path in gpu/tests/ops.rs.
    calls = [call for call in calls if call["op"] != "_rowwise_prune"]
    # Validate prepared inputs outside the worker's operator exception handler.
    for example in calls:
        aten_ops.check_reference_buffers(example)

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
                if name == "vendor_convolutions":
                    # A CPU-only build must not produce a passing CUDA comparison
                    # by returning matching missing-kernel errors on both sides.
                    if gradients:
                        first = result.get("first", {})
                        if "second" not in result or not all(
                            isinstance(first.get(arg), list) for arg in call["requires_grad"]
                        ):
                            raise RuntimeError(f"Missing CUDA gradients for {call['op']}: {result}")
                    elif not result.get("results"):
                        raise RuntimeError(f"Missing CUDA result for {call['op']}: {result}")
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
