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


# These kernels write one element after the other, in the order of the input, whatever strides the
# outputs have.
WRITES_WITHOUT_STRIDES = {
    "_softmax_backward_data.out": ["grad_input"],
    "adaptive_avg_pool2d.out": ["out"],
    "avg_pool2d_backward.grad_input": ["grad_input"],
    "max_pool2d_with_indices.out": ["out", "indices"],
    "max_pool2d_with_indices_backward.grad_input": ["grad_input"],
}
# These read one element after the other from inputs whose channels come last.
READS_WITHOUT_STRIDES = {
    # The sums over a channel do, while the gradient of the input goes through a view.
    "native_group_norm_backward": ["input", "grad_out"],
    # The kernel for channels last forgets the padding when it looks for the windows of an element.
    "avg_pool2d_backward": ["self", "grad_output"],
    "avg_pool2d_backward.grad_input": ["self", "grad_output"],
}
# These round what they compute in between to the type of the input. The mean and the deviation of
# the group norm, and the products with the weights of the attention, are off by several units then.
ROUNDS_IN_BETWEEN = ("native_group_norm", "scaled_dot_product_attention")
REDUCED = ("float16", "bfloat16")


def run_with(op, arguments):
    name, _, overload = op.partition(".")
    outputs = getattr(getattr(torch.ops.aten, name), overload or "default")(**arguments)
    return [outputs] if isinstance(outputs, torch.Tensor) else outputs


def in_rows(tensor):
    """A copy whose strides are those of rows, also where another layout would fit as well."""
    return torch.empty(tensor.size(), dtype=tensor.dtype, device=tensor.device).copy_(tensor)


def with_rows(value, kinds=()):
    """The same numbers in rows, and in ``float64`` if the type is one of these."""
    if not aten_ops.is_tensor(value):
        return value
    numbers = [aten_ops.json_number(x) for x in aten_ops.convert(value, "cpu").flatten().tolist()]
    dtype = "float64" if value["dtype"] in kinds else value["dtype"]
    return dict(value, stride=aten_ops.strides_of(value["size"]), offset=0, value=numbers, dtype=dtype)


def is_reduced(call):
    return any(aten_ops.is_tensor(x) and x["dtype"] in REDUCED for x in call["args"].values())


def replace_values(result, outputs):
    for record, output in zip(result["results"], outputs, strict=True):
        if "values" in record:
            assert record["size"] == list(output.size())
            output = output.to(getattr(torch, record["dtype"]))
            record["values"] = aten_ops.describe(output, [], True)["values"]
    return result


def logical_values(call, result):
    """Computes the elements by another way of PyTorch for CUDA where a kernel is known to be wrong.

    Sizes, strides and errors stay those of the call itself.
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
    if any(aten_ops.is_tensor(x) and "shares" in x for x in args.values()):
        return result
    if op in ROUNDS_IN_BETWEEN and is_reduced(call) and not 0 < args.get("dropout_p", 0) < 1:
        return replace_values(result, run_with(op, convert_all({k: with_rows(v, REDUCED) for k, v in args.items()})))
    outputs = WRITES_WITHOUT_STRIDES.get(op, [])
    inputs = READS_WITHOUT_STRIDES.get(op, [])
    if not outputs and not any(has_channels_last(args[name]) for name in inputs):
        return result
    arguments = convert_all(args)
    for name in inputs:
        arguments[name] = in_rows(arguments[name])
    for name in outputs:
        arguments[name] = arguments[name].new_empty(0)
    again = run_with(op, arguments)
    if op == "adaptive_avg_pool2d.out" and result["results"][0]["size"] != list(again[0].size()):
        # An output with the channels last keeps a wrong size, and the kernel writes as if it had the
        # right one.
        return {"skipped": "PyTorch does not resize an output with the channels last"}
    return replace_values(result, again)


def convert_all(args):
    return {name: aten_ops.convert(value, "cuda") for name, value in args.items()}


def has_channels_last(spec):
    size, stride = spec["size"], spec["stride"]
    return len(size) == 4 and 0 not in size and stride[1] == 1 and stride != aten_ops.strides_of(size)


def exact_gradients(call, result, arrays, first):
    """Replaces gradients by more exact ones of PyTorch where its kernels are known to be off.

    ``first`` is how many arrays came before those of the call.
    """
    op, args = call["op"], call["args"]
    if "error" in result or 0 < args.get("dropout_p", 0) < 1:
        return
    stages, kinds = {"first": "first", "graph_first": "first"}, ()
    if "conv" in op:
        # cuDNN is up to 2e-2 away from the exact sums. In a reduced type, the gradients of a backward
        # pass come from several operators, each of which rounds, so exact sums say nothing about them.
        if is_reduced(call) and "backward" in op:
            return
        kinds = (*REDUCED, "float32")
        stages["second"] = "second"
    elif op == "scaled_dot_product_attention" and is_reduced(call):
        # See ROUNDS_IN_BETWEEN.
        kinds = REDUCED
    elif op in ("tanh", "tanh_") and is_reduced(call):
        # TanhBackward rounds the square of the result, and then the difference from 1. Where that is
        # 0.07, the first error alone is up to 3e-3 of it.
        output = torch.tanh(aten_ops.convert(args["self"], "cuda"))
        y = output.double()
        grad = autograd_ops.weight(output, 19) * (1 - y.square())
        second = autograd_ops.weight(output, 23) * -2 * y * grad
        for stage, value in (("first", grad), ("graph_first", grad), ("second", second)):
            place = (result.get(stage) or {}).get("self")
            if place:
                arrays[place[0] - first - 1] = as_array(value.to(output.dtype))
        return
    elif op.startswith("avg_pool2d"):
        # See READS_WITHOUT_STRIDES.
        stages["second"] = "second"
    else:
        return
    exact, weight = [], autograd_ops.weight
    reduced = {getattr(torch, x["dtype"]) for x in args.values() if aten_ops.is_tensor(x) and x["dtype"] in kinds}

    def store(grad):
        exact.append(grad)
        return len(exact) - 1

    def rounded_weight(output, period):
        for dtype in reduced:
            values = aten_ops.pattern(output.numel(), dtype, period).reshape(output.shape)
            return values.to(output.device, output.dtype)
        return weight(output, period)

    autograd_ops.weight = rounded_weight
    try:
        wide = dict(call, args={name: with_rows(value, kinds) for name, value in args.items()})
        precise = autograd_ops.gradients(wide, store, device="cuda")
    finally:
        autograd_ops.weight = weight
    for stage, source in stages.items():
        for name, place in (result.get(stage) or {}).items():
            if isinstance(place, list):
                grad = exact[precise[source][name]]
                arrays[place[0] - first - 1] = as_array(grad.to(getattr(torch, args[name]["dtype"])))


def as_array(tensor):
    """NumPy has no bfloat16. This keeps its bits on the way through the pipe."""
    host = tensor.detach().cpu().contiguous()
    bf16 = host.dtype == torch.bfloat16
    return (host.view(torch.uint16) if bf16 else host).numpy(), bf16


def fault(call, message=""):
    """Why PyTorch leaves its memory in a call, which then has no result to compare with."""
    if call["op"] not in ("embedding", "embedding_backward", "embedding_dense_backward"):
        return None
    if "invalid configuration argument" in message:
        return "PyTorch starts no threads for a gradient without rows, which is an error"
    if "illegal memory access" in message:
        # The kernels for the sums get no threads if the rows have no elements. The next step reads
        # what they should have written.
        return "PyTorch reads outside of its memory for rows without elements"
    args = call["args"]
    if call["op"] != "embedding" and any(not 0 <= i < args["num_weights"] for i in args["indices"].get("value") or []):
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
    for place, value in zip(places.flatten().tolist(), values.expand(places.size()).flatten().tolist()):
        found.setdefault(place, []).append(aten_ops.json_number(int(value) if value in (True, False) else value))
    result["results"][0]["candidates"] = {place: values for place, values in found.items() if len(values) > 1}


def attention(call):
    """The efficient kernel fails for some memory that its caller lets through. A copy of the same
    numbers works there, and this side has to compute the same without one."""
    args = convert_all(call["args"])
    if args["value"].storage_offset() % 4:
        # Loads of four numbers from such an address are a fault that ends the process.
        args["value"] = args["value"].clone()
    torch.manual_seed(1)
    try:
        output = torch.ops.aten.scaled_dot_product_attention(**args)
    except RuntimeError as error:
        if "last dimension must be contiguous" not in str(error):
            return autograd_ops.failure(error)
        # A mask with one column is repeated for all keys, which the kernel does not take.
        size = [args["query"].size(-2), args["key"].size(-2)]
        args["attn_mask"] = args["attn_mask"].expand(*args["attn_mask"].size()[:-2], *size).contiguous()
        output = torch.ops.aten.scaled_dot_product_attention(**args)
    return {"results": [aten_ops.describe(output, list(aten_ops.flat_tensors(args)), True)]}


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
            arrays.append(as_array(grad))
            return [offset + len(arrays), list(grad.stride())]

        try:
            if not gradients and call["op"] == "scaled_dot_product_attention" and call["args"]["value"]["dtype"] == "float32":
                result = attention(call)
            elif gradients:
                result = autograd_ops.gradients(call, store, device="cuda")
                exact_gradients(call, result, arrays, offset)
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
                candidates(call, result)
        except (RuntimeError, TypeError, IndexError, ValueError) as error:
            result = autograd_ops.failure(error)
        try:
            torch.cuda.synchronize()
        except RuntimeError as error:
            reason = fault(call, str(error))
            pipe.send(({"skipped": reason} if reason else autograd_ops.failure(error), [], True))
            return
        if reason := fault(call, result.get("message", "")):
            result = {"skipped": reason}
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
