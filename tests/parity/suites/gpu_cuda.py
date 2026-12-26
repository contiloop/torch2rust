# SPDX-License-Identifier: BSD-3-Clause
"""CUDA references never substitute a result or an error from another device."""
import json
import multiprocessing
import os
import warnings
from pathlib import Path

import torch
from parity import Case
from suites import aten_ops, autograd_ops

ENABLED = os.environ.get("TORCH2RUST_EXPERIMENTAL_CUDA") == "1"
DEVICE = "cuda" if ENABLED else "mps"


def prepared(suite):
    """The bundle contains arguments only. A checkout makes the same calls from source."""
    family = os.environ.get("TORCH2RUST_TEST_FAMILY")
    if not ENABLED or not family:
        return None
    path = Path(os.environ["TORCH2RUST_TEST_ROOT"]) / "calls" / suite / f"{family}.json"
    return case(family, json.loads(path.read_text())["calls"], suite == "gpu_autograd_ops")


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
            arrays.append(grad.detach().cpu().contiguous().numpy())
            return [offset + len(arrays), list(grad.stride())]

        try:
            if gradients:
                result = autograd_ops.gradients(call, store, device="cuda")
            else:
                # This flag asks describe() for elements. The execution device is the second argument.
                result = aten_ops.run_on(dict(call, device="cpu"), "cuda")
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
                outputs.extend(torch.from_numpy(array) for array in arrays)
                if restart:
                    process.join()
                    process = None
        finally:
            if process is not None and process.is_alive():
                pipe.send(None)
                process.join()
        return [torch.frombuffer(bytearray(json.dumps(records).encode()), dtype=torch.uint8), *outputs]

    return Case(name, "calls", run, args={"calls": calls})
