# SPDX-License-Identifier: BSD-3-Clause
"""Runs the cases of one suite with the reference PyTorch and stores the results.

Usage: generate.py <suite> <output folder>

A suite is a module in ``suites/`` with a function ``cases()`` that yields ``Case`` objects.
The Rust side (crates/torch2rust-parity) reads ``<suite>.json`` and ``<suite>.bin``.
"""

import faulthandler
import importlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from parity import Case  # noqa: E402

REFERENCE = "2.12.1"


class Blob:
    """Tensor bytes in one file; the JSON refers to them by offset."""

    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, tensor):
        flat = tensor.detach().cpu().contiguous().reshape(-1)
        data = flat.view(torch.uint8).numpy().tobytes() if flat.numel() else b""
        entry = {
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "offset": self.size,
            "nbytes": len(data),
        }
        padding = -len(data) % 8
        self.parts += [data, bytes(padding)]
        self.size += len(data) + padding
        return entry


def cotangent(output):
    """A fixed, uneven weight per element, so that a wrong gradient cannot cancel out."""
    count = max(output.numel(), 1)
    weights = torch.arange(output.numel(), dtype=torch.float64) / count + 0.5
    return weights.reshape(output.shape).to(output.dtype).to(output.device)


def run(case, blob):
    record = {"name": case.name, "op": case.op, "args": case.args, "error": None}
    record["inputs"] = {name: blob.add(value) for name, value in case.inputs.items()}
    leaves = {}
    for name, value in case.inputs.items():
        leaf = value.detach().clone(memory_format=torch.contiguous_format)
        leaves[name] = leaf.requires_grad_() if name in case.grad else leaf
    try:
        outputs = case.run(*leaves.values())
        outputs = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
        record["outputs"] = [blob.add(output) for output in outputs]
        if case.grad:
            roots = [output for output in outputs if output.requires_grad]
            torch.autograd.backward(roots, [cotangent(root) for root in roots])
            grads = {n: leaves[n].grad for n in case.grad}
            record["grads"] = {n: blob.add(g) for n, g in grads.items() if g is not None}
    except Exception as error:
        if not case.fails:
            raise RuntimeError(f"case {case.name} failed in PyTorch") from error
        record["error"] = type(error).__name__
    else:
        if case.fails:
            raise RuntimeError(f"case {case.name} was expected to fail in PyTorch")
    record.setdefault("outputs", [])
    record.setdefault("grads", {})
    return record


def main():
    faulthandler.enable()  # Says which case was running when PyTorch crashes.
    suite, folder = sys.argv[1], Path(sys.argv[2])
    if torch.__version__.split("+")[0] != REFERENCE:
        sys.exit(f"the reference is PyTorch {REFERENCE}, found {torch.__version__}")
    # On x86 PyTorch hands some operators to oneDNN, which rejects operands that broadcast. torch2rust
    # ports PyTorch's own kernels, so those are the reference on every machine.
    torch.backends.mkldnn.set_flags(False)
    torch.manual_seed(0)
    blob = Blob()
    records = []
    module = importlib.import_module(f"suites.{suite}")
    cases = module.cases(cpu=True) if suite == "aten_ops" else module.cases()
    # In a source checkout, generate the same arguments in the same order as
    # the full suite. Only start CUDA workers for the requested family.
    family = os.environ.get("TORCH2RUST_TEST_FAMILY") if suite.startswith("gpu_") else None
    for case in cases:
        if family and os.environ.get("TORCH2RUST_EXPERIMENTAL_CUDA") == "1" and case.name != family:
            continue
        assert isinstance(case, Case)
        records.append(run(case, blob))
    names = [record["name"] for record in records]
    assert len(names) == len(set(names)), "case names must be unique"
    folder.mkdir(parents=True, exist_ok=True)
    # Tests of several crates may generate the same suite at once, so replace files atomically.
    # The JSON goes last: the reader treats it as the sign that the suite is complete.
    outputs = [("bin", b"".join(blob.parts)), ("json", json.dumps({"cases": records}).encode())]
    for extension, data in outputs:
        partial = folder / f"{suite}.{extension}.{os.getpid()}"
        partial.write_bytes(data)
        partial.replace(folder / f"{suite}.{extension}")


if __name__ == "__main__":
    main()
    if os.environ.get("TORCH2RUST_EXPERIMENTAL_CUDA") == "1":
        # The threads of PyTorch for the backward pass on CUDA can abort a process that ends on its own.
        sys.stdout.flush()
        os._exit(0)
