# SPDX-License-Identifier: BSD-3-Clause
"""The training of the example ``examples/python/char_gpt.py``, with its own functions.
``crates/torch2rust/benches/char_gpt.rs`` does the same with those of its twin in Rust.

PyTorch has several implementations of AdamW, and the fastest depends on the machine. The rows for a step try
them first, take the fastest, and name it on the standard error.
"""

import sys
from pathlib import Path

import torch
from harness import fastest, serve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/python"))

import char_gpt as example  # noqa: E402

# So small that thousands of steps change nothing that matters for the speed.
LR = 1e-9
OPTIMIZERS = {"the default": {}, "foreach": {"foreach": True}, "fused": {"fused": True}}
# A step on the GPU is short next to the wait for it.
GPU_STEPS = 8


def model_and_batch(device):
    text = example.Text(ROOT / "data/tinyshakespeare.txt")
    starts = torch.arange(example.BATCH_SIZE) * 1000
    model = example.GPT(len(text.chars)).to(device)
    return model, *(x.to(device) for x in example.windows(text.train, starts))


def forward(device, count):
    def prepare():
        model, chars, targets = model_and_batch(device)

        @torch.no_grad()
        def call():
            for _ in range(count):
                example.loss_of(model, chars, targets)
            if device == "mps":
                torch.mps.synchronize()

        return call

    return prepare


def step(name, device, count):
    def make(options):
        model, chars, targets = model_and_batch(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, **options)

        def call():
            for _ in range(count):
                example.train_step(model, optimizer, chars, targets)
            if device == "mps":
                torch.mps.synchronize()

        return call

    return lambda: fastest(name, {label: make(options) for label, options in OPTIMIZERS.items()}, 5)


if __name__ == "__main__":
    torch.manual_seed(0)
    benchmarks = {"forward": forward("cpu", 1), "step": step("step", "cpu", 1)}
    if torch.backends.mps.is_available():
        benchmarks[f"mps_forward_x{GPU_STEPS}"] = forward("mps", GPU_STEPS)
        benchmarks[f"mps_step_x{GPU_STEPS}"] = step("mps_step", "mps", GPU_STEPS)
    serve(benchmarks)
