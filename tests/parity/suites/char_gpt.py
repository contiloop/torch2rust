# SPDX-License-Identifier: BSD-3-Clause
"""The example ``examples/python/char_gpt.py`` with the real text.

- ``text`` has the numbers of the first characters and the sizes of the parts, and ``args["chars"]`` all
  characters.
- ``steps`` has the parameters before the training, where the pieces of 100 batches start, the gradients of
  the first step, and the losses of all steps. ``args["names"]`` names the parameters.
- ``program`` has the losses of the program for the seed 0 after some steps, and ``args["text"]`` what it
  writes then.
"""

# Depends on examples/python/char_gpt.py

import sys
from pathlib import Path

import torch
from suites import gpu_cuda
from parity import Case

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/python"))

import char_gpt as example  # noqa: E402

SEED = 0
STEPS = 100
LENGTH = 100
# The part of the text for tests that the program uses here, so that the test in Rust stays short.
HELD_OUT = 10_000
DEVICE = torch.device("cuda" if gpu_cuda.ENABLED else "cpu")


def make(text):
    model = example.GPT(len(text.chars)).to(DEVICE)
    return model, torch.optim.AdamW(model.parameters(), lr=3e-4)


def steps(text):
    torch.manual_seed(SEED)
    model, optimizer = make(text)
    params = [param.detach().clone() for param in model.parameters()]
    starts = torch.randint(len(text.train) - example.CONTEXT, (STEPS, example.BATCH_SIZE))
    grads, losses = [], []
    for batch in starts:
        losses.append(example.train_step(model, optimizer, *(x.to(DEVICE) for x in example.windows(text.train, batch))))
        grads = grads or [param.grad.clone() for param in model.parameters()]
    names = [name for name, _ in model.named_parameters()]
    outputs = [*params, starts, *grads, torch.stack(losses)]
    return Case("steps", "training", lambda: outputs, args={"names": names})


def program(text):
    torch.manual_seed(SEED)
    model, optimizer = make(text)
    loss = example.train(model, optimizer, text.train, STEPS, DEVICE)
    losses = torch.tensor([loss, example.test(model, text.test[:HELD_OUT], DEVICE)], dtype=torch.float64)
    written = example.generate(model, torch.zeros(1, dtype=torch.int64), LENGTH, DEVICE)
    args = {"seed": SEED, "steps": STEPS, "held_out": HELD_OUT, "length": LENGTH, "text": text.decode(written)}
    return Case("program", "training", lambda: [losses], args=args)


def cases():
    text = example.Text(ROOT / "data/tinyshakespeare.txt")
    sizes = torch.tensor([len(text.train), len(text.test)])
    yield Case("text", "data", lambda: [text.train[:1000], text.test[-1000:], sizes], args={"chars": "".join(text.chars)})
    yield steps(text)
    yield program(text)
