# SPDX-License-Identifier: BSD-3-Clause
"""Time synchronized batches after kernel compilation, alternating packages."""
import statistics
import sys
import time
from pathlib import Path

import torch
import torch2rust

sys.path.insert(0, str(Path("python/tests").resolve()))
from examples import ROOT, example, network, optimizer_of


def step(module, name, size):
    if name == "matmul":
        x = module.randn(size, size, device="cuda")
        return lambda: x @ x
    program = example(name, module)
    module.manual_seed(0)
    if name == "char_gpt":
        text = program.Text(ROOT / "data/tinyshakespeare.txt")
        model = program.GPT(len(text.chars))
        starts = module.randint(len(text.train) - program.CONTEXT, (program.BATCH_SIZE,))
        batch = program.windows(text.train, starts)
    else:
        model = network(name, module)
        data = example("mnist_mlp", module).read(ROOT / "data/mnist", "train")
        batch = next(iter(module.utils.data.DataLoader(data, 64)))
    model.to("cuda")
    optimizer = optimizer_of(name, model, module)
    x, y = (t.to("cuda") for t in batch)
    return lambda: program.train_step(model, optimizer, x, y)


def measure(name, size):
    modules = (torch, torch2rust)
    steps = {m: step(m, name, size) for m in modules}
    samples = {m: [] for m in modules}
    for i in range(10):
        for m in modules if i % 2 else reversed(modules):
            m.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                steps[m]()
            m.cuda.synchronize()
            if i:
                samples[m].append((time.perf_counter() - start) * 200)
    for m in modules:
        print(name, size, m.__name__, statistics.median(samples[m]), "ms per step", flush=True)


if "--check" not in sys.argv:
    for size in (256, 1024, 4096) if sys.argv[1] == "matmul" else (None,):
        measure(sys.argv[1], size)
