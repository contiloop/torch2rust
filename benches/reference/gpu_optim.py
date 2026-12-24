# SPDX-License-Identifier: BSD-3-Clause
"""The benchmarks of ``optim`` on ``mps``. A call makes one step, or 16 if the name ends with ``x16``, and
then waits for the GPU. ``crates/torch2rust-optim/benches/gpu_optim.rs`` has the same.
"""

import torch
from harness import serve
from optim import benchmarks_on

torch.manual_seed(0)
benchmarks = {}
for repeats, suffix in [(1, ""), (16, "_x16")]:
    for name, benchmark in benchmarks_on("mps", repeats, torch.mps.synchronize).items():
        benchmarks[name + suffix] = benchmark
serve(benchmarks)
