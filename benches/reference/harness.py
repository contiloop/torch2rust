# SPDX-License-Identifier: BSD-3-Clause
"""The PyTorch side of ``cargo xtask bench``: measures benchmarks when asked for them by name.

The rules are those of ``benches/harness.rs``; change both together.
"""

import sys
from time import perf_counter

WARM_UP = 0.020
MEASURE = 0.060


def run(duration, call):
    start = perf_counter()
    calls = 0
    while perf_counter() - start < duration or calls == 0:
        for _ in range(8):
            call()
        calls += 8
    return (perf_counter() - start) / calls


def serve(benchmarks):
    """``benchmarks`` maps a name to a function that prepares the inputs and returns the call."""
    if sys.argv[1:] == ["list"]:
        print("\n".join(benchmarks))
        return
    if sys.argv[1:] != ["serve"]:
        sys.exit("this program belongs to `cargo xtask bench`")
    prepared = {}
    for line in sys.stdin:
        name = line.strip()
        if name not in prepared:
            prepared[name] = benchmarks[name]()
        run(WARM_UP, prepared[name])
        print(repr(run(MEASURE, prepared[name])), flush=True)
