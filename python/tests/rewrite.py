# SPDX-License-Identifier: BSD-3-Clause
"""Runs a program that was written for PyTorch with torch2rust: only the lines that import it change."""

import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

IMPORTS = [
    (r"^(\s*)import torch$", r"\1import torch2rust as torch"),
    (r"^(\s*)import torch\.([\w.]+) as (\w+)$", r"\1import torch2rust.\2 as \3"),
    (r"^(\s*)from torch(\.[\w.]+)? import ", r"\1from torch2rust\2 import "),
]
# Files next to a program that import PyTorch as well, and the lines that import them.
NEIGHBOURS = r"^from (generate|parity|mnist_mlp) import "
SUITES = r"^from suites import (\w+)$"


def rewrite(source):
    for pattern, replacement in IMPORTS:
        source = re.sub(pattern, replacement, source, flags=re.MULTILINE)
    source = re.sub(NEIGHBOURS, r"from torch2rust_\1 import ", source, flags=re.MULTILINE)
    return re.sub(SUITES, r"import torch2rust_\1 as \1", source, flags=re.MULTILINE)


def load(path, module):
    """The program in a file as a module that uses ``module`` for PyTorch."""
    folder = str(ROOT / "examples/python")
    if folder not in sys.path:
        # In front, because `benches/reference` has files with the names of the examples.
        sys.path.insert(0, folder)
    is_ours = module.__name__ == "torch2rust"
    path = ROOT / path
    name = f"{module.__name__}_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    source = path.read_text()
    if is_ours:
        for neighbour in re.findall(NEIGHBOURS, source, re.MULTILINE) + re.findall(SUITES, source, re.MULTILINE):
            folder = path.parent if (path.parent / f"{neighbour}.py").exists() else ROOT / "tests/parity"
            load(folder / f"{neighbour}.py", module)
        source = rewrite(source)
    program = types.ModuleType(name)
    program.__file__ = str(path)
    # Classes of the program are found by this name when they are pickled.
    sys.modules[name] = program
    exec(compile(source, str(path), "exec"), program.__dict__)
    return program
