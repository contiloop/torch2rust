# SPDX-License-Identifier: BSD-3-Clause
"""Lists the names that PyTorch has and the package ``torch2rust`` lacks.

The package reads the list, so that using such a name is an error that says what is missing. Run it after
``cargo xtask python`` whenever the package has got new names or modules, and build the package again:

    PYTHONPATH=target/python .venv/bin/python python/tools/missing_names.py

With ``--check``, it only says whether the list is right.
"""

import importlib
import operator
import pkgutil
import sys
import types
import typing
from pathlib import Path

import torch
import torch2rust

LIST = Path(__file__).resolve().parent.parent / "src/missing_names.txt"
CLASSES = ["Tensor", "UntypedStorage", "Generator", "Size", "device", "dtype", "nn.Module", "optim.Optimizer"]


def modules_of(package):
    """The names of all modules, without importing them. Those for internal use begin with an underscore."""
    found = set()
    folders = [(package.__path__, "")]
    while folders:
        path, prefix = folders.pop()
        for module in pkgutil.iter_modules(path):
            if module.name.startswith("_"):
                continue
            found.add(prefix + module.name)
            if module.ispkg:
                folders.append(([f"{folder}/{module.name}" for folder in path], f"{prefix}{module.name}."))
    return found


def is_own(place, name, value):
    """Whether PyTorch has the name for its users, and not because a file imports it for itself."""
    if isinstance(value, types.ModuleType):
        return value.__name__ == f"{place}.{name}"
    if isinstance(value, (torch.Tensor, typing.TypeVar)) or name == "TYPE_CHECKING":
        return False
    origin = getattr(value, "__module__", None)
    if not isinstance(origin, str):
        return True
    # The versions of Python differ in what they take from `typing_extensions`.
    imported = {*sys.stdlib_module_names, "typing_extensions"} - {"builtins"}
    return origin.split(".")[0] not in imported


def missing(place, original, own):
    names = {name for name in dir(original) if not name.startswith("_") and not hasattr(own, name)}
    return " ".join(sorted(name for name in names if is_own(place, name, getattr(original, name, None))))


def changes(old, new):
    """The names that are only in one of two lists."""
    old, new = (dict(line.split(":") for line in text.splitlines()[1:]) for text in (old, new))
    for place in sorted({*old, *new}):
        before, now = (set(names.get(place, "").split()) for names in (old, new))
        yield from (f"{place}: {name} is not missing" for name in sorted(before - now))
        yield from (f"{place}: {name} is missing" for name in sorted(now - before))


def main():
    own_modules = modules_of(torch2rust)
    lines = ["# Written by python/tools/missing_names.py. Do not edit."]
    lines.append(f"modules: {' '.join(sorted(modules_of(torch) - own_modules))}")
    lines.append(f"torch: {missing('torch', torch, torch2rust)}")
    for name in sorted(own_modules):
        try:
            original = importlib.import_module(f"torch.{name}")
        except ModuleNotFoundError:
            continue  # `safetensors` is a package of its own.
        own = importlib.import_module(f"torch2rust.{name}")
        lines.append(f"torch.{name}: {missing(f'torch.{name}', original, own)}")
    for name in CLASSES:
        original, own = (operator.attrgetter(name)(module) for module in (torch, torch2rust))
        lines.append(f"torch.{name}: {missing(f'torch.{name}', original, own)}")
    text = "".join(f"{line.rstrip()}\n" for line in lines)
    if "--check" not in sys.argv:
        LIST.write_text(text)
    elif LIST.read_text() != text:
        for change in changes(LIST.read_text(), text):
            print(change)
        sys.exit(f"{LIST.name} is out of date; run python/tools/missing_names.py and build the package again")


if __name__ == "__main__":
    main()
