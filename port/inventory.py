# SPDX-License-Identifier: BSD-3-Clause
"""Record PyTorch's public paths and operator schemas without importing torch2rust."""

import argparse
import importlib
import pkgutil
import sys
import types
import typing
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import yaml

PORT = Path(__file__).resolve().parent
INVENTORY = PORT / "inventory.txt"
NATIVE = PORT.parent / "crates/torch2rust-codegen/upstream/native_functions.yaml"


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


def python_names():
    # TensorBoard is a locked dependency because merely recording its three
    # module paths would omit SummaryWriter, its methods and its re-exports.
    modules = {"torch": torch}
    # Import first so that names attached to parents do not depend on traversal order.
    for name in sorted(modules_of(torch)):
        path = f"torch.{name}"
        modules[path] = importlib.import_module(path)
    rows = dict.fromkeys(modules, "module")
    exports = defaultdict(list)
    values = {}
    for path, module in modules.items():
        for name in dir(module):
            if name.startswith("_"):
                continue
            value = getattr(module, name, None)
            if not is_own(path, name, value):
                continue
            key = f"{path}.{name}"
            if key in modules:
                if not callable(value):
                    continue
                key += "()"  # torch.autograd.gradcheck also names a module.
            # Interning a string or a small integer does not make two constants aliases.
            if type(value) in (type(None), bool, int, float, complex, str, bytes, tuple):
                rows[key] = "name"
                continue
            exports[id(value)].append(key)
            values[id(value)] = value  # Keep dynamic exports alive during identity comparisons.

    classes = {}
    for identity, paths in exports.items():
        value = values[identity]
        definition = None
        if isinstance(value, (type, types.FunctionType, types.BuiltinFunctionType)):
            definition = f"{value.__module__}.{value.__qualname__}"
        main = min(paths, key=lambda p: (p.removesuffix("()") != definition, p.count("."), len(p), p))
        for path in paths:
            if path != main:
                rows[path] = f"alias {main}"
        if isinstance(value, type):
            classes[identity] = main
        else:
            rows[main] = "function" if main.endswith("()") else "name"

    for identity, path in classes.items():
        cls = values[identity]
        # The public part of the actual MRO also handles diamonds. A private base
        # cannot be referenced by a public path, so keep its definitions here.
        bases = [classes[id(base)] for base in cls.__mro__[1:] if id(base) in classes]
        rows[path] = " ".join(["class", *bases])
        members = []
        for name in dir(cls):
            if name.startswith("_"):
                continue
            owner = next((base for base in cls.__mro__ if name in vars(base)), cls)
            if owner is cls or not any(
                id(base) in classes and owner in base.__mro__ for base in cls.__mro__[1:]
            ):
                members.append(name)
        if members:
            rows[path] += " : " + " ".join(members)
    return rows


def generate():
    schemas = yaml.safe_load(NATIVE.read_text())
    operators = {row["func"].split("(")[0]: "operator" for row in schemas}
    if len(operators) != len(schemas):
        raise ValueError("duplicate operator in native_functions.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return operators | python_names()


# get_libc returns None on macOS. On Linux ctypes.CDLL belongs to the standard library
# and is excluded by is_own. The wheel stubs do not describe this conditional export.
# The benchmark's timer is a function of PyTorch only where an accelerator is available, as mps is on a Mac.
# Elsewhere it is timeit.default_timer.
SYSTEM_ONLY = {
    "torch.distributed.elastic.multiprocessing.redirects.libc": ("name", "darwin"),
    "torch.utils.benchmark.timer": ("alias torch.utils.benchmark.utils.timer.timer", "darwin"),
    "torch.utils.benchmark.utils.timer.timer": ("name", "darwin"),
}


def render(names):
    for key, (kind, system) in SYSTEM_ONLY.items():
        if system == sys.platform:
            if names.get(key) != kind:
                sys.exit(f"{key} is no longer a {kind} on {system}")
        elif key in names:
            sys.exit(f"{key} also exists on {sys.platform}")
        else:
            names[key] = kind
    # Legacy constructors expose the same hundreds of names without inheriting
    # Tensor. Share just the spelling list, never the ownership of those members.
    spelling = {}
    for key, row in sorted(names.items(), key=lambda item: (len(item[0]), item[0])):
        _, _, members = row.partition(" : ")
        if members:
            spelling.setdefault(members, key)
    for key, row in sorted(names.items()):
        header, _, members = row.partition(" : ")
        if members and len(members) > 120 and spelling[members] != key:
            row = f"{header} : ={spelling[members]}"
        kind, _, details = row.partition(" ")
        suffix = f" {SYSTEM_ONLY[key][1]}" if key in SYSTEM_ONLY else ""
        yield f"{kind} {key} {details}".rstrip() + suffix + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    lines = list(render(generate()))
    if args.check:
        old = INVENTORY.read_text().splitlines(True)
        if old != lines:
            for line in sorted(set(old) - set(lines)):
                print(f"{sys.platform} lacks {line}", end="")
            for line in sorted(set(lines) - set(old)):
                print(f"{sys.platform} adds {line}", end="")
            sys.exit("inventory differs from PyTorch")
    else:
        INVENTORY.write_text("".join(lines))
