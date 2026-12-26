# SPDX-License-Identifier: BSD-3-Clause
"""Record PyTorch's public paths and operator schemas without importing torch2rust."""

import argparse
import importlib
import pkgutil
import sys
import types
import typing
import warnings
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
    modules = {"torch": torch}
    # Import first so that names attached to parents do not depend on traversal order.
    for name in sorted(modules_of(torch)):
        path = f"torch.{name}"
        modules[path] = importlib.import_module(path)
    names = dict.fromkeys(modules, "module")
    for path, module in modules.items():
        for name in dir(module):
            if name.startswith("_"):
                continue
            value = getattr(module, name, None)
            if not is_own(path, name, value):
                continue
            key = f"{path}.{name}"
            # A package can export a function under the name of an importable module.
            # For example, torch.autograd.gradcheck has both interfaces.
            if key in modules and callable(value):
                names[key + "()"] = "function"
            elif isinstance(value, type):
                names[key] = "class"
                for attr in dir(value):
                    if not attr.startswith("_"):
                        names[f"{key}.{attr}"] = "member"
            else:
                names.setdefault(key, "name")
    return names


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
SYSTEM_ONLY = {
    "torch.distributed.elastic.multiprocessing.redirects.libc": ("name", "darwin"),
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
    for key, kind in sorted(names.items()):
        suffix = f" {SYSTEM_ONLY[key][1]}" if key in SYSTEM_ONLY else ""
        yield f"{kind} {key}{suffix}\n"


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
