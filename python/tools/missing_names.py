# SPDX-License-Identifier: BSD-3-Clause
"""Check coverage and derive the wheel's error messages from the two port lists."""

import argparse
import importlib
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = ROOT / "port"
LIST = ROOT / "python/src/missing_names.txt"


class Inventory(dict):
    """All lookup paths, with the defining path of each alias and inherited member."""

    def __init__(self, lines):
        super().__init__()
        self.main = {}
        mro = {}
        members = {}
        for row in lines:
            head, _, attrs = row.partition(" : ")
            kind, key, *details = head.split()
            if kind == "alias":
                self.main[key] = details[0]
            elif kind == "class":
                mro[key] = [key, *details]
                members[key] = attrs
            self[key] = kind

        for key in list(self):
            main = self.main.get(key, key)
            self[key] = "function" if key.endswith("()") else self[main]
            for base in mro.get(main, ()):
                attrs = members[base]
                if attrs.startswith("="):
                    attrs = members[attrs[1:]]
                for attr in attrs.split():
                    path = f"{key}.{attr}"
                    if path not in self:  # The first definition in the MRO wins.
                        self[path] = "member"
                        if key != base:
                            self.main[path] = f"{base}.{attr}"


def inventory():
    return Inventory((PORT / "inventory.txt").read_text().splitlines())


def supported_python(names):
    import torch2rust

    objects = {"torch": torch2rust}
    for key in sorted(names):
        kind = names[key]
        if kind == "operator" or key == "torch":
            continue
        place, _, name = key.rpartition(".")
        if place not in objects:
            continue
        if kind == "module":
            module = key.replace("torch.", "torch2rust.", 1)
            try:
                objects[key] = importlib.import_module(module)
            except ModuleNotFoundError as error:
                if error.name != module and not isinstance(error, NotImplementedError):
                    raise
        else:
            try:
                value = getattr(objects[place], name.removesuffix("()"))
                if kind != "function" or callable(value):
                    objects[key] = value
            except AttributeError:  # Includes NotInTorch2rust and MissingMember descriptors.
                pass
    return objects.keys()


def entries():
    group = None
    for line in (PORT / "later.txt").read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        if line.startswith("["):
            group, reason = line[1:].split("] ", 1)
            if not reason.strip():
                raise ValueError(f"{group} needs a reason")
        elif group:
            yield line, f"later/{group}", reason
        else:
            raise ValueError(f"no reason for {line}")
    for file in sorted((PORT / "pending").glob("*.txt")):
        for line in file.read_text().splitlines():
            if line and not line.startswith("#"):
                yield line, file.stem, ""


def coverage(names, supported, rules):
    """Expand each rule independently, so a parent cannot hide a duplicate or a new implementation."""
    groups = defaultdict(list)
    for key, kind in names.items():
        if kind == "operator":
            groups[key.partition(".")[0]].append(key)
        else:
            parent = key.removesuffix("()")
            while parent:
                if names.get(parent) in ("class", "module"):
                    groups[parent].append(key)
                parent = parent.rpartition(".")[0]
    owners = dict.fromkeys(supported, ("supported", ""))
    errors = []
    explicit = set()
    for entry, group, reason in rules:
        # A bare schema with no overload suffix can itself have named siblings.
        key = entry.removeprefix("=")
        explicit.add(key)
        targets = None if entry.startswith("=") else groups.get(key)
        if not targets and key not in names:
            errors.append(f"{group}: unknown {entry}")
            continue
        for path in targets or [key]:
            if path in owners:
                errors.append(f"{path}: both {owners[path][0]} and {group} ({entry})")
            owners[path] = group, reason
    # A subtree classifies its local paths first. Propagate only to paths
    # without a local rule, since e.g. distributed re-exports CPU classes.
    main = getattr(names, "main", {})
    for key, source in main.items():
        if key in owners:
            continue
        parent = key.rpartition(".")[0]
        if names[key] == "member" and parent in main and parent in owners and parent not in supported:
            # The alias of an absent class includes even supported base methods.
            owners[key] = owners[parent]
        elif source in owners and source not in supported:
            owners[key] = owners[source]
    for key in explicit & main.keys():
        source = main[key]
        if source in owners and source not in supported:
            if bool(owners[key][1]) == bool(owners[source][1]):
                errors.append(f"{key}: redundant alias or inherited member of {source}")
    errors.extend(f"unclassified: {key}" for key in sorted(names.keys() - owners.keys()))
    errors.extend(f"unknown supported: {key}" for key in sorted(owners.keys() - names.keys()))
    if errors:
        raise ValueError("\n".join(errors))
    return owners


def messages(names, owners, supported):
    from torch2rust._C import _missing_classes

    # A lookup stops at the first missing component. Do not ship its descendants.
    lines = ["# Generated by python/tools/missing_names.py. Do not edit."]
    for key, kind in sorted(names.items()):
        if kind == "member" and key.rpartition(".")[0] not in _missing_classes:
            continue
        if kind != "operator" and key not in supported and key.rpartition(".")[0] in supported:
            path = key.removesuffix("()")
            if kind == "function" and path not in supported:
                continue  # The absent module already supplies the lookup error.
            lines.append(f"{kind} {path} {owners[key][1]}".rstrip())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    names = inventory()
    selected = subprocess.check_output(["cargo", "xtask", "selected"], cwd=ROOT, text=True)
    supported = set(selected.splitlines()) | supported_python(names)
    try:
        owners = coverage(names, supported, entries())
    except ValueError as error:
        sys.exit(str(error))
    counts = Counter((group, names[key] == "operator") for key, (group, _) in owners.items())
    print(f"{'group':24} operators   Python")
    for group in sorted({group for group, _ in counts}):
        print(f"{group:24} {counts[group, True]:9} {counts[group, False]:8}")
    ops = sum(kind == "operator" for kind in names.values())
    print(f"{'inventory':24} {ops:9} {len(names)-ops:8}")
    text = messages(names, owners, supported)
    if not args.check:
        LIST.write_text(text)
    elif LIST.read_text() != text:
        sys.exit("run cargo xtask names and rebuild the Python package")


if __name__ == "__main__":
    main()
