# SPDX-License-Identifier: BSD-3-Clause
"""The Python suites and the Rust tests read the same case names from families/*.txt."""

from importlib import import_module
from pathlib import Path

# Depends on tests/parity/suites/families
FAMILIES = sorted(Path(__file__).with_name("families").glob("*.txt"))


def contributions(suite, name, first=()):
    """Collect optional generators, checks or settings in a stable order."""
    def order(path):
        return first.index(path.stem) if path.stem in first else len(first)

    for family in sorted(FAMILIES, key=order):
        module = import_module(f"suites.{suite}.{family.stem}")
        if hasattr(module, name):
            yield getattr(module, name)


def makers(*groups):
    # The order matters because successive cases draw from the same generator.
    selected = []
    for family in FAMILIES:
        for line in family.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            group, order, name = line.split()
            if group in groups:
                selected.append((int(order), family.stem, name))
    suite = "aten" if groups[0] in ("late", "capi") else groups[0]
    for _, family, name in sorted(selected):
        yield getattr(import_module(f"suites.{suite}.{family}"), name)
