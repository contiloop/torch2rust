# SPDX-License-Identifier: BSD-3-Clause
"""Remove one rule at a time, including a name hidden behind an absent module."""

import re
from pathlib import Path

import pytest

from python.tools.missing_names import Inventory, coverage, inventory


@pytest.fixture(scope="module")
def names():
    original = inventory()
    paths = ("acos", "acos.out", "concat", "concat.out", "torch.distributions",
             "torch.distributions.Normal", "torch.Tensor.sparse_resize_", "torch.Tensor")
    return {path: original[path] for path in paths}


def check(names, *entries):
    return coverage(names, {"torch.Tensor"}, [(entry, "pending", "") for entry in entries])


RULES = ("acos", "=concat", "concat.out", "=torch.distributions",
         "torch.distributions.Normal", "torch.Tensor.sparse_resize_")


@pytest.mark.parametrize("removed", ["acos", "concat.out", "torch.distributions.Normal",
                                     "torch.Tensor.sparse_resize_"])
def test_removing_one_entry(names, removed):
    check(names, *RULES)
    with pytest.raises(ValueError, match=re.escape(f"unclassified: {removed}")):
        check(names, *(entry for entry in RULES if entry != removed))


@pytest.mark.parametrize(("extra", "error"), [
    ("torch.Tensor", "both supported and pending"),
    ("torch.nonexistent", "unknown torch.nonexistent"),
    ("acos.out", "both pending and pending"),
    ("torch.distributions", "both pending and pending"),
])
def test_extra_entry(names, extra, error):
    with pytest.raises(ValueError, match=error):
        check(names, *RULES, extra)


def test_importing_a_module_does_not_implement_the_function():
    module = "torch.autograd.gradcheck"
    names = {module: "module", module + "()": "function"}
    with pytest.raises(ValueError, match="unclassified: torch.autograd.gradcheck"):
        coverage(names, {module}, [])
    coverage(names, {module}, [(module + "()", "gradients", "")])


@pytest.fixture(scope="module")
def layers():
    # Use the real class records, including Linear.forward overriding Module.forward.
    paths = {"torch.nn.Module", "torch.nn.modules.module.Module", "torch.nn.modules.linear.Linear"}
    rows = (Path(__file__).parent / "inventory.txt").read_text().splitlines()
    return Inventory(row for row in rows if row.split()[1] in paths)


def test_missing_alias(layers):
    alias = "torch.nn.Module"
    supported = layers.keys() - {alias}
    with pytest.raises(ValueError, match="unclassified: torch.nn.Module"):
        coverage(layers, supported, [])
    coverage(layers, supported, [("=" + alias, "layers", "")])


def test_missing_inherited_member(layers):
    path = "torch.nn.modules.linear.Linear.compile"
    assert layers.main[path] == "torch.nn.modules.module.Module.compile"
    assert "torch.nn.modules.linear.Linear.forward" not in layers.main
    with pytest.raises(ValueError, match=re.escape("unclassified: " + path)):
        coverage(layers, layers.keys() - {path}, [])


def test_main_member_covers_alias_and_subclass(layers):
    base = "torch.nn.modules.module.Module.compile"
    supported = {path for path in layers if not path.endswith(".compile")}
    rule = (base, "later/compiler", "compiler")
    owners = coverage(layers, supported, [rule])
    assert owners["torch.nn.Module.compile"] == owners["torch.nn.modules.linear.Linear.compile"] == rule[1:]


def test_redundant_alias(layers):
    base = "torch.nn.modules.module.Module"
    alias = "torch.nn.Module"
    supported = layers.keys() - {base, alias}
    with pytest.raises(ValueError, match="redundant alias"):
        coverage(layers, supported, [("=" + base, "layers", ""), ("=" + alias, "core", "")])
