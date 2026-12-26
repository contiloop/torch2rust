# SPDX-License-Identifier: BSD-3-Clause
"""Remove one rule at a time, including a name hidden behind an absent module."""

import re

import pytest

from python.tools.missing_names import coverage, inventory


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
