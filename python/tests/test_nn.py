# SPDX-License-Identifier: BSD-3-Clause
"""``torch.nn``: the suites of ``torch2rust-nn`` from Python."""

import types

import torch2rust
from suite import compare_all


def test_modules(monkeypatch):
    # The suite makes PyTorch compute without its shorter ways, of which there are none here.
    ways = types.SimpleNamespace(set_fastpath_enabled=lambda is_enabled: None)
    monkeypatch.setattr(torch2rust.backends, "mha", ways, raising=False)
    compare_all("nn_modules", lambda case: case.args.get("only_on") == "mps")


def test_init():
    compare_all("nn_init")


def test_state_dict():
    compare_all("nn_state_dict")
