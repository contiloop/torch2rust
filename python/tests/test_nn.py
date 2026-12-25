# SPDX-License-Identifier: BSD-3-Clause
"""The suites of ``torch2rust-nn`` once more from Python: the same file makes its cases with PyTorch and with
torch2rust. So names, arguments, defaults, ``repr``, first weights, results, gradients and errors have to be
the same."""

import itertools
import sys
import types
import warnings

import torch
import torch2rust
from compare import check, kind, outcome
from rewrite import load


# On other systems than macOS, the compiler of PyTorch rounds some first weights differently, by less than the
# tolerance of ``float32``. In a module with ``float64``, that is more than the usual tolerance.
OTHER_WEIGHTS = {} if sys.platform == "darwin" else {"tolerance": (1.3e-6, 1e-5)}

# The strides say nothing about a result, and the suites count on neither of the others.
NOT_COMPARED = ("class", "is_leaf", "stride")


def pairs(suite):
    """The cases of both modules, next to each other."""

    def run(module):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield from load(f"tests/parity/suites/{suite}.py", module).cases()

    return itertools.zip_longest(run(torch), run(torch2rust))


def compare(expected, actual):
    assert expected.name == actual.name
    # The words of an error can differ, but not its kind.
    ours, theirs = ({k: v for k, v in case.args.items() if k != "message"} for case in (actual, expected))
    assert ours == theirs
    results = [outcome(lambda _: case.run(*case.inputs.values()), None) for case in (expected, actual)]
    (theirs, wrong), (ours, error) = results
    assert kind(wrong) == kind(error), f"{wrong!r} in PyTorch, but {error!r} here"
    check(theirs, ours, skip=NOT_COMPARED, **OTHER_WEIGHTS)


def compare_all(suite, is_left_out=lambda case: False):
    failed, count = [], 0
    for expected, actual in pairs(suite):
        if is_left_out(expected):
            continue
        count += 1
        try:
            compare(expected, actual)
        except Exception as error:  # noqa: BLE001
            failed.append(f"{expected.name}: {type(error).__name__}: {str(error)[:500]}")
    assert not failed, f"{len(failed)} of {count}:\n" + "\n".join(failed[:40])
    assert count > 20


def test_modules(monkeypatch):
    # The suite makes PyTorch compute without its shorter ways, of which there are none here.
    ways = types.SimpleNamespace(set_fastpath_enabled=lambda is_enabled: None)
    monkeypatch.setattr(torch2rust.backends, "mha", ways, raising=False)
    compare_all("nn_modules", lambda case: case.args.get("only_on") == "mps")


def test_init():
    compare_all("nn_init")


def test_state_dict():
    compare_all("nn_state_dict")
