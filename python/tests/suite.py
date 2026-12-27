# SPDX-License-Identifier: BSD-3-Clause
"""The suites of the Rust crates once more from Python: the same file makes its cases with PyTorch and with
torch2rust. So names, arguments, defaults, ``repr``, results, gradients and errors have to be the same."""

import itertools
import sys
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


def pairs(suite, **case_options):
    """The cases of both modules, next to each other."""

    def run(module):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield from load(f"tests/parity/suites/{suite}.py", module).cases(**case_options)

    return itertools.zip_longest(run(torch), run(torch2rust))


def compare(expected, actual, **options):
    assert expected.name == actual.name
    # The words of an error can differ, but not its kind.
    ours, theirs = ({k: v for k, v in case.args.items() if k != "message"} for case in (actual, expected))
    assert ours == theirs
    results = [outcome(lambda _: case.run(*case.inputs.values()), None) for case in (expected, actual)]
    (theirs, wrong), (ours, error) = results
    assert kind(wrong) == kind(error), f"{wrong!r} in PyTorch, but {error!r} here"
    check(theirs, ours, skip=NOT_COMPARED, **(OTHER_WEIGHTS | options))


def compare_all(suite, is_left_out=lambda case: False, *, case_options=None, **options):
    failed, count = [], 0
    for expected, actual in pairs(suite, **(case_options or {})):
        if is_left_out(expected):
            continue
        count += 1
        try:
            compare(expected, actual, **options)
        except Exception as error:  # noqa: BLE001
            failed.append(f"{expected.name}: {type(error).__name__}: {str(error)[:500]}")
    assert not failed, f"{len(failed)} of {count}:\n" + "\n".join(failed[:40])
    assert count > 0
