# SPDX-License-Identifier: BSD-3-Clause
"""Parameter registration, ordering and mapping operations."""

from collections import OrderedDict
import inspect

import pytest
import torch
import torch2rust


def exercise(m):
    d = m.nn.ParameterDict({"z": m.ones(2, 3), "a": m.zeros(2)})
    d.update(OrderedDict([("y", m.ones(2)), ("b", None)]))
    d.update([("n", 7), ("x", m.ones(3))])
    initial = repr(d), list(d), list(reversed(d)), list(d.keys()), list(d.state_dict())
    params = list(dict(d.named_parameters()))
    d["z"].square().sum().backward()
    grad = d["z"].grad.tolist()
    copy = d.copy()
    assert copy["z"] is d["z"]
    assert d.setdefault("z", None) is d["z"]
    assert d.setdefault("other", 5) == d.get("other")
    merged = d | m.nn.ParameterDict([("r", m.ones(2)), ("n", 2)])
    d |= {"p": None}
    new = d.fromkeys(["f", "e"], d["a"])
    assert new["f"] is new["e"]
    last = d.popitem()
    popped = d.pop("n")
    del d["x"]
    final = list(d), list(merged), list(new), popped, last, d.get("missing", 9)
    assert all(d[k] is v for k, v in d.items())
    assert all(a is b for a, b in zip(d.values(), [d[k] for k in d], strict=True))
    d.clear()
    return initial, params, grad, final, len(d), list(d.state_dict())


def test_parameter_dict():
    assert exercise(torch) == exercise(torch2rust)
    for name in ("ParameterDict", "Container"):
        assert list(inspect.signature(getattr(torch.nn, name)).parameters) == list(inspect.signature(getattr(torch2rust.nn, name)).parameters)


@pytest.mark.parametrize("action", [
    lambda d: d["missing"], lambda d: d.popitem(), lambda d: d.update(4),
    lambda d: d.update([1]), lambda d: d.update([("x",)]), lambda d: d.update([(2, 4)]),
    lambda d: d(None),
])
def test_mapping_errors(action):
    with pytest.raises(Exception) as expected:
        action(torch.nn.ParameterDict())
    with pytest.raises(type(expected.value)):
        action(torch2rust.nn.ParameterDict())


def test_container():
    def run(m):
        with pytest.warns(FutureWarning, match="deprecated"):
            container = m.nn.Container(first=m.nn.Linear(2, 3), second=m.nn.ReLU())
        return repr(container), list(container.state_dict()), list(dict(container.named_children()))

    assert run(torch) == run(torch2rust)
