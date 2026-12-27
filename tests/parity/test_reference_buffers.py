# SPDX-License-Identifier: BSD-3-Clause
"""Reject unsafe PyTorch 2.12.1 inputs while the examples are still descriptions."""

import pytest
from suites import aten_ops
from suites.aten_ops import T, call


@pytest.mark.parametrize("shape", [[0], [], [2, 2]])
def test_rrelu_training_rejects_short_outputs_before_running(shape):
    x = T([2, 3])
    sample = call("rrelu_with_noise.out", "cpu", self=x, noise=x, training=True, out=T(shape))
    # Never execute this example, even when the check regresses.
    with pytest.raises(ValueError, match="rrelu_with_noise.out.*out"):
        aten_ops.family("unsafe", [sample])
    # A direct call must reject the same description before trying to dispatch.
    # Meta tensors have no data, so the test stays safe even without the guard.
    with pytest.raises(ValueError, match="rrelu_with_noise.out.*out"):
        aten_ops.run_as_it_is(sample, "meta")


@pytest.mark.parametrize("op", ["rrelu_with_noise", "rrelu_with_noise_.default", "rrelu_with_noise.out"])
def test_rrelu_training_rejects_short_noise_storage(op):
    x = T([2, 3])
    noise = dict(x, stride=[0, 1], offset=5)
    kwargs = {"out": x} if op.endswith(".out") else {}
    sample = call(op, "cpu", self=x, noise=noise, training=True, **kwargs)
    with pytest.raises(ValueError, match="rrelu_with_noise.*noise"):
        aten_ops.family("unsafe", [sample])


@pytest.mark.parametrize("shape,training,out", [([2, 3], False, [0]), ([2, 3], True, [2, 3]),
                                                ([0], True, [0]), ([], True, [])])
def test_rrelu_preserves_safe_references(shape, training, out):
    x = T(shape)
    sample = call("rrelu_with_noise.out", "cpu", self=x, noise=x, training=training, out=T(out))
    case = aten_ops.family("safe", [sample])
    assert case.args["calls"] == [sample]
    expected = aten_ops.run_call(call("rrelu_with_noise", "cpu", self=x, noise=x, training=training))
    actual = aten_ops.run_call(sample)
    assert actual["results"][0]["size"] == expected["results"][0]["size"]
    assert actual["results"][0]["values"] == expected["results"][0]["values"]
