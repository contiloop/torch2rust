# SPDX-License-Identifier: BSD-3-Clause
"""Reject unsafe PyTorch 2.12.1 inputs while the examples are still descriptions."""

import random

import pytest
from suites import aten_ops
from suites.aten.random import dropout_variants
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


# Seed 11 draws the original empty float output for a [2, 3] training input.
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7, 11])
def test_rrelu_training_outputs(monkeypatch, seed):
    family = aten_ops.family("dropout_variants", dropout_variants())
    calls = [c for c in family.args["calls"] if c["op"] == "rrelu_with_noise"]
    assert len(calls) == 6
    for c in calls:
        args = c["args"]
        assert args["noise"] == aten_ops.T(args["self"]["size"])

    # variants probes the functional calls. Check every out before dispatching any.
    monkeypatch.setattr(aten_ops, "R", random.Random(seed))
    variants = aten_ops.family("variants", aten_ops.variants(calls))
    outputs = [c for c in variants.args["calls"] if c["op"] == "rrelu_with_noise.out"]
    # Evaluation makes the same draws without correcting any shapes.
    state = aten_ops.R.getstate()
    aten_ops.R.seed(seed)
    evaluation = [dict(c, args=dict(c["args"], training=False)) for c in calls]
    baseline = [c for c in aten_ops.variants(evaluation) if c["op"] == "rrelu_with_noise.out"]
    assert aten_ops.R.getstate() == state
    assert len(outputs) == len(baseline) == len(calls)
    for actual, original in zip(outputs, baseline, strict=True):
        out = original["args"]["out"]
        assert actual["args"]["out"]["dtype"] == out["dtype"]
        if not actual["args"]["training"] or out["size"] == actual["args"]["self"]["size"]:
            assert actual["args"]["out"] == out
    training = [c for c in outputs if c["args"]["training"]]
    assert [c["args"]["self"]["size"] for c in training] == [[2, 3], [0], []]
    for c in training:
        args = c["args"]
        assert args["out"]["size"] == args["self"]["size"]
    for c, original in zip(training, (c for c in calls if c["args"]["training"]), strict=True):
        args = c["args"]
        result = aten_ops.run_call(c)
        if args["out"]["dtype"] == args["self"]["dtype"]:
            expected = aten_ops.run_call(original)
            assert result["results"][0]["values"] == expected["results"][0]["values"]
        else:
            assert result["error"] == "RuntimeError"
