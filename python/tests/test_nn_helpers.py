# SPDX-License-Identifier: BSD-3-Clause
"""Factory options and public names of neural network helpers."""

import inspect

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("options", [None, {}, {"device": "cpu"}, {"factory_kwargs": {"custom": 3}, "device": None}])
def test_factory_options(options):
    assert torch.nn.factory_kwargs(options) == torch2rust.nn.factory_kwargs(options)
    if options:
        assert torch2rust.nn.factory_kwargs(options) is not options.get("factory_kwargs")


@pytest.mark.parametrize("options", [{"bogus": 1}, {"dtype": None, "factory_kwargs": {"dtype": None}}])
def test_factory_errors(options):
    with pytest.raises(TypeError) as expected:
        torch.nn.factory_kwargs(options)
    with pytest.raises(TypeError) as actual:
        torch2rust.nn.factory_kwargs(options)
    assert str(expected.value) == str(actual.value)


def test_public_names():
    for m in (torch, torch2rust):
        assert m.nn.common_types.Tensor is m.Tensor
        assert m.nn.functional.Tensor is m.Tensor
        for module in (m.nn.modules.conv, m.nn.modules.pooling):
            assert module.Module is m.nn.Module and module.Tensor is m.Tensor
        assert m.nn.modules.conv.Parameter is m.nn.Parameter
        assert m.nn.modules.conv.reproducibility_notes is m.nn.functional.reproducibility_notes
        f = m.nn.functional
        assert f.BroadcastingList1 is f.BroadcastingList2 is f.BroadcastingList3
        assert f.BroadcastingList1[int] is None
        assert f.assert_int_or_pair([2, 3], "arg", "{}") is None
        with pytest.raises(AssertionError, match="wrong arg"):
            f.assert_int_or_pair([2], "arg", "wrong {}")
    for name in ("tf32_notes", "reproducibility_notes", "sparse_support_notes"):
        assert getattr(torch.nn.functional, name) == getattr(torch2rust.nn.functional, name)
    assert torch.nn.modules.conv.convolution_notes == torch2rust.nn.modules.conv.convolution_notes
    assert list(inspect.signature(torch.nn.factory_kwargs).parameters) == list(inspect.signature(torch2rust.nn.factory_kwargs).parameters)


@pytest.mark.parametrize("name", ["ScalingType", "SwizzleType"])
def test_scaling_types(name):
    def run(m):
        cls = getattr(m.nn.functional, name)
        return [(key, value.name, value.value, int(value), str(value), repr(value), value == cls(value.value))
                for key, value in cls.__members__.items()]

    assert run(torch) == run(torch2rust)


def test_native_class_methods_bind_subclasses():
    for m in (torch, torch2rust):
        for cls, name in [(m.nn.EmbeddingBag, "from_pretrained"),
                          (m.nn.parameter.UninitializedTensorMixin, "__torch_function__")]:
            derived = type("Derived", (cls,), {})
            assert getattr(cls, name).__self__ is cls
            assert getattr(derived, name).__self__ is derived
