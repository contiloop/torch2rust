# SPDX-License-Identifier: BSD-3-Clause
"""Runs the same code with both modules and compares what happens."""

import warnings

import torch
import torch2rust

MODULES = (torch, torch2rust)


def both_have_mps():
    """On virtual Macs the two libraries can see different Metal devices."""
    return all(m.backends.mps.is_available() for m in MODULES)


# The default tolerances of `torch.testing.assert_close`.
TOLERANCES = {
    "torch.float64": (1e-7, 1e-7),
    "torch.float32": (1.3e-6, 1e-5),
    "torch.float16": (1e-3, 1e-5),
    "torch.bfloat16": (1.6e-2, 1e-5),
}


def to_torch(tensor):
    """A tensor of torch2rust as one of PyTorch with the same elements."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu()
    dtype = getattr(torch, str(tensor.dtype).removeprefix("torch."))
    tensor = tensor.detach().cpu()
    if dtype == torch.complex32:  # NumPy has no complex half.
        return torch.tensor(tensor.tolist(), dtype=dtype).reshape(tensor.shape)
    if dtype == torch.bfloat16:
        return torch.from_numpy(tensor.float().numpy().copy()).to(dtype)
    return torch.from_numpy(tensor.numpy().copy())


def from_torch(tensor):
    """A tensor of torch2rust with the elements of one of PyTorch, in its own memory."""
    tensor = tensor.detach().contiguous()
    dtype = getattr(torch2rust, str(tensor.dtype).removeprefix("torch."))
    if tensor.dtype == torch.bfloat16:
        return torch2rust.from_numpy(tensor.float().numpy()).to(dtype)
    return torch2rust.from_numpy(tensor.numpy()).clone()


def is_tensor(value):
    return isinstance(value, (torch.Tensor, torch2rust.Tensor))


def look(tensor):
    """Everything about a tensor but its elements."""
    return {
        "shape": tuple(tensor.shape),
        "stride": tuple(tensor.stride()),
        "offset": tensor.storage_offset(),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "requires_grad": tensor.requires_grad,
        "is_leaf": tensor.is_leaf,
        "class": type(tensor).__name__,
    }


def check(expected, actual, place="result", values=True, tolerance=None, skip=()):
    """Fails if a program could tell the results apart, except by numbers within the tolerance."""
    if is_tensor(expected):
        assert is_tensor(actual), f"{place}: {type(actual)}"
        looks = [{k: v for k, v in look(t).items() if k not in skip} for t in (expected, actual)]
        assert looks[0] == looks[1], place
        if values and not expected.is_meta:
            # Complex dtypes use the precision of their real components (docs/contracts.md).
            if tolerance is None and expected.is_complex():
                component = expected.real.dtype
                tolerance = TOLERANCES[str(component)]
                if expected.device.type != "cpu" and component == torch.float32:
                    tolerance = (1e-4, 1e-4)
            rtol, atol = tolerance or TOLERANCES.get(str(expected.dtype), (0, 0))
            ours, theirs = to_torch(actual), to_torch(expected)
            torch.testing.assert_close(ours, theirs, rtol=rtol, atol=atol, equal_nan=True, msg=lambda m: f"{place}: {m}")
    elif isinstance(expected, (list, tuple)):
        assert type(expected).__name__ == type(actual).__name__, place
        assert len(expected) == len(actual), place
        for i, (e, a) in enumerate(zip(expected, actual)):
            check(e, a, f"{place}[{i}]", values, tolerance, skip)
    elif isinstance(expected, dict):
        assert type(expected).__name__ == type(actual).__name__, place
        assert list(expected) == list(actual), place
        for key in expected:
            check(expected[key], actual[key], f"{place}[{key!r}]", values, tolerance, skip)
    elif isinstance(expected, float):
        assert isinstance(actual, float), f"{place}: {actual!r}"
        assert actual == expected or abs(actual - expected) <= 1.3e-6 * abs(expected) + 1e-5 or (
            actual != actual and expected != expected
        ), f"{place}: {actual} instead of {expected}"
    elif type(expected).__module__.split(".")[0] == "torch":
        assert repr(expected) == repr(actual), place
    else:
        assert type(expected) is type(actual) and expected == actual, f"{place}: {actual!r} instead of {expected!r}"


def outcome(run, module):
    """The result of a call, or its exception. Warnings are part of neither."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return run(module), None
        except Exception as error:  # noqa: BLE001
            return None, error


def kind(error):
    """The name of an exception that PyTorch could raise."""
    if isinstance(error, torch2rust.NotInTorch2rust):
        return "NotInTorch2rust"
    return None if error is None else type(error).__name__


def same(run, works=False, **options):
    """Runs ``run(module)`` with both modules: the results must be equal, or the kinds of exceptions.
    ``works`` says that there must be results."""
    (expected, wrong), (actual, error) = (outcome(run, module) for module in MODULES)
    if works and wrong is not None:
        raise wrong
    if wrong is None and error is not None:
        raise error
    assert kind(wrong) == kind(error), f"{wrong!r} in PyTorch, but {error!r} and {actual!r} here"
    if wrong is None:
        check(expected, actual, **options)
    return expected, actual
