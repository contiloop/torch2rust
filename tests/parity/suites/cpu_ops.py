# SPDX-License-Identifier: BSD-3-Clause
"""Calls of operators that need more than a few elements to go wrong.

``aten_ops`` has thousands of small calls. These here have lengths around the size of vectors, of the
buffers in loops and of the parts that threads get, special numbers, and tensors that are views with
gaps, of another order, or of the same memory.

A case has the calls ``args["calls"]``, which follow each other in a family. The inputs of the case are
the storages of all arguments, and a tensor among the arguments of a call is described as a view of one:
``{"shares": "s0", "size": ..., "stride": ..., "offset": ...}``. Every call gets the storages as they
are, whatever the calls before it wrote. The outputs of the case are those of all calls, of which each
has ``"outputs"``, or the name of its ``"error"``.
"""

import math
import warnings

import torch
from parity import Case
from suites import operators

# Depends on tests/parity/suites/cpu

INF, NAN = math.inf, math.nan
FLOATS = [torch.float32, torch.float64]
INTS = [torch.int64, torch.int32, torch.uint8]
ALL = FLOATS + INTS + [torch.bool]
# Around vectors of 2 to 8 elements, four of them, a buffer of 128, and beyond the length from which
# threads share the work.
SIZES = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 127, 128, 129, 255, 257, 1000, 40_003]
LARGE = 100_003
SPECIAL = [0.0, -0.0, 1.0, -1.0, INF, -INF, NAN, 0.5, -0.5, 1.5, 2.5, -2.5, 1e-40, -1e-40, 1e-30, 1e30,
           -1e30, 88.0, 89.0, -87.5, -103.0, -104.5, 700.0, 1e5, 16777217.0]  # fmt: skip

G = torch.Generator().manual_seed(1)


# --- Making tensors


def real(*size, dtype=torch.float32, scale=1.0):
    return (torch.randn(size, dtype=torch.float64, generator=G) * scale).to(dtype)


def special(size, dtype=torch.float32):
    """Ordinary numbers with special ones at irregular places."""
    x = real(size, dtype=dtype, scale=3.0)
    places = torch.randperm(size, generator=G)[: max(size // 3, min(size, 3))]
    choice = torch.randint(len(SPECIAL), (len(places),), generator=G)
    x[places] = torch.tensor(SPECIAL, dtype=torch.float64)[choice].to(dtype)
    return x


def whole(*size, dtype=torch.int64, low=-100, high=100):
    if dtype == torch.bool:
        return torch.randint(2, size, generator=G) == 1
    if dtype == torch.uint8:
        low, high = 0, min(high, 256) if high > 0 else 256
    return torch.randint(low, high, size, generator=G).to(dtype)


def numbers(*size, dtype=torch.float32):
    return real(*size, dtype=dtype) if dtype.is_floating_point else whole(*size, dtype=dtype)


def ties(*size, dtype=torch.float32):
    """Many equal numbers, and NaN among real ones."""
    x = whole(*size, low=-3, high=4).to(dtype)
    if dtype.is_floating_point:
        x[whole(*size, low=0, high=20) == 0] = NAN
    return x


# --- Describing calls


def storage_of(tensor):
    base = torch.empty(0, dtype=tensor.dtype)
    return base.set_(tensor.untyped_storage(), 0, (tensor.untyped_storage().nbytes() // tensor.itemsize,))


class Call:
    """``checks`` says how to compare the results if not with the usual tolerance.

    ``ulps`` is the largest difference in units in the last place. ``in_float64`` computes the expected
    results from arguments in ``float64``, for operators that are not exact enough in ``float32``. ``values_only`` leaves out the places,
    which PyTorch does not define for equal elements. ``only_on_mac`` marks results that depend on the
    processor. ``rounding`` has a tensor for each result with what its elements may differ in addition to the
    usual tolerance. These tensors follow the results of the call.
    """

    def __init__(self, op, arguments, checks):
        self.op, self.arguments, self.checks = op, arguments, checks
        name, _, overload = op.partition(".")
        self.function = getattr(getattr(torch.ops.aten, name), overload or "default")

    def tensors(self):
        for value in self.arguments.values():
            for item in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(item, torch.Tensor):
                    yield item

    def run(self, replace):
        """Calls the operator with other tensors in place of the own ones."""
        if self.checks.get("in_float64"):
            single, replace = replace, lambda tensor: single(tensor).double()
            return [r.float() for r in self.run_as_it_is(replace)]
        return self.run_as_it_is(replace)

    def run_as_it_is(self, replace):
        convert = lambda v: replace(v) if isinstance(v, torch.Tensor) else v
        both = lambda v: [convert(i) for i in v] if isinstance(v, (list, tuple)) else convert(v)
        result = self.function(**{n.removesuffix("_"): both(v) for n, v in self.arguments.items()})
        results = [r for r in result if r is not None] if isinstance(result, (list, tuple)) else [result]
        return [r if isinstance(r, torch.Tensor) else torch.tensor(r) for r in results]


def call(op, checks=None, /, **arguments):
    return Call(op, arguments, checks or {})


def storage_key(tensor):
    return tensor.untyped_storage()._cdata, tensor.dtype


class Group:
    """Calls that become one case."""

    def __init__(self):
        self.calls, self.names, self.storages = [], {}, {}

    def size(self):
        return sum(storage.nbytes for storage in self.storages.values())

    def add(self, call):
        self.calls.append(call)
        for tensor in call.tensors():
            if storage_key(tensor) not in self.names:
                name = self.names[storage_key(tensor)] = f"s{len(self.names)}"
                self.storages[name] = storage_of(tensor).clone()

    def describe(self, value):
        if isinstance(value, torch.Tensor):
            view = {"size": list(value.shape), "stride": list(value.stride()), "offset": value.storage_offset()}
            if value.is_conj():
                view["conj"] = True
            if value.is_neg():
                view["neg"] = True
            return {"shares": self.names[storage_key(value)], "dtype": str(value.dtype).removeprefix("torch."), **view}
        if isinstance(value, torch.dtype):
            return {"dtype": str(value).removeprefix("torch.")}
        if isinstance(value, (list, tuple)):
            return [self.describe(item) for item in value]
        return str(value) if isinstance(value, float) and not math.isfinite(value) else value

    def case(self, name):
        if not name.startswith("overlapping_outputs "):
            return self.run_case(name)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            return self.run_case(name)
        finally:
            torch.set_num_threads(threads)

    def run_case(self, name):
        records, outputs = [], []
        for call in self.calls:
            arguments = {n.removesuffix("_"): self.describe(v) for n, v in call.arguments.items()}
            checks = dict(call.checks)
            allowed = checks.pop("rounding", [])
            record = {"op": call.op, "args": arguments, **checks}
            storages = {}

            def replace(tensor):
                own = self.names[storage_key(tensor)]
                storage = storages.setdefault(own, self.storages[own].clone())
                view = storage.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset()).detach()
                if tensor.is_conj():
                    view = view.conj()
                return torch._neg_view(view) if tensor.is_neg() else view

            try:
                results = [r.contiguous().clone() for r in call.run(replace)]
                record |= {"outputs": len(results), "has_rounding": bool(allowed)}
                outputs += results + allowed
            except Exception as error:  # noqa: BLE001
                record["error"] = type(error).__name__
            records.append(record)
        return Case(name, "calls", lambda *_: outputs, dict(self.storages), {"calls": records})


def views(x):
    """The same elements in other layouts, for a tensor with two dimensions."""
    n, m = x.shape
    gaps = torch.zeros(n, 2 * m + 1, dtype=x.dtype)
    gaps[:, 1::2] = x
    yield x
    yield x.t().contiguous().t()
    yield gaps[:, 1::2]
    yield x[:1].expand(n, m)
    yield x[:, :1].expand(n, m)


# --- The calls


def exact(dtype):
    """PyTorch adds up the products of a convolution and of a batch norm in ``float32``, and gives batches from
    16 images on to NNPACK, which computes them by the method of Winograd. For 64 images of 32x26x26 its
    results are up to 48 times as far from the exact ones as the usual tolerance allows, and the gradient of
    the weight 160 times. So the expected results are computed in ``float64``."""
    return {"in_float64": True} if dtype == torch.float32 else {}


def rounding(function, tensors, counts, **options):
    """How far a sum of products in ``float32`` may be from the exact one, for each result of a function that
    is linear in each of the tensors. ``counts`` has the number of products of a sum.

    The sum after ``j`` of ``k`` products is about ``q * sqrt(j / k)``, where ``q`` is the root of the sum of
    their squares, and adding the next one changes it by up to ``2**-24`` of that. Such errors add up to about
    ``2**-24 * q * sqrt(k / 6)`` if their signs are random. Five times as much is allowed, as there are up to
    100,000 results."""
    squares = {name: t.double().square() if isinstance(t, torch.Tensor) else t for name, t in tensors.items()}
    sums = function(**squares, **options)
    sums = [q for q in (sums if isinstance(sums, tuple) else [sums]) if q is not None]
    return [(q.sqrt() * 2**-24 * 5 * math.sqrt(count / 6)).float() for q, count in zip(sums, counts, strict=True)]


def cases():
    warnings.simplefilter("ignore")
    for family in operators.makers("cpu"):
        group, count = Group(), 0
        for one in family():
            group.add(one)
            if len(group.calls) == 200 or group.size() > 8e6:
                yield group.case(f"{family.__name__} {count}")
                group, count = Group(), count + 1
        if group.calls:
            yield group.case(f"{family.__name__} {count}")
