# SPDX-License-Identifier: BSD-3-Clause

from suites.aten import random
from suites.aten import pointwise
from suites.aten import reductions
from suites.aten import shapes
from suites.aten import linalg
from suites.aten import layers
from suites.aten_ops import COMPUTED, FLOATS, R, SHAPES, STORED, T, any_layout, call, dtype


def conversions():
    for _ in range(60):
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        format = R.choice([None, {"format": R.choice(["preserve_format", "contiguous_format", "channels_last"])}])
        options = dict(copy=R.random() < 0.3, memory_format=format)
        yield call("to.dtype", "cpu", self=a, dtype=dtype(R.choice(STORED)), **options)
        yield call("to.dtype_layout", "cpu", self=a, dtype=R.choice([None, dtype("float64")]), **options)
        yield call("to.other", "cpu", self=a, other=T([1], R.choice(STORED)), **options)
        yield call("to.device", "cpu", True, self=a, device={"device": R.choice(["cpu", "meta"])}, dtype=dtype("float32"), **options)
        yield call("_to_copy", "cpu", self=a, dtype=R.choice([None, dtype("int32")]), memory_format=format)
        yield call("item", "cpu", self=a)
        yield from shapes.copies(a)
    yield from pointwise.comparisons()
    for _ in range(20):
        yield from layers.one_hot()
        yield from random.multinomial()


def others():
    """Operators that the families above miss."""
    for _ in range(12):
        size = R.choice([[3], [2, 3], [2, 3, 4], [], [0]])
        a = T(size, R.choice(FLOATS), any_layout())
        yield from pointwise.activations(a, size)
        yield from linalg.ger()
        yield from pointwise.where(size)
        yield from reductions.norms(a, size)
        yield from shapes.other_factories(a)
        yield from random.bernoulli(size)
        yield from shapes.linspace()
        yield from random.normal(a, size)
        yield from shapes.empty_strided()
        yield from random.integers(size)
        yield call("detach_", "cpu", self=T(size))
        yield from random.dropout(size)
        yield from layers.nll_loss2d()
        yield from shapes.other_indexes()
        for device in ["cpu", "meta"]:
            out = lambda: T(R.choice([[0], [2, 3], [4]]), R.choice(COMPUTED), any_layout())
            shape = R.choice([[2, 3], [0], []])
            yield from shapes.outputs(device, shape, out)
            yield from random.outputs(device, shape, out)
        yield from random.randperm()


def numeric_conversions():
    # Keep the original randomized choices unchanged. Use nonnegative values
    # so scalar and vector conversions agree even for unsigned destinations.
    types = STORED + ["int8", "int16", "uint16", "uint32", "uint64"]
    for source in types:
        yield call("item", "cpu", self=T([], source, value=[1]))
        for target in types:
            for step in (1, 2):
                a = T([67], source, value=[i % 17 for i in range(66 * step + 1)])
                a["stride"] = [step]
                yield call("to.dtype", "cpu", self=a, dtype=dtype(target), copy=True)
