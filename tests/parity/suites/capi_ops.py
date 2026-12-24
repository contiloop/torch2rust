# SPDX-License-Identifier: BSD-3-Clause
"""Calls of the operators of the C interface that ``aten_ops`` leaves out, in the form of that suite: those with a
generator, those with ``out_dtype``, and two others.

A generator among the arguments is described by its seed: ``{"generator": 7}``.
"""

import torch
from suites import aten_ops
from suites.aten_ops import T, call, dtype, family

convert_others = aten_ops.convert


def convert(value, device):
    if isinstance(value, dict) and list(value) == ["generator"]:
        return torch.Generator().manual_seed(value["generator"])
    return convert_others(value, device)


aten_ops.convert = convert


def on_cpu(op, /, **arguments):
    return call(op, "cpu", **arguments)


def generators():
    for seed in [0, 7]:
        generator = {"generator": seed}
        for given in [generator, None]:
            for op in ["rand", "randn"]:
                yield on_cpu(f"{op}.generator", size=[2, 9], generator=given)
                yield on_cpu(f"{op}.generator", size=[20], generator=given, dtype=dtype("float64"))
                yield on_cpu(f"{op}.generator_out", size=[3, 7], generator=given, out=T([3, 7]))
                yield on_cpu(f"{op}_like.generator", self=T([4, 5], "float64"), generator=given)
            yield on_cpu("randint.generator", high=9, size=[11], generator=given)
            yield on_cpu("randint.generator", high=9, size=[11], generator=given, dtype=dtype("float32"))
            yield on_cpu("randint.low_generator", low=-4, high=3, size=[2, 6], generator=given)
            yield on_cpu("randint.generator_out", high=5, size=[8], generator=given, out=T([8], "int64"))
            yield on_cpu("randint.low_generator_out", low=2, high=5, size=[8], generator=given, out=T([8], "int32"))
            yield on_cpu("randperm.generator", n=13, generator=given)
            yield on_cpu("randperm.generator_out", n=13, generator=given, out=T([13], "int64"))
        yield on_cpu("bernoulli", self=T([12], value=[0.5] * 12), generator=generator)
        yield on_cpu("normal_", self=T([20]), mean=1.0, std=2.0, generator=generator)
        yield on_cpu("uniform_", self=T([20]), from_=-1.0, to=2.0, generator=generator)
        yield on_cpu("multinomial", self=T([5], value=[1.0, 2.0, 0.0, 3.0, 4.0]), num_samples=4, generator=generator)
    yield on_cpu("rand.generator", size=[-1], generator={"generator": 0})
    yield on_cpu("randint.low_generator", low=3, high=3, size=[2], generator={"generator": 0})


def result_types():
    """PyTorch has these only for CUDA."""
    a, b, c = T([2, 3]), T([3, 4]), T([2, 4])
    batches = T([5, 2, 3]), T([5, 3, 4])
    for name in ["float32", "float64"]:
        wanted = dtype(name)
        yield on_cpu("mm.dtype", self=a, mat2=b, out_dtype=wanted)
        yield on_cpu("mm.dtype_out", self=a, mat2=b, out_dtype=wanted, out=T([2, 4], name))
        yield on_cpu("bmm.dtype", self=batches[0], mat2=batches[1], out_dtype=wanted)
        yield on_cpu("bmm.dtype_out", self=batches[0], mat2=batches[1], out_dtype=wanted, out=T([5, 2, 4], name))
        yield on_cpu("addmm.dtype", self=c, mat1=a, mat2=b, out_dtype=wanted, beta=2, alpha=3)
        yield on_cpu("addmm.dtype_out", self=c, mat1=a, mat2=b, out_dtype=wanted, out=T([2, 4], name))
        yield on_cpu("baddbmm.dtype", self=T([5, 2, 4]), batch1=batches[0], batch2=batches[1], out_dtype=wanted)
        yield on_cpu(
            "baddbmm.dtype_out", self=T([5, 2, 4]), batch1=batches[0], batch2=batches[1], out_dtype=wanted,
            out=T([5, 2, 4], name),
        )  # fmt: skip


def others():
    for name in ["float32", "int64", "bool"]:
        yield on_cpu("_local_scalar_dense", self=T([1, 1], name))
        yield on_cpu("_local_scalar_dense", self=T([2], name))
        yield on_cpu("requires_grad_", self=T([2], name))
        yield on_cpu("requires_grad_", self=T([2], name), requires_grad=False)


def cases():
    yield family("generators", generators())
    yield family("result_types", result_types())
    yield family("others", others())
