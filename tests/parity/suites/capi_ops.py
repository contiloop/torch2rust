# SPDX-License-Identifier: BSD-3-Clause
"""Calls of the operators of the C interface that ``aten_ops`` leaves out, in the form of that suite.

``aten_ops`` compares only the shapes that many operators return. ``values`` repeats some of its calls for each of
these on the CPU, because arguments in the wrong order show in the elements. The other families have operators
that ``aten_ops`` does not call: those with a generator, those with ``out_dtype``, and other helpers.

A generator among the arguments is described by its seed: ``{"generator": 7}``. ``"draws"`` marks a call that takes
numbers from the default generator.
"""

import itertools
import json
import random

import torch
from suites import aten_ops, operators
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
            yield on_cpu("randint_like.generator", self=T([3, 5]), high=13, generator=given)
            yield on_cpu("randint_like.Tensor_generator", self=T([3, 5]), high=T([], "int64", value=[13]), generator=given)
            yield on_cpu("randint_like.low_generator_dtype", self=T([3, 5]), low=-5, high=13, generator=given, dtype=dtype("int32"))
            yield on_cpu("randperm.generator", n=13, generator=given)
            yield on_cpu("randperm.generator_out", n=13, generator=given, out=T([13], "int64"))
        yield on_cpu("bernoulli", self=T([12], value=[0.5] * 12), generator=generator)
        yield on_cpu("normal_", self=T([20]), mean=1.0, std=2.0, generator=generator)
        yield on_cpu("uniform_", self=T([20]), from_=-1.0, to=2.0, generator=generator)
        yield on_cpu("multinomial", self=T([5], value=[1.0, 2.0, 0.0, 3.0, 4.0]), num_samples=4, generator=generator)
    yield on_cpu("rand.generator", size=[-1], generator={"generator": 0})
    yield on_cpu("randint.low_generator", low=3, high=3, size=[2], generator={"generator": 0})


def philox():
    # PyTorch only implements these on CUDA. Compare CPU dispatch errors here.
    # The C operator tests also run these examples on MPS against the Rust API.
    for seed in [7, 42]:
        key = T([2], "uint64", value=[seed, 0])
        yield on_cpu("_philox_key_split", key=key, num_splits=4)
        yield on_cpu("_philox_key_fold_in", key=key, data=3)
        yield on_cpu("_philox_uniform_", self=T([64]), key=key, low=-2.0, high=3.0)
        yield on_cpu("_philox_normal_", self=T([64]), key=key, mean=1.5, std=0.25)


def sobol():
    engine = torch.quasirandom.SobolEngine(3)
    dimension, bits = engine.sobolstate.shape
    state = T([dimension, bits], "int64", value=engine.sobolstate.flatten().tolist())
    yield on_cpu("_sobol_engine_initialize_state_", self=T([dimension, bits], "int64", value=[0] * (dimension * bits)), dimension=dimension)
    rng = torch.Generator().manual_seed(7)
    ltm = torch.randint(2, (dimension, bits, bits), generator=rng).tril()
    yield on_cpu("_sobol_engine_scramble_", self=state, ltm=aten_ops.V(ltm.tolist()), dimension=dimension)
    engine.fast_forward(5)
    quasi = aten_ops.V(engine.quasi.tolist())
    args = dict(n=7, sobolstate=state, dimension=dimension, num_generated=engine.num_generated - 1)
    yield on_cpu("_sobol_engine_ff_", self=quasi, **args)
    for kind in ["float32", "float64"]:
        yield on_cpu("_sobol_engine_draw", quasi=quasi, dtype=dtype(kind), **args)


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


def without_ordinary_calls():
    """``values`` finds no calls for these."""
    for real, complex_type in [("float16", "complex32"), ("float32", "complex64"), ("float64", "complex128")]:
        z = T([2, 3], complex_type)
        x = T([2, 3], real)
        for name in ("angle", "_conj_copy", "conj_physical", "conj_physical_", "imag", "is_complex", "is_conj", "is_neg",
                     "isreal", "_neg_view", "real", "resolve_conj", "resolve_neg", "view_as_real"):
            yield call(name, "cpu", True, self=z)
        yield call("view_as_complex", "cpu", True, self=T([2, 3, 2], real))
        yield call("angle.out", "cpu", True, self=z, out=x)
        yield call("conj_physical.out", "cpu", True, self=z, out=z)
        for extra in ({}, {"out": z}):
            suffix = ".out" if extra else ""
            yield call("complex" + suffix, "cpu", True, real=x, imag=x, **extra)
            yield call("polar" + suffix, "cpu", True, abs=x, angle=x, **extra)
    a, b, c = T([2, 3], "float64"), T([3, 4], "float64"), T([2, 4], "float64")
    batches = {"batch1": T([5, 2, 3], "float64"), "batch2": T([5, 3, 4], "float64")}
    yield on_cpu("addmm.out", self=c, mat1=a, mat2=b, beta=2, alpha=3, out=c)
    yield on_cpu("baddbmm.out", self=T([5, 2, 4], "float64"), **batches, beta=2, alpha=3, out=T([5, 2, 4], "float64"))
    yield on_cpu("matmul.out", self=a, other=b, out=c)
    places = T([2, 2], "int64", value=[0, 2, 1, 0])
    for form, given in [("src", {"src": T([2, 3], "float64", value=[9, 8, 7, 6, 5, 4])}), ("value", {"value": 2.5})]:
        yield on_cpu(f"scatter.{form}", self=a, dim=1, index=places, **given)
        yield on_cpu(f"scatter_.{form}", self=a, dim=1, index=places, **given)
        yield on_cpu(f"scatter.{form}_out", self=a, dim=1, index=places, **given, out=a)
        reduce = "reduce" if form == "src" else "value_reduce"
        yield on_cpu(f"scatter_.{reduce}", self=a, dim=1, index=places, **given, reduce="multiply")
    source = T([2, 2], "float64", value=[1, 2, 3, 4])
    yield on_cpu("index_add", self=a, dim=1, index=T([2], "int64", value=[2, 0]), source=source, alpha=3)
    yield on_cpu("lerp.Scalar_out", self=a, end=T([2, 3], "float64", value=[1, 2, 3, 4, 5, 6]), weight=0.25, out=a)
    yield on_cpu("norm.out", self=a, p=3, dim=[1], keepdim=True, out=T([2, 1], "float64"))
    yield on_cpu("gelu.out", self=a, approximate="tanh", out=a)
    yield on_cpu("std.correction_out", self=b, dim=[0], correction=2, keepdim=True, out=T([1, 4], "float64"))
    ranks = T([2, 4], "float64", value=[3, 1, 4, 2, 8, 5, 7, 6])
    found = {"values": T([2, 2], "float64"), "indices": T([2, 2], "int64")}
    yield on_cpu("topk.values", self=ranks, k=2, dim=1, largest=False, sorted=True, **found)
    target = {"target": T([2], "int64", value=[2, 0]), "weight": T([3], "float64", value=[1, 2, 3])}
    outputs = {"output": T([], "float64"), "total_weight": T([], "float64")}
    yield on_cpu("nll_loss_forward.output", self=a, **target, reduction=1, ignore_index=-100, **outputs)
    for op in ["_softmax_backward_data", "_log_softmax_backward_data"]:
        arguments = {"grad_output": a, "output": T([2, 3], "float64", value=[1, 2, 3, 4, 5, 6]), "dim": 1}
        yield on_cpu(f"{op}.out", **arguments, input_dtype=dtype("float64"), **{"grad_input" if op[1] == "s" else "out": a})
    for op, size in [("rand", [5]), ("randn", [20])]:
        yield on_cpu(f"{op}.out", size=size, out=T(size)) | {"draws": True}
    yield on_cpu("randperm.out", n=7, out=T([7], "int64")) | {"draws": True}
    yield on_cpu("normal.float_float_out", mean=1.0, std=3.0, size=[9], out=T([9])) | {"draws": True}


def others():
    yield call("_resize_output_", "meta", True, self=T([0]), size=[2, 3], device={"device": "meta"})
    yield on_cpu("_masked_scale", self=T([2, 3]), mask=T([2, 3], "uint8"), scale=0.5)
    x = T([2, 3])
    yield on_cpu("view_copy.dtype", self=x, dtype=dtype("int32"))
    for op, args, shapes in [
        ("split_copy.Tensor_out", {"split_size": 2}, [[2, 2], [2, 1]]),
        ("split_with_sizes_copy.out", {"split_sizes": [2, 1]}, [[2, 2], [2, 1]]),
        ("unbind_copy.int_out", {}, [[2], [2], [2]]),
    ]:
        yield on_cpu(op, self=x, dim=1, out=[T(s) for s in shapes], **args) | {
            "changes": [f"out.{i}" for i in range(len(shapes))]
        }

    for name in ["float32", "int64", "bool"]:
        yield on_cpu("_local_scalar_dense", self=T([1, 1], name))
        yield on_cpu("_local_scalar_dense", self=T([2], name))
        yield on_cpu("requires_grad_", self=T([2], name))
        yield on_cpu("requires_grad_", self=T([2], name), requires_grad=False)

    # These helpers return nothing. Compare both buffers, including indices at ties.
    for op in ("_cummax_helper", "_cummin_helper"):
        yield on_cpu(op, self=T([2, 3], value=[3, 3, 1, 2, 0, 0]), dim=1,
                     values=T([2, 3]), indices=T([2, 3], "int64")) | {"changes": ["values", "indices"]}


# What is in new memory is not defined.
WITHOUT_VALUES = ["empty", "empty_like", "empty_strided", "new_empty", "resize_"]
DRAWING = ["rand", "randn", "randint", "randperm", "bernoulli", "normal", "random", "uniform", "multinomial"]
CALLS_EACH = 12


def is_plain(tensor):
    """Whether the elements come one after the other."""
    return tensor["stride"] == aten_ops.strides_of(tensor["size"]) and tensor["offset"] == 0


def is_ordinary(call, has_plain_inputs):
    """Whether the call takes the usual way through a kernel. Tensors without elements, that share memory, or whose
    type the CPU can only store take others, which the suites for the kernels cover."""
    name, _, overload = call["op"].partition(".")
    schema = getattr(getattr(torch.ops.aten, name), overload or "default")._schema
    written = [a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write]
    for name, value in call["args"].items():
        for tensor in filter(aten_ops.is_tensor, value if isinstance(value, list) else [value]):
            if 0 in tensor["size"] or "shares" in tensor or "16" in tensor["dtype"]:
                return False
            if (has_plain_inputs or name in written) and not is_plain(tensor):
                return False
    return True


def values(cases):
    """A few calls of every operator of which ``aten_ops`` never compares the elements."""
    calls, compared = [], set()
    for case in cases:
        for original in case.args["calls"]:
            calls.append(original)
            if original["device"] == "cpu" and not original.get("without_values"):
                compared.add(original["op"])
    seen = {}
    # Some operators have only calls with other layouts.
    for has_plain_inputs, original in itertools.product([True, False], calls):
        op = original["op"]
        name = op.partition(".")[0]
        if op in compared or name in WITHOUT_VALUES or seen.get(op, 0) >= (CALLS_EACH if has_plain_inputs else 3):
            continue
        on_meta = json.dumps(original["args"])
        again = {"op": op, "device": "cpu", "args": json.loads(on_meta.replace('"device": "meta"', '"device": "cpu"'))}
        # Retain the shape, layout and alias checks for uninitialized storage.
        if name in ("empty_permuted", "new_empty_strided"):
            again["without_values"] = True
        if name.rstrip("_").removesuffix("_like") in DRAWING:
            again["draws"] = True
        if name == "topk":  # Which of several equal elements it finds is not defined.
            size = original["args"]["self"]["size"]
            elements = list(range(torch.Size(size).numel()))
            random.Random(0).shuffle(elements)
            again["args"]["self"] = T(size, "float32", value=elements)
        # An error shows nothing about the order of the arguments.
        if is_ordinary(again, has_plain_inputs) and "results" in aten_ops.run_call(again):
            seen[op] = seen.get(op, 0) + 1
            yield again


def cases():
    yield family("values", values(aten_ops.cases()))
    yield family("generators", generators())
    yield family("philox", philox())
    yield family("sobol", sobol())
    yield family("result_types", result_types())
    yield family("without_ordinary_calls", without_ordinary_calls())
    yield family("others", others())
    # CPU families with explicit out buffers for each overload.
    for make_calls in operators.makers("capi"):
        yield family(make_calls.__name__, make_calls())
