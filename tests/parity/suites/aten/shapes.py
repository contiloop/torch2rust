# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.aten import random
from suites.aten import reductions
from suites.aten_ops import COMPUTED, FLOATS, INF, R, SHAPES, STORED, T, V, a_dim, any_layout, call, dtype, out_for, some_dims, with_own_numbers


def views():
    for _ in range(140):
        device = R.choice(["meta", "cpu"])
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        size, rank = a["size"], len(a["size"])
        count = 1
        for length in size:
            count *= length
        d0, d1 = a_dim(rank), a_dim(rank)
        order = R.sample(range(rank), rank)
        if R.random() < 0.15 and rank:
            order[0] = order[-1]
        targets = [[-1], [count], [count, 1], [1, -1, 1], size[::-1], [2, -1], [-1, 3], [-1, -1], [-2], [0], [0, -1], [], size]
        for target in R.sample(targets, 4):
            yield call("view", device, self=a, size=target)
            yield call("reshape", device, self=a, shape=target)
            yield call("_unsafe_view", device, self=a, size=target)
        for suffix in ["", "_"]:
            yield call(f"transpose{suffix}" + ("" if suffix else ".int"), device, self=a, dim0=d0, dim1=d1)
            yield call(f"unsqueeze{suffix}", device, self=a, dim=R.randrange(-rank - 2, rank + 2))
            yield call(f"squeeze{suffix}", device, self=a)
            yield call(f"squeeze{suffix}.dim", device, self=a, dim=d0)
            yield call(f"squeeze{suffix}.dims", device, self=a, dim=some_dims(rank))
            yield call(f"t{suffix}", device, self=a)
        yield call("permute", device, self=a, dims=order)
        wide = [R.choice([-1, 1, 2, 3]) for _ in range(R.randrange(3))] + [s if s != 1 or R.random() < 0.5 else 4 for s in size]
        yield call("expand", device, self=a, size=wide)
        yield call("expand_as", device, self=a, other=T(R.choice([size, [2, *size], [3]])))
        index = R.choice([0, -1, 1, 5, -4])
        yield call("select.int", device, self=a, dim=d0, index=index)
        start, end = R.choice([None, 0, 1, -2, 9]), R.choice([None, 2, -1, 0, 9])
        yield call("slice.Tensor", device, self=a, dim=d0, start=start, end=end, step=R.choice([1, 1, 2, 0]))
        yield call("narrow", device, self=a, dim=d0, start=R.choice([0, 1, -1, 7]), length=R.choice([0, 1, 2, -1]))
        yield call("narrow.Tensor", "cpu", self=a, dim=d0, start=V(R.choice([0, 1])), length=1)
        yield call("split.Tensor", device, self=a, split_size=R.choice([1, 2, 0, -1, 5]), dim=d0)
        yield call("split_with_sizes", device, self=a, split_sizes=R.choice([[1, 2], [3], [0, 3], [1, 1], [-1, 4]]), dim=d0)
        yield call("chunk", device, self=a, chunks=R.choice([1, 2, 3, 0, 7]), dim=d0)
        yield call("tensor_split.sections", device, self=a, sections=R.choice([1, 2, 3, 0, 7]), dim=d0)
        yield call("tensor_split.indices", device, self=a, indices=R.choice([[1], [1, 2], [2, 1], [], [0, 9]]), dim=d0)
        sections = R.choice([V(2), V([1, 2]), V(2.0, "float32"), V([[1]])])
        yield call("tensor_split.tensor_indices_or_sections", "cpu", self=a, tensor_indices_or_sections=sections, dim=d0)
        yield call("unbind.int", device, self=a, dim=d0)
        yield call("movedim.int", device, self=a, source=d0, destination=d1)
        yield call("movedim.intlist", device, self=a, source=[d0, 0], destination=[d1, -1])
        yield call("flatten.using_ints", device, self=a, start_dim=d0, end_dim=d1)
        yield call("diagonal", device, self=a, offset=R.choice([0, 1, -1, 5]), dim1=d0, dim2=d1)
        yield call("unfold", device, self=a, dimension=d0, size=R.choice([0, 1, 2, 9, -1]), step=R.choice([1, 2, 0]))
        yield call("detach", device, self=a)
        yield call("alias", device, self=a)
        shape = [R.choice([0, 1, 2]) for _ in range(R.randrange(3))]
        steps = [R.choice([0, 1, 2, -1]) if R.random() < 0.3 else 1 for _ in shape]
        for suffix in ["", "_"]:
            offset = R.choice([None, 0, 1, 500, -1])
            yield call(f"as_strided{suffix}", "cpu", self=a, size=shape, stride=steps, storage_offset=offset)
        yield call("contiguous", device, self=a, memory_format={"format": R.choice(["contiguous_format", "channels_last"])})
        for suffix in [{}, {"memory_format": {"format": R.choice(["preserve_format", "contiguous_format", "channels_last"])}}]:
            yield call("clone", device, self=a, **suffix)
            yield call("empty_like", device, True, self=a, **suffix)
            yield call("zeros_like", device, self=a, **suffix)
        yield call("view.dtype", device, self=a, dtype=dtype(R.choice(STORED)))
        yield call("resize_", "cpu", True, self=T(size, a["dtype"]), size=R.choice([[], [2], [3, 7], [0], [2, -1]]))
        yield call("repeat", device, self=a, repeats=[R.choice([0, 1, 2, 3]) for _ in range(max(rank + R.choice([0, 0, 1, -1]), 0))])
        yield call("flip", "cpu", self=a, dims=some_dims(rank))
        rolled = some_dims(rank)
        yield call("roll", "cpu", self=a, shifts=[R.choice([-1, 1, 2, 7]) for _ in rolled] or [1], dims=rolled)
        for name in ["triu", "tril"]:
            yield call(name, self=a, diagonal=R.choice([-1, 0, 1]))


def concatenations():
    for _ in range(80):
        device = R.choice(["meta", "cpu"])
        base, kind = R.choice(SHAPES), R.choice(COMPUTED)
        rank = len(base)
        dim = a_dim(rank)
        parts = []
        for _ in range(R.randrange(1, 4)):
            size = list(base)
            if size and R.random() < 0.5:
                size[dim if -rank <= dim < rank else 0] = R.choice([0, 1, 2])
            if R.random() < 0.1:
                size = R.choice([[0], [2, 2]])
            parts.append(T(size, kind if R.random() < 0.7 else R.choice(COMPUTED), any_layout()))
        yield call("cat", device, tensors=parts, dim=dim)
        yield call("cat.out", tensors=parts, dim=dim, out=out_for(base, COMPUTED))
        yield call("stack", device, tensors=parts, dim=a_dim(rank + 1))
        same = [T(base, kind, any_layout()) for _ in range(3)]
        yield call("stack", device, tensors=same, dim=a_dim(rank + 1))
        yield call("stack.out", device, tensors=same, dim=a_dim(rank + 1), out=T([0], kind))
    yield call("cat", tensors=[], dim=0)
    yield call("stack", tensors=[], dim=0)


def an_index(length, size, kind="int64"):
    count = 1
    for s in size:
        count *= s
    flat = [R.randrange(-length, length) if kind == "int64" and length else 0 for _ in range(count)]
    return T(size, kind, value=flat)


def indexing():
    for _ in range(120):
        size = R.choice([[4], [3, 4], [2, 3, 4], [2, 0, 3], [2, 3, 4, 5], []])
        a = T(size, R.choice(COMPUTED), R.choice(["contiguous", "permuted", "stepped"]))
        rank = len(size)
        dim = a_dim(rank)
        length = size[dim] if -rank <= dim < rank else 1
        shape = R.choice([[2], [2, 2], [1], [], [0], [3]])
        indices = []
        d = 0
        while d < rank:
            kind = R.random()
            if kind < 0.45:
                indices.append(None)
            elif kind < 0.9 or d + 1 >= rank:
                fits = shape if R.random() < 0.8 else R.choice([[1], [2, 1], [3]])
                indices.append(an_index(size[d], fits))
            else:
                mask = size[d : d + 2] if R.random() < 0.9 else [1, 1]
                indices.append(T(mask, "bool"))
                d += 1
            d += 1
        if R.random() < 0.05:
            indices += [an_index(1, [1])] * 2
        if any(i is not None for i in indices):
            yield call("index.Tensor", "cpu", self=a, indices=indices)
            if not any(i and i["dtype"] == "bool" for i in indices):
                yield call("index.Tensor", self=a, indices=indices)
            values = T(R.choice([[], [1], shape]), a["dtype"] if R.random() < 0.9 else "float32")
            repeated = {"accumulate": R.random() < 0.5}
            yield call("index_put", "cpu", self=a, indices=indices, values=values, **repeated)
            yield call("index_put_", "cpu", self=a, indices=indices, values=values, **repeated)
        # The index of these must not be negative.
        length = max(length, 1)
        inner = [R.randrange(s + 1) if R.random() < 0.3 else s for s in size] or [1]
        if R.random() < 0.1:
            inner = [2, 2]
        count = 1
        for s in inner:
            count *= s
        index = T(inner, R.choice(["int64", "int64", "int64", "int32", "float32"]), value=[R.randrange(length) for _ in range(count)])
        same = T(inner, a["dtype"])
        yield call("gather", "cpu" if 0 not in size else "meta", self=a, dim=dim, index=index)
        yield call("scatter.src", self=a, dim=dim, index=index, src=R.choice([same, T([1], a["dtype"])]))
        yield call("scatter.value", self=a, dim=dim, index=index, value=1)
        yield call("scatter.reduce", self=a, dim=dim, index=index, src=same, reduce=R.choice(["add", "multiply", "max"]))
        yield call("scatter_add_", self=a, dim=dim, index=index, src=R.choice([same, T(inner, "float32")]))
        picks = V([R.randrange(length) for _ in range(R.randrange(4))] or [0], R.choice(["int64", "int32", "int64", "float32"]))
        if 0 not in size:
            yield call("index_select", "cpu", self=a, dim=dim, index=picks)
        source = list(size)
        if source and -rank <= dim < rank:
            source[dim] = len(picks["value"])
        yield call("index_add", self=a, dim=dim, index=picks, source=T(source, a["dtype"] if R.random() < 0.9 else "int64"))
        yield call("nonzero", "cpu", self=a)
        yield call("nonzero_numpy", "cpu", self=a)
        if rank and 0 not in size and -rank <= dim < rank:
            start, step, position = R.randrange(length), R.choice([1, 2]), R.randrange(-length, length)
            part = T([s for i, s in enumerate(size) if i != dim % rank], a["dtype"])
            yield call("select_backward", "cpu", grad_output=part, input_sizes=size, dim=dim, index=position)
            cut = list(size)
            cut[dim] = (length - start + step - 1) // step
            yield call("slice_backward", "cpu", grad_output=T(cut, a["dtype"]), input_sizes=size, dim=dim, start=start, end=length, step=step)
            cut[dim] = 1
            zeros = T(cut, value=[0] * torch.Size(cut).numel(), dtype="int64")
            yield call("value_selecting_reduction_backward", "cpu", grad=T(cut, a["dtype"]), dim=dim, indices=zeros, sizes=size, keepdim=True)


    yield from indexing_nothing()


def indexing_nothing():
    """A tensor without elements whose places an index names. What the original says to that depends on
    the operator and on the number of dimensions."""

    def places(size, value):
        return T(size, "int64", value=[value] * torch.Size(size).numel())

    def ones(size, kind="float32"):
        return T(size, kind, value=[1] * torch.Size(size).numel())

    for picks in [V([0]), V([0], "int32"), V([5, -1]), V([], "int64")]:
        count = len(picks["value"])
        for name in ["index_add", "index_add_"]:
            yield call(name, "cpu", self=ones([0]), dim=0, index=picks, source=ones([count]))
            yield call(name, "cpu", self=ones([0, 3]), dim=0, index=picks, source=ones([count, 3]))
            yield call(name, "cpu", self=ones([0, 3]), dim=1, index=picks, source=ones([0, count]))
            yield call(name, "cpu", self=ones([2, 0, 3]), dim=-2, index=picks, source=ones([2, count, 3]), alpha=2)
    # These are checked before.
    for index, source in [
        (T([1], "float32", value=[0]), ones([1, 3])),
        (places([1, 1], 0), ones([1, 3])),
        (V([0]), ones([1, 3], "float64")),
        (V([0, 0]), ones([1, 3])),
        (V([0]), ones([1, 4])),
        (V([0]), ones([3])),
    ]:
        yield call("index_add", "cpu", self=ones([0, 3]), dim=0, index=index, source=source)
    for size, picked in [([0], [1]), ([0, 3], [1, 3]), ([0, 3], [1, 0])]:
        a, index, source = ones(size), places(picked, 0), ones(picked)
        yield call("gather", "cpu", self=a, dim=0, index=index)
        yield call("scatter.src", "cpu", self=a, dim=0, index=index, src=source)
        yield call("scatter.value", "cpu", self=a, dim=0, index=index, value=1)
        yield call("scatter_add_", "cpu", self=a, dim=0, index=index, src=source)


def factories():
    kinds = [None] + [dtype(name) for name in STORED]
    for size in SHAPES + [[2, -1]]:
        for device in ["cpu", "meta"]:
            kind = R.choice(kinds)
            place = {"device": {"device": device}}
            for name in ["zeros", "ones"]:
                yield call(name, device, size=size, dtype=kind, **place)
            yield call("empty.memory_format", device, True, size=size, dtype=kind, memory_format={"format": "channels_last"}, **place)
            yield call("empty.memory_format", device, True, size=size, dtype=kind, **place)
            for fill in [1, 1.5, True, -1]:
                yield call("full", device, size=size, fill_value=fill, dtype=R.choice([None, kind]), **place)
            yield from random.factories(size, device, place)
        a = T(size, R.choice(STORED), any_layout()) if -1 not in size else T([2])
        for name in ["zeros_like", "ones_like", "rand_like", "randn_like", "empty_like"]:
            yield call(name, self=a, dtype=R.choice([None, dtype("float64")]))
        yield call("full_like", self=a, fill_value=3)
        for name in ["new_empty", "new_zeros"]:
            yield call(name, self=a, size=[2, 3])
        yield call("fill.Scalar", "cpu", self=a, value=3)
        yield call("fill_.Tensor", "cpu", self=T(a["size"], a["dtype"]), value=T(R.choice([[], [1]]), "float32"))
        yield call("zero_", "cpu", self=T(a["size"], a["dtype"], R.choice(["contiguous", "stepped"])))
        yield from random.inplace(size, a)
    for start, end, step in [(0, 5, 1), (1, 5, 2), (5, 0, -1), (0, 1, 0.3), (0, 5, 0), (0, 5, -1), (0.5, 3, 1), (2, 2, 1), (0, INF, 1)]:
        for kind in [None, dtype("float32"), dtype("int64"), dtype("int32")]:
            if kind == dtype("int64") and 0 < abs(step) < 1:
                continue  # The step becomes 0 and PyTorch divides by it, which ends the process on x86.
            for device in ["cpu", "meta"]:
                yield call("arange.start_step", device, start=start, end=end, step=step, dtype=kind, device={"device": device})
    for n in [0, 1, 4, -1]:
        yield call("randperm", "cpu", True, n=n)
        for device in ["cpu", "meta"]:
            place = {"device": {"device": device}}
            yield call("arange", device, end=n, **place)
            yield call("eye", device, n=n, **place)
            yield call("eye.m", device, n=n, m=3, dtype=dtype("int64"), **place)
            yield call("linspace", device, start=0, end=1, steps=n, **place)
            yield call("scalar_tensor", device, s=n, **place)


def backwards():
    for _ in range(30):
        size = R.choice([[3], [2, 3], [2, 3, 4]])
        dim = R.randrange(-len(size), len(size))
        a = T(size, "float64")
        yield from reductions.cumprod_backward(size, dim, a)
        index = V([R.randrange(size[dim]) for _ in range(2)])
        part = list(size)
        part[dim] = 2
        yield call("index_select_backward", "cpu", grad=T(part, "float64"), self_sizes=size, dim=dim, index=index)
        full = T(size, "int64", value=[R.randrange(size[dim]) for _ in range(torch.Size(size).numel())])
        yield call("gather_backward", "cpu", grad=a, self=a, dim=dim, index=full, sparse_grad=False)
        square = [3, 4]
        yield call("diagonal_backward", "cpu", grad_output=T([3], "float64"), input_sizes=square, offset=0, dim1=0, dim2=1)


def overlaps():
    """Tensors that share memory with another one or with themselves."""
    places = [([3, 4], [4, 1], 0), ([3, 4], [4, 1], 1), ([3, 4], [4, 1], 4), ([3, 4], [4, 1], 20),
              ([4, 3], [1, 4], 0), ([3, 4], [0, 1], 0), ([3, 4], [4, 0], 0), ([3, 4], [1, 1], 0),
              ([3, 4], [8, 2], 0), ([3, 4], [8, 2], 1), ([4], [1], 0), ([4], [1], 4), ([1], [1], 0),
              ([12], [1], 0), ([3, 1], [4, 1], 0), ([3, 4], [16, 1], 2), ([0], [1], 0)]  # fmt: skip

    def tensor(place, dtype, shares=None):
        size, stride, offset = place
        spec = {"size": size, "stride": stride, "offset": offset, "dtype": dtype}
        return spec | ({"shares": shares} if shares else {"storage": 60})

    unary = ["neg", "exp", "abs", "logical_not", "floor", "sqrt", "relu", "zero", "tril", "triu"]
    for own, other in itertools.product(places, places):
        d = R.choice(FLOATS)
        a, b = tensor(own, d), tensor(other, d, "self")
        device = R.choice(["meta", "meta", "cpu"])
        # What a kernel makes of memory that it reads and writes in one loop depends on the order of the
        # elements. For the operators that are not elementwise, that holds for the same place as well.
        unclear = own != other
        name = R.choice(unary)
        if hasattr(torch.ops.aten, name) and "out" in getattr(torch.ops.aten, name).overloads() and name not in ("zero", "relu"):
            yield call(f"{name}.out", R.choice(["meta", "cpu"]) if name in ("neg", "exp", "abs", "logical_not") else "meta", unclear, self=a, out=b)
        yield call("copy_", device, unclear, self=a, src=b)
        yield call("add_.Tensor", device, unclear, self=a, other=b)
        yield call("add.out", device, True, self=a, other=tensor(places[0], d, "self"), out=b)
        yield call("mul.out", device, unclear, self=tensor(own, d), other=V([2.0], d), out=b)
        yield call("lerp_.Scalar", self=a, end=b, weight=0.5)
        yield call("addcmul_", self=a, tensor1=b, tensor2=b)
        yield call("where.self_out", device, unclear, condition=V([True], "bool"), self=a, other=a, out=b)
        yield call("masked_fill_.Scalar", "cpu", unclear, self=tensor(own, "bool"), mask=tensor(other, "bool", "self"), value=True)
        yield call("cumsum.out", self=a, dim=0, out=b)
        yield call("sum.IntList_out", device, True, self=a, dim=[0], out=b)
        yield call("amax.out", self=a, dim=[-1], out=b)
        yield call("clamp.out", self=a, min=0.0, max=None, out=b)
        yield call("gather.out", self=a, dim=0, index=V([[0, 1, 0, 1]] if len(own[0]) == 2 else [0]), out=b)
        yield call("scatter_.src", device, True, self=a, dim=0, index=V([[0, 1, 0, 0]] if len(own[0]) == 2 else [0]), src=b)
        yield call("index_add_", self=a, dim=0, index=V(list(range(max(other[0][0], 1)))[:3]), source=b)
        yield call("index_put_", "cpu", True, self=a, indices=[V([0])], values=b)
        yield call("index.Tensor_out", device, True, self=a, indices=[V([0, 1])], out=b)
        yield call("index_select.out", device, True, self=a, dim=0, index=V(list(range(min(own[0][0], 2)))), out=b)
        yield call("topk.values", self=a, k=1, values=b, indices=T([0], "int64"))
        yield call("sort.values_stable", self=a, stable=True, dim=-1, descending=False, values=b, indices=T([0], "int64"))
        yield call("std.correction_out", self=a, dim=[0], out=b)
        yield call("softmax.int_out", self=a, dim=0, out=b)
        yield call("nll_loss.out", self=a, target=V([0, 1, 2]), out=b)
        square = tensor(([3, 3], [4, 1], R.choice([0, 1, 20])), d)
        result = tensor(([3, 3], *R.choice([([4, 1], 0), ([4, 1], 1), ([3, 1], 30), ([1, 4], 0), ([0, 1], 40)])), d, "self")
        yield call("mm.out", device, True, self=square, mat2=T([3, 3], d), out=result)
        yield call("addmm.out", device, True, self=square, mat1=T([3, 3], d), mat2=T([3, 3], d), out=result)
    for size, stride, offset in places:
        for name in ["fill_.Scalar", "zero_", "neg_", "exp_", "add_.Scalar", "relu_", "uniform_", "normal_", "random_",
                     "bernoulli_.float", "tril_", "masked_fill_.Tensor", "clamp_", "abs_", "sigmoid_", "detach_"]:  # fmt: skip
            device = "meta" if name in ("tril_", "clamp_") else "cpu"
            options = {"fill_.Scalar": {"value": 1}, "add_.Scalar": {"other": 1}, "clamp_": {"min": 0.0},
                       "masked_fill_.Tensor": {"mask": V([True], "bool"), "value": V(1.0, "float32")}}  # fmt: skip
            random_ = name in ("uniform_", "normal_", "random_", "bernoulli_.float")
            yield call(name, device, random_, self=tensor((size, stride, offset), "float32"), **options.get(name, {}))




def copies(a):
    yield call("copy", "cpu", self=a, src=T(R.choice([a["size"], [], [1], [2]]), R.choice(STORED)))
    plain = T(a["size"], a["dtype"], R.choice(["contiguous", "permuted", "stepped", "expanded"]))
    for device in ["cpu", "meta"]:
        yield call("copy_", device, self=plain, src=T(R.choice([a["size"], [], [1], [2]]), R.choice(STORED)))


def other_factories(a):
    yield call("arange.start", "cpu", start=1, end=4)
    yield call("split.sizes", "cpu", self=T([3, 2]), split_size=R.choice([[1, 2], [3], [1]]), dim=0)
    yield call("fill.Tensor", "cpu", self=a, value=V(2.0, "float32"))


def linspace():
    for n in ["Tensor_Tensor", "Tensor_Scalar", "Scalar_Tensor"]:
        low, high = [V(1.0, "float32") if part == "Tensor" else 1.0 for part in n.split("_")]
        yield call(f"linspace.{n}", "cpu", start=low, end=high, steps=3)
        yield call(f"linspace.{n}_out", "cpu", start=low, end=high, steps=3, out=T([0]))
    yield call("linspace.Tensor_Scalar", "cpu", start=T([1]), end=1, steps=3)


def empty_strided():
    yield call("empty_strided", "cpu", True, size=[2, 3], stride=R.choice([[3, 1], [1, 2], [4, 2], [1]]))


def other_indexes():
    length, size_, step = R.choice([4, 7]), R.choice([1, 2, 3]), R.choice([1, 2])
    windows = (length - size_) // step + 1
    yield call("unfold_backward", "cpu", grad_in=T([2, windows, 3, size_], "float64"), input_sizes=[2, length, 3], dim=R.choice([1, -2]), size=size_, step=step)
    for name in ["scatter.value_reduce", "scatter.reduce"]:
        source = {"value": 2} if "value" in name else {"src": T([2, 2])}
        index = T([2, 2], "int64", value=[0, 1, 1, 0])
        yield call(name, "cpu", self=T([3, 2]), dim=0, index=index, reduce=R.choice(["add", "multiply"]), **source)
    yield call("_index_put_impl_", "cpu", self=T([3, 2]), indices=[V([0, 2])], values=T([2]))
    yield call("scatter_add", "cpu", self=T([3, 2]), dim=0, index=V([[0, 1], [1, 0]]), src=T([2, 2]))
    yield call("_reshape_alias", self=T([2, 3]), size=[3, 2], stride=[2, 1])


def outputs(device, shape, out):
    yield call("arange.out", device, end=R.choice([4, 2.5, 0]), out=out())
    yield call("arange.start_out", device, start=1, end=R.choice([4, 2.5]), step=R.choice([1, 0.5]), out=T([0], "float32"))
    yield call("eye.out", device, n=R.choice([3, 0]), out=out())
    yield call("eye.m_out", device, n=R.choice([3, -1]), m=2, out=out())
    yield call("full.out", device, size=shape, fill_value=R.choice([1, 2.5]), out=T([0], "float32"))
    yield call("linspace.out", device, start=0, end=1, steps=R.choice([4, 1, 0]), out=T([0], "float32"))
    yield call("empty.out", device, True, size=shape, out=out())
    for name in ["ones.out", "zeros.out"]:
        yield call(name, device, size=shape, out=out())


ON_CPU = """tril triu""".split()


def padding():
    for mode in ("constant", "reflect", "replicate", "circular"):
        for batch in (0, 2):
            x = T([batch, 3, 4, 4], layout="channels_last")
            yield call("pad", "cpu", self=x, pad=[1, 2, 1, 2], mode=mode, value=None)
        for dtype_name in ("bool", "int32", "float64"):
            yield call("pad", "cpu", self=T([2, 4], dtype_name), pad=[1, 2], mode=mode, value=None)
    for pad in ([], [0, 0], [-1, -1], [1, -2]):
        yield call("constant_pad_nd", "cpu", self=T([2, 4]), pad=pad, value=1.5)
    for n in (1, 2, 3):
        x = T([2] + [4] * n)
        for kind in ("reflection", "replication"):
            name = f"{kind}_pad{n}d"
            for left, right in ((1, 2), (-1, 1)):
                args = dict(self=x, padding=[left, right] * n)
                grad = T([2] + [4 + left + right] * n)
                yield call(name, "cpu", **args)
                yield call(name + "_backward", "cpu", grad_output=grad, **args)
                yield call(name + ".out", "cpu", out=grad, **args)
                yield call(name + "_backward.grad_input", "cpu", grad_output=grad,
                           grad_input=T([2] + [4] * n), **args)
        for mode in ("constant", "reflect", "replicate", "circular"):
            for pad in ([1, 2] * n, [-1, 1] * n):
                yield call("pad", "cpu", self=x, pad=pad, mode=mode, value=None)
        yield call("constant_pad_nd", "cpu", self=x, pad=[1, -1] * n, value=2)
        yield call("_pad_circular", "cpu", self=x, pad=[1, 1] * n)
        yield call("_pad_enum", "cpu", self=x, pad=[1, 1] * n, mode=0, value=None)
    # The 3D CPU kernels restore the input format even on a same-size output.
    for kind in ("reflection", "replication"):
        out = dict(T([2, 4, 4, 4]), stride=[4, 1, 8, 32], offset=3)
        yield call(kind + "_pad3d.out", "cpu", self=T([2, 4, 4, 4]), padding=[-1, 1] * 3, out=out)
    for pad, mode, value in [([1], "constant", None), ([4, 1], "reflect", None),
                             ([1, 1], "replicate", 1.), ([5, 0], "circular", None),
                             ([], "reflect", None), ([], "unknown", None)]:
        yield call("pad", "cpu", self=T([2, 4]), pad=pad, mode=mode, value=value)


@with_own_numbers(166)
def view_scatter():
    for layout in ("contiguous", "stepped", "expanded", "permuted"):
        x = T([3, 4], layout=layout)
        yield call("select_scatter", "cpu", self=x, src=T([4]), dim=0, index=-1)
        yield call("slice_scatter", "cpu", self=x, src=T([3, 2]), dim=1, start=0, end=4, step=2)
        yield call("diagonal_scatter", "cpu", self=x, src=T([3]), offset=1, dim1=0, dim2=1)
        yield call("select_scatter", "cpu", self=x, src=T([3]), dim=0, index=0)
    yield call("select_scatter", "cpu", self=T([0, 2]), src=T([2]), dim=0, index=0)
    yield call("diagonal_scatter", "cpu", self=T([2, 0]), src=T([0]), offset=0, dim1=0, dim2=1)


def linear_indexing():
    yield call("masked_scatter_backward", "cpu", grad_output=T([2, 3]), mask=T([2, 3], "bool"), sizes=[2, 3])
    yield call("masked_select_backward", "cpu", grad=T([6]), input=T([2, 3]), mask=T([2, 3], "bool"))
    x = T([2, 3])
    for shape in ([2, 3], [1, 3], [2, 1], []):
        mask = T(shape, "bool")
        yield call("masked_select", "cpu", self=x, mask=mask)
        yield call("masked_select.out", "cpu", self=x, mask=mask, out=T([0]))
        for name in ("masked_scatter", "masked_scatter_"):
            yield call(name, "cpu", self=x, mask=mask, source=T([7]))
    yield call("masked_select", "cpu", self=x, mask=T([2, 3], "int64"))
    for idx in ([1, -1, 1], [6], [], [-7]):
        index = T([len(idx)], "int64", value=idx)
        yield call("take", "cpu", self=x, index=index)
        yield call("take.out", "cpu", self=x, index=index, out=T([len(idx)]))
        for op in ("put", "put_"):
            for accumulate in (True, False):
                yield call(op, "cpu", self=x, index=index, source=T([len(idx)]), accumulate=accumulate)
    yield call("reshape_as", "cpu", self=x, other=T([3, 2]))
    for shape in ([], [2, 0], [2, 3]):
        x = T(shape)
        yield call("argwhere", "cpu", self=x)
        for size in (-1, 0, 2, 10):
            yield call("nonzero_static", "cpu", self=x, size=size, fill_value=-3)


@with_own_numbers(168)
def rearrangements():
    for shape in ([], [4], [2, 4], [2, 4, 2], [2, 0]):
        x = T(shape, layout="stepped")
        yield call("ravel", "cpu", self=x)
        yield call("view_as", "cpu", self=x, other=T(shape))
        yield call("broadcast_to", "cpu", self=x, size=[3] + shape)
        yield call("unflatten.int", "cpu", self=x, dim=-1, sizes=[2, -1])
        for name in ("swapaxes", "swapaxes_"):
            yield call(name, "cpu", self=x, axis0=0, axis1=-1)
        for name in ("swapdims", "swapdims_"):
            yield call(name, "cpu", self=x, dim0=0, dim1=-1)
        yield call("moveaxis.int", "cpu", self=x, source=0, destination=-1)
        yield call("moveaxis.intlist", "cpu", self=x, source=[0], destination=[-1])
        for name in ("fliplr", "flipud"):
            yield call(name, "cpu", self=x)
        for k in (-1, 0, 1, 2):
            yield call("rot90", "cpu", self=x, k=k, dims=[0, 1])
        yield call("tile", "cpu", self=x, dims=[2])
        for n in (1, 2, 3):
            yield call(f"atleast_{n}d", "cpu", self=x)
            yield call(f"atleast_{n}d.Sequence", "cpu", tensors=[x, T([])])
        for name in ("hsplit", "vsplit", "dsplit"):
            yield call(name + ".int", "cpu", self=x, sections=2)
            yield call(name + ".array", "cpu", self=x, indices=[1, -1])
        for name in ("hstack", "vstack", "dstack", "column_stack", "row_stack"):
            yield call(name, "cpu", tensors=[x, T(shape)])
            yield call(name + ".out", "cpu", tensors=[x, T(shape)], out=T([0]))
        for name in ("concat", "concatenate"):
            yield call(name, "cpu", tensors=[x, T(shape)], dim=0)
            yield call(name + ".out", "cpu", tensors=[x, T(shape)], dim=0, out=T([0]))
        yield call("broadcast_tensors", "cpu", tensors=[x, T([])])


@with_own_numbers(169)
def view_copies():
    for layout in ("contiguous", "stepped", "permuted"):
        x = T([2, 3], layout=layout)
        for name in ("view_copy", "_reshape_copy"):
            yield call(name, "cpu", self=x, size=[3, 2])
        yield call("as_strided_copy", "cpu", self=x, size=[2], stride=[2], storage_offset=0)
        yield call("_neg_view_copy", "cpu", self=x)
        yield call("_reshape_alias_copy", "cpu", self=x, size=[3, 2], stride=[2, 1])
        yield call("diagonal_copy", "cpu", self=x, offset=1, dim1=0, dim2=1)
        yield call("expand_copy", "cpu", self=x, size=[2, 2, 3], implicit=False)
        yield call("permute_copy", "cpu", self=x, dims=[1, 0])
        yield call("select_copy.int", "cpu", self=x, dim=0, index=-1)
        yield call("slice_copy.Tensor", "cpu", self=x, dim=1, start=0, end=None, step=2)
        yield call("squeeze_copy", "cpu", self=x)
        yield call("squeeze_copy.dim", "cpu", self=x, dim=0)
        yield call("squeeze_copy.dims", "cpu", self=x, dim=[0, 1])
        yield call("unsqueeze_copy", "cpu", self=x, dim=0)
        yield call("t_copy", "cpu", self=x)
        yield call("transpose_copy.int", "cpu", self=x, dim0=0, dim1=1)
        yield call("unfold_copy", "cpu", self=x, dimension=1, size=2, step=1)
        yield call("narrow_copy", "cpu", self=x, dim=1, start=1, length=2)
        yield call("unbind_copy.int", "cpu", self=x, dim=1)
        yield call("split_copy.Tensor", "cpu", self=x, split_size=2, dim=1)
        yield call("split_with_sizes_copy", "cpu", self=x, split_sizes=[1, 2], dim=1)
        yield call("diag", "cpu", self=x, diagonal=-1)
        yield call("diag_embed", "cpu", self=x, offset=1, dim1=-1, dim2=0)
        yield call("diagflat", "cpu", self=x, offset=-1)
    yield call("diag", "cpu", self=T([3]), diagonal=2)
    yield call("view_as_complex_copy", "cpu", self=T([3, 2]))
    yield call("view_as_real_copy", "cpu", self=T([3], "complex64"))


def shape_factories():
    for size, order in [([], []), ([2, 3], [1, 0]), ([2, 0, 3], [2, 0, 1]), ([2, 3], [0, 0]), ([2], [-1])]:
        yield call("empty_permuted", "cpu", True, size=size, physical_layout=order)
    for kind in ("int64", "float32", "bool"):
        x = T([2, 3], kind)
        yield call("new_full", "cpu", self=x, size=[3, 2], fill_value=2)
        yield call("new_ones", "cpu", self=x, size=[3], dtype=dtype("float64"))
        yield call("new_empty_strided", "cpu", True, self=x, size=[2, 3], stride=[1, 4])
        yield call("is_same_size", "cpu", self=x, other=T([2, 3]))
        yield call("is_same_size", "cpu", self=x, other=T([3, 2]))
        for name in ("dim", "numel", "storage_offset"):
            yield call(name, "cpu", self=x)
        for name in ("size.int", "stride.int"):
            for dim in (-1, 0, 2):
                yield call(name, "cpu", self=x, dim=dim)


def matrix_views():
    for shape in ([], [3], [2, 3], [2, 2, 2]):
        x = T(shape)
        for op in ("adjoint", "mT", "mH", "numpy_T", "_shape_as_tensor"):
            yield call(op, "cpu", self=x)
        yield call("_dim_arange", "cpu", like=x, dim=-1)
        for wrap in (True, False):
            yield call("fill_diagonal_", "cpu", self=x, fill_value=3, wrap=wrap)
        for n in (0, 1, 2):
            yield call("diff", "cpu", self=x, n=n, dim=-1, prepend=None, append=None)
    yield call("fill_diagonal_", "cpu", self=T([7, 2]), fill_value=2, wrap=True)
    # _reshape_from_tensor reads its shape through a host accessor. Giving
    # that argument CUDA memory crashes PyTorch 2.12.1 in the accessor.
    yield call("_reshape_from_tensor", "cpu", self=T([2, 3]), shape=V([3, 2]) | {"host": True})
    yield call("diff", "cpu", self=T([2, 3], "bool"), n=1, dim=1, prepend=None, append=None)
    yield call("diff.out", "cpu", self=T([2, 3]), n=1, dim=1, prepend=T([2, 1]), append=None, out=T([2, 3]))
    for order in (0, 1):
        yield call("diff.out", "cpu", self=T([2, 3]), n=order, dim=-1, prepend=None, append=None, out=T([3], "float64"))
    yield call("flatten_dense_tensors", "cpu", tensors=[T([2, 3]), T([2])])
    yield call("unflatten_dense_tensors", "cpu", flat=T([8]), tensors=[T([2, 3]), T([0]), T([2])])
    for xs in ([T([3]), T([2])], [T([2]), T([])], [T([0]), T([2])]):
        for indexing in ("ij", "xy", "bad"):
            yield call("meshgrid.indexing", "cpu", tensors=xs, indexing=indexing)
        yield call("meshgrid", "cpu", tensors=xs)
        yield call("cartesian_prod", "cpu", tensors=xs)
    for r in (0, 1, 2, 3):
        for replacement in (False, True):
            yield call("combinations", "cpu", self=T([3]), r=r, with_replacement=replacement)
    yield call("block_diag", "cpu", tensors=[T([2, 2]), T([3]), T([])])


def indexed_updates():
    for dim in (0, 1):
        yield call("index_select", "cpu", self=T([2, 3]), index=V([-1]), dim=dim)
    x = T([2, 4])
    for positions in ([3, 1], [1, 1], [-1, 2], [4], []):
        index = V(positions)
        src = T([2, len(positions)])
        for op in ("index_copy", "index_copy_", "index_copy.out"):
            output = dict(out=T([2, 4])) if op.endswith(".out") else {}
            yield call(op, "cpu", self=x, dim=-1, index=index, source=src, **output)
        for op in ("index_fill", "index_fill_"):
            yield call(op + ".int_Scalar", "cpu", self=x, dim=1, index=index, value=2)
            yield call(op + ".int_Tensor", "cpu", self=x, dim=1, index=index, value=T([]))
    yield call("index_copy", "cpu", self=T([]), dim=0, index=V([0]), source=T([]))
    yield call("index_fill.int_Tensor", "cpu", self=T([]), dim=0, index=V([0]), value=T([]))


def indexed_reductions():
    for op in ("scatter_reduce", "index_reduce"):
        for reduce in ("sum", "prod", "amax", "amin", "mean", "invalid"):
            for include in (True, False):
                x = T([2, 4], value=[2, 3, 4, 5, 6, 7, 8, 9])
                src = T([2, 3], value=[1, 2, 4, 2, 3, 4])
                args = dict(self=x, dim=1, reduce=reduce, include_self=include)
                if op == "scatter_reduce":
                    args.update(index=V([[1, 1, 3], [1, 2, 2]]), src=src)
                    names = ["scatter_reduce.two", "scatter_reduce_.two", "scatter_reduce.two_out"]
                else:
                    args.update(index=V([1, 1, 3]), source=src)
                    names = ["index_reduce", "index_reduce_", "index_reduce.out"]
                for name in names:
                    yield call(name, "cpu", **args, **({"out": T([2, 4])} if name.endswith("out") else {}))
    for reduce in ("sum", "mean", "prod", "amax", "amin"):
        yield call("scatter_reduce.two", "cpu", self=T([3], "int64"), index=V([0, 0, 1]),
                   src=T([3], "int64"), dim=0, reduce=reduce, include_self=False)


def split_updates():
    for shape in ([2, 4], [2, 0]):
        x = T(shape)
        yield call("unsafe_chunk", "cpu", self=x, chunks=3, dim=1)
        yield call("unsafe_split.Tensor", "cpu", self=x, split_size=2, dim=1)
        yield call("unsafe_split_with_sizes", "cpu", self=x, split_sizes=[1, 3], dim=1)
        yield call("_stack", "cpu", tensors=[x, T(shape)], dim=1)
        yield call("_stack.out", "cpu", tensors=[x, T(shape)], dim=1, out=T([2, 2, shape[1]]))
        yield call("slice_inverse", "cpu", self=x, src=T(shape), dim=0, start=0, end=2, step=1)
        yield call("resize_as_", "cpu", True, self=x, the_template=T([2, 3]), memory_format=None)
        # Only MPS has this kernel. The CPU result is a dispatch error.
        yield call("_copy_from_and_resize", "cpu", self=x, dst=T([1])) | {"device_reference": True}
    x = T([3, 2])
    mask = V([[True, False], [False, True]], "bool")
    values = T([2, 2])
    yield call("_unsafe_index.Tensor", "cpu", self=x, indices=[V([0, 2])])
    yield call("_unsafe_index_put", "cpu", self=x, indices=[V([1, 1])], values=values, accumulate=True)
    yield call("_unsafe_masked_index", "cpu", self=x, mask=mask, indices=[V([0, 2])], fill=1)
    yield call("_unsafe_masked_index_put_accumulate", "cpu", self=x, mask=mask, indices=[V([0, 2])], values=values)


def intervals():
    for kind in ("float32", "float64", "int64", "int32"):
        for start, end, step in ((0, 4, 1), (3, -2, -2), (1, 3, 0)):
            yield call("range.step", "cpu", start=start, end=end, step=step, dtype=dtype(kind))
            yield call("range.out", "cpu", start=start, end=end, step=step, out=T([0], kind))
        yield call("range", "cpu", start=1, end=4, dtype=dtype(kind))
        yield call("range.out_", "cpu", start=1, end=4, out=T([4], kind))
        for steps in (-1, 0, 1, 5):
            yield call("logspace", "cpu", start=0, end=3, steps=steps, base=2., dtype=dtype(kind))
            yield call("logspace.out", "cpu", start=0, end=3, steps=steps, base=2., out=T([0], kind))
    for name, start, end in (("Tensor_Tensor", T([]), T([])), ("Tensor_Scalar", T([]), 2.), ("Scalar_Tensor", 0., T([]))):
        yield call(f"logspace.{name}", "cpu", start=start, end=end, steps=4, base=10.)
        yield call(f"logspace.{name}_out", "cpu", start=start, end=end, steps=4, base=10., out=T([4]))
    for name in ("tril_indices", "triu_indices"):
        for rows, cols, offset in [(2, 4, -1), (3, 4, 1), (4, 2, 0), (0, 2, 2), (2, 2, -4), (-1, 2, 0)]:
            for dt in ("int32", "int64", "float32"):
                yield call(name, "cpu", row=rows, col=cols, offset=offset, dtype=dtype(dt))


def repeat_positions():
    x = T([2, 3])
    for counts in ([1, 0, 2], [0, 0, 0], [2], [-1, 2, 0], []):
        for kind in ("int32", "int64"):
            repeats = V(counts, kind)
            yield call("repeat_interleave.Tensor", "cpu", repeats=repeats, output_size=None)
            yield call("repeat_interleave.self_Tensor", "cpu", self=x, repeats=repeats, dim=1, output_size=None)
    for repeats in (-1, 0, 2):
        for dim in (0, -1, None):
            yield call("repeat_interleave.self_int", "cpu", self=x, repeats=repeats, dim=dim, output_size=None)
    for dim, positions in [(None, [0, 4]), (1, [[-1, 1, 3]]), (0, [[0], [1]]), (0, [1])]:
        yield call("take_along_dim", "cpu", self=x, indices=V(positions), dim=dim)
        yield call("take_along_dim.out", "cpu", self=x, indices=V(positions), dim=dim, out=T([0]))


def scatter_geometry():
    for kind in ("float32", "int32"):
        yield call("as_strided_scatter", "cpu", self=T([6], kind), src=T([2], kind),
                   size=[2], stride=[2], storage_offset=1)
    yield call("as_strided_scatter", "cpu", self=T([4]), src=T([3]), size=[3], stride=[2], storage_offset=1)
    for chunks in (1, 2, 4, 0):
        tensors = [T([2, 3, 2]), T([2, 4])]
        yield call("_chunk_cat", "cpu", tensors=tensors, dim=1, num_chunks=chunks)
        yield call("_chunk_cat.out", "cpu", tensors=tensors, dim=1, num_chunks=chunks, out=T([0]))


def windows():
    for kind in ("hann", "hamming", "blackman", "bartlett", "kaiser"):
        name = kind + "_window"
        for length in (-1, 0, 1, 7, 16):
            yield call(name, "cpu", window_length=length)
            yield call(name + ".periodic", "cpu", window_length=length, periodic=False, dtype=dtype("float64"))
        yield call(name, "cpu", window_length=4, dtype=dtype("int32"))
    yield call("hamming_window.periodic_alpha", "cpu", window_length=6, periodic=True, alpha=0.4)
    yield call("hamming_window.periodic_alpha_beta", "cpu", window_length=6, periodic=False, alpha=0.42, beta=0.36)
    yield call("kaiser_window.beta", "cpu", window_length=6, periodic=False, beta=5.)
    for n in (-1, 0, 1, 4, None):
        for increasing in (True, False):
            yield call("vander", "cpu", x=T([4]), N=n, increasing=increasing)
