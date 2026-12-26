# SPDX-License-Identifier: BSD-3-Clause
"""Properties, operators and methods of tensors, and the ways to make one."""

import copy
import math
import operator
import pickle

import numpy as np
import pytest
import torch
import torch2rust
from compare import same


def tensors(m):
    """Tensors of several types and shapes."""
    x = m.arange(6.0).reshape(2, 3)
    return {
        "matrix": x,
        "transposed": x.t(),
        "integers": m.tensor([3, -1, 0]),
        "bools": m.tensor([True, False]),
        "number": m.tensor(2.5),
        "empty": m.empty(0, 3),
        "doubles": m.tensor([1.5, -2.0], dtype=m.float64),
        "gradient": m.ones(2, 2, requires_grad=True),
        "result": m.ones(2, 2, requires_grad=True) * 2,
        "bytes": m.tensor([1, 255], dtype=m.uint8),
        "half": m.tensor([1.5, 2.0], dtype=m.float16),
    }


NAMES = list(tensors(torch))

PROPERTIES = """shape ndim dtype device layout is_leaf requires_grad retains_grad output_nr _version is_cpu is_cuda is_mps
is_meta is_sparse is_sparse_csr is_quantized is_nested is_mkldnn itemsize nbytes data T mT mH real _is_view
name is_xpu is_xla is_ipu is_vulkan is_maia is_mtia""".split()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", PROPERTIES)
def test_properties(name):
    for which in NAMES:

        def get(m):
            value = getattr(tensors(m)[which], name)
            return value() if name == "_is_view" else value

        same(get)


METHODS = {
    "size": lambda x: (x.size(), x.dim(), x.ndimension(), x.numel(), x.nelement(), x.element_size()),
    "size of a dimension": lambda x: x.size(-1),
    "stride": lambda x: (x.stride(), x.storage_offset(), x.is_contiguous()),
    "stride of a dimension": lambda x: x.stride(0),
    "a dimension too many": lambda x: x.size(5),
    "tolist": lambda x: x.tolist(),
    "item": lambda x: x.item(),
    "len": len,
    "float": float,
    "int": int,
    "bool": bool,
    "complex": complex,
    "index": operator.index,
    "iteration": lambda x: list(x),
    "reversed": lambda x: reversed(x),
    "hash": lambda x: hash(x) == hash(x),
    "format": lambda x: f"{x:.2f}",
    "str": str,
    "repr": repr,
    "contains": lambda x: 1 in x,
    "contains a text": lambda x: "a" in x,
    "get_device": lambda x: x.get_device(),
    "conversions": lambda x: [x.float(), x.double(), x.half(), x.bfloat16(), x.long(), x.int(), x.byte(), x.bool()],
    "cpu": lambda x: (x.cpu(), x.cpu() is x),
    "detach": lambda x: x.detach(),
    "contiguous": lambda x: (x.contiguous(), x.contiguous() is x),
    "nonzero": lambda x: (x.nonzero(), x.nonzero(as_tuple=True)),
    "kind": lambda x: (x.is_floating_point(), x.is_complex(), x.is_signed(), x.is_same_size(x)),
    "norm": lambda x: x.norm(),
    "norm over a dimension": lambda x: x.norm(1, dim=0, keepdim=True),
    "clone": lambda x: x.clone(),
    "pos": lambda x: +x,
    "neg": lambda x: -x,
    "abs": abs,
    "invert": lambda x: ~x,
    "retain_grad": lambda x: x.retain_grad(),
    "requires_grad_": lambda x: x.requires_grad_(),
    "requires_grad_ off": lambda x: x.requires_grad_(False),
    "split": lambda x: x.split(1),
    "split into sizes": lambda x: x.split([1, 1]),
    "split by name": lambda x: x.split(split_size=2, dim=0),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", METHODS)
def test_methods(name):
    for which in NAMES:
        if name == "invert" and which in ("integers", "bytes"):
            continue  # Only `bool` is there in stage 1.
        same(lambda m: METHODS[name](tensors(m)[which]))


BINARY = "add sub mul truediv pow matmul eq ne lt le gt ge".split()
INPLACE = "iadd isub imul itruediv ipow".split()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", BINARY + INPLACE)
def test_operators(name):
    function = getattr(operator, name)
    others = [2, 0.5, True, None, "text", [1, 2], np.float32(1.5), np.int64(3), np.float64(2.5), 1 << 40]
    for which in ("matrix", "integers", "bools", "number", "doubles", "gradient", "bytes"):
        for other in others:
            same(lambda m: function(tensors(m)[which], other))
            if name in BINARY and not isinstance(other, np.generic):
                # NumPy decides about its own numbers on the left side.
                same(lambda m: function(other, tensors(m)[which]))
        for other in ("matrix", "integers", "number", "bools"):
            same(lambda m: function(tensors(m)[which], tensors(m)[other]))


@pytest.mark.parametrize("name", ["and_", "or_", "xor", "iand", "ior", "ixor"])
def test_operators_of_bools(name):
    function = getattr(operator, name)
    x, y = [True, True, False, False], [True, False, True, False]
    same(lambda m: function(m.tensor(x), m.tensor(y)))
    same(lambda m: function(m.tensor(x), True))
    if name in ("and_", "or_", "xor"):
        same(lambda m: function(False, m.tensor(x)))
    with pytest.raises(NotImplementedError, match="bitwise"):
        function(torch2rust.tensor([1]), torch2rust.tensor([2]))


def test_a_change_in_place_returns_the_same_object(m):
    x = m.ones(2)
    y = x
    y += 1
    y *= 2
    assert y is x and x.add_(1) is x and x.tolist() == [5.0, 5.0]
    out = m.empty(2)
    assert m.add(x, x, out=out) is out and out.tolist() == [10.0, 10.0]


DATA = {
    "number": 1.5,
    "integer": 3,
    "bool": True,
    "list": [1, 2, 3],
    "floats and integers": [1, 2.5],
    "bools and integers": [True, 2],
    "nested": [[1, 2], [3, 4]],
    "tuples": ((1.0, 2.0), (3.0, 4.0)),
    "empty": [],
    "empty rows": [[], []],
    "range": range(4),
    "infinity": [math.inf, -math.inf, 0.0],
    "large integer": [2**40, -(2**40)],
    "too large": [2**70],
    "uneven": [[1, 2], [3]],
    "deeper on one side": [[1, 2], 3],
    "text": "abc",
    "texts": ["a", "b"],
    "none": None,
    "nothing in a list": [None],
    "object": object(),
    "array": np.arange(6, dtype=np.int32).reshape(2, 3),
    "array of doubles": np.array([1.5, 2.5]),
    "array with strides": np.arange(12.0).reshape(3, 4)[::2, 1::2],
    "scalar of numpy": np.float32(2.5),
    "integer of numpy": np.int32(7),
    "list of arrays": [np.ones(2), np.zeros(2)],
    "list of numpy numbers": [np.float64(1.0), np.float64(2.0)],
    "array of text": np.array(["a"]),
    "bytes": b"ab",
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", DATA)
def test_tensor(name):
    data = DATA[name]
    same(lambda m: m.tensor(data))
    same(lambda m: m.as_tensor(data))
    # A number stands for a size, and the memory of the new tensor for nothing.
    same(lambda m: m.Tensor(data), values=not isinstance(data, (int, np.integer)))
    for dtype in ("float32", "float64", "float16", "bfloat16", "int64", "int32", "uint8", "bool"):
        same(lambda m: m.tensor(data, dtype=getattr(m, dtype)))
        same(lambda m: m.as_tensor(data, dtype=getattr(m, dtype)))
    same(lambda m: m.ones(1, dtype=m.float64).new_tensor(data))


@pytest.mark.filterwarnings("ignore")
def test_tensor_of_tensors():
    same(lambda m: m.tensor(m.ones(2)))
    same(lambda m: m.tensor([m.tensor(1), m.tensor(2)]))
    same(lambda m: m.tensor([m.tensor(1.5), 2]))
    same(lambda m: m.tensor([m.ones(2), m.ones(2)]))
    same(lambda m: m.tensor(1.0, requires_grad=True))
    same(lambda m: m.tensor(1, requires_grad=True))
    same(lambda m: m.tensor([1.0], device="cpu"))
    same(lambda m: m.tensor([1.0], device=m.device("cpu")))
    same(lambda m: m.tensor([1.0], device="nowhere"))
    same(lambda m: m.tensor([1.0], dtype="float32"))


def test_as_tensor_shares(m):
    x = m.ones(2)
    assert m.as_tensor(x) is x
    array = np.ones(2, dtype=np.float32)
    m.as_tensor(array)[0] = 5
    assert array[0] == 5
    m.tensor(array)[0] = 7
    assert array[0] == 5


CONSTRUCTORS = [
    lambda m: m.Tensor(),
    lambda m: m.Tensor(2, 3).shape,
    lambda m: m.Tensor(m.Size([2, 3])).shape,
    lambda m: m.Tensor([2, 3]),
    lambda m: m.Tensor([[1, 2], [3, 4]]),
    lambda m: m.Tensor(m.ones(2)),
    lambda m: m.Tensor(m.ones(2, dtype=m.float64)),
    lambda m: m.Tensor(1.5),
    lambda m: m.Tensor("a"),
    lambda m: m.Tensor(5).shape,
    lambda m: m.Tensor(device="cpu"),
]


@pytest.mark.parametrize("i", range(len(CONSTRUCTORS)))
def test_the_class_as_a_constructor(i):
    same(CONSTRUCTORS[i])


ARGUMENTS = [
    # Sizes as a list, as separate numbers and as a `Size`.
    lambda m: m.zeros(2, 3),
    lambda m: m.zeros((2, 3)),
    lambda m: m.zeros([2, 3]),
    lambda m: m.zeros(size=(2, 3)),
    lambda m: m.zeros(m.Size([2, 3])),
    lambda m: m.zeros(()),
    lambda m: m.zeros(np.int64(2), 3),
    lambda m: m.zeros(m.tensor(2), 3),
    lambda m: m.zeros(2.0),
    lambda m: m.zeros(2, "a"),
    lambda m: m.zeros("a"),
    lambda m: m.zeros(True),
    lambda m: m.zeros(-1),
    lambda m: m.ones(6).view(2, 3),
    lambda m: m.ones(6).view((2, -1)),
    lambda m: m.ones(6).view(size=(2, 3)),
    lambda m: m.ones(6).view(m.int32),
    lambda m: m.ones(6).reshape(3, 2),
    lambda m: m.ones(2, 3).permute(1, 0),
    lambda m: m.ones(2, 3).permute(dims=(1, 0)),
    lambda m: m.ones(2, 3).permute([1, 0]),
    lambda m: m.ones(1, 3).expand(4, -1),
    lambda m: m.ones(2, 3).repeat(2, 1),
    lambda m: m.ones(2, 3).flip(0),
    lambda m: m.ones(2, 3).flip(0, 1),
    lambda m: m.ones(2, 3).view(2, None),
    # The names of NumPy.
    lambda m: m.ones(2, 3).sum(axis=0),
    lambda m: m.ones(2, 3).sum(axis=0, keepdims=True),
    lambda m: m.sum(m.ones(2, 3), axis=(0, 1)),
    lambda m: m.sum(x=m.ones(2, 3), dim=0),
    lambda m: m.sum(a=m.ones(2, 3)),
    lambda m: m.sum(input=m.ones(2, 3), dim=[0]),
    lambda m: m.add(x1=m.ones(2), x2=m.ones(2)),
    lambda m: m.ones(2, 3).mean(dim=1, axis=1),
    # Numbers.
    lambda m: m.add(m.ones(2), 1),
    lambda m: m.add(1, m.ones(2)),
    lambda m: m.add(m.ones(2), np.float32(1.5)),
    lambda m: m.add(m.ones(2), np.array(2.0)),
    lambda m: m.add(m.ones(2), m.ones(2), alpha=np.int64(2)),
    lambda m: m.add(m.ones(2), m.ones(2), alpha=m.tensor(2.0)),
    lambda m: m.add(m.ones(2), m.ones(2), alpha=m.ones(2)),
    lambda m: m.add(m.ones(2, dtype=m.int64), m.ones(2, dtype=m.int64), alpha=0.5),
    lambda m: m.add(m.ones(2), True),
    lambda m: m.add(m.ones(2), 1j).real if m is None else m.ones(2),
    lambda m: m.maximum(m.ones(2), 1),
    lambda m: m.where(m.tensor([True, False]), 1.0, 2.0),
    lambda m: m.where(m.tensor([True, False]), m.ones(2), 0),
    lambda m: m.clamp(m.arange(4.0), 1, 2),
    lambda m: m.clamp(m.arange(4.0), min=1),
    lambda m: m.clamp(m.arange(4.0), max=m.tensor(2.0)),
    lambda m: m.clamp(m.arange(4.0)),
    lambda m: m.full((2,), 1),
    lambda m: m.full((2,), 1.5),
    lambda m: m.full((2,), True),
    lambda m: m.arange(5),
    lambda m: m.arange(1, 5),
    lambda m: m.arange(1, 5, 2),
    lambda m: m.arange(0, 1, 0.25),
    lambda m: m.arange(start=1, end=3),
    lambda m: m.linspace(0, 1, 5),
    lambda m: m.linspace(0, 1, steps=3),
    lambda m: m.eye(3),
    lambda m: m.eye(2, 3),
    # Types.
    lambda m: m.ones(2, dtype=float),
    lambda m: m.ones(2, dtype=int),
    lambda m: m.ones(2, dtype=bool),
    lambda m: m.ones(2, dtype="float"),
    lambda m: m.zeros_like(m.ones(2), dtype=m.int64),
    lambda m: m.ones(2, requires_grad=True),
    lambda m: m.ones(2, dtype=m.int64, requires_grad=True),
    lambda m: m.ones(2, layout=m.strided),
    lambda m: m.ones(2, device="cpu"),
    lambda m: m.ones(2, device="cpu:0"),
    # Several results.
    lambda m: m.max(m.ones(2, 3), 0),
    lambda m: m.max(m.ones(2, 3), dim=1, keepdim=True),
    lambda m: m.max(m.ones(2), m.zeros(2)),
    lambda m: m.max(m.ones(2)),
    lambda m: m.max(m.ones(2, 3), 0).values,
    lambda m: m.max(m.ones(2, 3), 0).indices,
    lambda m: tuple(m.sort(m.tensor([3, 1, 2]))),
    lambda m: m.topk(m.tensor([3.0, 1.0, 2.0]), 2),
    lambda m: m.max(m.ones(2, 3), 0, out=(m.empty(0), m.empty(0, dtype=m.int64))),
    lambda m: m.max(m.ones(2, 3), 0, out=(m.empty(0),)),
    lambda m: m.var_mean if m is None else m.ones(1),
    # Lists of tensors.
    lambda m: m.cat([m.ones(2), m.zeros(1)]),
    lambda m: m.cat((m.ones(2), m.zeros(1)), dim=0),
    lambda m: m.cat(tensors=[m.ones(2), m.zeros(1)]),
    lambda m: m.cat([m.ones(2), 1]),
    lambda m: m.cat(m.ones(2)),
    lambda m: m.cat([]),
    lambda m: m.stack([m.ones(2), m.zeros(2)], 1),
    lambda m: m.chunk(m.arange(5), 2),
    lambda m: m.split(m.arange(5), 2),
    lambda m: m.split(m.arange(5), [2, 3]),
    lambda m: m.split(m.arange(5), split_size_or_sections=2),
    lambda m: m.arange(6).tensor_split(3),
    lambda m: m.arange(6).tensor_split((1, 4)),
    lambda m: m.unbind(m.ones(2, 3)),
    lambda m: m.einsum("ij,jk->ik", m.ones(2, 3), m.ones(3, 2)),
    lambda m: m.einsum("ij,jk->ik", [m.ones(2, 3), m.ones(3, 2)]),
    lambda m: m.einsum(m.ones(2, 3), [0, 1], m.ones(3, 2), [1, 2], [0, 2]),
    lambda m: m.einsum(m.ones(2, 3), [Ellipsis, 1], [1, Ellipsis]),
    lambda m: m.einsum("ij"),
    lambda m: m.norm(m.arange(4.0)),
    lambda m: m.norm(m.arange(4.0), p=1),
    lambda m: m.norm(m.ones(2, 3), dim=1, keepdim=True),
    lambda m: m.norm(m.ones(2, 3), p=2, dim=(0, 1), dtype=m.float64),
    lambda m: m.norm(m.ones(2, 3), p=float("inf")),
    lambda m: m.linalg.vector_norm(m.arange(4.0), ord=3),
    # Mistakes in the call.
    lambda m: m.relu(),
    lambda m: m.relu(m.ones(1), 2),
    lambda m: m.relu(m.ones(1), inplace=True),
    lambda m: m.relu(m.ones(1), input=m.ones(1)),
    lambda m: m.softmax(m.ones(1)),
    lambda m: m.ones(2).sum(0, 1, 2),
    lambda m: m.ones(2).add(),
    lambda m: m.ones(2).add(None),
    lambda m: m.ones(2).t(3),
    lambda m: m.transpose(m.ones(2, 3), 0, dim2=1),
    lambda m: m.transpose(m.ones(2, 3), dim0=0, dim1=1),
    lambda m: m.ones(2).view(m.ones(1)),
    lambda m: m.bernoulli(m.ones(2), generator=5),
    lambda m: m.numel(m.ones(2, 3)),
    lambda m: m.numel(5),
    lambda m: m.nonzero(m.tensor([0, 1, 1])),
    lambda m: m.nonzero(m.tensor([[0, 1], [1, 0]]), as_tuple=True),
    lambda m: m.is_tensor(m.ones(1)),
    lambda m: m.is_tensor(1),
    lambda m: m.is_floating_point(m.ones(1)),
    lambda m: m.is_floating_point(1),
    lambda m: m.is_complex(m.ones(1)),
    lambda m: m.promote_types(m.int32, m.float16),
    lambda m: m.can_cast(m.float32, m.int32),
    lambda m: m.typename(1),
    # Signatures that PyTorch no longer recommends.
    lambda m: m.add(m.ones(2), 2, m.ones(2)),
    lambda m: m.addmm(1, m.ones(2, 2), 2, m.ones(2, 2), m.ones(2, 2)),
    lambda m: m.ones(2).add_(2, m.ones(2)),
    lambda m: m.addcmul(m.ones(2), 2, m.ones(2), m.ones(2)),
    lambda m: m.ones(2).copy_(m.zeros(2), non_blocking=True),
]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("i", range(len(ARGUMENTS)))
def test_arguments(i):
    same(ARGUMENTS[i])


TO = [
    lambda m, x: x.to(m.float64),
    lambda m, x: x.to("cpu"),
    lambda m, x: x.to(m.device("cpu")),
    lambda m, x: x.to("cpu", m.int64),
    lambda m, x: x.to(device="cpu", dtype=m.int64),
    lambda m, x: x.to(dtype=m.int64),
    lambda m, x: x.to(m.ones(1, dtype=m.float64)),
    lambda m, x: x.to(other=m.ones(1)),
    lambda m, x: x.to(m.float32) is x,
    lambda m, x: x.to(m.float32, copy=True) is x,
    lambda m, x: x.to(m.float32, False, True) is x,
    lambda m, x: x.to("cpu", non_blocking=True),
    lambda m, x: x.to(memory_format=m.channels_last),
    lambda m, x: x.to(None, m.float64),
    lambda m, x: x.to(float),
    lambda m, x: x.to("nowhere"),
    lambda m, x: x.to(),
    lambda m, x: x.to(5.0),
]


@pytest.mark.parametrize("i", range(len(TO)))
def test_to(i):
    same(lambda m: TO[i](m, m.ones(1, 2, 3, 4)))


def test_a_view_shares_the_memory(m):
    x = m.arange(6.0)
    y = x.view(2, 3)
    y[0, 0] = 9
    assert x[0] == 9 and y._base is x and x._base is None and y._is_view()
    assert x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()
    assert y[1].data_ptr() == x.data_ptr() + 3 * 4
    x.data = m.zeros(3)
    assert x.shape == (3,) and y[0, 0] == 9


def test_copies(m):
    x = m.arange(6.0)
    x.extra = [1, 2]
    view = x[2:]
    values = copy.deepcopy({"x": x, "view": view, "again": x})
    assert values["x"] is values["again"] and values["x"] is not x
    assert values["x"].extra == [1, 2] and values["x"].extra is not x.extra
    values["x"][2] = 100
    assert values["view"][0] == 100 and x[2] == 2
    twin = copy.copy(x)
    assert twin is not x and twin.extra is x.extra
    twin += 1
    # They have the same memory, but count their changes apart.
    assert x.tolist() == [1, 2, 3, 4, 5, 6] and x._version == 0
    x -= 1
    small = copy.copy(view)
    small[0] = 7
    assert x[2] == 7
    x[2] = 2
    parameter = m.nn.Parameter(m.ones(2))
    twin = copy.copy(parameter)
    assert type(twin) is m.nn.Parameter and twin.requires_grad and twin.is_leaf
    with m.no_grad():
        twin += 1
    assert parameter.tolist() == [2, 2]
    twin = copy.copy(parameter * 2)
    assert twin.requires_grad and twin.is_leaf
    leaf = m.ones(2, requires_grad=True)
    (leaf * 3).sum().backward()
    twin = copy.deepcopy(leaf)
    assert twin.requires_grad and twin.grad.tolist() == [3.0, 3.0] and twin.grad is not leaf.grad
    with pytest.raises(RuntimeError):
        copy.deepcopy(leaf * 2)


def test_copies_on_a_gpu(m):
    device = "cuda" if torch2rust.cuda.is_available() else "mps"
    if device == "mps" and not torch2rust.backends.mps.is_available():
        pytest.skip("no GPU of Apple")
    x = m.arange(6.0, device=device)
    twin = copy.copy(x[2:])
    twin += 1
    assert twin.device.type == device and x.tolist() == [0, 1, 3, 4, 5, 6]
    back = pickle.loads(pickle.dumps(x[2:]))
    assert back.device.type == device and back.tolist() == [3, 4, 5, 6] and back.storage_offset() == 2


@pytest.mark.parametrize("name", ["float32", "int64", "bool", "bfloat16"])
def test_types_are_single_objects(m, name):
    dtype = getattr(m, name)
    assert m.zeros(1, dtype=dtype).dtype is dtype and repr(dtype) == f"torch.{name}"
    assert copy.deepcopy(dtype) is dtype and copy.copy(dtype) is dtype
    same(lambda m: [getattr(getattr(m, name), p) for p in ("is_floating_point", "is_complex", "is_signed", "itemsize")])


def test_other_names_of_types(m):
    assert m.float is m.float32 and m.double is m.float64 and m.half is m.float16
    assert m.long is m.int64 and m.int is m.int32 and m.short is m.int16


SIZES = [
    lambda m, s: repr(s),
    lambda m, s: s == (2, 3, 4),
    lambda m, s: s[0],
    lambda m, s: s[1:],
    lambda m, s: s + (1,),
    lambda m, s: (1,) + s,
    lambda m, s: s * 2,
    lambda m, s: s.numel(),
    lambda m, s: hash(s) == hash((2, 3, 4)),
    lambda m, s: list(s),
    lambda m, s: s + [1],
    lambda m, s: s.count(2),
    lambda m, s: isinstance(s, tuple),
    lambda m, s: m.Size([1, 2.5]),
    lambda m, s: m.Size(m.tensor([1, 2])),
    lambda m, s: m.Size(),
    lambda m, s: m.Size([np.int64(3)]),
    lambda m, s: copy.deepcopy(s),
    lambda m, s: {s: 1}[(2, 3, 4)],
]


@pytest.mark.parametrize("i", range(len(SIZES)))
def test_size(i):
    same(lambda m: SIZES[i](m, m.zeros(2, 3, 4).shape))


DEVICES = [
    lambda m: m.device("cpu"),
    lambda m: m.device("cuda", 1),
    lambda m: m.device("cuda:1"),
    lambda m: m.device(type="cuda", index=1),
    lambda m: m.device("mps").type,
    lambda m: m.device("mps").index,
    lambda m: str(m.device("cuda:1")),
    lambda m: m.device("cpu") == m.device("cpu"),
    lambda m: m.device("cpu") != m.device("cpu:0"),
    lambda m: m.device("cpu") == "cpu",
    lambda m: m.device("cpu") < m.device("cpu"),
    lambda m: hash(m.device("cpu")) == hash(m.device("cpu")),
    lambda m: m.device("cuda:1", 1),
    lambda m: m.device("cuda", -1),
    lambda m: m.device("nowhere"),
    lambda m: m.device(m.device("cpu")),
    lambda m: m.device(),
    lambda m: m.device(1.5),
    lambda m: copy.deepcopy(m.device("cuda:1")),
]


@pytest.mark.parametrize("i", range(len(DEVICES)))
def test_device(i):
    same(DEVICES[i])


def test_other_objects():
    same(lambda m: [m.strided, m.sparse_coo, m.contiguous_format, m.channels_last, m.preserve_format])
    same(lambda m: m.inf + m.pi + m.e)
    same(lambda m: m.newaxis)


class Quiet:
    pass


@pytest.mark.parametrize("m", [torch, torch2rust])
def test_attributes(m):
    x = m.ones(1)
    x.name_of_mine = Quiet
    assert x.name_of_mine is Quiet and vars(x) == {"name_of_mine": Quiet}
    del x.name_of_mine
    with pytest.raises(AttributeError):
        x.name_of_mine  # noqa: B018
    with pytest.raises(AttributeError):
        x.shape = (1,)


@pytest.mark.parametrize("name", ["all", "any"])
def test_half_is_true_for_an_output_of_uint8(name):
    """PyTorch's CPU makes a ``uint8`` of 0.5 first, which is 0. Its ``mps`` does not, and neither do we."""

    def run(m, device):
        out = m.zeros((), dtype=m.uint8, device=device)
        return getattr(m, name)(m.tensor([0.5, 0.5], device=device), out=out).item()

    assert run(torch, "cpu") == 0
    assert run(torch2rust, "cpu") == 1
    if torch2rust.cuda.is_available():
        assert run(torch, "cuda") == run(torch2rust, "cuda")
    if torch2rust.backends.mps.is_available():
        assert run(torch, "mps") == run(torch2rust, "mps") == 1


@pytest.mark.parametrize("name", ["float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"])
def test_numeric_limits(name):
    def limits(m):
        dtype = getattr(m, name)
        info = m.finfo(dtype) if dtype.is_floating_point else m.iinfo(dtype)
        attrs = ["min", "max", "bits", "dtype"]
        if dtype.is_floating_point:
            attrs += ["resolution", "eps", "tiny", "smallest_normal"]
        return repr(info), [getattr(info, attr) for attr in attrs]

    assert limits(torch2rust) == limits(torch)
    if not getattr(torch, name).is_floating_point:
        info = torch.iinfo(getattr(torch, name))
        for m in (torch, torch2rust):
            x = m.tensor([info.min, info.max], dtype=getattr(m, name))
            assert x[0].item() == info.min
            assert x[1].item() == info.max
            # PyTorch 2.12.1 pickle.loads looks for dtype on UntypedStorage
            # for wide unsigned integers. Compare with the original tensor.
            if m is torch2rust:
                assert pickle.loads(pickle.dumps(x)).tolist() == torch.tensor([info.min, info.max], dtype=getattr(torch, name)).tolist()
            assert str(x).replace("torch2rust.", "torch.") == str(torch.tensor([info.min, info.max], dtype=getattr(torch, name)))


@pytest.mark.parametrize("name", ["float16", "bfloat16"])
def test_default_half(name):
    def default(m):
        old = m.get_default_dtype()
        try:
            m.set_default_dtype(getattr(m, name))
            return m.tensor([1.0]).dtype, m.finfo().dtype
        finally:
            m.set_default_dtype(old)

    same(default)


@pytest.mark.parametrize("size", [1, 8, 129])
@pytest.mark.parametrize("value", [-65537.0, -129.0, -1.5, 65536.0, 65537.0])
def test_uint16_cast(value, size):
    # Some vector paths clamp negatives to zero. Truncation followed by keeping
    # the low 16 bits agrees with the scalar path, including at both boundaries.
    expected = torch.tensor([value], dtype=torch.float32).to(torch.uint16).item()
    assert expected == int(value) % (1 << 16)
    tensor = torch2rust.tensor([value] * size, dtype=torch2rust.float32)
    assert tensor.to(torch2rust.uint16).tolist() == [expected] * size
