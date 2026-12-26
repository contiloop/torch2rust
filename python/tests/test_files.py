# SPDX-License-Identifier: BSD-3-Clause
"""Files that PyTorch and torch2rust exchange, and pickles between processes."""

import io
import pickle
import subprocess
import sys
from collections import OrderedDict

import numpy as np
import pytest
import safetensors.torch
import torch
import torch2rust
from compare import check, same


def contents(m):
    x = m.arange(12.0).reshape(3, 4)
    state = OrderedDict(weight=x, bias=m.ones(3, dtype=m.float64))
    state._metadata = OrderedDict([("", {"version": 1})])
    return {
        "tensor": x,
        "view": x[1:, ::2],
        "again": x,
        "leaf": m.ones(2, requires_grad=True),
        "parameter": m.nn.Parameter(m.ones(2)),
        "fixed parameter": m.nn.Parameter(m.ones(2), requires_grad=False),
        "state": state,
        "numbers": [1, 2.5, True, None, "text", 2**40, -1],
        "tuple": (1, (2, 3)),
        "size": x.shape,
        "type": m.float16,
        "device": m.device("cpu"),
        "types": [m.tensor([1], dtype=getattr(m, t)) for t in ("int64", "int32", "int16", "int8", "uint8", "uint16", "uint32", "uint64", "bool", "float16", "bfloat16")],
        "empty": m.empty(0, 3),
        "number": m.tensor(1.5),
        5: "five",
        True: "yes",
        2.5: [],
    }


def check_contents(expected, actual):
    check(expected, actual)
    assert actual["tensor"] is actual["again"]
    assert actual["view"].untyped_storage() == actual["tensor"].untyped_storage()
    assert isinstance(actual["parameter"], (torch.nn.Parameter, torch2rust.nn.Parameter))
    check(expected["state"]._metadata, actual["state"]._metadata)
    assert repr(actual["size"]) == "torch.Size([3, 4])"


@pytest.mark.parametrize("writer", [torch, torch2rust], ids=["from torch", "from torch2rust"])
def test_files_in_both_directions(tmp_path, writer):
    path = tmp_path / "file.pt"
    writer.save(contents(writer), path)
    theirs, ours = torch.load(path), torch2rust.load(path)
    check_contents(contents(torch), theirs)
    check_contents(contents(torch), ours)
    buffer = io.BytesIO()
    writer.save(contents(writer), buffer)
    buffer.seek(0)
    check_contents(contents(torch), torch2rust.load(buffer))
    buffer.seek(0)
    torch.load(buffer, weights_only=True)
    with open(path, "rb") as file:
        check_contents(contents(torch), torch2rust.load(file, map_location="cpu"))
    with open(path, "wb") as file:
        writer.save({"x": writer.ones(1)}, file)
    assert torch2rust.load(str(path), map_location=torch2rust.device("cpu"))["x"].item() == 1


def test_changes_do_not_reach_the_file(tmp_path):
    path = tmp_path / "file.pt"
    torch2rust.save(torch2rust.ones(2), path)
    x = torch2rust.load(path)
    x.add_(1)
    path.unlink()
    assert x.tolist() == [2.0, 2.0]


class Own:
    pass


def test_what_cannot_be_saved(tmp_path):
    x = torch2rust.ones(1)
    x.mark = 1
    circle = []
    circle.append(circle)
    for value in (Own(), {(1, 2): 3}, x, 2**70, {1, 2}, b"bytes"):
        with pytest.raises(NotImplementedError):
            torch2rust.save(value, tmp_path / "file.pt")
    with pytest.raises(ValueError):
        torch2rust.save(circle, tmp_path / "file.pt")
    assert not (tmp_path / "file.pt").exists()
    with pytest.raises(TypeError):
        torch2rust.save([], 5)


def test_what_cannot_be_loaded(tmp_path):
    path = tmp_path / "file.pt"
    torch.save(Own(), path)
    for m in (torch, torch2rust):
        with pytest.raises(pickle.UnpicklingError):
            m.load(path)
        with pytest.raises(FileNotFoundError):
            m.load(tmp_path / "missing.pt")
    with pytest.raises(NotImplementedError):
        torch2rust.load(path, weights_only=False)
    with pytest.raises(NotImplementedError):
        torch2rust.load(path, map_location=lambda storage, place: storage)
    path.write_bytes(b"no archive")
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        torch2rust.load(path)


def test_safetensors(tmp_path):
    ours, theirs = tmp_path / "ours.safetensors", tmp_path / "theirs.safetensors"

    def tensors(m):
        return {"a": m.arange(6.0).reshape(2, 3), "b": m.tensor([1, 2]), "c": m.ones(2, dtype=m.bfloat16)}

    torch2rust.safetensors.save_file(tensors(torch2rust), ours, metadata={"format": "pt"})
    safetensors.torch.save_file(tensors(torch), theirs, metadata={"format": "pt"})
    assert ours.read_bytes() == theirs.read_bytes()

    def by_name(tensors):  # The package does not say in which order it returns them.
        return dict(sorted(tensors.items()))

    check(by_name(safetensors.torch.load_file(ours)), by_name(torch2rust.safetensors.load_file(theirs)))
    assert torch2rust.safetensors.load_metadata(theirs) == {"format": "pt"}
    data = torch2rust.safetensors.save(tensors(torch2rust))
    assert data == safetensors.torch.save(tensors(torch))
    check(by_name(safetensors.torch.load(data)), by_name(torch2rust.safetensors.load(data)))
    with pytest.raises(ValueError):
        torch2rust.safetensors.save_file({"a": 5}, ours)


def pickled(m):
    x = m.arange(6.0).reshape(2, 3)
    x.mark = "mine"
    generator = m.Generator().manual_seed(3)
    m.rand(3, generator=generator)
    return {
        "tensor": x,
        "view": m.arange(6.0).reshape(2, 3).t(),
        "leaf": m.ones(2, requires_grad=True),
        "parameter": m.nn.Parameter(m.ones(2)),
        "size": x.shape,
        "type": m.int32,
        "device": m.device("cpu"),
        "layout": m.strided,
        "format": m.channels_last,
        "generator": generator,
        "seed": generator.initial_seed(),
        "half": m.tensor([1.5], dtype=m.float16),
    }


def check_pickled(m, values):
    expected = pickled(m)
    generator, theirs = expected.pop("generator"), values.pop("generator")
    if m is torch2rust:
        check_same_module(expected, values)
    assert values["tensor"].mark == "mine" and values["type"] is m.int32
    assert m.rand(4, generator=generator).tolist() == m.rand(4, generator=theirs).tolist()


def check_same_module(expected, actual):
    for name, value in expected.items():
        if isinstance(value, torch2rust.Tensor):
            assert type(value) is type(actual[name]) and value.tolist() == actual[name].tolist(), name
            assert value.stride() == actual[name].stride() and value.requires_grad == actual[name].requires_grad
            assert value.dtype is actual[name].dtype
        else:
            assert type(value) is type(actual[name]) and value == actual[name], name


@pytest.mark.parametrize("protocol", range(2, pickle.HIGHEST_PROTOCOL + 1))
def test_pickles(m, protocol):
    check_pickled(m, pickle.loads(pickle.dumps(pickled(m), protocol)))


CHILD = """
import pickle, sys
sys.path[:0] = {path!r}
import test_files, torch2rust
values = pickle.load(sys.stdin.buffer)
test_files.check_pickled(torch2rust, dict(values))
pickle.dump(test_files.pickled(torch2rust), sys.stdout.buffer)
"""


def test_pickles_between_processes():
    child = CHILD.format(path=sys.path)
    data = pickle.dumps(pickled(torch2rust))
    result = subprocess.run([sys.executable, "-c", child], input=data, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode()
    check_pickled(torch2rust, pickle.loads(result.stdout))


def test_a_hostile_pickle_is_an_error():
    rebuild, (cls, storage, *rest) = torch2rust.ones(4).__reduce_ex__(2)
    rebuild_storage, (data, device) = storage.__reduce__()
    assert len(data) == 16 and device == "cpu"
    for size, stride, offset in ([(5,), (1,), 0], [(4,), (2,), 0], [(4,), (1,), 1], [(4,), (1,), -1], [(2**62,), (4,), 0]):
        with pytest.raises((RuntimeError, OverflowError)):
            rebuild(cls, rebuild_storage(data, device), "float32", offset, size, stride, False, None)
    for wrong in [(int, storage, *rest), (cls, data, *rest), (cls, None, *rest)]:
        with pytest.raises(TypeError):
            rebuild(*wrong)
    with pytest.raises(RuntimeError):
        rebuild_storage(data, "nowhere")


def test_plain_pickles_do_not_share(m):
    """As in PyTorch, only ``save`` and ``deepcopy`` keep shared memory shared."""
    x = m.arange(4.0)
    a, b = pickle.loads(pickle.dumps((x, x[1:])))
    a[1] = 9
    assert b[0] == 1
    a, b = pickle.loads(pickle.dumps((x, x)))
    assert a is b


def test_numpy_values():
    same(lambda m: m.tensor(np.arange(3)).numpy().sum().item())


@pytest.mark.parametrize("dtype", ["complex32", "complex64", "complex128"])
@pytest.mark.parametrize("writer,reader", [(torch, torch2rust), (torch2rust, torch)])
def test_complex_archive(dtype, writer, reader, tmp_path):
    x = writer.tensor([1 + 2j, -3j], dtype=getattr(writer, dtype))
    path = tmp_path / "complex.pt"
    writer.save([x, x.conj(), writer._neg_view(x)], path)
    a, b, c = reader.load(path, weights_only=True)
    assert a.tolist() == x.tolist()
    assert b.is_conj() and b.tolist() == x.conj().tolist()
    assert c.is_neg() and c.tolist() == (-x).tolist()
    assert a.untyped_storage() == b.untyped_storage() == c.untyped_storage()


def test_complex_safetensors():
    x = torch.tensor([1 - 2j, 3j])
    data = safetensors.torch.save({"z": x})
    assert torch2rust.safetensors.load(data)["z"].tolist() == x.tolist()
    ours = torch2rust.tensor(x.tolist()).conj()
    assert torch2rust.safetensors.save({"z": ours}) == safetensors.torch.save({"z": x.conj().resolve_conj()})
