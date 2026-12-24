# SPDX-License-Identifier: BSD-3-Clause
"""Files of the ``safetensors`` package, and how it judges files with other headers.

The first output of a case is the file. ``args`` has the description of the tensors, whose storages are
the other outputs, or the name of the exception.
"""

import json
import struct

import torch
from parity import Case
from safetensors.torch import load, save
from suites import serialize_pt


def outcome(data):
    """What the package makes of a file. The order of its dictionary is not defined."""
    describe = serialize_pt.Description()
    try:
        value = load(data)
    except Exception as error:
        return describe, {"error": type(error).__name__}
    return describe, {"value": describe({key: value[key] for key in sorted(value)})}


def with_header(header, data=b"", length=None):
    if not isinstance(header, bytes):
        header = json.dumps(header).encode()
    return struct.pack("<Q", len(header) if length is None else length) + header + data


def entry(shape, start, end, dtype="F32"):
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


def headers():
    """Files with other headers than the package writes. PyTorch is not involved, so all names of types
    are fair."""
    two = {"a": entry([2], 0, 8), "b": entry([1], 8, 12)}
    data = bytes(range(12))
    yield "two tensors", with_header(two, data)
    yield "order of the header", with_header(dict(reversed(two.items())), data)
    yield "other fields", with_header({"a": {**entry([3], 0, 12), "note": [1, {"b": None}]}}, data)
    yield "spaces", with_header(json.dumps(two, indent=3).encode() + b"  \n", data)
    yield "metadata", with_header({"__metadata__": {"format": "pt", "": "é"}, **two}, data)
    yield "no tensors", with_header({})
    yield "without elements", with_header({"a": entry([0, 5], 0, 0), "b": entry([3], 0, 12)}, data)

    yield "nothing", b""
    yield "length only", struct.pack("<Q", 0)
    yield "short length", b"\2\0\0\0{}"
    yield "header longer than the file", with_header(two, data, length=1000)
    yield "header longer than allowed", with_header(two, data, length=2**62)
    yield "header of 2^64 - 1 bytes", with_header(two, data, length=2**64 - 1)
    yield "not JSON", with_header(b"{'a': 1}")
    yield "not UTF-8", with_header(b'{"\xff": {}}')
    yield "a list", with_header([two], data)
    yield "deep nesting", with_header(b'{"a":' + b"[" * 100000)
    yield "bytes after the tensors", with_header(two, data + b"\0")
    yield "fewer bytes than declared", with_header(two, data[:-1])
    yield "hole between tensors", with_header({"a": entry([1], 0, 4), "b": entry([1], 8, 12)}, data)
    yield "hole at the start", with_header({"a": entry([2], 4, 12)}, data)
    yield "overlap", with_header({"a": entry([2], 0, 8), "b": entry([2], 4, 12)}, data)
    yield "the same bytes twice", with_header({"a": entry([3], 0, 12), "b": entry([3], 0, 12)}, data)
    yield "backwards", with_header({"a": entry([0], 0, 0), "b": entry([1], 12, 8)}, data)
    yield "shape larger than the bytes", with_header({"a": entry([4], 0, 12)}, data)
    yield "shape smaller than the bytes", with_header({"a": entry([2], 0, 12)}, data)
    yield "shape that overflows", with_header({"a": entry([2**62, 8], 0, 12)}, data)
    yield "bytes that overflow", with_header({"a": entry([2**62], 0, 12)}, data)
    yield "zero times an overflow", with_header({"a": entry([2**62, 8, 0], 0, 0)})
    yield "negative size", with_header({"a": entry([-3], 0, 12)}, data)
    yield "size with a fraction", with_header({"a": entry([3.0], 0, 12)}, data)
    yield "offset beyond 64 bits", with_header({"a": entry([3], 0, 2**64)}, data)
    yield "one offset", with_header({"a": {"dtype": "F32", "shape": [3], "data_offsets": [0]}}, data)
    yield "unknown type", with_header({"a": entry([3], 0, 12, "X32")}, data)
    yield "without a type", with_header({"a": {"shape": [3], "data_offsets": [0, 12]}}, data)
    yield "metadata that is no text", with_header({"__metadata__": {"a": 1}, **two}, data)


def cases():
    source = {**serialize_pt.dtypes(), "scalar": torch.tensor(1.5), "empty": torch.empty(0, 3)}
    source |= {"matrix": torch.arange(6.0).reshape(2, 3), "Größe \"x\"\n": torch.ones(1)}
    halves = torch.arange(6.0)
    files = [
        ("dtypes", source, None),
        ("metadata", {"weight": torch.ones(2)}, {"format": "pt \"é\"\n"}),
        ("parts of one storage", {"first": halves[:3], "second": halves[3:]}, None),
        ("nothing", {}, None),
    ]
    for name, tensors, metadata in files:
        data = save(tensors, metadata)
        describe, args = outcome(data)
        args["metadata"] = metadata
        yield Case(
            f"file {name}",
            "file",
            lambda data=data, d=describe: [serialize_pt.as_tensor(data), *d.storages],
            args=args,
        )
    for name, data in headers():
        describe, args = outcome(data)
        yield Case(
            f"header {name}",
            "header",
            lambda data=data, d=describe: [serialize_pt.as_tensor(data), *d.storages],
            args=args,
        )

    # What the package refuses to write. The storage of "a" and "b" is the same.
    x = torch.arange(6.0).reshape(2, 3)
    for name, tensors in (
        ("shared", {"a": x, "b": x}),
        ("overlapping", {"a": halves[:4], "b": halves[3:]}),
        ("not contiguous", {"a": x.t()}),
        ("no tensor", {"a": 3}),
    ):
        yield Case(f"save {name}", "save", lambda t=tensors: [serialize_pt.as_tensor(save(t))], fails=True)
