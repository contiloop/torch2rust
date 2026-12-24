# SPDX-License-Identifier: BSD-3-Clause
"""Files with hand-written pickles and records, and how ``torch.load(weights_only=True)`` ends.

The output is the file. ``args`` has either the description of the value or the name of the exception.
The case "names" lists what the original accepts by default.
"""

import io
import struct

import torch
from parity import Case
from suites import serialize_pt

DATA = struct.pack("<6f", *range(6))


def text(value):
    return b"X" + struct.pack("<I", len(value)) + value


def name(module, attribute):
    return f"c{module}\n{attribute}\n".encode()


def integer(value):
    return b"J" + struct.pack("<i", value)


def storage(kind="FloatStorage", key=b"0", location=b"cpu", numel=6):
    parts = [text(b"storage"), name("torch", kind), text(key), text(location), integer(numel)]
    return b"(" + b"".join(parts) + b"tQ"


V2 = name("torch._utils", "_rebuild_tensor_v2")
V3 = name("torch._utils", "_rebuild_tensor_v3")
PARAMETER = name("torch._utils", "_rebuild_parameter")
NO_HOOKS = name("collections", "OrderedDict") + b")R"
UNTYPED = b"(" + text(b"storage") + name("torch.storage", "UntypedStorage") + text(b"0") + text(b"cpu")
UNTYPED += integer(24) + b"tQ"


def tensor(source=None, offset=0, sizes=(6,), strides=(1,), requires_grad=False, rest=b""):
    source = storage() if source is None else source
    shape = b"".join(b"(" + b"".join(map(integer, numbers)) + b"t" for numbers in (sizes, strides))
    flag = b"\x88" if requires_grad else b"\x89"
    return V2 + b"(" + source + integer(offset) + shape + flag + NO_HOOKS + rest + b"tR"


def programs():
    """Pickles without the first opcode ``PROTO`` and the last one ``STOP``."""
    yield "tensor", tensor()
    yield "tensor of ones and zeros", tensor(sizes=(1, 6, 1), strides=(0, 1, 77))
    yield "tensor with requires_grad", tensor(requires_grad=True)
    yield "tensor with an empty note", tensor(rest=b"}")
    yield "integers cannot require gradients", tensor(storage("IntStorage"), requires_grad=True)
    yield "parameter", PARAMETER + tensor() + b"\x88" + NO_HOOKS + b"\x87R"
    # The type comes as an argument, which PyTorch does for types that it added later.
    third = V3 + b"(" + UNTYPED + integer(1) + b"(" + integer(2) + b"t(" + integer(2) + b"t\x89" + NO_HOOKS
    yield "tensor of the third kind", third + name("torch", "float32") + b"tR"
    # Changes after a value was put somewhere are visible there, because it is the same object.
    yield "list changed later", b"](]q\x00]h\x00ah\x00K\x07ae"
    yield "dictionary changed later", b"](}q\x00\x85h\x00K\x01K\x02se"
    yield "same key twice", b"}(K\x01K\x02K\x03K\x04K\x01K\x05u"
    yield "equal keys", b"}(\x88K\x02K\x01K\x04G" + struct.pack(">d", 1.0) + b"K\x05u"
    metadata, other = text(b"_metadata"), text(b"other")
    yield "metadata", NO_HOOKS + b"}" + metadata + b"}sb"
    yield "metadata and another attribute", NO_HOOKS + b"}(" + other + b"N" + metadata + b"}K\x01K\x02sub"
    yield "another attribute", NO_HOOKS + b"}" + other + b"}sb"
    yield "metadata that is no dictionary", NO_HOOKS + b"}" + metadata + b"K\x01sb"
    yield "metadata twice in one state", NO_HOOKS + b"}(" + metadata + b"K\x01" + metadata + b"}ub"
    yield "metadata replaced", NO_HOOKS + b"}" + metadata + b"}sb}" + metadata + b"}K\x01Nssb"
    yield "metadata replaced by a number", NO_HOOKS + b"}" + metadata + b"}sb}" + metadata + b"K\x01sb"
    yield "metadata kept by another state", NO_HOOKS + b"}" + metadata + b"}sb}" + other + b"Nsb"
    # The state is copied when it is set, and the metadata inside is still the same object.
    later = b"](" + NO_HOOKS + b"}q\x00" + metadata + b"}q\x01sb"
    yield "state changed later", later + b"h\x00" + metadata + b"Nse"
    yield "metadata changed later", later + b"h\x01K\x01K\x02se"
    yield "metadata as an entry", NO_HOOKS + metadata + b"}s"
    yield "ordered dictionary by NEWOBJ", name("collections", "OrderedDict") + b")\x81"
    yield "short strings", b"]U\x03abcaU\x00a"
    yield "long integers", b"](\x8a\x00\x8a\x01\xff\x8a\x01\x7f\x8a\x09\x00\x00\x00\x00\x00\x00\x00\x80\xff" + b"e"
    yield "size", name("torch", "Size") + b"K\x02K\x03\x86\x85R"
    yield "devices", b"](" + name("torch", "device") + text(b"cuda:3") + b"\x85R" + name("torch", "device") + (
        text(b"cuda") + b"K\x02\x86Re"
    )
    yield "the last protocol opcode counts", b"\x80\x02K\x01"
    yield "bytes after the end", b"K\x01.garbage"

    # What must fail.
    yield "device that does not exist", name("torch", "device") + text(b"gpu") + b"\x85R"
    yield "storage larger than its record", tensor(storage(numel=7))
    yield "storage smaller than its record", tensor(storage(numel=5), sizes=(5,))
    yield "storage without a record", tensor(storage(key=b"1"))
    yield "storage of an unknown place", tensor(storage(location=b"moon"))
    yield "storage of an unknown place, similar name", tensor(storage(location=b"cpu:0"))
    yield "tensor larger than its storage", tensor(sizes=(7,))
    yield "tensor beyond its storage by the stride", tensor(sizes=(4,), strides=(2,))
    yield "tensor beyond its storage by the offset", tensor(offset=1)
    yield "size that overflows", tensor(sizes=(2**31 - 1,) * 4, strides=(1,) * 4)
    yield "stride that overflows", tensor(sizes=(2, 2), strides=(2**31 - 1, 2**31 - 1))
    yield "negative size", tensor(sizes=(-1,))
    yield "negative stride", tensor(sizes=(6,), strides=(-1,))
    yield "negative offset", tensor(offset=-1, sizes=(1,))
    yield "sizes without strides", tensor(sizes=(2, 3), strides=(1,))
    for module, attribute in (
        ("os", "system"),
        ("posix", "system"),
        ("builtins", "eval"),
        ("__builtin__", "exec"),
        ("subprocess", "Popen"),
        ("torch", "load"),
        ("torch.hub", "load"),
        ("collections", "defaultdict"),
        ("numpy.core.multiarray", "_reconstruct"),
    ):
        yield f"name {module}.{attribute}", name(module, attribute) + text(b"true") + b"\x85R"
    yield "call of a value", b"K\x01)R"
    yield "attributes of a dictionary", b"}}b"
    yield "item for a tuple", b")K\x01a"
    yield "entry for a list", b"]K\x01K\x02s"
    yield "list as a key", b"}]K\x01s"
    yield "storage by another name", b"(" + text(b"module") + b"tQ"
    yield "nothing on the stack", b""
    yield "unknown entry of the memo", b"h\x05"
    yield "mark that is missing", b"K\x01t"
    yield "below the mark", b"K\x01(\x85"
    yield "odd number of entries", b"}(K\x01u"
    yield "opcode of another protocol", b"\x95\x00\x00\x00\x00\x00\x00\x00\x00"
    yield "opcode INST", b"(ios\nsystem\n"
    yield "string longer than the file", b"X\xff\xff\xff\x7fabc"
    yield "invalid text", text(b"\xff\xfe")


def outcome(data):
    try:
        value = torch.load(io.BytesIO(data), weights_only=True)
    except Exception as error:
        return {"error": type(error).__name__}
    return {"value": serialize_pt.Description()(value)}


def cases():
    def case(name, data):
        return Case(name, "load", lambda: serialize_pt.as_tensor(data), args=outcome(data))

    for title, program in programs():
        records = {"data.pkl": b"\x80\x02" + program + b".", "data/0": DATA}
        yield case(title, serialize_pt.written(records))
    good = {"data.pkl": b"\x80\x02" + tensor() + b".", "data/0": DATA}
    yield case("no pickle", serialize_pt.written({"data/0": DATA}))
    yield case("pickle that ends early", serialize_pt.written({**good, "data.pkl": good["data.pkl"][:-9]}))
    for version in (b"0\n", b"1\n", b"10\n", b"11\n", b"x\n", b""):
        yield case(f"version {version}", serialize_pt.written({**good, "version": version}))
    yield case("unknown byte order", serialize_pt.written({**good, "byteorder": b"middle"}))
    yield case("TorchScript", serialize_pt.written({**good, "constants.pkl": b"\x80\x02)."}))

    names = sorted(torch._weights_only_unpickler._get_allowed_globals())
    yield Case("names", "names", lambda: [], args={"names": names})
