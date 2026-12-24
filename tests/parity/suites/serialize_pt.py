# SPDX-License-Identifier: BSD-3-Clause
"""Files that PyTorch writes with ``torch.save``, and what ``torch.load`` makes of them.

The first output of a case is the file. ``args["value"]`` describes the loaded value, and the other
outputs are the bytes of its storages. ``args["identical"]`` tells the Rust test to write the value
again and to expect the same file.

As a program (``serialize_pt.py <folder>``), it describes the files in a folder that torch2rust wrote,
one line of JSON for each in the order of their names.
"""

import io
import json
import struct
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch
from parity import Case
from torch.utils.serialization import config


class Description:
    """A value as JSON. Two values with the same description cannot be told apart by a program that
    torch2rust supports.

    ``_metadata`` is the attribute in which ``Module.state_dict`` keeps the versions of the modules."""

    def __init__(self):
        self.storages, self.numbers, self.tensors = [], {}, {}

    def tensor(self, value):
        storage = value.untyped_storage()
        number = None  # PyTorch does not share storages without bytes after loading.
        if storage.nbytes():
            number = self.numbers.setdefault(storage._cdata, len(self.numbers))
            if number == len(self.storages):
                self.storages.append(torch.empty(0, dtype=torch.uint8).set_(storage.cpu()))
        return {
            "tensor": self.tensors.setdefault(id(value), len(self.tensors)),
            "dtype": str(value.dtype).removeprefix("torch."),
            "sizes": list(value.shape),
            "strides": list(value.stride()),
            "offset": value.storage_offset(),
            "storage": number,
            "requires_grad": value.requires_grad,
            "is_parameter": isinstance(value, torch.nn.Parameter),
            "device": value.device.type,
        }

    def __call__(self, value):
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, int):
            return {"int": str(value)}
        if isinstance(value, float):
            return {"float": struct.pack(">d", value).hex()}
        if isinstance(value, torch.Tensor):
            return self.tensor(value)
        if isinstance(value, dict):
            entries = [[self(key), self(item)] for key, item in value.items()]
            result = {"dict": entries, "is_ordered": isinstance(value, OrderedDict)}
            metadata = getattr(value, "_metadata", None)
            if isinstance(metadata, dict):
                result["metadata"] = self(metadata)
            return result
        if isinstance(value, torch.Size):
            return {"size": list(value)}
        if isinstance(value, (list, tuple)):
            name = "list" if isinstance(value, list) else "tuple"
            return {name: [self(item) for item in value]}
        if isinstance(value, torch.dtype):
            return {"dtype": str(value).removeprefix("torch.")}
        if isinstance(value, torch.device):
            return {"device": str(value)}
        raise TypeError(type(value))


def as_tensor(data):
    return torch.tensor(list(data), dtype=torch.uint8)


def saved(value, **options):
    buffer = io.BytesIO()
    torch.save(value, buffer, **options)
    return buffer.getvalue()


def file_case(name, data, identical=False, **args):
    value = torch.load(io.BytesIO(data), weights_only=True, map_location=args.get("map_location"))
    describe = Description()
    args |= {"value": describe(value), "identical": identical}
    return Case(name, "load", lambda: [as_tensor(data), *describe.storages], args=args)


def views():
    x = torch.arange(24.0).reshape(4, 6)
    channels_last = torch.arange(48.0).reshape(1, 2, 4, 6).to(memory_format=torch.channels_last)
    return {
        "transposed": x.t(),
        "whole": x,
        "row": x[1],
        "every second column": x[:, 1::2],
        "last": x[3, 5],
        "one row four times": x[2:3].expand(4, 6),
        "overlapping": torch.arange(6).as_strided((3, 2), (1, 2), 1),
        "part of a larger storage": torch.arange(100, dtype=torch.uint8)[40:43],
        "channels last": channels_last,
        "nothing of something": x[4:],
    }


def dtypes():
    numbers = [0.0, 1.0, -2.5, 1e-6, 65504.0, float("inf"), float("nan")]
    floating = {
        str(t): torch.tensor(numbers, dtype=t)
        for t in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    }
    integral = {
        str(t): torch.tensor([0, 1, 100, 255, 7], dtype=t)
        for t in (torch.uint8, torch.int32, torch.int64)
    }
    return floating | integral | {"bool": torch.tensor([True, False, True])}


def plain_values():
    integers = [0, 1, 255, 256, 65535, 65536, 2**31 - 1, 2**31, 2**32, 2**40, 2**63 - 1]
    integers += [-1, -127, -128, -129, -(2**31), -(2**31) - 1, -(2**39), -(2**63)]
    return {
        "integers": integers,
        "floats": [0.1, -0.0, 1e-320, 1.5e300, float("inf"), float("-inf"), float("nan")],
        "strings": ["", "name", "Größe 크기 \U0001d54f", "a\nb\0c", "x" * 300],
        "none": None,
        "booleans": (True, False),
        "tuples": [(), (1,), (1, 2), (1, 2, 3), (1, 2, 3, 4), ((), ((),))],
        "lists": [[], [1], [[]], [[1, 2], [3]]],
        "dictionaries": [{}, {"a": 1}, {"a": {"b": {"c": {}}}}],
        "keys": {0: "zero", -5: "negative", "0": "text", 2.5: "fraction", False + 7: 7},
        "boolean key": {True: 1, "true": 2},
        "dtype": [torch.float32, torch.bfloat16, torch.int8, torch.complex64, torch.float32],
        "device": [torch.device("cpu"), torch.device("cuda", 1), torch.device("mps")],
    }


def training():
    """A model and the state of two optimizers after two steps, as a program saves them."""
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.ReLU(), torch.nn.Linear(4, 2)
    )
    parameters = list(model.parameters())
    adam = torch.optim.AdamW([{"params": parameters[:2]}, {"params": parameters[2:], "lr": 0.1}])
    sgd = torch.optim.SGD(parameters, lr=0.1, momentum=0.9, nesterov=True)
    x = torch.linspace(-1, 1, 15).reshape(5, 3)
    for _ in range(2):
        for optimizer in (adam, sgd):
            optimizer.zero_grad()
            model(x).square().sum().backward()
            optimizer.step()
    return model, adam, sgd


def shared():
    weight = torch.arange(6.0).reshape(2, 3)
    settings = [1, (2, 3), {"a": 4}]
    return {
        "encoder.weight": weight,
        "the same tensor": weight,
        "another view": weight.view(3, 2),
        "decoder.weight": weight[1:],
        "settings": settings,
        "the same list": settings,
        "in a list": [weight, settings, settings],
    }


def written(records):
    """A file with the given records, for what ``torch.save`` does not write on this machine."""
    buffer = io.BytesIO()
    writer = torch._C.PyTorchFileWriter(buffer)
    for name, data in records.items():
        writer.write_record(name, data, len(data))
    writer.write_end_of_file()
    return buffer.getvalue()


def records_of(data):
    reader = torch._C.PyTorchFileReader(io.BytesIO(data))
    skipped = ("version", ".data/serialization_id")
    return {name: reader.get_record(name) for name in reader.get_all_records() if name not in skipped}


def cases():
    yield file_case("dtypes", saved(dtypes()), identical=True)
    yield file_case("views", saved(views()), identical=True)
    yield file_case("one tensor", saved(torch.arange(5)), identical=True)
    shapes = [torch.zeros(shape) for shape in ((), (0,), (0, 3), (3, 0, 2), (1, 1), (2, 1, 3, 1, 2))]
    yield file_case("shapes", saved(shapes), identical=True)

    for name, value in plain_values().items():
        yield file_case(name, saved(value), identical=True)
    for count in (999, 1000, 1001, 2001):
        numbers = {i: float(i) for i in range(count)}
        yield file_case(f"{count} items", saved([list(numbers), numbers]), identical=True)
    many = {i: torch.full((2,), float(i)) for i in range(300)}
    yield file_case("300 tensors", saved(many), identical=True)

    leaf = torch.ones(2, requires_grad=True)
    yield file_case("requires_grad", saved([leaf, leaf.detach(), torch.zeros(1)]), identical=True)
    parameters = [torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2), False)]
    yield file_case("parameters", saved(parameters), identical=True)
    yield file_case("results of an operation", saved({"y": leaf * 2}), identical=True)
    yield file_case("shared", saved(shared()))
    yield file_case("ordered", saved(OrderedDict(b=1, a=OrderedDict(), c=torch.ones(1))), identical=True)
    yield file_case("size", saved(torch.ones(2, 3).shape), identical=True)

    model, adam, sgd = training()
    yield file_case("module", saved(model.state_dict()), identical=True)
    # Python writes a string again when it is another object with the same text. Here that happens with
    # the names of the modules and the numbers of the storages, and with the names of the devices.
    twice = [torch.nn.Linear(1, 1).state_dict(), torch.nn.Sequential(model, model[0]).state_dict()]
    yield file_case("two modules", saved(twice), identical=True)
    devices = [torch.device("cpu"), torch.zeros(1), torch.device("cpu"), torch.zeros(1)]
    yield file_case("equal names", saved([*devices, "".join(["c", "pu"])]), identical=True)
    # Python has one object for this text in the program and in PyTorch, which a loaded value cannot
    # know. torch2rust writes the text a second time.
    yield file_case("a name that PyTorch uses itself", saved([torch.zeros(1), "cpu"]))
    yield file_case("module without parameters", saved(torch.nn.ReLU().state_dict()), identical=True)
    for count in (1, 1000, 1001, 2001):
        ordered = OrderedDict((i, None) for i in range(count))
        ordered._metadata = OrderedDict((i, {"version": 1}) for i in range(count))
        yield file_case(f"{count} items with metadata", saved(ordered), identical=True)
    yield file_case("parameters of a module", saved(dict(model.named_parameters())), identical=True)
    yield file_case("AdamW", saved(adam.state_dict()))
    yield file_case("SGD", saved(sgd.state_dict()))
    checkpoint = {"model": model.state_dict(), "optimizer": adam.state_dict(), "epoch": 2}
    yield file_case("checkpoint", saved(checkpoint))

    # The name of the file becomes that of the folder in the archive.
    with tempfile.TemporaryDirectory() as folder:
        for name in ("model.v2.pt", "model", "Größe.pt"):
            path = Path(folder) / name
            torch.save({"x": torch.ones(3)}, path)
            yield file_case(f"path {name}", path.read_bytes(), identical=True, path=name)

    x = {"x": torch.arange(3.0), "n": torch.arange(4), "b": torch.tensor([True]), "e": torch.empty(0)}
    config.save.compute_crc32 = False
    yield file_case("without checksums", saved(x))
    config.save.compute_crc32 = True
    config.save.storage_alignment = 4096
    yield file_case("another alignment", saved(x))
    config.save.storage_alignment = 64
    yield file_case("without byte order", saved(x, _disable_byteorder_record=True))

    records = records_of(saved(x))
    swapped = dict(records, byteorder=b"big")
    for name, tensor in zip(("data/0", "data/1", "data/2"), x.values()):
        swapped[name] = tensor.numpy().byteswap().tobytes()
    yield file_case("the other byte order", written(swapped))
    yield file_case("version of TorchScript", written({**records, ".data/version": b"10\n"}))
    yield file_case("unknown record", written({**records, "extra/note.txt": b"hello"}))

    for location in ("cuda:0", "cuda", "cuda:7", "mps", "mps:0", "xpu:0"):
        text = struct.pack("<I", len(location)) + location.encode()
        moved = records["data.pkl"].replace(b"X\x03\x00\x00\x00cpu", b"X" + text)
        data = written({**records, "data.pkl": moved})
        yield file_case(f"from {location}", data, map_location="cpu")
        yield file_case(f"from {location} by name", data, map_location={location: "cpu"})


def main():
    from safetensors.torch import load_file

    for path in sorted(Path(sys.argv[1]).iterdir()):
        is_pt = path.suffix != ".safetensors"
        value = torch.load(path, weights_only=True) if is_pt else load_file(path)
        describe = Description()
        value = describe(value)
        storages = [storage.numpy().tobytes().hex() for storage in describe.storages]
        print(json.dumps({"name": path.name, "value": value, "storages": storages}))


if __name__ == "__main__":
    main()
