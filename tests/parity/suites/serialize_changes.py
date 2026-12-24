# SPDX-License-Identifier: BSD-3-Clause
"""A small file with single bytes changed, and what ``torch.load(weights_only=True)`` makes of each.

The output is the file without a change. ``args["changes"]`` has for each change its place, the new byte,
and either the name of the exception, the loaded value with its storages, or nothing if the value is
that of the file without a change.
"""

import io
import random
import warnings
from collections import OrderedDict

import torch
from parity import Case
from suites import serialize_pt


def value():
    x = torch.arange(6.0).reshape(2, 3)
    model = OrderedDict(weight=torch.nn.Parameter(x), view=x.t(), count=torch.tensor(7))
    model._metadata = OrderedDict({"": {"version": 2}})
    return {"model": model, 0: [1.5, (True, None)], "size": x.shape, "type": torch.int32}


def outcome(data):
    try:
        loaded = torch.load(io.BytesIO(data), weights_only=True)
    except Exception as error:
        return {"error": type(error).__name__}
    describe = serialize_pt.Description()
    try:
        result = {"value": describe(loaded)}
    except TypeError:
        return {"other": type(loaded).__name__}  # Contains something that torch2rust does not have.
    return result | {"storages": [storage.numpy().tobytes().hex() for storage in describe.storages]}


def cases():
    warnings.simplefilter("ignore")
    file = serialize_pt.saved(value())
    source, unchanged, changes = random.Random(0), outcome(file), []
    end = file.index(b"PK\x07\x08")
    for i in range(8000):
        # Half of them in the pickle, where most of the meaning is.
        place = source.randrange(64, end) if i % 2 else source.randrange(len(file))
        byte = source.choice((source.randrange(256), file[place] ^ (1 << source.randrange(8))))
        result = outcome(file[:place] + bytes([byte]) + file[place + 1 :])
        changes.append([place, byte, None if result == unchanged else result])
    yield Case("changes", "changes", lambda: [serialize_pt.as_tensor(file)], args={"changes": changes})
