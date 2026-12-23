# SPDX-License-Identifier: BSD-3-Clause
"""Numbers, names and set operations of dispatch keys, and the key sets that tensors get."""

import random

import torch
from parity import Case
from torch._C import DispatchKey, DispatchKeySet

COUNT = 1 + max(int(key) for key in DispatchKey.__members__.values())
KEYS = [DispatchKey(number) for number in range(COUNT)]
ALIASES = [key for key in KEYS if torch._C._dispatch_is_alias_key(key)]
ABSENT = -1


def bits(keyset):
    """A key set as int64, because its 64 bits must arrive unchanged."""
    raw = keyset.raw_repr()
    return raw - 2**64 if raw >= 2**63 else raw


def random_sets(count):
    source = random.Random(0)
    sets = [DispatchKeySet.from_raw_repr(0), torch._C._dispatch_keyset_full()]
    width = torch._C._dispatch_keyset_full().raw_repr().bit_length()
    while len(sets) < count:
        # Sparse sets too: a dense random set nearly always has the same highest key.
        value = source.getrandbits(width)
        for _ in range(source.randrange(4)):
            value &= source.getrandbits(width)
        sets.append(DispatchKeySet.from_raw_repr(value >> source.randrange(width)))
    return sets


def parse(name):
    key = torch._C._parse_dispatch_key(name)
    return ABSENT if key is None else int(key)


def cases():
    members = {name: int(key) for name, key in DispatchKey.__members__.items()}
    yield Case("members", "members", lambda: torch.tensor(len(members)), args={"members": members})

    names = [torch._C._dispatch_key_name(key) for key in KEYS]
    yield Case(
        "names",
        "names",
        lambda: torch.tensor([parse(name) for name in names]),
        args={"names": names},
    )
    yield Case(
        "keyset_of_key", "keyset_of_key", lambda: torch.tensor([bits(DispatchKeySet(key)) for key in KEYS])
    )
    yield Case(
        "is_alias",
        "is_alias",
        lambda: torch.tensor([torch._C._dispatch_is_alias_key(key) for key in KEYS]),
    )
    yield Case(
        "included_in_alias",
        "included_in_alias",
        lambda: torch.tensor(
            [[torch._C._dispatch_is_included_in_alias(k, alias) for k in KEYS] for alias in ALIASES]
        ),
        args={"aliases": [int(alias) for alias in ALIASES]},
    )
    yield Case(
        "backend_keyset_from_autograd",
        "backend_keyset_from_autograd",
        lambda: torch.tensor([bits(torch._C._dispatch_get_backend_keyset_from_autograd(k)) for k in KEYS]),
    )
    yield Case(
        "constants",
        "constants",
        lambda: torch.tensor(
            [
                bits(torch._C._dispatch_keyset_full()),
                bits(torch._C._dispatch_keyset_full_after(DispatchKey.AutogradOther)),
                bits(torch._C._dispatch_keyset_full_after(DispatchKey.ADInplaceOrView)),
                bits(torch._C._dispatch_autogradother_backends),
                bits(torch._C._dispatch_tls_local_include_set()),
                bits(torch._C._dispatch_tls_local_exclude_set()),
                torch._C._dispatch_num_backends(),
            ]
        ),
    )

    sets = random_sets(400)
    lhs, rhs = sets[:200], sets[200:]
    keys = [KEYS[i % COUNT] for i in range(len(lhs))]
    # `has` asserts a defined key in the original.
    keys = [DispatchKey.CPU if key == DispatchKey.Undefined else key for key in keys]
    inputs = {
        "lhs": torch.tensor([bits(s) for s in lhs]),
        "rhs": torch.tensor([bits(s) for s in rhs]),
        "keys": torch.tensor([int(k) for k in keys]),
    }

    def operations(*_):
        rows = [
            [
                bits(a | b), bits(a & b), bits(a - b), bits(a.add(k)), bits(a.remove(k)),
                int(a.has(k)), int(a.highestPriorityTypeId()),
            ]
            for a, b, k in zip(lhs, rhs, keys)
        ]  # fmt: skip
        return torch.tensor(rows)

    strings = [torch._C._dispatch_keyset_to_string(s) for s in lhs]
    yield Case("set_operations", "set_operations", operations, inputs, args={"strings": strings})

    for device in ["cpu", "cuda", "mps", "meta", "xla", "hpu", "xpu", "ve", "lazy", "mtia", "maia",
                   "ipu", "hip", "fpga", "vulkan", "privateuseone"]:  # fmt: skip
        key = torch._C._dispatch_key_for_device(device)
        yield Case(
            f"key_for_device {device}",
            "key_for_device",
            lambda key=key: torch.tensor(parse(key)),
            args={"device": device},
        )

    def tensor_keys(make, inference):
        def run():
            with torch.inference_mode(inference):
                return torch.tensor([bits(torch._C._dispatch_keys(make()))])

        return run

    makers = {
        "cpu": lambda: torch.empty(1),
        "meta": lambda: torch.empty(1, device="meta"),
        "sparse": lambda: torch.empty(1, 1, layout=torch.sparse_coo),
    }
    if torch.backends.mps.is_available():
        makers["mps"] = lambda: torch.empty(1, device="mps")
    for name, make in makers.items():
        for inference in (False, True):
            yield Case(
                f"tensor {name} inference={inference}",
                "tensor_keys",
                tensor_keys(make, inference),
                args={"kind": name, "inference": inference},
            )
