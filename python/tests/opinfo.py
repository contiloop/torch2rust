# SPDX-License-Identifier: BSD-3-Clause
"""List PyTorch's OpInfo data types or compare its examples through both Python packages."""

import argparse
from operator import attrgetter

import torch
from torch.utils._pytree import tree_leaves, tree_map

DEVICES = ("cpu", "mps", "cuda")


def select(names):
    # Import after parsing our options. PyTorch's own test runner handles --help at import.
    from torch.testing._internal.common_methods_invocations import op_db

    unknown = set(names) - {name for op in op_db for name in (op.name, op.full_name)}
    if unknown:
        raise ValueError(f"unknown OpInfo names: {', '.join(sorted(unknown))}")
    return [op for op in op_db if not names or op.name in names or op.full_name in names]


def arguments(args, kwargs):
    """Copy each storage once, including holes, so out= and overlapping views stay related."""
    import torch2rust as ours

    storages, tensors = {}, {}

    def convert(x):
        if isinstance(x, torch.device):
            return ours.device(str(x))
        if isinstance(x, (torch.dtype, torch.layout, torch.memory_format)):
            return getattr(ours, str(x).removeprefix("torch."))
        if not isinstance(x, torch.Tensor):
            return x
        if x not in tensors:
            storage = x.untyped_storage()
            if storage not in storages:
                raw = torch.empty(0, dtype=torch.uint8, device=x.device).set_(storage)
                # An empty NumPy array can have a zero byte stride. view(dtype) needs unit stride.
                data = ours.from_numpy(raw.cpu().numpy()).clone() if raw.numel() else ours.empty(0, dtype=ours.uint8)
                storages[storage] = data.to(str(x.device))
            base = storages[storage].view(convert(x.dtype))
            view = base.as_strided(tuple(x.shape), x.stride(), x.storage_offset())
            if x.is_conj():
                view = view.conj()
            if x.is_neg():
                view = ours._neg_view(view)
            tensors[x] = view.detach().requires_grad_(x.requires_grad)
        return tensors[x]

    return tree_map(convert, (args, kwargs))


def check_values(expected, actual):
    from compare import TOLERANCES, check, to_torch

    check(expected, actual, values=False)
    for ref, result in zip(tree_leaves(expected), tree_leaves(actual), strict=True):
        if not isinstance(ref, torch.Tensor):
            continue
        dtype = ref.real.dtype if ref.is_complex() else ref.dtype
        rtol, atol = TOLERANCES.get(str(dtype), (0, 0))
        if ref.device.type != "cpu" and dtype == torch.float32:
            rtol, atol = 1e-4, 1e-4
        result = result.detach().cpu().resolve_conj().resolve_neg()
        if ref.dtype == torch.complex32:  # NumPy has no complex half.
            result = torch.tensor(result.tolist(), dtype=ref.dtype).reshape(ref.shape)
        else:
            result = to_torch(result)
        torch.testing.assert_close(result, ref.detach().cpu(), equal_nan=True, rtol=rtol, atol=atol)


def compare_samples(op, device, dtype):
    """A positive example must produce values. Negative examples have to raise in both packages."""
    import torch2rust
    from compare import kind, outcome

    lookup = attrgetter(op.name)
    if lookup(torch) is not op.op:
        raise ValueError(f"{op.full_name} uses a custom PyTorch test wrapper")
    function = lookup(torch2rust)
    supported = op.supported_dtypes(device)
    types = sorted(supported, key=str) if dtype == "all" else [getattr(torch, dtype)]
    if not types or not set(types) <= supported:
        raise ValueError(f"{op.full_name} has no {dtype} samples for {device}")

    def compare(sample, error_type=None):
        args = (sample.input, *sample.args)
        copied, options = arguments(args, sample.kwargs)
        if error_type is None:
            expected = op.op(*args, **sample.kwargs)
            actual = function(*copied, **options)
            check_values(expected, actual)
        else:
            _, wrong = outcome(lambda _: op.op(*args, **sample.kwargs), torch)
            _, error = outcome(lambda _: function(*copied, **options), torch2rust)
            assert isinstance(wrong, error_type) and kind(wrong) == kind(error), (wrong, error)

    values = errors = 0
    for dt in types:
        count = 0
        for sample in op.sample_inputs(device, dt):
            try:
                compare(sample)
            except Exception as exc:
                exc.add_note(f"{op.full_name} {dt} sample {count}: {sample.summary()}")
                raise
            count += 1
        if not count:
            raise ValueError(f"{op.full_name} generated no samples for {dt} on {device}")
        values += count
    if op.error_inputs_func is not None:
        for item in op.error_inputs(device):
            try:
                compare(item.sample_input, item.error_type)
            except Exception as exc:
                exc.add_note(f"{op.full_name} error {errors}: {item.sample_input.summary()}")
                raise
            errors += 1
    return values, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="operator names or individual variants")
    parser.add_argument("--list", action="store_true", help="print declared types without running examples")
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--dtype", default="float32", help="one dtype, or all declared types")
    args = parser.parse_args()
    if not args.list and not args.names:
        parser.error("choose at least one operator or use --list")
    if args.list:
        print("operator", *DEVICES, sep="\t")
    for op in select(args.names):
        if args.list:
            columns = [",".join(sorted(str(t).removeprefix("torch.") for t in op.supported_dtypes(d)))
                       for d in DEVICES]
            print(op.full_name, *columns, sep="\t")
        else:
            values, errors = compare_samples(op, args.device, args.dtype)
            print(f"{op.full_name} on {args.device}: {values} results and {errors} errors matched")


if __name__ == "__main__":
    main()
