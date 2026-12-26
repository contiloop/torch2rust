# SPDX-License-Identifier: BSD-3-Clause
"""The operators ``_fused_sgd_``, ``_fused_adam_`` and ``_fused_adamw_``, called directly.

The inputs of a case are its lists of tensors, named ``params.0`` and so on, and ``lr``, ``grad_scale`` and
``found_inf`` if they are tensors. ``args["options"]`` has the numbers. The outputs are all tensors of the
lists afterwards, in the order of ``args["lists"]``.
"""

import itertools

import torch
from parity import Case

SIZES = [(3, 4), (17,), (), (0, 2)]


def case(op, lists, options, dtype="float32", fails=False, **tensors):
    generator = torch.Generator().manual_seed(2)
    inputs = {}
    for name, count in lists.items():
        for i in range(count):
            if name == "state_steps":
                inputs[f"{name}.{i}"] = torch.tensor(float(3 * i + 1))
                continue
            value = torch.randn(SIZES[i], dtype=getattr(torch, dtype), generator=generator)
            inputs[f"{name}.{i}"] = value.abs() if "sqs" in name else value
    inputs |= {name: torch.tensor(value) for name, value in tensors.items()}

    def run(*values):
        given = dict(zip(inputs, values))
        arguments = [[given[f"{name}.{i}"] for i in range(count)] for name, count in lists.items()]
        extra = {name: given[name] for name in tensors}
        if op == "_fused_sgd_" and dtype in ("float16", "bfloat16"):
            # For p=g=1, lr=1/2, an exact step gives 1/2. On NEON a row of
            # eight ones stays unchanged: FusedSGDKernel.cpp omits the store
            # in the vector loop. Its float loads at lines 60-61 also read
            # past a reduced momentum buffer. Use the double kernel and
            # round once, including for the gradients after unscaling.
            wide = [[x.double() for x in group] for group in arguments]
            torch._fused_sgd_(*wide, **options, **extra)
            return [x.to(getattr(torch, dtype)) for group in wide for x in group]
        getattr(torch, op)(*arguments, **options, **extra)
        return [tensor for tensors in arguments for tensor in tensors]

    args = {"lists": list(lists.items()), "options": options, "tensors": list(tensors)}
    return Case(f"{op} {args} {tensors} {dtype}", op, run, inputs, args=args, fails=fails)


def cases():
    scales = [{}, {"grad_scale": 4.0}, {"grad_scale": 4.0, "found_inf": 0.0}, {"grad_scale": 4.0, "found_inf": 1.0}]
    everything = len(SIZES)
    for dtype, scale, is_tensor in itertools.product(["float32", "float64", "float16", "bfloat16"], scales, [False, True]):
        lr = {"lr": 0.1}
        numbers, tensors = ({}, scale | lr) if is_tensor else (lr, scale)
        for momentum, first in [(0.0, False), (0.9, True), (0.9, False)]:
            lists = {"params": everything, "grads": everything, "momentum_buffer_list": everything if momentum else 0}
            options = {"weight_decay": 0.1, "momentum": momentum, "dampening": 0.2, "nesterov": False}
            options |= {"maximize": True, "is_first_step": first} | numbers
            yield case("_fused_sgd_", lists, options, dtype, **tensors)
        for op, amsgrad in itertools.product(["_fused_adam_", "_fused_adamw_"], [False, True]):
            lists = {name: everything for name in ["params", "grads", "exp_avgs", "exp_avg_sqs"]}
            lists |= {"max_exp_avg_sqs": everything if amsgrad else 0, "state_steps": everything}
            options = {"beta1": 0.9, "beta2": 0.99, "weight_decay": 0.1, "eps": 1e-6, "amsgrad": amsgrad, "maximize": False}
            yield case(op, lists, options | numbers, dtype, **tensors)

    options = {"weight_decay": 0.0, "momentum": 0.9, "lr": 0.1, "dampening": 0.0, "nesterov": False, "maximize": False}
    options |= {"is_first_step": False}
    for lists in [(2, 1, 2), (2, 2, 1), (2, 2, 0)]:
        names = ["params", "grads", "momentum_buffer_list"]
        yield case("_fused_sgd_", dict(zip(names, lists)), options, fails=True)
    options = {"lr": 0.1, "beta1": 0.9, "beta2": 0.99, "weight_decay": 0.1, "eps": 1e-6, "amsgrad": False, "maximize": False}
    for lists in [(2, 1, 2, 2, 0, 2), (2, 2, 1, 2, 0, 2), (2, 2, 2, 1, 0, 2), (2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 0, 1)]:
        names = ["params", "grads", "exp_avgs", "exp_avg_sqs", "max_exp_avg_sqs", "state_steps"]
        yield case("_fused_adam_", dict(zip(names, lists)), options, fails=True)
