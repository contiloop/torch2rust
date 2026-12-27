# SPDX-License-Identifier: BSD-3-Clause
"""The functions of ``torch.nn.init`` after ``manual_seed``, and ``clip_grad_norm_``.

A case ``init`` calls ``args["name"]`` with ``args["options"]`` on a tensor of the size and type. A case
``clip`` has gradients as its inputs, of which each belongs to a parameter; ``args["without"]`` parameters
more have none. Its outputs are the norm and the gradients afterwards.
"""

import itertools
import math

import torch
from parity import Case
from torch import nn

INF = math.inf
SIZES = [(3, 4), (20, 30), (2, 3, 4, 5), (0, 3), (3, 0), (4,), ()]
MODES = ["fan_in", "fan_out"]
NONLINEARITIES = ["linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
                  "sigmoid", "tanh", "relu", "leaky_relu", "selu"]  # fmt: skip


def init(name, size, options, dtype="float32", own=False):
    args = {"name": name, "size": size, "options": options, "dtype": dtype, "own_generator": own}

    def run():
        torch.manual_seed(7)
        more = {"generator": torch.Generator().manual_seed(9)} if own else {}
        parameter = nn.Parameter(torch.full(size, 2.0, dtype=getattr(torch, dtype)))
        result = getattr(nn.init, name)(parameter, **options, **more)
        assert result is parameter and parameter.grad_fn is None
        return parameter.detach()

    try:
        run()
        fails = False
    except (ValueError, RuntimeError, ZeroDivisionError) as error:
        if isinstance(error, ZeroDivisionError):
            return  # Python fails to divide, and says nothing about the tensor.
        fails = True
    yield Case(f"{name} {size} {options} {dtype} {own}", "init", run, args=args, fails=fails)


def inits():
    for size, dtype in itertools.product(SIZES, ["float32", "float64"]):
        for name in ["uniform_", "normal_", "ones_", "zeros_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_",
                     "kaiming_normal_"]:  # fmt: skip
            yield from init(name, size, {}, dtype)
        yield from init("constant_", size, {"val": 0.3}, dtype)
        yield from init("eye_", size, {}, dtype)
        yield from init("sparse_", size, {"sparsity": 0.4}, dtype)
        yield from init("trunc_normal_", size, {}, dtype)
    for size in [(6, 3, 4), (4, 5, 3, 3), (2, 1, 2, 4, 3), (3, 2, 1), (2, 2)]:
        yield from init("dirac_", size, {"groups": 2})
    for dtype in ["float32", "float64"]:
        yield from init("sparse_", (7, 5), {"sparsity": 0.3, "std": 0.2}, dtype, own=True)
        for a, b in [(-0.6, 0.7), (1.0, 1.5)]:
            yield from init("trunc_normal_", (7, 5), {"mean": 0.1, "std": 0.8, "a": a, "b": b}, dtype, own=True)
    size = (6, 5)
    yield from init("uniform_", size, {"a": -2.0, "b": 0.5})
    yield from init("uniform_", size, {"a": 2.0, "b": 0.5})
    yield from init("normal_", size, {"mean": 3.0, "std": 0.1})
    yield from init("normal_", size, {"std": -1.0})
    for name in ["uniform_", "normal_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_"]:
        yield from init(name, size, {}, own=True)
    for name in ["xavier_uniform_", "xavier_normal_"]:
        yield from init(name, size, {"gain": 1.7})
    for name in ["kaiming_uniform_", "kaiming_normal_"]:
        for mode, nonlinearity in itertools.product(MODES, NONLINEARITIES):
            yield from init(name, size, {"mode": mode, "nonlinearity": nonlinearity, "a": 0.3})
    gains = [[name, param, nn.init.calculate_gain(name, param)] for name in NONLINEARITIES for param in [None, 0.2]]
    yield Case("gains", "gains", lambda: torch.zeros(1), args={"gains": gains})


def clip(name, grads, max_norm, norm_type=2.0, strict=False, without=0):
    # JSON has no infinity.
    args = {"max_norm": max_norm, "norm_type": str(float(norm_type)), "error_if_nonfinite": strict, "without": without}

    def run(*grads):
        if norm_type == 0.5 and grads[0].dtype == torch.float32:
            # PyTorch adds the 2000 roots one after the other in float32, which makes an error of 1.7e-6 (it
            # returns 2827845.5 for 2827850.44). The right result in float32 is that of its float64.
            return [result.float() for result in run(*(grad.double() for grad in grads))]
        parameters = [nn.Parameter(torch.zeros_like(grad)) for grad in grads]
        for parameter, grad in zip(parameters, grads):
            parameter.grad = grad.clone()
        parameters += [nn.Parameter(torch.zeros(2)) for _ in range(without)]
        norm = nn.utils.clip_grad_norm_(parameters, max_norm, norm_type, strict)
        return [norm, *(parameter.grad for parameter in parameters if parameter.grad is not None)]

    try:
        run(*grads)
        fails = False
    except RuntimeError:
        fails = True
    inputs = {f"{i}": grad for i, grad in enumerate(grads)}
    return Case(f"clip {name} {args}", "clip", run, inputs, args=args, fails=fails)


def clip_steps():
    """Compare the split API and value clipping independently of clip_grad_norm_."""
    def run(*grads):
        params = [nn.Parameter(torch.zeros_like(g)) for g in grads]
        for p, g in zip(params, grads):
            p.grad = g.clone()
        params.append(nn.Parameter(torch.zeros(2)))
        norm = nn.utils.get_total_norm([p.grad for p in params if p.grad is not None], 3.0)
        nn.utils.clip_grads_with_norm_(params, 2.5, norm)
        scaled = [p.grad.clone() for p in params if p.grad is not None]
        nn.utils.clip_grad_value_(params, 0.75)
        return [norm, *scaled, *(p.grad for p in params if p.grad is not None)]

    generator = torch.Generator().manual_seed(23)
    for dtype in (torch.float32, torch.float64):
        inputs = {"0": torch.randn((2, 3), generator=generator), "1": torch.randn(4, dtype=dtype, generator=generator)}
        args = dict(without=1, norm_type="3.0", max_norm=2.5, clip_value=0.75)
        yield Case(f"split clip {dtype}", "clip", run, inputs, args=args)


def clips():
    yield from clip_steps()
    generator = torch.Generator().manual_seed(3)
    grads = [torch.randn(size, generator=generator) for size in [(4, 3), (3,), (), (2, 0), (50, 40)]]
    for norm_type, max_norm in itertools.product([2.0, 1.0, 3.0, 0.5, 0.0, -1.0, INF, -INF], [0.5, 1e4, 0.0]):
        # Of nothing, there is no largest or smallest element.
        some = [grad for grad in grads if grad.numel() or norm_type not in (INF, -INF, -1.0)]
        yield clip("some", some, max_norm, norm_type, without=1)
        yield clip("double", [grad.double() for grad in some], max_norm, norm_type)
    yield clip("empty", grads, 1.0, INF)
    yield clip("both types", [grads[0], grads[1].double()], 0.5)
    yield clip("none", [], 1.0, without=2)
    for value, norm_type, strict in itertools.product([INF, math.nan], [2.0, INF], [True, False]):
        spoiled = grads[0].clone()
        spoiled[1, 1] = value
        yield clip(f"{value}", [spoiled, grads[1]], 1.0, norm_type, strict)


def cases():
    yield from inits()
    yield from clips()
    yield from orthogonal()


def orthogonal():
    for shape in [(5, 3), (3, 5), (2, 3, 4), (0, 3), (4,)]:
        for dtype in ("float32", "float64"):
            for case in init("orthogonal_", shape, {"gain": 1.5}, dtype, own=True):
                case.op = "orthogonal"
                yield case
