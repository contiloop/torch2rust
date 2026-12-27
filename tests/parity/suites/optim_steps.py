# SPDX-License-Identifier: BSD-3-Clause
"""Steps of the optimizers of ``torch.optim`` with their options, and the errors of the constructors.

The cases ``steps`` train the same parameters with the same gradients, which the case ``data`` has as its
outputs: the first values of the parameters of ``SIZES``, and for each of them the slopes of the loss in
every step. The loss is ``(param * slope).sum() + 0.05 * param.square().sum()``.

``args["groups"]`` has the options of each group and the numbers of its parameters. ``args["late"]`` maps the
number of a parameter to the first step in which it has a gradient. The learning rates are multiplied by
``args["decay"]`` after every step. Outputs are the parameters after the last step, and then the state in the
order of ``args["state"]``: pairs of the number of the parameter and the name.
"""

import itertools

import torch
from parity import Case

STEPS = 10
# The largest is divided over threads, and one has the strides of a transposed matrix.
SIZES = [(4, 3), (5,), (), (150, 120), (2, 0), (3, 6)]
TRANSPOSED = 5
FLOATS = ["float32", "float64"]


def data():
    generator = torch.Generator().manual_seed(1)
    make = lambda *size: torch.randn(size, generator=generator)
    return [make(*size) for size in SIZES], [make(STEPS, *size) for size in SIZES]


FIRST, SLOPES = data()


def parameter(index, dtype, device="cpu"):
    first = FIRST[index].to(dtype).to(device)
    if index == TRANSPOSED:
        first = first.t().contiguous().t()
    return torch.nn.Parameter(first.clone())


def train(name, groups, dtype, steps, decay, late, device="cpu"):
    """The optimizer after the steps, and its parameters."""
    count = sum(len(group["params"]) for group in groups)
    params = {i: parameter(i, getattr(torch, dtype), device) for group in groups for i in group["params"]}
    assert len(params) == count
    groups = [group | {"params": [params[i] for i in group["params"]]} for group in groups]
    optimizer = getattr(torch.optim, name)(groups)
    for step in range(steps):
        optimizer.zero_grad()
        for i, param in params.items():
            if step >= late.get(i, 0):
                slope = SLOPES[i][step % STEPS].to(param.dtype).to(device)
                ((param * slope).sum() + 0.05 * param.square().sum()).backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] *= decay
    return optimizer, params


def steps(name, groups, dtype="float32", steps=STEPS, decay=1.0, late=None, device="cpu"):
    optimizer, params = train(name, groups, dtype, steps, decay, late or {}, device)
    state = optimizer.state_dict()["state"]
    pairs = [(i, key) for i in sorted(state) for key in state[i]]
    results = [param.detach() for param in params.values()] + [state[i][key] for i, key in pairs]
    args = {"name": name, "groups": groups, "dtype": dtype, "steps": steps, "decay": decay}
    args |= {"late": {str(i): step for i, step in (late or {}).items()}, "state": pairs}
    return Case(f"{name} {args}", "steps", lambda: results, args=args)


def options():
    """The combinations of options that change the formula."""
    for momentum, dampening, decay, nesterov, maximize in itertools.product(
        [0.0, 0.9], [0.0, 0.3], [0.0, 0.1], [False, True], [False, True]
    ):
        if nesterov and (momentum == 0.0 or dampening != 0.0) or (momentum == 0.0 and dampening != 0.0):
            continue
        more = {"momentum": momentum, "dampening": dampening, "nesterov": nesterov}
        yield "SGD", {"lr": 0.1, "weight_decay": decay, "maximize": maximize} | more
    for name in ["Adam", "AdamW"]:
        for betas, eps, decay, amsgrad, maximize in itertools.product(
            [(0.9, 0.999), (0.3, 0.6), (0.0, 0.0)], [1e-8, 1e-3], [0.0, 0.1], [False, True], [False, True]
        ):
            more = {"weight_decay": decay, "amsgrad": amsgrad, "maximize": maximize}
            yield name, {"lr": 0.05, "betas": betas, "eps": eps} | more
    yield "Adam", {"lr": 0.05, "weight_decay": 0.1, "decoupled_weight_decay": True}


def errors():
    everything = {
        "SGD": [
            {"lr": -1.0},
            {"momentum": -0.1},
            {"weight_decay": -1.0},
            {"nesterov": True},
            {"nesterov": True, "momentum": 0.9, "dampening": 0.1},
            {"foreach": True, "fused": True},
        ],
        "Adam": [
            {"lr": -1.0},
            {"eps": -1.0},
            {"betas": (1.0, 0.9)},
            {"betas": (0.9, -0.1)},
            {"weight_decay": -1.0},
            {"foreach": True, "fused": True},
        ],
    }
    everything["Adagrad"] = [{"lr_decay": -0.1}, {"initial_accumulator_value": -0.1}, {"fused": True, "foreach": True}]
    everything["RMSprop"] = [{"momentum": -0.1}, {"alpha": -0.1}]
    everything["Adadelta"] = [{"rho": -0.1}, {"rho": 1.1}]
    everything["NAdam"] = [{"momentum_decay": -0.1}]
    everything["RAdam"] = [{"betas": (0.9, 1.0)}]
    everything["Adamax"] = [{"betas": (1.0, 0.99)}, {"eps": -0.1}]
    everything["ASGD"] = [{"lr": -0.1}, {"weight_decay": -0.1}]
    everything["Rprop"] = [{"etas": (0.5, 1.0)}, {"etas": (0.0, 1.2)}]
    everything["AdamW"] = everything["Adam"]
    for name, wrong in everything.items():
        for given in wrong:
            run = lambda: getattr(torch.optim, name)([parameter(0, torch.float32)], **given)
            yield Case(f"{name} {given}", "error", run, args={"name": name, "options": given}, fails=True)


def cases():
    yield Case("data", "data", lambda: [*FIRST, *SLOPES])
    everyone, late = [0, 1, 2, 3, 4, 5], {1: 2, 4: STEPS}
    for dtype, (name, given) in itertools.product(FLOATS, options()):
        yield steps(name, [given | {"params": [0, 1, 2, 4, 5]}], dtype, decay=0.9, late=late)
    for name in ["SGD", "Adam", "AdamW"]:
        for dtype in FLOATS:
            yield steps(name, [{"params": everyone}], dtype)  # The defaults.
        first = {"SGD": {"lr": 0.1, "momentum": 0.9}, "Adam": {"lr": 0.1, "amsgrad": True}, "AdamW": {"lr": 0.1}}[name]
        second = {"lr": 0.02, "weight_decay": 0.3, "maximize": True}
        yield steps(name, [first | {"params": [5, 0]}, second | {"params": [1, 2]}], late=late)
        yield steps(name, [first | {"params": [0, 1, 2]}], steps=1000, decay=0.999)
    yield from reduced_steps("cpu")
    for name, settings in [
        ("Adagrad", {"lr_decay": 0.15}),
        ("RMSprop", {"alpha": 0.8, "momentum": 0.6, "centered": True}),
        ("Adadelta", {"rho": 0.75}),
    ]:
        for dtype in FLOATS:
            first = settings | {"params": [0, 1, 5], "weight_decay": 0.1, "maximize": True}
            yield steps(name, [first, {"params": [2, 4]}], dtype, decay=0.95, late=late)
    for name, settings in [
        ("NAdam", {"momentum_decay": 0.02, "weight_decay": 0.1}),
        ("RAdam", {"weight_decay": 0.1}),
        ("Adamax", {"betas": (0.81, 0.93), "weight_decay": 0.1}),
        ("ASGD", {"lambd": 0.04, "t0": 2.0, "weight_decay": 0.1}),
        ("Rprop", {"etas": (0.4, 1.3), "step_sizes": (0.008, 0.04)}),
    ]:
        for dtype in FLOATS:
            first = settings | {"params": [0, 1, 5], "maximize": True}
            yield steps(name, [first, {"params": [2, 4]}], dtype, decay=0.95, late=late)
    for dtype in FLOATS:
        yield steps("Adafactor", [{"params": [0, 1, 2, 5], "maximize": True}], dtype, late=late)
        yield steps("Muon", [{"params": [0, 5], "momentum": 0.8}], dtype)
    for search in (None, "strong_wolfe"):
        args = dict(lr=4.0 if search else 0.25, max_iter=3, history_size=3, line_search_fn=search)
        yield Case(f"LBFGS {search}", "lbfgs", lambda args=args: lbfgs_steps(args), args=args)
    yield from errors()


def lbfgs_steps(args):
    p = torch.tensor([1.25, -0.75], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], **args)
    results = []
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        opt.zero_grad()
        loss = p[0].square() + 3 * p[1].square()
        loss.backward()
        return loss.detach()

    for i in range(12):
        loss = opt.step(closure)
        state = opt.state[p]
        results.extend([loss, p.detach().clone(), torch.tensor([calls, state["func_evals"], state["n_iter"]])])
        if i == 5:
            saved = opt.state_dict()
            opt = torch.optim.LBFGS([p])
            opt.load_state_dict(saved)
    return results


def reduced_steps(device):
    for dtype in ("float16", "bfloat16"):
        for name in ("SGD", "Adam", "AdamW"):
            settings = {"momentum": 0.9} if name == "SGD" else {"amsgrad": True}
            yield steps(name, [settings | {"params": [0, 1, 2, 5], "lr": 0.01}], dtype, device=device)
