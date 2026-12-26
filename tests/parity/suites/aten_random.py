# SPDX-License-Identifier: BSD-3-Clause
"""Random numbers of the CPU generator: raw output, distributions and saved states."""

import torch
from parity import Case

SEEDS = [0, 1, 42, 67280421310721, 2**63 + 11]
FLOATS = ["float32", "float64", "float16", "bfloat16"]
DTYPES = [*FLOATS, "int8", "int16", "int64", "int32", "uint8", "bool"]


def seeded(seed, draw):
    def run():
        torch.manual_seed(seed)
        return draw()

    return run


def empty(count, dtype):
    return torch.empty(count, dtype=getattr(torch, dtype))


def cases():
    # The whole range of int64 takes 64 bits as they come out of the engine.
    for seed in SEEDS:
        draw = lambda: empty(1500, "int64").random_(-(2**63), None)
        yield Case(f"engine {seed}", "engine", seeded(seed, draw), args={"seed": seed})

    for dtype in FLOATS:
        for low, high in [(0.0, 1.0), (-3.0, 5.0), (0.1, 0.3)]:
            args = {"dtype": dtype, "from": low, "to": high}
            draw = lambda d=dtype, a=low, b=high: empty(500, d).uniform_(a, b)
            yield Case(f"uniform {args}", "uniform", seeded(7, draw), args=args)

        for count in [1, 2, 3, 15, 16, 17, 31, 32, 100, 1000]:
            for mean, std in [(0.0, 1.0), (2.5, 0.3)]:
                args = {"dtype": dtype, "count": count, "mean": mean, "std": std}
                draw = lambda d=dtype, n=count, m=mean, s=std: empty(n, d).normal_(m, s)
                yield Case(f"normal {args}", "normal", seeded(7, draw), args=args)

    for dtype in DTYPES:
        draw = lambda d=dtype: empty(300, d).random_()
        yield Case(f"random {dtype}", "random", seeded(7, draw), args={"dtype": dtype})
        for low, high in [(0, 1), (0, 200), (-5, 9), (0, 2**27), (0, 2**28), (0, 2**29 + 3), (-(2**60), 2**61), (3, None)]:
            if dtype in ("float16", "bfloat16", "int8", "int16") and high is not None and high > 127:
                continue
            if dtype in ("uint8", "bool") and (low < 0 or high is None or high > 200):
                continue
            if dtype == "bool" and high != 1:
                continue
            if dtype == "int32" and (high is None or high > 2**31):
                continue
            args = {"dtype": dtype, "from": low, "to": high}
            draw = lambda d=dtype, a=low, b=high: empty(300, d).random_(a, b)
            yield Case(f"random_from_to {args}", "random_from_to", seeded(7, draw), args=args)

    for dtype in ["uint16", "uint32", "uint64"]:
        args = {"dtype": dtype, "from": 0, "to": 1000}
        draw = lambda d=dtype: empty(300, d).random_(0, 1000)
        yield Case(f"random_from_to {args}", "random_from_to", seeded(7, draw), args=args)

    for p in [0.0, 0.3, 0.5, 1.0]:
        draw = lambda p=p: empty(500, "float32").bernoulli_(p)
        yield Case(f"bernoulli {p}", "bernoulli", seeded(7, draw), args={"p": p})
    for dtype in FLOATS:
        probabilities = torch.arange(500, dtype=getattr(torch, dtype)) / 499
        draw = lambda p=probabilities: torch.bernoulli(p)
        yield Case(f"bernoulli {dtype}", "bernoulli_tensor", seeded(7, draw), args={"dtype": dtype})

    for count in [0, 1, 2, 10, 256, 257, 258, 1000]:
        yield Case(f"randperm {count}", "randperm", seeded(7, lambda n=count: torch.randperm(n)), args={"n": count})

    def states():
        yield torch.get_rng_state()
        torch.empty(3).normal_()  # Leaves a number for the next call.
        yield torch.get_rng_state()
        torch.empty(700).uniform_()
        yield torch.get_rng_state()

    yield Case("states", "states", seeded(5, lambda: list(states())), args={"seed": 5})

    for name, params in [
        ("exponential_", (1.25,)),
        ("geometric_", (0.25,)),
        ("cauchy_", (-0.5, 2.0)),
        ("log_normal_", (0.25, 0.5)),
    ]:
        for dtype in DTYPES[:-1] if name == "geometric_" else FLOATS:
            for count, step in [(1, 1), (15, 2), (16, 1), (33, 2), (321, 1)]:
                def sample(name=name, params=params, dtype=dtype, count=count, step=step):
                    gen = torch.Generator().manual_seed(7)
                    x = empty(count * step, dtype)[::step]
                    getattr(x, name)(*params, generator=gen)
                    return [x.contiguous(), gen.get_state(), torch.randn(3, generator=gen)]

                args = {"dtype": dtype, "count": count, "step": step, "name": name, "params": params}
                yield Case(f"fill {args}", "fill", sample, args=args)

    for dtype in FLOATS:
        def sample_poisson(dtype=dtype):
            gen = torch.Generator().manual_seed(7)
            rates = torch.tensor([0.0, 0.5, 3.0, 9.5, 10.0, 15.0, 50.0, 120.0], dtype=getattr(torch, dtype))
            out = torch.poisson(rates, generator=gen)
            return [out, gen.get_state(), torch.randn(3, generator=gen)]

        yield Case(f"poisson {dtype}", "poisson", sample_poisson, args={"dtype": dtype})

    for dtype in ["float32", "float64"]:
        def sample_binomial(dtype=dtype):
            gen = torch.Generator().manual_seed(7)
            dt = getattr(torch, dtype)
            count = torch.tensor([0.0, 5.0, 15.0, 30.0, 50.0, 100.0, 20.0, 40.0], dtype=dt)
            prob = torch.tensor([0.5, 0.3, 0.2, 0.5, 0.8, 0.75, 0.0, 1.0], dtype=dt)
            out = torch.binomial(count, prob, generator=gen)
            return [out, gen.get_state(), torch.randn(3, generator=gen)]

        yield Case(f"binomial {dtype}", "binomial", sample_binomial, args={"dtype": dtype})

        def sample_gamma(dtype=dtype):
            gen = torch.Generator().manual_seed(7)
            alpha = torch.tensor([0.0, 0.25, 0.75, 1.0, 2.5, 10.0, 50.0], dtype=getattr(torch, dtype))
            out = torch._standard_gamma(alpha, generator=gen)
            return [out, gen.get_state(), torch.randn(3, generator=gen)]

        yield Case(f"standard_gamma {dtype}", "standard_gamma", sample_gamma, args={"dtype": dtype})

        def sample_dirichlet(dtype=dtype):
            gen = torch.Generator().manual_seed(7)
            alpha = torch.tensor([[0.5, 1.5, 3.0], [10.0, 0.25, 4.0]], dtype=getattr(torch, dtype))
            out = torch._sample_dirichlet(alpha, generator=gen)
            return [out, gen.get_state(), torch.randn(3, generator=gen)]

        yield Case(f"sample_dirichlet {dtype}", "sample_dirichlet", sample_dirichlet, args={"dtype": dtype})

    for dtype in ["float32", "float64", "bfloat16"]:
        def sample_rrelu(dtype=dtype):
            gen = torch.Generator().manual_seed(7)
            x = torch.tensor([-2.0, 0.0, 1.5, -0.5, 3.0, -4.0], dtype=getattr(torch, dtype))
            noise = torch.empty_like(x)
            out = torch.ops.aten.rrelu_with_noise(x, noise, 0.1, 0.3, True, gen)
            return [out, noise, gen.get_state(), torch.randn(3, generator=gen)]

        yield Case(f"rrelu {dtype}", "rrelu", sample_rrelu, args={"dtype": dtype})

    def sample_sobol():
        s1 = torch.quasirandom.SobolEngine(dimension=5, scramble=False)
        d1 = s1.draw(4, dtype=torch.float32)
        s1.fast_forward(3)
        d2 = s1.draw(2, dtype=torch.float64)
        s2 = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=19)
        d3 = s2.draw(5, dtype=torch.float32)
        return [d1, d2, d3]

    yield Case("sobol", "sobol", sample_sobol, args={})
