# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import COMPUTED, FLOATS, R, T, call, dtype


def factories(size, device, place):
    yield call("rand", device, True, size=size, **place)
    yield call("randn", device, True, size=size, dtype=dtype("float64"), **place)
    yield call("randint", device, True, high=5, size=size, **place)
    yield call("randint.low", device, True, low=R.choice([0, 7]), high=5, size=size, **place)
    yield call("normal.float_float", device, True, mean=0.0, std=R.choice([1.0, -1.0]), size=size, **place)


def inplace(size, a):
    for p in [0.3, 1.5]:
        yield call("bernoulli.p", "cpu", True, self=a, p=p)
        yield call("bernoulli_.float", "cpu", True, self=T(a["size"], a["dtype"]), p=p)
    yield call("uniform_", "cpu", True, self=T(a["size"], a["dtype"]), from_=R.choice([0.0, 2.0]), to=1.0)
    yield call("random_.from", "cpu", True, self=T(a["size"], a["dtype"]), from_=R.choice([0, 9, -3]), to=R.choice([5, None, 300]))
    yield call("dropout", input=a, p=R.choice([0.0, 0.5, 1.0, 1.5]), train=R.random() < 0.8)


def multinomial():
    yield call("multinomial", "cpu", True, self=T(R.choice([[4], [2, 4], [2, 2, 2], []]), "float32", value=None) | {"value": [0.25] * 8, "offset": 0},
               num_samples=R.choice([1, 3, 5, 0]), replacement=R.random() < 0.5)  # fmt: skip


def bernoulli(size):
    yield call("bernoulli", "cpu", True, self=T(size, value=[0.5] * 100))
    yield call("bernoulli_.Tensor", "cpu", True, self=T(size, "int64"), p=T(size, value=[0.5] * 100))


def normal(a, size):
    positive = T(size, a["dtype"], value=[0.5] * 100)
    for device in ["cpu", "meta"]:
        yield call("normal.Tensor_float", device, True, mean=a, std=R.choice([1.0, -1.0]))
        yield call("normal.float_Tensor", device, True, mean=1.0, std=positive)
        yield call("normal.Tensor_Tensor", device, True, mean=a, std=R.choice([positive, T([1], value=[0.5])]))
    yield call("normal.float_Tensor", "cpu", True, mean=1.0, std=T([3], value=[0.5, -0.5, 1.0]))


def integers(size):
    yield call("random_", "cpu", True, self=T(size, R.choice(COMPUTED)))
    yield call("random_.to", "cpu", True, self=T(size, R.choice(COMPUTED)), to=R.choice([0, 1, 7, 300]))


def dropout(size):
    yield call("dropout_", "cpu", True, self=T(size), p=0.5, train=True)


def outputs(device, shape, out):
    for name in ["rand.out", "randn.out"]:
        yield call(name, device, True, size=shape, out=T([0], R.choice(FLOATS)))
    yield call("randint.out", device, True, high=5, size=shape, out=out())
    yield call("randint.low_out", device, True, low=1, high=5, size=shape, out=out())
    yield call("normal.float_float_out", device, True, mean=0.0, std=1.0, size=shape, out=T([0], R.choice(FLOATS)))


def randperm():
    yield call("randperm.out", "cpu", True, n=R.choice([4, 0, -1]), out=T([0], R.choice(["int64", "int32", "uint8"])))


def distributions():
    for name, args in [
        ("exponential_", {"lambd": 1.25}),
        ("cauchy_", {"median": -0.5, "sigma": 2.0}),
        ("geometric_", {"p": 0.25}),
        ("log_normal_", {"mean": 0.25, "std": 0.5}),
    ]:
        for kind in ["float16", "bfloat16", "float32", "float64", "int64", "bool", "complex64"]:
            yield call(name, "cpu", True, self=T([3], kind), **args)
        for size in [[], [0]]:
            yield call(name, "cpu", True, self=T(size), **args)
        yield call(name, "cpu", True, self=T([2]), **(args | {list(args)[-1]: 0.0}))
    for size in [[], [0], [2, 3]]:
        a = T(size)
        yield call("randint_like", "cpu", True, self=a, high=9)
        yield call("randint_like.low_dtype", "cpu", True, self=a, low=-2, high=8, dtype=dtype("int64"))
        yield call("randint_like.Tensor", "cpu", True, self=a, high=T([], "int64", value=[7])) | {"device_reference": True}
    yield call("randint_like.Tensor", "cpu", True, self=T([4]), high=T([1], "int64", value=[7])) | {"device_reference": True}
    yield call("normal_functional", "cpu", True, self=T([3, 7], "float32", "permuted"), mean=0.5, std=1.5)
    for kind in ["float16", "bfloat16", "float32", "float64", "int64"]:
        yield call("poisson", "cpu", True, self=T([4], kind, value=[0.0, 2.5, 10.0, 25.0]))
        yield call("binomial", "cpu", True, count=T([4], kind, value=[0.0, 5.0, 30.0, 50.0]), prob=T([4], kind, value=[0.0, 0.3, 0.5, 0.8]))
        yield call("_standard_gamma", "cpu", True, self=T([4], kind, value=[0.0, 0.5, 2.5, 12.0]))
        yield call("_sample_dirichlet", "cpu", True, self=T([2, 3], kind, value=[0.5, 1.5, 3.0, 2.0, 0.25, 4.0]))
    for size in [[], [0]]:
        yield call("poisson", "cpu", True, self=T(size, value=[3.0]))
        yield call("binomial", "cpu", True, count=T(size, value=[10.0]), prob=T(size, value=[0.4]))
        yield call("_standard_gamma", "cpu", True, self=T(size, value=[2.0]))
    yield call("binomial", "cpu", True, count=T([2, 3], value=[5.0, 12.0, 30.0, 0.0, 20.0, 50.0]), prob=T([3], value=[0.2, 0.5, 0.8]))
    yield call("_sample_dirichlet", "cpu", True, self=T([0, 3], value=[]))
    for kind in ["float16", "bfloat16", "float32", "float64", "int64"]:
        yield call(
            "_standard_gamma_grad",
            "cpu",
            self=T([6], kind, value=[0.5, 2.0, 10.0, 10.0, 10.0, 0.25]),
            output=T([6], kind, value=[0.3, 1.5, 10.0, 5.0, 15.0, 0.7]),
        )
    for size in [[], [0]]:
        yield call("_standard_gamma_grad", "cpu", self=T(size, value=[2.0]), output=T(size, value=[1.5]))
    yield call("_standard_gamma_grad", "cpu", self=T([2, 3], value=[0.5, 2.0, 10.0, 1.5, 9.0, 3.0]), output=T([3], value=[0.4, 1.5, 9.5]))
    for kind in ["float32", "float64", "int64"]:
        yield call(
            "_dirichlet_grad",
            "cpu",
            x=T([6], kind, value=[0.1, 0.9, 0.5, 0.3, 0.7, 0.4]),
            alpha=T([6], kind, value=[1.5, 1.5, 10.0, 10.0, 10.0, 3.0]),
            total=T([6], kind, value=[5.0, 5.0, 20.0, 20.0, 20.0, 15.0]),
        )
    for size in [[], [0]]:
        yield call("_dirichlet_grad", "cpu", x=T(size, value=[0.4]), alpha=T(size, value=[3.0]), total=T(size, value=[10.0]))
    yield call(
        "_dirichlet_grad",
        "cpu",
        x=T([2, 3], value=[0.1, 0.5, 0.9, 0.4, 0.3, 0.7]),
        alpha=T([3], value=[1.5, 10.0, 2.0]),
        total=T([3], value=[5.0, 20.0, 6.0]),
    )


def dropout_variants():
    for name in ["feature_dropout", "alpha_dropout", "feature_alpha_dropout"]:
        for size, p, train in [([2, 3, 4], 0.25, True), ([2], 0.3, True), ([], 0.0, True),
                               ([2, 0], 0.5, True), ([2, 3], 1.0, True), ([3], 0.5, False), ([1], -0.1, False)]:
            for inplace in [False, True]:
                arg = {"self" if inplace else "input": T(size)}
                yield call(name + ("_" if inplace else ""), "cpu", p=p, train=train, **arg) | {"draws": True}
    for train in [None, True, False]:
        for size, p in [([2, 3], 0.25), ([3], 1.0), ([0], 0.5), ([], 0.0)]:
            yield call("native_dropout", "cpu", input=T(size), p=p, train=train) | {"draws": True}
    yield call("native_dropout_backward", "cpu", grad_output=T([2, 3]), mask=T([2, 3], "bool"), scale=1.5)
    yield call("native_dropout_backward", "cpu", grad_output=T([2, 3]), mask=T([2, 3], "float32"), scale=1.5)
    for training in [False, True]:
        for size in [[2, 3], [0], []]:
            yield call("rrelu", "cpu", self=T(size), lower=0.1, upper=0.3, training=training) | ({"draws": True} if training else {})
            yield call("rrelu_", "cpu", self=T(size), lower=0.1, upper=0.3, training=training) | ({"draws": True} if training else {})
            yield call("rrelu_with_noise", "cpu", self=T(size), noise=T(size), lower=0.1, upper=0.3, training=training) | ({"draws": True} if training else {})
            yield call("rrelu_with_noise_", "cpu", self=T(size), noise=T(size), lower=0.1, upper=0.3, training=training) | ({"draws": True} if training else {})
    yield call("rrelu", "cpu", self=T([2, 3]), lower=0.5, upper=0.1, training=True)
    # Only evaluation delegates to leaky_relu_out, which resizes an empty output.
    yield call("rrelu_with_noise.out", "cpu", self=T([2, 3]), noise=T([2, 3]), lower=0.1, upper=0.3, training=False, out=T([0]))
    yield call("rrelu_with_noise_backward", "cpu", grad_output=T([2, 3]), self=T([2, 3]), noise=T([2, 3]), lower=0.1, upper=0.3, training=True, self_is_result=False)
    yield call("rrelu_with_noise_backward", "cpu", grad_output=T([2, 3]), self=T([2, 3]), noise=T([2, 3]), lower=0.1, upper=0.3, training=False, self_is_result=False)
    yield call("_fused_dropout", "cpu", self=T([2, 3]), p=0.7) | {"draws": True}
    yield call("_fill_mem_eff_dropout_mask_", "cpu", self=T([1, 2, 3, 4]), dropout_p=0.2, seed=7, offset=0) | {"draws": True}
