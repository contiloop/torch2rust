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
