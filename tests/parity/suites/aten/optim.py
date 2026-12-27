# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, call


def foreach_ops():
    # Different shapes and factors make the order of both lists observable.
    inputs = [T([2], value=[0.25, 0.75]), T([1, 1], value=[0.5])]
    other = [T([2], value=[0.5, 0.25]), T([1, 1], value=[0.75])]
    scalars = [2, 0.5]

    def pair(name, **args):
        base, dot, overload = name.partition(".")
        yield call(f"_foreach_{name}", "cpu", self=inputs, **args)
        inplace = call(f"_foreach_{base}_{dot}{overload}", "cpu", self=inputs, **args)
        yield dict(inplace, changes=["self.0", "self.1"])

    for op in (
        "abs acos asin atan ceil cos cosh erf erfc exp expm1 floor frac lgamma log log10 log1p "
        "log2 neg reciprocal round rsqrt sigmoid sign sin sinh sqrt tan tanh trunc"
    ).split():
        yield from pair(op)
    yield from pair("copy", src=other)
    yield dict(call("_foreach_zero_", "cpu", self=inputs), changes=["self.0", "self.1"])
    for op in ["clone", "max", "norm.Scalar", "powsum.Scalar"]:
        yield call(f"_foreach_{op}", "cpu", self=inputs)

    for op in ["add", "sub", "mul", "div", "clamp_min", "clamp_max", "maximum", "minimum"]:
        alpha = {"alpha": 0.25} if op in ("add", "sub") else {}
        yield from pair(f"{op}.Scalar", scalar=0.5)
        yield from pair(f"{op}.ScalarList", scalars=scalars)
        yield from pair(f"{op}.List", other=other, **alpha)
        if op in ("add", "mul", "div"):
            yield from pair(f"{op}.Tensor", other=T([], value=[0.5]), **alpha)

    for op in ["addcmul", "addcdiv"]:
        args = dict(tensor1=other, tensor2=inputs)
        yield from pair(f"{op}.Scalar", **args, value=0.25)
        yield from pair(f"{op}.ScalarList", **args, scalars=scalars)
        yield from pair(f"{op}.Tensor", **args, scalars=dict(T([2], value=scalars), host=True))
    yield from pair("lerp.Scalar", tensors1=other, weight=0.25)
    yield from pair("lerp.ScalarList", tensors1=other, weight=scalars)
    yield from pair("lerp.List", tensors1=other, weights=inputs)
    yield from pair("pow.Scalar", exponent=2)
    yield from pair("pow.ScalarList", exponent=scalars)
    yield from pair("pow.List", exponent=other)
    yield call("_foreach_pow.ScalarAndTensor", "cpu", self=2, exponent=inputs)


def fused_adagrad():
    # The CPU kernel reads contiguous arrays of the parameter's dtype and length.
    # Each description makes fresh storage, including the scalar controls.
    args = dict(
        self=[T([2], value=[1.0, -0.5]), T([1], value=[0.25])],
        grads=[T([2], value=[0.5, -0.25]), T([1], value=[-1.0])],
        state_sums=[T([2], value=[0.25, 0.5]), T([1], value=[0.125])],
        state_steps=[T([], value=[1.0]), T([], value=[3.0])],
        lr_decay=0.125,
        weight_decay=0.125,
        eps=1e-8,
    )
    changes = [f"{key}.{i}" for key in ("self", "grads", "state_sums", "state_steps") for i in range(2)]
    for op, lr in [("_fused_adagrad_", 0.125), ("_fused_adagrad_.tensor_lr", T([], value=[0.125]))]:
        yield dict(call(op, "cpu", **args, lr=lr, maximize=False), changes=changes)
        for found_inf in [0.0, 1.0]:
            step = call(
                op, "cpu", **args, lr=lr, maximize=True,
                grad_scale=T([], value=[2.0]), found_inf=T([], value=[found_inf]),
            )
            yield dict(step, changes=changes)
