# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import with_own_numbers, COMPUTED, FLOATS, R, SCALARS, STORED, T, any_layout, broadcast, call, out_for, pairs


def binary():
    names = ["add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge"]
    for name in names:
        extra = lambda: {"alpha": R.choice(SCALARS)} if name in ("add", "sub") and R.random() < 0.4 else {}
        for a, b in pairs(60, STORED):
            yield call(f"{name}.Tensor", self=a, other=b, **extra())
        for a, b in pairs(25):
            yield call(f"{name}_.Tensor", self=a, other=b, **extra())
            out = "out" if name in ("add", "sub", "mul", "div") else "Tensor_out"
            yield call(f"{name}.{out}", self=a, other=b, out=out_for(broadcast(a, b), COMPUTED), **extra())
        for a, _ in pairs(20, STORED):
            scalar = R.choice(SCALARS)
            yield call(f"{name}.Scalar", self=a, other=scalar)
            yield call(f"{name}_.Scalar", self=a, other=scalar)
            if out == "Tensor_out":
                yield call(f"{name}.Scalar_out", self=a, other=scalar, out=out_for(a["size"], COMPUTED))
    for name in ["maximum", "minimum"]:
        for a, b in pairs(25, STORED):
            yield call(name, self=a, other=b)
            yield call(f"{name}.out", self=a, other=b, out=out_for(broadcast(a, b), COMPUTED))
        for a, b in pairs(10):
            yield call({"maximum": "max", "minimum": "min"}[name] + ".other", self=a, other=b)
    for a, b in pairs(30):
        mode = R.choice(["trunc", "floor", None, "up"])
        yield call("div.Tensor_mode", self=a, other=b, rounding_mode=mode)
        yield call("div_.Tensor_mode", self=a, other=b, rounding_mode=mode)
        yield call("div.Scalar_mode", self=a, other=2, rounding_mode=mode)
    for name in ["sigmoid_backward", "tanh_backward"]:
        for a, b in pairs(20, FLOATS):
            yield call(name, grad_output=a, output=b)
    for a, b in pairs(20, FLOATS):
        yield call("silu_backward", grad_output=a, self=b)
        yield call("gelu_backward", grad_output=a, self=b, approximate=R.choice(["none", "tanh"]))
        yield call("leaky_relu_backward", grad_output=a, self=b, negative_slope=0.1, self_is_result=False)
        yield call("leaky_relu_backward", grad_output=a, self=b, negative_slope=-0.1, self_is_result=True)
        yield call("threshold_backward", grad_output=a, self=b, threshold=0)
    for name in ["logical_and", "logical_or"]:
        for a, b in pairs(25):
            yield call(name, "cpu", self=a, other=b)
            yield call(f"{name}_", "cpu", self=a, other=b)
            yield call(f"{name}.out", "cpu", self=a, other=b, out=out_for(broadcast(a, b), COMPUTED))
    for a, b in pairs(40):
        yield call("pow.Tensor_Tensor", self=a, exponent=b)
        yield call("pow_.Tensor", self=a, exponent=b)
        yield call("pow.Tensor_Scalar", self=a, exponent=R.choice(SCALARS))
        yield call("pow_.Scalar", self=a, exponent=R.choice(SCALARS))
        yield call("pow.Scalar", self=R.choice(SCALARS), exponent=a)


def unary():
    promoting = ["cos", "exp", "log", "log1p", "reciprocal", "rsqrt", "sigmoid", "sin", "sqrt", "tanh"]
    keeping = ["ceil", "floor", "round", "neg", "sign", "sgn", "silu", "gelu", "leaky_relu"]
    for name in promoting + keeping:
        for a, _ in pairs(25, STORED):
            yield call(name, self=a)
            if name != "sgn":
                yield call(f"{name}_", self=a)
            yield call(f"{name}.out", self=a, out=out_for(a["size"], COMPUTED))
    for a, _ in pairs(25):
        for name in ["abs", "abs_", "logical_not", "logical_not_", "relu", "relu_", "square", "isnan", "isfinite"]:
            yield call(name, "cpu", self=a)
        yield call("abs.out", "cpu", self=a, out=out_for(a["size"], COMPUTED))
        yield call("logical_not.out", "cpu", self=a, out=out_for(a["size"], COMPUTED))
        yield call("round.decimals", self=a, decimals=1)


def clamps():
    choices = [None, 1, 0.5, True, -3]
    for a, b in pairs(60):
        low, high = R.choice(choices), R.choice(choices)
        yield call("clamp", self=a, min=low, max=high)
        yield call("clamp_", self=a, min=low, max=high)
        yield call("clamp_min", self=a, min=R.choice(choices[1:]))
        yield call("clamp_max_", self=a, max=R.choice(choices[1:]))
        yield call("clamp_max", self=a, max=R.choice(choices[1:]))
        third = T(R.choice([a["size"], b["size"], []]), R.choice(COMPUTED))
        yield call("clamp.Tensor", self=a, min=b, max=R.choice([None, third]))
        yield call("clamp.Tensor", self=a, min=None, max=R.choice([None, third]))
        yield call("clamp_min.Tensor", self=a, min=b)
        yield call("clamp_max.Tensor", self=a, max=b)


def ternary():
    for a, b in pairs(60):
        c = T(R.choice([a["size"], b["size"], []]), R.choice(COMPUTED), any_layout())
        yield call("addcmul", self=a, tensor1=b, tensor2=c, value=R.choice(SCALARS))
        yield call("addcdiv", self=a, tensor1=b, tensor2=c)
        yield call("addcmul_", self=a, tensor1=b, tensor2=c)
        same = dict(b, dtype=a["dtype"])
        yield call("lerp.Scalar", self=a, end=R.choice([b, same]), weight=0.5)
        yield call("lerp.Tensor", self=a, end=same, weight=R.choice([c, dict(c, dtype=a["dtype"])]))
        yield call("lerp_.Tensor", self=a, end=same, weight=dict(c, dtype=a["dtype"]))
        condition = T(c["size"], R.choice(["bool", "bool", "bool", "uint8", "float32"]))
        yield call("where.self", "cpu", condition=condition, self=a, other=b)
        yield call("where.ScalarOther", "cpu", condition=condition, self=a, other=R.choice(SCALARS))
        yield call("where.ScalarSelf", "cpu", condition=condition, self=R.choice(SCALARS), other=b)
        yield call("where.Scalar", "cpu", condition=condition, self=R.choice(SCALARS), other=R.choice(SCALARS))
        mask = T(b["size"], R.choice(["bool", "bool", "bool", "uint8"]))
        plain = T(a["size"], a["dtype"], R.choice(["contiguous", "permuted", "stepped"]))
        for suffix in ["", "_"]:
            yield call(f"masked_fill{suffix}.Scalar", "cpu", self=plain, mask=mask, value=R.choice([1, 0.5]))
            value = T(R.choice([[], [], [1]]), a["dtype"])
            yield call(f"masked_fill{suffix}.Tensor", "cpu", self=plain, mask=mask, value=value)




def comparisons():
    for a, b in pairs(40):
        yield call("equal", "cpu", self=a, other=dict(a) if R.random() < 0.5 else b)
        yield call("isclose", "cpu", self=a, other=dict(b, dtype=a["dtype"]), rtol=R.choice([0.5, 0.0, -1.0]), equal_nan=R.random() < 0.5)
        yield call("allclose", "cpu", self=a, other=R.choice([a, b]))


def activations(a, size):
    yield call("log_sigmoid", "cpu", self=a)
    yield call("log_sigmoid_forward", "cpu", self=a)
    same = T(size, a["dtype"])
    yield call("log_sigmoid_backward", grad_output=same, self=a, buffer=same)
    yield call("conj", self=a)


def where(size):
    yield call("where", "cpu", condition=T(size, "bool"))


ON_CPU = """remainder.Tensor fmod.Tensor trunc frac floor_divide divide.Tensor_mode rsub.Tensor
addcdiv addcmul ceil clamp clamp_max clamp_max.Tensor clamp_min clamp_min.Tensor clamp.Tensor cos floor
ge.Scalar gelu gelu_backward gt.Tensor le.Scalar leaky_relu leaky_relu_backward lerp.Scalar lerp.Tensor log
log1p log_sigmoid_backward lt.Scalar lt.Tensor maximum minimum reciprocal round round.decimals rsqrt sgn
sigmoid_backward sign silu silu_backward sin sqrt tanh tanh_backward threshold_backward""".split()


@with_own_numbers(391)
def division():
    for a, b in pairs(12, FLOATS):
        for name in ("fmod", "remainder", "divide", "true_divide", "floor_divide"):
            yield call(name if name == "floor_divide" else name + ".Tensor", self=a, other=b)
            yield call(name + "_.Tensor", "cpu" if name == "floor_divide" else "meta", self=a, other=b)
            yield call(name + ".Scalar", self=a, other=-2)
            yield call(name + "_.Scalar", self=a, other=-2)
            suffix = ".Tensor_out" if name in ("fmod", "remainder") else ".out"
            yield call(name + suffix, self=a, other=b, out=out_for(broadcast(a, b), FLOATS))
            if suffix == ".Tensor_out":
                yield call(name + ".Scalar_out", self=a, other=2, out=out_for(a["size"], FLOATS))
        yield call("remainder.Scalar_Tensor", self=-3, other=a)
        yield call("rsub.Tensor", self=a, other=b, alpha=2)
        yield call("rsub.Scalar", self=a, other=3, alpha=-2)
        for name in ("trunc", "fix", "frac"):
            yield call(name, self=a)
            yield call(name + "_", self=a)
            yield call(name + ".out", self=a, out=out_for(a["size"], FLOATS))
        for mode in (None, "floor", "trunc", "invalid"):
            for tail in ("", "_"):
                yield call("divide" + tail + ".Tensor_mode", self=a, other=b, rounding_mode=mode)
                yield call("divide" + tail + ".Scalar_mode", self=a, other=2, rounding_mode=mode)
            yield call("divide.out_mode", self=a, other=b, rounding_mode=mode, out=out_for(broadcast(a, b), FLOATS))


@with_own_numbers(392)
def pointwise_aliases():
    for a, b in pairs(10, STORED):
        for name in ("absolute", "negative", "positive"):
            yield call(name, self=a)
        for name in ("multiply", "subtract", "greater", "greater_equal", "less", "less_equal", "not_equal"):
            yield call(name + ".Tensor", self=a, other=b)
            yield call(name + ".Scalar", self=a, other=-2)
        yield call("clip", self=a, min=-2, max=1)
        yield call("clip.Tensor", self=a, min=b, max=None)


@with_own_numbers(393)
def bits():
    for dtype in ("bool", "uint8", "int32", "int64"):
        a = T([2, 3], dtype, "stepped")
        b = T([3], dtype, value=[0, 1, 2])
        yield call("bitwise_not", self=a)
        yield call("logical_xor", "cpu", self=a, other=b)
        yield call("logical_xor_", "cpu", self=a, other=b)
        for name in ("and", "or", "xor", "left_shift", "right_shift"):
            base = "bitwise_" + name
            scalar = "Tensor_Scalar" if "shift" in name else "Scalar"
            yield call(base + ".Tensor", self=a, other=b)
            yield call(base + "." + scalar, self=a, other=1)
            yield call(base + ".Scalar_Tensor", self=1, other=b)
            alias = {"left_shift": "lshift", "right_shift": "rshift"}.get(name, name)
            for prefix in ("", "i"):
                yield call("__" + prefix + alias + "__.Tensor", self=a, other=b)
                yield call("__" + prefix + alias + "__.Scalar", "cpu" if prefix and "shift" in name else "meta", self=a, other=1)


@with_own_numbers(394)
def pointwise_extrema():
    for dtype in COMPUTED:
        a = T([2, 3], dtype, "stepped")
        b = T([3], dtype)
        for name in ("fmin", "fmax", "hypot", "gcd", "lcm"):
            yield call(name, self=a, other=b)
        yield call("heaviside", self=a, values=b)
        for name in ("signbit", "isinf", "isposinf", "isneginf"):
            yield call(name, self=a)


@with_own_numbers(395)
def transcendental():
    names = """acos asin atan acosh asinh atanh sinh cosh tan exp2 expm1 log2 log10 deg2rad rad2deg sinc
               arccos arcsin arctan arccosh arcsinh arctanh""".split()
    for dtype in STORED:
        a = T([2, 3], dtype, "stepped")
        for name in names:
            yield call(name, self=a)
        for name in ("atan2", "arctan2"):
            yield call(name, self=a, other=T([3], dtype))


POLYNOMIALS = [
    *(prefix + "chebyshev_polynomial_" + kind for prefix in ("", "shifted_") for kind in "tuvw"),
    "hermite_polynomial_h", "hermite_polynomial_he", "legendre_polynomial_p", "laguerre_polynomial_l",
]


@with_own_numbers(396)
def special_functions():
    for dtype in FLOATS:
        a = T([2, 3], dtype, value=[0.1, 0.2, 0.3, 0.51, 0.62, 0.81])
        for name in ("erf", "erfc", "erfinv"):
            yield call(name, self=a)
        for name in ("erf", "erfc", "erfinv", "erfcx", "expit", "expm1", "exp2", "sinc", "log1p",
                     "ndtr", "ndtri", "log_ndtr", "entr", "round"):
            yield call("special_" + name, self=a)
        for name in POLYNOMIALS:
            n = T([3], dtype, value=[0, 1, 5])
            yield call("special_" + name, x=a, n=n)
            yield call("special_" + name + ".x_scalar", x=0.25, n=n)
            yield call("special_" + name + ".n_scalar", x=a, n=3)


@with_own_numbers(397)
def pointwise_logs():
    for dtype in FLOATS:
        a = T([2, 3], dtype, value=[0.1, 0.2, 0.3, 0.51, 0.62, 0.81])
        b = T([3], dtype, value=[0.5, 1.5, 3.0])
        for name in ("copysign.Tensor", "logaddexp", "logaddexp2", "xlogy.Tensor", "special_xlogy", "special_xlog1py", "ldexp.Tensor"):
            yield call(name, self=a, other=b)
        for name in ("special_xlogy", "special_xlog1py"):
            yield call(name + ".self_scalar", self=0.2, other=b)
            yield call(name + ".other_scalar", self=a, other=0.4)
        yield call("xlogy.Scalar_Self", self=0.2, other=b)
        yield call("xlogy.Scalar_Other", self=a, other=0.4)
        yield call("copysign.Scalar", self=a, other=-1.5)
        yield call("float_power.Tensor_Tensor", self=a, exponent=b)
        yield call("float_power.Scalar", self=2, exponent=a)
        yield call("float_power.Tensor_Scalar", self=a, exponent=0.5)
        yield call("nan_to_num", self=a, nan=-1., posinf=2., neginf=-3.)
        yield call("nextafter", self=a, other=b)
        for eps in (None, 0.2):
            yield call("logit", self=a, eps=eps)
            yield call("special_logit", self=a, eps=eps)
            yield call("logit_backward", grad_output=a, self=a, eps=eps)


@with_own_numbers(398)
def gamma_functions():
    for dtype in FLOATS:
        a = T([2, 3], dtype, value=[0.75, 1.25, 1.75, 2.25, 3.25, 6.5])
        b = T([3], dtype, value=[1.5, 2.5, 3.5])
        for name in ("lgamma", "digamma", "special_gammaln", "special_psi", "special_digamma", "i0", "special_i0",
                     "special_i0e", "special_i1", "special_i1e"):
            yield call(name, self=a)
        for name in ("polygamma", "special_polygamma"):
            for n in (-1, 0, 1, 2, 3):
                yield call(name, n=n, self=a)
        yield call("polygamma_", self=a, n=1)
        for name in ("mvlgamma", "special_multigammaln"):
            yield call(name, self=a, p=2)
        for name in ("igamma", "igammac", "special_gammainc", "special_gammaincc", "special_zeta"):
            yield call(name, self=b, other=a)
        for name in ("igamma", "igammac", "special_gammainc", "special_gammaincc", "special_zeta"):
            yield call(name, self=a, other=b)
        for name in ("igamma_", "igammac_"):
            yield call(name, self=a, other=b)
            yield call(name, self=a, other=a)
        yield call("special_zeta.self_scalar", self=2., other=a)
        yield call("special_zeta.other_scalar", self=b, other=1.5)


@with_own_numbers(399)
def pointwise_misc():
    for dtype in COMPUTED:
        a = T([2, 3], dtype, "stepped")
        b = T([3], dtype, value=[0, 1, 2])
        for inv in (False, True):
            yield call("isin.Tensor_Tensor", elements=a, test_elements=b, invert=inv)
            yield call("isin.Tensor_Scalar", elements=a, test_element=1, invert=inv)
            yield call("isin.Scalar_Tensor", element=1, test_elements=b, invert=inv)
        yield call("frexp.Tensor", self=a)
        yield call("hash_tensor", self=a, dim=[1], keepdim=True)
        yield call("hash_tensor", self=a, mode=1)
    # The output that already fits determines the resized sibling's strides,
    # even when the input has a different dimension order.
    x = T([2, 3], "float64") | {"stride": [6, 1], "offset": 3}
    for device in ("cpu", "meta"):
        yield call("frexp.Tensor_out", device, self=x,
                   mantissa=T([2, 3], "float64") | {"stride": [1, 2]}, exponent=T([2, 0], "int32"))
        yield call("frexp.Tensor_out", device, self=x,
                   mantissa=T([2, 0], "float64"), exponent=T([2, 3], "int32") | {"stride": [1, 2]})
    yield call("_rowwise_prune", "cpu", weight=T([3, 2]), mask=T([3], "bool", value=[1, 0, 1]), compressed_indices_dtype={"dtype": "int64"})


@with_own_numbers(400)
def bessel():
    for dtype in FLOATS:
        x = T([2, 3], dtype, value=[0.1, 0.5, 1.0, 1.5, 2.0, 3.0])
        yield call("special_airy_ai", x=x)
        for op in ("bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1", "modified_bessel_i0", "modified_bessel_i1",
                   "modified_bessel_k0", "modified_bessel_k1", "scaled_modified_bessel_k0", "scaled_modified_bessel_k1",
                   "spherical_bessel_j0"):
            yield call("special_" + op, **{"x" if op.startswith(("scaled_", "spherical_")) else "self": x})


@with_own_numbers(412)
def activation_aliases():
    for dtype in FLOATS:
        for shape in ([2, 3], [0, 3], []):
            x = T(shape, dtype)
            grad = T(shape, dtype)
            weight = T([3] if shape else [1], dtype)
            broadcast_weight = T([1, 3] if shape else [], dtype)
            yield call("prelu", "cpu", self=x, weight=weight)
            yield call("_prelu_kernel", "cpu", self=x, weight=broadcast_weight)
            yield call("_prelu_kernel_backward", "cpu", grad_output=grad, self=x, weight=broadcast_weight)
            for name, opts in [
                ("threshold", dict(threshold=0.1, value=-1.0)),
                ("hardshrink", dict(lambd=0.35)),
                ("celu", dict(alpha=1.25)),
                ("selu", {}),
                ("elu", dict(alpha=1.25, scale=0.75, input_scale=1.5)),
            ]:
                yield call(name, "cpu", self=x, **opts)
                if name != "hardshrink":
                    yield call(name + "_", "cpu", self=x, **opts)
                if name not in ("selu", "celu"):
                    yield call(name + ".out", "cpu", self=x, out=T(shape, dtype), **opts)
            for name, opts in [
                ("hardshrink_backward", dict(grad_out=grad, self=x, lambd=0.35)),
                ("elu_backward", dict(grad_output=grad, alpha=1.25, scale=0.75, input_scale=1.5,
                                      is_result=False, self_or_result=x)),
            ]:
                yield call(name, "cpu", **opts)
                yield call(name + ".grad_input", "cpu", grad_input=T(shape, dtype), **opts)
        yield call("celu", "cpu", self=T([4], dtype), alpha=0.)
        yield call("prelu", "cpu", self=T([2, 3], dtype), weight=T([2], dtype))
        yield call("hardshrink", "cpu", self=T([2, 3], dtype) | {"stride": [1, 2]})
    yield call("threshold.out", "cpu", self=T([2, 3], "float32"), threshold=0., value=-1.,
               out=T([2, 3], "float64"))
    yield call("threshold", "cpu", self=T([2, 3], "int64"), threshold=0, value=-1)
    yield call("elu_backward", "cpu", grad_output=T([3]), alpha=-1., scale=1., input_scale=1.,
               is_result=True, self_or_result=T([3]))
    yield call("elu_backward", "cpu", grad_output=T([3]), alpha=1.25, scale=0.75, input_scale=1.5,
               is_result=True, self_or_result=T([3]))


@with_own_numbers(413)
def remaining_activations():
    for dtype in FLOATS:
        for shape in ([2, 4], [0, 4], []):
            x = T(shape, dtype)
            g = T(shape, dtype)
            for name, options in [
                ("hardsigmoid", {}), ("hardswish", {}), ("mish", {}),
                ("hardtanh", dict(min_val=-0.75, max_val=1.25)),
                ("softplus", dict(beta=1.25, threshold=2.0)), ("softshrink", dict(lambd=0.25)),
                ("relu6", {}),
            ]:
                yield call(name, "cpu", self=x, **options)
                if name not in ("softplus", "softshrink"):
                    yield call(name + "_", "cpu", self=x, **options)
                if name == "relu6":
                    continue
                yield call(name + ".out", "cpu", self=x, out=T(shape, dtype), **options)
                grad = {"grad_output": g}
                yield call(name + "_backward", "cpu", self=x, **grad, **options)
                if name not in ("hardswish", "mish"):
                    yield call(name + "_backward.grad_input", "cpu", self=x, grad_input=T(shape, dtype),
                               **grad, **options)
            yield call("infinitely_differentiable_gelu_backward", "cpu", grad=g, self=x)
            for op in ("_add_relu", "_add_relu_"):
                yield call(op + ".Tensor", "cpu", self=x, other=g, alpha=0.5)
                yield call(op + ".Scalar", "cpu", self=x, other=0.25, alpha=0.5)
            yield call("_add_relu.out", "cpu", self=x, other=g, alpha=0.5, out=T(shape, dtype))
            if not shape:
                continue
            half = T([shape[0], 2], dtype)
            yield call("glu", "cpu", self=x, dim=-1)
            yield call("glu.out", "cpu", self=x, dim=1, out=half)
            yield call("glu_backward", "cpu", grad_output=half, self=x, dim=1)
            yield call("glu_backward.grad_input", "cpu", grad_output=half, self=x, dim=1, grad_input=g)
            yield call("glu_jvp", "cpu", glu=half, x=x, dx=g, dim=1)
            yield call("glu_backward_jvp", "cpu", grad_x=g, grad_glu=half, x=x,
                       dgrad_glu=T([shape[0], 2], dtype), dx=T(shape, dtype), dim=1)
        yield call("glu", "cpu", self=T([2, 3], dtype), dim=-1)
        yield call("glu", "cpu", self=T([], dtype), dim=0)
        yield call("softshrink", "cpu", self=T([2, 3], dtype), lambd=-0.5)
        yield call("hardswish", "cpu", self=T([2, 3], dtype, "stepped"))


def activation_precision():
    # Activation.cpp computes the reciprocal in float before converting it to double.
    x = T([2, 4], "float64", value=[-3., -2., -1., 0., 1., 2., 3., 4.])
    grad = T([2, 4], "float64", value=[0.75, 1.5, -2., -1.25, -0.5, 0.25, 1., 1.75])
    yield call("hardsigmoid_backward", "cpu", grad_output=grad, self=x)
    out = T([2, 4], "float64") | {"offset": 4, "stride": [8, 1]}
    yield call("hardsigmoid_backward.grad_input", "cpu", grad_output=grad, self=x, grad_input=out)
    for dt in ["float32", "float64", "int64"]:
        out = T([0], dt) | {"offset": 1, "stride": [2]}
        yield call("_add_relu.out", "cpu", self=x, other=grad, alpha=0.5, out=out)
