# SPDX-License-Identifier: BSD-3-Clause
"""Compare the Python slots as well as the generated operators on each device."""

import operator
import platform

import pytest
import torch

import torch2rust
from compare import both_have_mps


DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not both_have_mps(), reason="MPS required in both packages"))]
INTEGERS = ["uint8", "int8", "int16", "int32", "int64"]
FLOATS = ["float16", "bfloat16", "float32", "float64"]


def on_cpu(function, *args, **kwargs):
    """Use PyTorch CPU values for CUDA kernels absent from PyTorch MPS."""
    tensors = [x.cpu() if isinstance(x, torch.Tensor) else x for x in args]
    return function(*tensors, **kwargs).to("mps")


def compare(run, *, reference=None):
    try:
        expected = run(torch) if reference is None else reference()
    except (RuntimeError, TypeError) as error:
        with pytest.raises(type(error)) as caught:
            run(torch2rust)
        assert caught.type is type(error)
        return
    actual = run(torch2rust)
    assert actual.dtype == getattr(torch2rust, str(expected.dtype).split(".")[-1])
    assert actual.device.type == expected.device.type
    values = torch.tensor(actual.cpu().tolist(), dtype=expected.dtype)
    tolerance = {}
    if expected.dtype in (torch.float32, torch.complex64) and expected.device.type == "mps":
        tolerance = {"rtol": 1e-4, "atol": 1e-4}
    expected = expected.cpu()
    if expected.is_complex() and expected.dtype != torch.complex32:
        # The distance between two infinite numbers is NaN even if they are equal, so that a difference of one
        # unit in the last place of the finite part would fail. Compare the parts of these with the same limits.
        infinite = expected.isinf()
        torch.testing.assert_close(
            torch.view_as_real(values[infinite]), torch.view_as_real(expected[infinite]), equal_nan=True, **tolerance
        )
        values, expected = values[~infinite], expected[~infinite]
    torch.testing.assert_close(values, expected, equal_nan=True, **tolerance)
    if expected.is_floating_point():
        zeros = expected.cpu() == 0
        assert torch.equal(values[zeros].signbit(), expected.cpu()[zeros].signbit())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", INTEGERS + FLOATS)
def test_signed_division(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects float64")
    if dtype in FLOATS:
        values = [-0.0, 0.0, -5.25, 5.25, -4.0, 4.0, float("inf"), -float("inf"), float("nan")]
    else:
        info = torch.iinfo(getattr(torch, dtype))
        values = [info.min, info.max, 0, 1, 2, 7]
        if dtype != "uint8":
            values.extend([-1, -2, -7])

    def tensor(m):
        return m.tensor(values, dtype=getattr(m, dtype), device=device)

    for divisor in ([2, 0] if dtype == "uint8" else [-2, 2, 0]) + ([float("inf")] if dtype in FLOATS else []):
        for op in (operator.floordiv, operator.mod, operator.ifloordiv, operator.imod):
            def run(m):
                a = tensor(m)
                result = op(a, divisor)
                if op in (operator.ifloordiv, operator.imod):
                    assert result is a
                return result
            compare(run)
        compare(lambda m: m.fmod(tensor(m), divisor))
        for mode in ("trunc", "floor", None):
            compare(lambda m: m.divide(tensor(m), divisor, rounding_mode=mode))
    # On x86 PyTorch's native signed division can trap on MIN / -1.
    if dtype != "uint8" and platform.machine() == "arm64":
        compare(lambda m: tensor(m) // -1)
        compare(lambda m: tensor(m) % -1)
    for op in (operator.floordiv, operator.mod, operator.sub):
        compare(lambda m: op(3, tensor(m)))
    for name in ("frac", "trunc", "fix"):
        compare(lambda m: getattr(m, name)(tensor(m)))
    compare(lambda m: divmod(tensor(m), 2))


@pytest.mark.parametrize("device", DEVICES)
def test_zero_divisors(device):
    types = INTEGERS + FLOATS + ["uint16", "uint32", "uint64", "bool", "complex32", "complex64", "complex128"]
    if device == "mps":
        types = [t for t in types if t not in ("float64", "complex128")]
    for left in types:
        for right in types:
            for op in ("floor_divide", "remainder", "fmod", "floor", "trunc", None):
                def run(m):
                    a = m.tensor([1], dtype=getattr(m, left), device=device)
                    b = m.tensor([0], dtype=getattr(m, right), device=device)
                    if op in ("floor", "trunc", None):
                        return m.div(a, b, rounding_mode=op)
                    return getattr(m, op)(a, b)
                compare(run)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", INTEGERS + ["bool", "uint16", "uint32", "uint64"])
def test_bits(dtype, device):
    def tensor(m):
        return m.tensor([0, 1, 2, 7], dtype=getattr(m, dtype), device=device)

    for op in (operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift):
        compare(lambda m: op(tensor(m), tensor(m)))
        compare(lambda m: op(tensor(m), 1))
        compare(lambda m: op(1, tensor(m)))
    compare(lambda m: ~tensor(m))
    compare(lambda m: m.logical_xor(tensor(m), tensor(m)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", INTEGERS + FLOATS + ["bool", "uint16", "uint32", "uint64"])
def test_classification(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects float64")
    values = [0, 1, 2, 7]
    if dtype in FLOATS:
        values += [-0.0, -2.0, float("inf"), -float("inf"), float("nan")]
    elif dtype.startswith("int"):
        values += [-1, -12, torch.iinfo(getattr(torch, dtype)).min]

    def tensor(m):
        return m.tensor(values, dtype=getattr(m, dtype), device=device)

    for name in ("signbit", "isinf", "isposinf", "isneginf"):
        compare(lambda m: getattr(m, name)(tensor(m)))
    for name in ("gcd", "lcm", "hypot", "heaviside", "fmin", "fmax"):
        def run(m):
            a = tensor(m)
            b = m.tensor([3], dtype=getattr(m, dtype), device=device)
            if m is torch and device == "mps" and name in ("lcm", "heaviside"):
                return on_cpu(getattr(m, name), a, b)
            return getattr(m, name)(a, b)
        compare(run)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", FLOATS + ["complex32", "complex64", "complex128"])
def test_transcendental(dtype, device):
    if device == "mps" and dtype in ("float64", "complex128"):
        pytest.skip("MPS rejects double precision")
    values = [-2.25, -1.0, -0.5, -0.0, 0.0, 0.2, 0.75, 1.0, 1.25, 2.5]
    if dtype.startswith("complex"):
        values = [complex(x, y) for x in values for y in (-0.5, 0.0, 0.25)]
    else:
        values += [float("inf"), -float("inf"), float("nan")]
    for name in "acos asin atan acosh asinh atanh sinh cosh tan exp2 expm1 log2 log10 deg2rad rad2deg sinc".split():
        def run(m):
            return getattr(m, name)(m.tensor(values, dtype=getattr(m, dtype), device=device))

        reference = None
        if device == "mps" and name in ("acos", "asin", "sinc") and dtype.startswith("complex"):
            # MPS returns pi for acos(1+0j), whose cosine is -1. At -2+0j
            # its asin has positive real part, so its sine is +2. Use the
            # principal branch computed by PyTorch in complex128 on CPU.
            # MPS also returns zero for complex sinc(0). The limit is one
            # because sin(t) = t + O(t**3).
            def reference():
                a = torch.tensor(values, dtype=getattr(torch, dtype))
                return getattr(torch, name)(a.to(torch.complex128)).to(a.dtype).to(device)

        if device == "mps" and dtype == "complex32" and name in ("log2", "log10"):
            # PyTorch rounds both dot products in half precision on MPS.
            # At 70 decimal digits mpmath gives log2(2.5)=1.32192809488736,
            # MPS 1.32421875 (error 0.00229, limit 0.00133). For log10(-2.25-0.5j)
            # the error is 0.00211 against 0.362649471529-1.269409637285j
            # (limit 0.00133). Keep the device result at the singularity.
            def reference():
                x = torch.tensor(values, dtype=torch.complex32)
                exact = getattr(torch, name)(x.to(torch.complex128)).to(x.dtype)
                return torch.where(x.abs() == 0, run(torch).cpu().to(torch.complex64),
                                   exact.to(torch.complex64)).to(x.dtype).to(device)

        compare(run, reference=reference)


@pytest.mark.skipif(not torch2rust.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_inverse_trig_principal_branch():
    # For x = 1 the only principal value of acos is zero. For x = -2,
    # sin(asin(x)) must equal x, even though the inverse is complex.
    a = torch.tensor([1, -2], dtype=torch.complex64)
    b = torch2rust.tensor([1, -2], dtype=torch2rust.complex64, device="mps")
    assert b.acos().cpu().tolist()[0] == a.acos().tolist()[0]
    torch.testing.assert_close(torch.tensor(b.asin().sin().cpu().tolist()), a)


@pytest.mark.parametrize("name", ["acosh_", "asinh_", "atanh_"])
def test_inplace_inverse_hyperbolic(name):
    def run(m):
        a = m.tensor([0.5, 2.0], requires_grad=True)
        getattr(a.clone(), name)().sum().backward()
        return a.grad

    compare(run)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", FLOATS + ["int32"])
def test_special(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects double precision")

    def x(m):
        return m.tensor([-2, -1, -0.5, 0.0, 0.2, 0.75, 1, 2], dtype=getattr(m, dtype), device=device)

    for name in "erf erfc erfinv erfcx expit expm1 exp2 sinc log1p ndtr ndtri log_ndtr entr round".split():
        def unary(m):
            f = getattr(m.special, name)
            return on_cpu(f, x(m)) if m is torch and device == "mps" and name in ("ndtri", "log_ndtr") else f(x(m))
        compare(unary)
    for name in [*(p + "chebyshev_polynomial_" + k for p in ("", "shifted_") for k in "tuvw"),
                 "hermite_polynomial_h", "hermite_polynomial_he", "legendre_polynomial_p", "laguerre_polynomial_l"]:
        def polynomial(m, left):
            args = (0.25, x(m)) if left else (x(m), 3)
            f = getattr(m.special, name)
            if m is torch and device == "mps" and name.startswith(("legendre", "laguerre")):
                return on_cpu(f, *args)
            return f(*args)
        compare(lambda m: polynomial(m, False))
        compare(lambda m: polynomial(m, True))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", FLOATS + ["int32"])
def test_logarithms(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects double precision")

    def args(m):
        values = [-1, 0, 1, 2] if dtype == "int32" else [-2, -0.0, 0.0, 0.25, 0.75, 1, float("inf"), -float("inf"), float("nan")]
        a = m.tensor(values, dtype=getattr(m, dtype), device=device)
        return a, m.tensor([1], dtype=getattr(m, dtype), device=device)

    for name in ("logaddexp", "logaddexp2", "copysign", "xlogy", "nextafter", "ldexp"):
        compare(lambda m: getattr(m, name)(*args(m)))
    compare(lambda m: m.special.xlog1py(*args(m)))
    compare(lambda m: m.logit(args(m)[0], eps=0.1))
    compare(lambda m: m.nan_to_num(args(m)[0]))


@pytest.mark.parametrize("inplace", [True, False])
def test_nextafter_backward(inplace):
    def run(m):
        a = m.tensor([1.0], requires_grad=True)
        b = m.tensor([2.0], requires_grad=True)
        y = a.clone().nextafter_(b) if inplace else m.nextafter(a, b)
        y.sum().backward()
        return a.grad

    compare(run)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", FLOATS)
def test_gamma_functions(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects double precision")

    def x(m):
        return m.tensor([0.75, 1.25, 1.75, 2.25, 3.25, 6.5], dtype=getattr(m, dtype), device=device)

    for name in "digamma gammaln psi i0 i0e i1 i1e".split():
        compare(lambda m: getattr(m.special, name)(x(m)))
    for n in (0, 1, 2, 3):
        compare(lambda m: m.special.polygamma(n, x(m)))
    compare(lambda m: m.special.multigammaln(x(m), 2))
    for name in ("gammainc", "gammaincc", "zeta"):
        compare(lambda m: getattr(m.special, name)(x(m) + 1, x(m)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", FLOATS + ["int32", "int64", "bool"])
def test_membership_hash_and_frexp(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects double precision")

    def x(m):
        return m.tensor([[0, -1, 1], [2, 3, -2]], device=device, dtype=getattr(m, dtype)).t()

    compare(lambda m: m.isin(x(m), x(m)[0], invert=True))
    compare(lambda m: m.isin(x(m), 1))
    compare(lambda m: m.isin(2, x(m)))
    compare(lambda m: on_cpu(m.hash_tensor, x(m), dim=[1]) if m is torch and device == "mps" else m.hash_tensor(x(m), dim=[1]))
    for index in (0, 1):
        compare(lambda m: m.frexp(x(m).cpu())[index].to(device) if m is torch else m.frexp(x(m))[index])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", FLOATS)
def test_bessel(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects double precision")
    values = [-2., -0.5, 0., 0.5, 1., 2., 3., 5., 5.5, 8., 12., 17.]
    for name in ("airy_ai", "bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1", "modified_bessel_i0", "modified_bessel_i1",
                 "modified_bessel_k0", "modified_bessel_k1", "scaled_modified_bessel_k0", "scaled_modified_bessel_k1",
                 "spherical_bessel_j0"):
        reference = None
        if device == "mps" and (name == "airy_ai" or (name == "bessel_j0" and dtype in ("float16", "bfloat16"))):
            # PyTorch has no MPS airy_ai. Its half-precision J0 loses
            # accuracy near roots. At 5.5, mpmath at 68 digits gives
            # -0.006843869417819197, MPS half -0.0067634583 and bfloat16
            # -0.005432129. The errors exceed 1.68e-5 and 1.20e-4 respectively.
            def reference():
                a = torch.tensor(values, dtype=getattr(torch, dtype))
                return getattr(torch.special, name)(a.double()).to(a.dtype).to(device)

        if device == "mps" and dtype == "float16" and name == "modified_bessel_i0":
            # At 12, I0 is 18948.925349... (mpmath at 68 digits).
            # MPS overflows an intermediate exp(12) in half precision.
            def reference():
                return torch.special.modified_bessel_i0(torch.tensor(values, dtype=torch.float64)).half().to(device)

        compare(lambda m: getattr(m.special, name)(m.tensor(values, dtype=getattr(m, dtype), device=device)),
                reference=reference)


@pytest.mark.parametrize("device", DEVICES)
def test_ldexp_extreme_integer_exponents(device):
    def run(m, where):
        x = m.tensor([0.0, 1.0, 0.125, 1e34, 1e-34], device=where)
        n = m.tensor([200, 0, 128, -190, 150], dtype=m.int32, device=where)
        return m.ldexp(x, n)

    # The PyTorch MPS path raises an internal assertion on integral exponents.
    compare(lambda m: run(m, device), reference=lambda: run(torch, "cpu").to(device))

@pytest.mark.parametrize("requires_grad", [True, False])
def test_conjugate_copy(requires_grad):
    def run(m):
        a = m.tensor([1 + 2j, 3 - 1j], requires_grad=requires_grad)
        b = m._conj_copy(a)
        a.zero_()
        return b

    compare(run)
