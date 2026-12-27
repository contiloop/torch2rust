# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch
import torch2rust


def exercise(lib):
    fw = lib.autograd.forward_ad
    x = lib.tensor([0.2, 0.4], dtype=lib.float64, requires_grad=True)
    t = lib.tensor([0.7, -0.3], dtype=lib.float64)
    with fw.dual_level() as level:
        dual = fw.make_dual(x, t, level=level)
        with pytest.raises(RuntimeError):
            fw.enter_dual_level()
        assert fw.unpack_dual(dual).tangent is t
        result = fw.unpack_dual(dual.exp())
        dx, = lib.autograd.grad(result.tangent.sum(), x)
    assert fw.unpack_dual(dual).tangent is None
    return result.primal.tolist(), result.tangent.tolist(), dx.tolist()


def test_forward_ad():
    for actual, expected in zip(exercise(torch2rust), exercise(torch)):
        assert actual == pytest.approx(expected, rel=1e-7, abs=1e-7)


def test_inference_and_views():
    for lib in (torch, torch2rust):
        fw = lib.autograd.forward_ad
        x = lib.tensor([1.0, 2.0, 3.0])
        with fw.dual_level():
            v = x.clone()
            dual = fw.make_dual(x, v)
            dual[1:].mul_(2)
            assert fw.unpack_dual(dual).tangent.tolist() == v.tolist()
            assert fw.unpack_dual(dual.detach()).tangent is None
            with lib.inference_mode():
                y = dual.exp()
                assert lib.is_inference(y) and y.is_inference()
                assert fw.unpack_dual(y).tangent is None


def test_tangent_on_an_existing_view():
    def run(lib):
        fw = lib.autograd.forward_ad
        x = lib.arange(4, dtype=lib.float32)
        with fw.dual_level():
            sibling = x[::2]
            view = x[1:]
            view.copy_(fw.make_dual(lib.tensor([1., 3., 4.]), lib.tensor([2., 5., 8.])))
            return [fw.unpack_dual(y).tangent.tolist() for y in (x, sibling, view)]
    assert run(torch2rust) == run(torch)


def test_complex_tangents():
    def run(lib):
        fw = lib.autograd.forward_ad
        with fw.dual_level():
            x = lib.tensor([1.0 + 2j, -1.0 + 3j], dtype=lib.complex128)
            v = lib.tensor([2.0 - 1j, 3.0 + 1j], dtype=lib.complex128)
            z = fw.make_dual(x, v)
            return [fw.unpack_dual(y).tangent.tolist() for y in (z * z, z.exp(), z.abs(), z.conj())]

    for actual, expected in zip(run(torch2rust), run(torch)):
        assert actual == pytest.approx(expected, rel=1e-7, abs=1e-7)


@pytest.mark.parametrize("name", ["addcdiv", "addcdiv_", "addcmul", "addcmul_"])
@pytest.mark.parametrize("value", [1., 2, 0.5])
def test_scalar_zero_tangent_promotion(name, value):
    def run(m):
        fw = m.autograd.forward_ad
        with fw.dual_level():
            x = m.tensor(0.75)
            t = fw.make_dual(m.tensor(2.), m.tensor(1.))
            result = getattr(x, name)(t, m.tensor(2.), value=value)
            tangent = fw.unpack_dual(result).tangent
            return str(tangent.dtype), tangent.item()

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("dual_first", [False, True])
@pytest.mark.parametrize("requires_grad", [(True, False), (False, True), (True, True)])
def test_product_with_one_tangent(dual_first, requires_grad):
    from compare import same

    def run(m):
        fw = m.autograd.forward_ad
        x = m.tensor([1.0, float("inf")], requires_grad=requires_grad[0])
        factor = m.tensor([2.0, -0.5], requires_grad=requires_grad[1])
        with fw.dual_level():
            dual = fw.make_dual(x, m.tensor([3.0, 4.0]))
            result = dual * factor if dual_first else factor * dual
            tangent = fw.unpack_dual(result).tangent
            inputs = [v for v in (x, factor) if v.requires_grad]
            grads = m.autograd.grad(tangent.sum(), inputs, allow_unused=True)
        return tangent, grads

    same(run, works=True)
