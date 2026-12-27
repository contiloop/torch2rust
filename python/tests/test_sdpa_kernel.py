# SPDX-License-Identifier: BSD-3-Clause
"""SDPA backend state, dispatch, and restoration against the installed PyTorch."""

import pytest
import torch
import torch2rust
from compare import same


def flags(m):
    cuda = m.backends.cuda
    return [getattr(cuda, f"{name}_sdp_enabled")() for name in ("flash", "math", "mem_efficient", "cudnn")]


def dispatch(m):
    a = m.nn.attention
    b = a.SDPBackend
    x = (m.arange(48, dtype=m.float64) / 17).reshape(1, 2, 6, 4).requires_grad_()
    q = x[:, :, :3]
    def choice():
        return m._fused_sdp_choice(q, x, x)

    log = [flags(m), choice()]
    with a.sdpa_kernel([b.MATH, b.MATH], set_priority=True) as state:
        y = m.nn.functional.scaled_dot_product_attention(q, x, x)
        y.sum().backward()
        log.extend([state, flags(m), choice(), y, x.grad])
        try:
            with a.sdpa_kernel(b.FLASH_ATTENTION):
                log.extend([flags(m), choice(), m.nn.functional.scaled_dot_product_attention(q, x, x)])
                raise LookupError
        except LookupError:
            log.extend([flags(m), choice()])
    with a.sdpa_kernel([b.MATH, b.FLASH_ATTENTION], set_priority=True):
        log.extend([choice(), m._C._get_sdp_priority_order()])
    return log, flags(m), choice(), m._C._get_sdp_priority_order()


def test_dispatch():
    same(dispatch, works=True)


def parameters(m):
    a = m.nn.attention
    b = a.SDPBackend
    x = m.ones(1, 2, 3, 4)
    mask = m.ones(3, 3, dtype=m.bool)
    p = a.SDPAParams(x, x, x, mask, 0.25, True, False)
    return (
        [(k, v.name, v.value, int(v), repr(v), str(v), b(int(v)) == v, v == int(v))
         for k, v in b.__members__.items()],
        p.query is x, p.key is x, p.value is x, p.attn_mask is mask, p.dropout, p.is_causal,
        p.enable_gqa, a.can_use_flash_attention(p), a.can_use_efficient_attention(p),
        a.SDPAParams is m.backends.cuda.SDPAParams, b is m.backends.cuda.SDPBackend,
        a.WARN_FOR_UNFUSED_KERNELS,
    )


def test_params():
    same(parameters, works=True)


def invalid(m, case):
    a = m.nn.attention
    b = a.SDPBackend
    x = m.ones(1, 2, 3, 4)
    if case == "params":
        return a.SDPAParams(x, x, 1, None, 0., False, False)
    if case == "readonly":
        p = a.SDPAParams(x, x, x, None, 0., False, False)
        p.query = x
        return p
    if case == "enum":
        return b("MATH")
    if case == "probe":
        return a.can_use_flash_attention(x)
    arg = {"tuple": (b.MATH,), "none": None, "empty": [], "efficient": b.EFFICIENT_ATTENTION,
           "string": ["bad"], "priority": ["bad"], "rank": b.FLASH_ATTENTION,
           "dropout": b.FLASH_ATTENTION, "error": b.ERROR}[case]
    with a.sdpa_kernel(arg, set_priority=case == "priority"):
        if case == "rank":
            x = x[0]
        return m.nn.functional.scaled_dot_product_attention(x, x, x, dropout_p=0.2 if case == "dropout" else 0.)


@pytest.mark.parametrize("case", "params readonly enum probe tuple none empty efficient string priority rank dropout error".split())
def test_invalid(case):
    before = flags(torch2rust)
    with pytest.raises(Exception) as exc:
        invalid(torch, case)
    with pytest.raises(type(exc.value)):
        invalid(torch2rust, case)
    assert flags(torch2rust) == before


def registry(m):
    a = m.nn.attention
    events = []
    class Handle:
        def remove(self):
            events.append("remove")

    def install():
        events.append("install")
        return Handle()

    def snapshot():
        return a.list_flash_attention_impls(), a.current_flash_attention_impl()

    log = [snapshot()]
    a.register_flash_attention_impl("test_custom", register_fn=install)
    try:
        a.activate_flash_attention_impl("test_custom")
        log.append(snapshot())
        a.restore_flash_attention_impl()
        log.append(snapshot())
        with pytest.raises(ValueError):
            a.activate_flash_attention_impl("not_registered")
    finally:
        a._registry._FLASH_ATTENTION_IMPLS.pop("test_custom", None)
    return log, events


def test_registry():
    same(registry, works=True)


def masked_choice(m):
    a = m.nn.attention
    b = a.SDPBackend
    x = m.ones(1, 1, 3, 4)
    mask = m.ones(3, 3, dtype=m.bool)

    @a.sdpa_kernel(b.FLASH_ATTENTION)
    def fused():
        return m.nn.functional.scaled_dot_product_attention(x, x, x, mask, is_causal=True)

    with a.sdpa_kernel(b.MATH):
        with pytest.raises(RuntimeError):
            m.nn.functional.scaled_dot_product_attention(x, x, x, mask, is_causal=True)
        outputs = fused(), fused()
        after = flags(m)
        m.backends.cuda.enable_flash_sdp(True)
        changed = m._fused_sdp_choice(x, x, x)
    return outputs, after, changed, flags(m)


def test_masked_choice():
    same(masked_choice, works=True)


def test_flag_type():
    for m in (torch, torch2rust):
        with pytest.raises(RuntimeError):
            m.backends.cuda.enable_math_sdp(1)
