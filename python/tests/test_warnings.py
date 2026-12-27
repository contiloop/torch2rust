# SPDX-License-Identifier: BSD-3-Clause
import warnings

import pytest
import torch
import torch2rust


def numpy_readonly(m):
    import numpy as np

    array = np.ones(1)
    array.flags.writeable = False
    m.from_numpy(array)
    m.from_numpy(array)


def invalid_mask(m):
    with pytest.raises(IndexError):
        m.ones(2)[m.ones(3, dtype=m.uint8)]


def attention(m):
    x = m.ones(2, 1, 4)
    m.nn.MultiheadAttention(4, 2)(
        x, x, x, attn_mask=m.zeros(2, 2), key_padding_mask=m.zeros(1, 2, dtype=m.bool)
    )


def encoder(m):
    layer = m.nn.TransformerEncoderLayer(4, 2)
    m.nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)(
        m.ones(2, 1, 4), mask=m.zeros(2, 2), src_key_padding_mask=m.zeros(1, 2, dtype=m.bool)
    )


def grad_layout(m):
    x = m.ones(2, 3, requires_grad=True)
    x.grad = m.zeros(3, 2).t()
    x.sum().backward()


def grad_legacy(m):
    x = m.ones(1, requires_grad=True)
    m.autograd.grad(x * x, x, only_inputs=False)
    m.autograd.backward(x * x, grad_variables=m.ones(1))


def backward(m):
    x = m.ones(1, requires_grad=True)
    (x * x).sum().backward(create_graph=True)
    x.grad = None


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.nn.functional.softmax(m.ones(2)),
        lambda m: m.nn.functional.log_softmax(m.ones(2)),
        lambda m: m.nn.MSELoss()(m.ones(2), m.ones(1)),
        lambda m: m.nn.functional.l1_loss(m.ones(2), m.ones(1)),
        lambda m: m.std(m.ones(1)),
        lambda m: m.var(m.ones(1)),
        lambda m: m.add(m.ones(2), m.ones(2), out=m.empty(1)),
        lambda m: m.arange(2, out=m.empty(1)),
        lambda m: m.where(m.ones(2, dtype=m.uint8), m.ones(2), m.zeros(2)),
        lambda m: m.ones(2)[m.ones(2, dtype=m.uint8)],
        lambda m: m.ones(1).expand(2).masked_fill_(m.ones(2, dtype=m.bool), 1),
        lambda m: m.ones(1).expand(2).index_put_((m.tensor([0]),), m.ones(1)),
        lambda m: m.nn.init.kaiming_uniform_(m.empty(0, 2)),
        lambda m: m.nn.init.kaiming_normal_(m.empty(0, 2)),
        lambda m: m.nn.TransformerEncoder(m.nn.TransformerEncoderLayer(4, 2), 1),
        lambda m: m.utils.data.random_split(range(1), [0.5, 0.5]),
        lambda m: m.optim.SGD([m.ones(1)] * 2, lr=0.1),
        lambda m: (m.ones(1, requires_grad=True) * 2).grad,
        lambda m: m.ones(1).T,
        lambda m: m.ones(()).T,
        lambda m: m.ones(()).H,
        lambda m: m.ones(()).mT,
        lambda m: m.ones(()).mH,
        lambda m: m.nn.Identity().to(m.complex64),
        lambda m: float(m.ones(1, requires_grad=True)),
        lambda m: m.nn.LogSoftmax()(m.ones(2)),
        numpy_readonly,
        invalid_mask,
        attention,
        encoder,
        lambda m: m.nn.functional.conv2d(m.ones(1, 1, 4, 4), m.ones(1, 1, 2, 2), padding="same"),
        lambda m: m.empty(2, dtype=m.float16).random_(-35000, 35000),
        lambda m: m.ones(2).scatter(0, m.tensor([0]), m.ones(1), reduce="add"),
        lambda m: m.nn.functional.mse_loss(m.ones(2), m.ones(2), reduction="elementwise_mean"),
        lambda m: m.utils.data.DataLoader(range(1), num_workers=10000),
        lambda m: m.nn.TransformerEncoderLayer(4, 2)(
            m.ones(2, 1, 4), src_mask=m.zeros(2, 2), src_key_padding_mask=m.zeros(1, 2, dtype=m.bool)
        ),
        grad_layout,
        grad_legacy,
        lambda m: m.nn.Linear(2, 2, device="meta").load_state_dict(m.nn.Linear(2, 2).state_dict()),
        pytest.param(
            lambda m: iter(m.utils.data.DataLoader(range(1), pin_memory=True, pin_memory_device="cpu")),
            marks=pytest.mark.skipif(
                torch.backends.mps.is_available() != torch2rust.backends.mps.is_available(),
                reason="The pinning warning depends on whether the library detects MPS",
            ),
            id="pin_memory_device",
        ),
        backward,
    ],
)
def test_warnings(call):
    def observe(m):
        previous = m.is_warn_always_enabled()
        m.set_warn_always(True)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                call(m)
            assert caught
            return [(w.category, str(w.message).split(" (Triggered internally at")[0]) for w in caught]
        finally:
            m.set_warn_always(previous)

    assert observe(torch) == observe(torch2rust)


def test_filters():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch2rust.ones(1).std()
        assert caught[0].filename == __file__
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="degrees of freedom"):
            torch2rust.ones(1).std()


def test_fork():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os, warnings, torch2rust as m
x = m.ones(1)
pid = os.fork()
if pid == 0:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x.std()
        os._exit(0 if len(caught) == 1 else 1)
assert os.waitpid(pid, 0)[1] == 0
""",
        ],
        timeout=30,
        check=True,
    )


@pytest.mark.parametrize("value", [1, None, "no"])
def test_warn_always_requires_bool(value):
    with pytest.raises(RuntimeError) as expected:
        torch.set_warn_always(value)
    with pytest.raises(type(expected.value)) as actual:
        torch2rust.set_warn_always(value)
    assert str(actual.value) == str(expected.value)


def test_warn_always_bypasses_once():
    def counts(m):
        previous = m.is_warn_always_enabled()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = []
                for flag in [True, True, False, False, True]:
                    m.set_warn_always(flag)
                    assert m.is_warn_always_enabled() is flag
                    m.ones(()).mH
                    result.append(len(caught))
                return result
        finally:
            m.set_warn_always(previous)

    assert counts(torch) == counts(torch2rust)
