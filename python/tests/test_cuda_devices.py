# SPDX-License-Identifier: BSD-3-Clause
"""Several GPUs of NVIDIA: which ones a program sees, copies between them, and training on another one than the
first. A machine needs two for most of it."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch2rust
from compare import MODULES
from examples import example, network, optimizer_of

HAS_ONE = torch.cuda.is_available() and torch2rust.cuda.is_available()
one_gpu = pytest.mark.skipif(not HAS_ONE, reason="there is no GPU of NVIDIA, or it is not switched on")
two_gpus = pytest.mark.skipif(not HAS_ONE or torch.cuda.device_count() < 2, reason="there are not two GPUs of NVIDIA")

VISIBLE = """
import json, sys
import torch, torch2rust

def look(m):
    count = m.cuda.device_count()
    # A driver that was asked once keeps its answer, so the count comes first.
    return [count, m.cuda.is_available(), [m.cuda.get_device_properties(i).name for i in range(count)]]

result = [look(m) for m in (torch, torch2rust)]
# Memory that torch2rust takes from its first GPU is missing on the first one of PyTorch.
if result[1][0]:
    free = [torch.cuda.mem_get_info(i)[0] for i in range(result[0][0])]
    x = torch2rust.zeros(1 << 28, device="cuda:0")
    torch2rust.cuda.synchronize()
    after = [torch.cuda.mem_get_info(i)[0] for i in range(result[0][0])]
    lost = [a - b for a, b in zip(free, after)]
    result.append(lost.index(max(lost)))
print(json.dumps(result))
"""


@one_gpu
@pytest.mark.parametrize("visible", ["0", "1", "0,1", "1,0", "", "-1", "0,-1,1", "7", "0,7,1"])
def test_visible_devices(visible):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": visible}
    done = subprocess.run([sys.executable, "-c", VISIBLE], env=environment, capture_output=True, text=True, timeout=240, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    expected, actual, *first = json.loads(done.stdout.splitlines()[-1])
    assert actual == expected
    assert first in ([], [0])


@two_gpus
def test_the_current_device_decides_where_tensors_go(m):
    assert m.cuda.current_device() == 0
    with m.cuda.device(1):
        assert m.cuda.current_device() == 1
        x = m.arange(4.0, device="cuda")
        assert str(x.device) == str(m.ones(2).cuda().device) == "cuda:1"
        with m.cuda.device("cuda:0"):
            assert str(m.ones(1, device="cuda").device) == "cuda:0"
        assert m.cuda.current_device() == 1
        # Results stay with their arguments.
        assert str((x + 1).device) == str(m.zeros_like(x).device) == "cuda:1"
    with pytest.raises(KeyError), m.cuda.device(1):
        raise KeyError
    assert m.cuda.current_device() == 0
    assert str((x * 2).sum().device) == "cuda:1"
    with m.cuda.device_of(x):
        assert m.cuda.current_device() == 1
    with pytest.raises((RuntimeError, AssertionError)):
        m.cuda.set_device(m.cuda.device_count())


@two_gpus
def test_tensors_on_two_devices_are_an_error(m):
    a, b = m.ones(3, 3, device="cuda:0"), m.ones(3, 3, device="cuda:1")
    calls = [
        lambda: a + b, lambda: a @ b, lambda: m.cat([a, b]), lambda: a.add_(b), lambda: m.where(a > 0, a, b),
        lambda: m.nn.functional.linear(a, b), lambda: m.nn.functional.mse_loss(a, b),
        lambda: a.index_select(0, m.tensor([1], device="cuda:1")),
        lambda: m.nn.Linear(3, 3).to("cuda:1")(a),
    ]  # fmt: skip
    for call in calls:
        with pytest.raises(RuntimeError):
            call()
    assert a.tolist() == b.tolist()


@two_gpus
@pytest.mark.parametrize("dtype", ["bool", "uint8", "int16", "int64", "float16", "bfloat16", "float32", "float64", "complex64", "complex128"])
def test_copies_between_devices(dtype):
    def run(m):
        x = m.arange(24).reshape(2, 3, 4).to(getattr(m, dtype))
        first = x.to("cuda:0")
        views = [first, first.transpose(0, 2), first[:, 1:, ::2], first[0, 0, 0], first[:, :0], first[:1].expand(3, 3, 4)]
        moved = [view.to("cuda:1") for view in views]
        assert all(str(y.device) == "cuda:1" for y in moved)
        # Into a part of a tensor, with another type.
        target = m.zeros(4, 3, 4, dtype=m.float32 if not x.is_complex() else m.complex64, device="cuda:1")
        target[1::2].copy_(first)
        back = [y.to("cuda:0") for y in moved] + [target.cpu()]
        return [[list(y.shape), list(y.stride()), y.cpu().tolist()] for y in (*moved, *back)]

    assert run(torch2rust) == run(torch)


@two_gpus
def test_a_gradient_goes_back_to_the_device_of_its_leaf(m):
    x = m.arange(6.0, device="cuda:0", requires_grad=True)
    w = m.ones(6, device="cuda:1", requires_grad=True)
    ((x * 2).to("cuda:1") * w).sum().backward()
    assert str(x.grad.device) == "cuda:0" and x.grad.tolist() == [2.0] * 6
    assert str(w.grad.device) == "cuda:1" and w.grad.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]


@two_gpus
def test_each_device_has_its_own_random_numbers_and_memory(m):
    m.cuda.manual_seed_all(5)
    state = m.cuda.get_rng_state(0)
    a = m.rand(4, device="cuda:1").tolist()
    assert m.cuda.get_rng_state(0).tolist() == state.tolist()
    m.cuda.manual_seed_all(5)
    m.rand(100, device="cuda:0")
    assert m.rand(4, device="cuda:1").tolist() == a
    before = [m.cuda.memory_allocated(i) for i in range(2)]
    x = m.zeros(1 << 20, device="cuda:1")
    after = [m.cuda.memory_allocated(i) for i in range(2)]
    assert after[0] == before[0] and after[1] - before[1] == x.numel() * 4


def training_inputs(module, name, steps, device):
    program = example(name, module)
    module.manual_seed(0)
    if name == "char_gpt":
        model = program.GPT(65).to(device)
        data = module.randint(65, (steps, program.BATCH_SIZE, program.CONTEXT + 1))
        batches = [(x[:, :-1], x[:, 1:]) for x in data]
    else:
        model = network(name, module).to(device)
        # mnist_mlp.read gives the first linear layer one row per image.
        batches = [(module.randn(64, 28 * 28), module.randint(10, (64,))) for _ in range(steps)]
    return program, model, batches


@pytest.mark.parametrize("name", ["mnist_mlp", "char_gpt"])
def test_second_device_training_inputs_on_cpu(name):
    # Exercise the exact batches with PyTorch before a two-device run.
    program, model, [(x, y)] = training_inputs(torch, name, 1, "cpu")
    loss = program.train_step(model, optimizer_of(name, model, torch), x, y)
    assert torch.isfinite(loss) and all(p.grad is not None for p in model.parameters())


@two_gpus
@pytest.mark.parametrize("name, steps", [("mnist_mlp", 20), ("char_gpt", 6)])
def test_training_on_the_second_device(name, steps):
    results = []
    for module in MODULES:
        used = module.cuda.memory_allocated(0)
        program, model, batches = training_inputs(module, name, steps, "cuda:1")
        optimizer = optimizer_of(name, model, module)
        losses = [program.train_step(model, optimizer, x.to("cuda:1"), y.to("cuda:1")) for x, y in batches]
        assert all(str(p.device) == "cuda:1" == str(p.grad.device) for p in model.parameters())
        assert module.cuda.memory_allocated(0) == used
        results.append([loss.item() for loss in losses])
    np.testing.assert_allclose(results[1], results[0], rtol=1e-3)


@one_gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("masked,p", [(True, 0.0), (False, 0.0), (False, 1.0), (False, 1.25)])
def test_attention_layout_and_dropout(dtype, masked, p):
    def run(m):
        x = m.ones((2, 3, 4, 16), dtype=getattr(m, dtype), device="cuda")
        mask = m.ones((4, 4), dtype=m.bool, device="cuda") if masked else None
        return m.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=mask, dropout_p=p)

    try:
        expected = run(torch)
    except RuntimeError as error:
        with pytest.raises(type(error)):
            run(torch2rust)
    else:
        actual = run(torch2rust)
        assert actual.stride() == expected.stride()
        assert actual.dtype == getattr(torch2rust, dtype)
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


@one_gpu
@pytest.mark.parametrize("source,destination", [("cpu", "cuda"), ("cuda", "cpu"), ("cuda", "cuda")])
def test_integer_mean_validates_device_before_zero_fill(source, destination):
    def run(m):
        x = m.ones((2, 3), device=source)
        out = m.ones(2, dtype=m.int32, device=destination)
        try:
            m.mean(x, dim=1, out=out)
        except RuntimeError as error:
            return type(error), out.tolist()
        return None, out.tolist()

    assert run(torch2rust) == run(torch)


@one_gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("width,p", [(13, 0.0), (13, 0.25), (13, 1.0), (13, 1.25), (16, 0.25)])
@pytest.mark.parametrize("transpose", [False, True])
def test_flash_attention_padding_and_seeded_dropout(dtype, width, p, transpose):
    def run(m):
        x = m.ones((2, 3, 4, width), dtype=getattr(m, dtype), device="cuda")
        if transpose:
            x = x.transpose(1, 2)
        x.requires_grad_()
        m.manual_seed(17)
        y = m.nn.functional.scaled_dot_product_attention(x, x, x, dropout_p=p)
        y.sum().backward()
        return y.stride(), y.detach().float().cpu().numpy(), x.grad.float().cpu().numpy()

    try:
        expected = run(torch)
    except RuntimeError as error:
        if p < 1:
            raise
        with pytest.raises(type(error)):
            run(torch2rust)
        return
    actual = run(torch2rust)
    assert actual[0] == expected[0]
    # The two generators need not choose the same mask. Replaying the seed
    # must reproduce the forward and backward passes independently.
    replay = run(torch2rust) if p else expected
    for observed, reference in zip(actual[1:], replay[1:]):
        np.testing.assert_array_equal(observed, reference)


@one_gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_efficient_attention_nan_dropout(dtype):
    def run(m):
        x = m.ones((2, 3, 4, 16), dtype=getattr(m, dtype), device="cuda")
        mask = None if dtype == "float32" else m.ones((4, 4), dtype=m.bool, device="cuda")
        m.manual_seed(19)
        before = m.cuda.get_rng_state().tolist()
        y = m.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=mask, dropout_p=float("nan"))
        return y.stride(), m.cuda.get_rng_state().tolist() != before, y.float().cpu().numpy()

    expected, actual = run(torch), run(torch2rust)
    assert actual[:2] == expected[:2]
    np.testing.assert_array_equal(actual[2], expected[2])


@one_gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_direct_efficient_attention_layout(dtype):
    def run(m):
        x = m.ones((2, 3, 4, 16), dtype=getattr(m, dtype), device="cuda")
        return m._scaled_dot_product_efficient_attention(x, x, x, None, False)[0]

    expected, actual = run(torch), run(torch2rust)
    assert actual.stride() == expected.stride()
    np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


@one_gpu
def test_attention_mask_gradient():
    def run(m):
        q = m.ones((2, 3, 4, 16), device="cuda", requires_grad=True)
        v = m.arange(4, dtype=m.float32, device="cuda").view(1, 1, 4, 1).expand_as(q).contiguous()
        mask = m.zeros((4, 4), device="cuda", requires_grad=True)
        y = m.nn.functional.scaled_dot_product_attention(q, q, v, attn_mask=mask)
        y.sum().backward()
        return y.stride(), mask.grad.cpu().numpy()

    expected, actual = run(torch), run(torch2rust)
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])


@one_gpu
@pytest.mark.parametrize("name", ["igamma", "igammac", "special.gammainc", "special.gammaincc", "special.zeta"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_binary_gamma_cuda_dispatch(name, dtype):
    def run(module, second):
        x = module.full((2, 3), 1.5, dtype=getattr(module, dtype), device="cuda")
        y = module.full((3,), 2.5, dtype=getattr(module, second), device="cuda")
        function = getattr(module.special, name.split(".")[1]) if name.startswith("special.") else getattr(module, name)
        return function(x, y)

    with pytest.raises(NotImplementedError) as expected:
        run(torch, dtype)
    with pytest.raises(type(expected.value)) as actual:
        run(torch2rust, dtype)
    assert str(actual.value) == str(expected.value)
    # Both inputs are converted to the common type before CUDA dispatch.
    reference = run(torch, "float32")
    result = run(torch2rust, "float32")
    assert str(result.dtype) == str(reference.dtype)
    torch.testing.assert_close(torch.tensor(result.cpu().tolist()), reference.cpu(), rtol=1e-4, atol=1e-4)


@one_gpu
@pytest.mark.parametrize("n", [5, 6, 8, 24])
@pytest.mark.parametrize("kind", ["bernoulli", "native", "rrelu"])
def test_dropout_philox_stream(n, kind):
    def run(m):
        x = m.ones(n, device="cuda")
        m.manual_seed(1)
        draws = []
        for _ in range(2):
            if kind == "native":
                y, mask = m.native_dropout(x, 0.25, True)
            elif kind == "bernoulli":
                y = m.empty_like(x).bernoulli_(0.75)
                mask = y.bool()
            else:
                y = m.rrelu(-x, 0.1, 0.3, True)
                mask = y < 0
            state = m.cuda.get_rng_state().tolist()
            draws.append((y.cpu().numpy(), mask.cpu().numpy(), state))
        return draws

    expected, actual = run(torch), run(torch2rust)
    for (ref, mask, state), (got, actual_mask, actual_state) in zip(expected, actual, strict=True):
        assert actual_state == state
        np.testing.assert_array_equal(actual_mask, mask)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
