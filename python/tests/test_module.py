# SPDX-License-Identifier: BSD-3-Clause
"""The module itself: names, settings, random numbers, devices, threads and the end of a program."""

import copy
import gc
import importlib
import os
import re
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch2rust
from compare import same

ROOT = Path(__file__).resolve().parent.parent.parent


def run(code, environment=None):
    """Runs a program of its own, which has to end without an error within a minute."""
    command = [sys.executable, "-X", "faulthandler", "-c", code]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False, env=environment)
    assert result.returncode == 0, result.stderr
    return result.stdout


# --- Names


def promised():
    """What the first stage promises, from the check of the names of the crate, without what part of the
    package has none of it yet."""
    source = (ROOT / "tests/public_names.py").read_text()
    space = {}
    exec(source[source.index("PROMISED = {") : source.index("# Promised as well")], space)  # noqa: S102
    for place, names in space["PROMISED"].items():
        if place.split(".")[0] in ("nn", "optim", "utils"):
            continue
        yield from ((place, name) for name in names.split())
    folder = ROOT / "crates/torch2rust-codegen/src/selection"
    operators = []
    for path in sorted(folder.glob("*.rs")):
        operators.extend(re.search(r'pub const OPERATORS: &str = "(.*?)";', path.read_text(), re.S).group(1).split())
    for name in operators:
        yield "", name
        yield "Tensor", name


def test_everything_promised_is_there():
    missing = []
    for place, name in promised():
        theirs, ours = torch, torch2rust
        for part in filter(None, place.split(".")):
            theirs, ours = getattr(theirs, part), getattr(ours, part)
        if hasattr(theirs, name) and not hasattr(ours, name):
            missing.append(f"{place}.{name}")
    # `Tensor.index` is another function, for dimensions as objects. `x[...]` calls the operator.
    assert missing == ["Tensor.index"]


# What Python needs here and PyTorch does not have, with the reason.
ONLY_HERE = {
    "NotInTorch2rust": "the error for a missing name",
    "safetensors": "PyTorch has a package of its own for it",
    "cuda.enable_experimental": "a program has to switch the experiment on",
}


def test_no_other_names():
    extra = []
    modules = ["", "autograd", "autograd.grad_mode", "autograd.graph", "linalg", "mps", "cuda", "backends", "backends.mps",
               "backends.cuda", "nn", "nn.parameter", "utils", "utils.hooks", "random", "serialization", "functional"]  # fmt: skip
    for module in modules:
        theirs = importlib.import_module(f"torch.{module}".rstrip("."))
        ours = importlib.import_module(f"torch2rust.{module}".rstrip("."))
        for name in dir(ours):
            path = f"{module}.{name}".lstrip(".")
            if not name.startswith("_") and not hasattr(theirs, name) and path not in ONLY_HERE:
                extra.append(path)
    extra += [n for n in dir(torch2rust.Tensor) if not hasattr(torch.Tensor, n)]
    assert extra == []


def test_missing_names():
    assert torch2rust.linalg.common_notes == torch.linalg.common_notes
    x = torch2rust.ones(1)
    for get, name in [
        (lambda: torch2rust.compile, "torch.compile"),
        (lambda: torch2rust.jit, "torch.jit"),
        (lambda: x.sparse_resize_, "torch.Tensor.sparse_resize_"),
        (lambda: torch2rust.Tensor.sparse_resize_, "torch.Tensor.sparse_resize_"),
        (lambda: torch2rust.autograd.NestedIOFunction, "torch.autograd.NestedIOFunction"),
    ]:
        with pytest.raises(NotImplementedError, match=re.escape(name)) as info:
            get()
        assert isinstance(info.value, AttributeError)
    assert not hasattr(torch2rust, "compile") and not hasattr(x, "sparse_resize_") and "sparse_resize_" not in dir(x)
    assert getattr(torch2rust, "compile", None) is None
    for get in (lambda: torch2rust.no_such_name, lambda: x.no_such_name, lambda: torch2rust.Tensor.no_such_name):
        with pytest.raises(AttributeError) as info:
            get()
        assert not isinstance(info.value, NotImplementedError)
    with pytest.raises(NotImplementedError, match=r"torch\.jit") as info:
        importlib.import_module("torch2rust.jit")
    assert isinstance(info.value, ModuleNotFoundError)
    with pytest.raises(ModuleNotFoundError) as info:
        importlib.import_module("torch2rust.no_such_module")
    assert not isinstance(info.value, NotImplementedError)
    with pytest.raises(ImportError, match="compile"):
        exec("from torch2rust import compile")  # noqa: S102
    x.sparse_resize_ = 5
    assert x.sparse_resize_ == 5


def test_a_type_that_is_missing_is_named():
    assert torch2rust.tensor([1j]).item() == torch.tensor([1j]).item()
    with pytest.raises(NotImplementedError, match="float8_e5m2"):
        torch2rust.empty(1, dtype=torch2rust.float8_e5m2)
    with pytest.raises(NotImplementedError, match="sum"):
        torch2rust.ones(2).sum(dim="N")


# --- Settings


def test_default_type(m):
    try:
        m.set_default_dtype(m.float64)
        assert m.get_default_dtype() is m.float64
        assert m.tensor(1.5).dtype is m.float64 and m.ones(1).dtype is m.float64 and m.Tensor([1]).dtype is m.float64
    finally:
        m.set_default_dtype(m.float32)
    same(lambda m: m.set_default_dtype(m.int64))
    same(lambda m: m.set_default_dtype("float32"))


def test_threads_of_operators(m):
    before = m.get_num_threads()
    m.set_num_threads(2)
    assert m.get_num_threads() == 2
    m.set_num_threads(before)
    for wrong in (0, -1, 1.5, "a"):
        same(lambda m: m.set_num_threads(wrong))


# --- Random numbers


def test_random_numbers_are_those_of_pytorch():
    def numbers(m):
        m.manual_seed(7)
        first = [m.rand(3), m.randn(20), m.randint(0, 10, (5,)), m.randperm(6), m.rand(2, dtype=m.float64)]
        state = m.get_rng_state()
        x = m.empty(4).normal_(1, 2)
        m.set_rng_state(state)
        again = m.empty(4).normal_(1, 2)
        dropped = m.dropout(m.ones(8), 0.5, True)
        chosen = m.multinomial(m.ones(4), 2), m.bernoulli(m.full((5,), 0.5)), m.empty(3).uniform_(-1, 1)
        return first, state, x, again, dropped, chosen, m.initial_seed()

    same(numbers, works=True)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "int8", "int16",
                                   "int32", "int64", "uint8", "uint16", "uint32", "uint64", "bool"])
@pytest.mark.parametrize("name", ["rand", "randn", "randint", "uniform_", "normal_", "bernoulli_", "random_"])
def test_random_dtypes(dtype, name):
    def numbers(m):
        d = getattr(m, dtype)
        m.manual_seed(123)
        values = []
        for n in (3, 35):
            if name == "randint":
                result = m.randint(0, 2, (n,), dtype=d)
            elif name.endswith("_"):
                result = getattr(m.empty(n, dtype=d), name)()
            else:
                result = getattr(m, name)(n, dtype=d)
            values.append(result)
        return values, m.get_rng_state()

    same(numbers)


def test_generators():
    def numbers(m):
        g = m.Generator()
        first = g.initial_seed(), m.rand(2, generator=g)
        assert g.manual_seed(5) is g and g.set_state(g.get_state()) is g
        copied = g.clone_state()
        both = m.rand(2, generator=g), m.rand(2, generator=copied)
        g.manual_seed(-1)
        return first, both, g.initial_seed(), str(g.device), g.get_state(), m.default_generator.initial_seed() >= 0

    same(numbers, works=True)
    for seed in ("a", 1.5, None, 2**70):
        same(lambda m: m.Generator().manual_seed(seed) and None)
    for m in (torch, torch2rust):
        assert m.manual_seed(3) is m.default_generator and m.initial_seed() == 3 and isinstance(m.seed(), int)
        assert copy.deepcopy(m.Generator().manual_seed(9)).initial_seed() == 9


# --- Devices


def test_mps():
    assert torch2rust.backends.mps.is_built() == (sys.platform == "darwin")
    if not (torch.backends.mps.is_available() and torch2rust.backends.mps.is_available()):
        pytest.skip("there is no GPU")

    def compute(m):
        x = m.arange(12.0).reshape(3, 4).to("mps").requires_grad_()
        y = (x @ x.t()).relu().sum() + x[1:, ::2].mean()
        y.backward()
        z = x.detach().clone()
        z[0] = 5
        return y, x.grad, z.cpu(), z.cpu().to(m.float64), str(x.device), x.is_mps, x.get_device(), z.tolist()

    same(compute, works=True)
    assert torch2rust.mps.is_available() and torch2rust.mps.device_count() == 1
    torch2rust.mps.manual_seed(3)
    state = torch2rust.mps.get_rng_state()
    first = torch2rust.rand(4, device="mps").tolist()
    torch2rust.mps.set_rng_state(state)
    assert torch2rust.rand(4, device="mps").tolist() == first
    torch2rust.mps.synchronize()
    kept = torch2rust.ones(1000, device="mps")
    assert torch2rust.mps.driver_allocated_memory() >= torch2rust.mps.current_allocated_memory() >= 4000
    del kept
    torch2rust.mps.empty_cache()
    copied = copy.deepcopy(torch2rust.ones(2, device="mps"))
    assert copied.is_mps and copied.tolist() == [1.0, 1.0]

    def ordered(m):
        values, indices = m.ones(2, device="mps").sort()
        # The four inputs used by numbers(&[4], GPU) in the Rust command test.
        x = m.tensor([((i * 37 + 11) % 101 - 50) / 16 for i in range(4)], device="mps")
        sums = x.cumsum(0)
        assert values.is_mps and indices.is_mps and sums.is_mps
        return values, indices, sums

    same(ordered, works=True)
    for module in (torch, torch2rust):
        sample = module.ones(2, device="mps").multinomial(1)
        assert sample.is_mps and sample.shape == (1,) and sample.item() in (0, 1)
        q = module.ones(1, 1, 2, 4, device="mps")
        with pytest.raises(NotImplementedError, match=r"(?i)aten::_scaled_dot_product_flash_attention_for_cpu.*mps"):
            module._scaled_dot_product_flash_attention_for_cpu(q, q, q)


def test_mps_memory_limit_and_event():
    if not torch2rust.mps.is_available():
        pytest.skip("no MPS device")
    with pytest.raises(ValueError):
        torch2rust.mps.set_per_process_memory_fraction(2.1)
    with pytest.raises(TypeError):
        torch2rust.mps.set_per_process_memory_fraction(1)
    start = torch2rust.mps.Event(enable_timing=True)
    end = torch2rust.mps.event.Event(enable_timing=True)
    assert not start.query()
    start.record()
    x = torch2rust.ones(4, device="mps")
    end.record()
    end.synchronize()
    assert start.query() and end.query()
    assert start.elapsed_time(end) >= 0
    assert x.cpu().tolist() == [1.0] * 4


def test_cuda_device_context_without_a_gpu():
    with torch2rust.cuda.device(-1), torch2rust.cuda.device_of(torch2rust.ones(1)):
        assert not torch2rust.cuda.is_initialized() or torch2rust.cuda.is_available()
    if not torch2rust.cuda.is_available():
        assert not torch2rust.cuda.is_bf16_supported()
        assert torch2rust.cuda.memory_stats() == {}
        assert torch2rust.cuda.get_rng_state_all() == []
        with torch2rust.cuda.stream(None):
            assert torch2rust.cuda.Event().query()
        torch2rust.cuda.set_rng_state_all([])


def test_cuda_is_switched_off():
    # The one check on GitHub that compiles the experiment says so.
    assert torch2rust.backends.cuda.is_built() == ("HAS_CUDA" in os.environ)
    code = """
import torch2rust as torch
assert not torch.cuda.is_available() and torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
for call in (lambda: torch.ones(1).cuda(), lambda: torch.ones(1, device="cuda"), torch.cuda.init):
    try:
        call()
    except AssertionError as error:
        print(error)
    else:
        raise SystemExit("no error")
device = "cuda" if torch.cuda.is_available() else "cpu"
assert torch.ones(1).to(device).item() == 1
"""
    environment = {name: value for name, value in os.environ.items() if name != "TORCH2RUST_EXPERIMENTAL_CUDA"}
    assert "cuda" in run(code, environment).lower()


@pytest.mark.skipif("HAS_CUDA" not in os.environ, reason="the experiment with GPUs of NVIDIA is not compiled in")
def test_cuda_without_a_driver():
    if Path("/dev/nvidia0").exists():
        pytest.skip("there is a GPU")
    code = """
import torch2rust as torch
torch.cuda.enable_experimental()
assert not torch.cuda.is_available() and torch.cuda.device_count() == 0
assert torch.cuda.memory_allocated() == 0
try:
    torch.ones(1).cuda()
except (AssertionError, RuntimeError) as error:
    print(error)
else:
    raise SystemExit("no error")
"""
    assert run(code)


# --- Threads


def test_operators_let_other_threads_run():
    """A thread that computes gives up the lock of the interpreter, so this one does not stand still."""
    x = torch2rust.ones(1500, 1500)
    times = []

    def compute():
        for _ in range(3):
            start = time.perf_counter()
            x @ x
            times.append(time.perf_counter() - start)

    thread = threading.Thread(target=compute)
    thread.start()
    longest, last = 0.0, time.perf_counter()
    while thread.is_alive():
        now = time.perf_counter()
        longest, last = max(longest, now - last), now
    assert longest < max(times) / 2, (longest, times)


def test_many_threads():
    """Threads share tensors, arrays, gradients and hooks. None may wait for another forever."""
    code = """
import threading, gc, numpy as np, torch2rust as torch
shared = torch.zeros(64)
array = np.zeros(1000, dtype=np.float32)
leaf = torch.ones(8, requires_grad=True)
leaf.register_hook(lambda grad: grad * 1.0)
errors = []

def work(number):
    try:
        for i in range(150):
            shared.add_(1)
            x = torch.from_numpy(np.ones(500, dtype=np.float32))
            y = (x[::2] * 2).numpy()
            (leaf * number).sum().backward()
            z = torch.ones(4, requires_grad=True)
            z.register_hook(lambda grad: (grad + shared[:4].detach() * 0))
            (z * z).sum().backward()
            assert z.grad.tolist() == [2.0] * 4 and y.sum() == 500
            view = torch.from_numpy(array)[number]
            del x, y, view
            if i % 50 == 0:
                gc.collect()
    except BaseException as error:
        errors.append(error)

threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
[t.start() for t in threads]
[t.join() for t in threads]
assert not errors, errors
assert shared.tolist() == [1200.0] * 64
assert leaf.grad.tolist() == [150.0 * sum(range(8))] * 8
"""
    run(code)


ENDS = {
    "a thread that computes": """
import threading, torch2rust as torch
def work():
    x = torch.ones(300, 300)
    while True:
        x = x @ x * 0 + 1
threading.Thread(target=work, daemon=True).start()
import time; time.sleep(0.2)
""",
    "arrays in tensors": """
import numpy as np, torch2rust as torch
keep = [torch.from_numpy(np.ones(10)) for _ in range(10)]
arrays = [torch.ones(5).numpy() for _ in range(10)]
circle = torch.ones(1, requires_grad=True); circle.me = circle
circle.register_hook(lambda grad: circle)
""",
    "a graph with hooks": """
import torch2rust as torch
x = torch.ones(3, requires_grad=True)
y = x * 2
y.register_hook(print)
torch.y = y
""",
    "the gpu": """
import torch2rust as torch
if torch.backends.mps.is_available():
    x = torch.ones(1000, 1000, device="mps")
    for _ in range(50):
        x = x @ x * 0 + 1
    leaf = torch.ones(1000, device="mps", requires_grad=True)
    leaf.register_hook(lambda grad: grad)
    (leaf * x).sum().backward()
""",
    "an exception": """
import torch2rust as torch
try:
    torch.ones(2) @ torch.ones(3)
except RuntimeError as error:
    kept = error
""",
}


@pytest.mark.parametrize("name", ENDS)
def test_a_program_ends(name):
    run(ENDS[name])


# --- Memory


def used():
    gc.collect()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


LOOPS = {
    "operators": lambda m, x: (x + x) * 2,
    "errors": lambda m, x: pytest.raises(RuntimeError, lambda: x @ m.ones(7)),
    "wrong arguments": lambda m, x: pytest.raises(TypeError, lambda: m.add(x, "a")),
    "gradients": lambda m, x: (x.clone().requires_grad_() * 2).sum().backward(),
    "hooks": lambda m, x: x.clone().requires_grad_().register_hook(lambda grad: grad),
    "attributes": lambda m, x: setattr(x.clone(), "mark", [x]),
    "arrays": lambda m, x: m.from_numpy(x.numpy()).numpy(),
    "indices": lambda m, x: x[0, [0, 1]].tolist(),
    "names": lambda m, x: hasattr(x, "sparse_resize_"),
    "copies": lambda m, x: copy.deepcopy(x),
    "named results": lambda m, x: m.max(x, 0),
    "texts": lambda m, x: repr(x[:1, :3]),
}


@pytest.mark.parametrize("name", LOOPS)
def test_memory_after_many_calls(name):
    x = torch2rust.ones(100, 100)
    loop = LOOPS[name]
    for _ in range(100):
        loop(torch2rust, x)
    counts = sys.getrefcount(x), sys.getrefcount(None), sys.getrefcount(torch2rust.float32), sys.getrefcount(torch2rust.Tensor)
    before = used()
    for _ in range(2000):
        loop(torch2rust, x)
    after = sys.getrefcount(x), sys.getrefcount(None), sys.getrefcount(torch2rust.float32), sys.getrefcount(torch2rust.Tensor)
    # The tensor has 40000 bytes, so a leak of it would be 80 MB.
    assert used() - before < 20e6
    assert all(abs(a - b) < 50 for a, b in zip(counts, after)), (counts, after)


def test_an_array_does_not_leak():
    arrays = [np.ones(3) for _ in range(3)]
    counts = [sys.getrefcount(a) for a in arrays]
    for i in range(300):
        torch2rust.from_numpy(arrays[i % 3])
        torch2rust.tensor(arrays[i % 3])
    assert [sys.getrefcount(a) for a in arrays] == counts


def test_new_public_names():
    from torch2rust.nn import ConvTranspose2d, LSTM

    assert ConvTranspose2d is torch2rust.nn.ConvTranspose2d
    assert LSTM is torch2rust.nn.LSTM
    assert callable(torch2rust.linalg.svd)


def test_missing_names_explain_the_release():
    from torch2rust.nn import EmbeddingBag

    assert EmbeddingBag is torch2rust.nn.modules.sparse.EmbeddingBag
    with pytest.raises(torch2rust.NotInTorch2rust, match=r"torch\.nn\.SyncBatchNorm"):
        torch2rust.nn.SyncBatchNorm
    with pytest.raises(torch2rust.NotInTorch2rust, match="TorchScript"):
        torch2rust.compile
    assert torch2rust.autograd.Function is torch2rust.autograd.function.Function
    assert callable(torch2rust.autograd.graph.Node.register_hook)
    with pytest.raises(torch2rust.NotInTorch2rust, match=r"autograd.SavedTensor yet"):
        torch2rust.autograd.SavedTensor
    assert callable(torch2rust.nn.MultiheadAttention(4, 2).merge_masks)
    assert not hasattr(torch2rust.nn, "SyncBatchNorm")
    assert not hasattr(torch2rust, "compile")
    with pytest.raises(ImportError, match="SyncBatchNorm"):
        exec("from torch2rust.nn import SyncBatchNorm")  # noqa: S102


def test_all_reachable_missing_names():
    table = ROOT / "python/src/missing_names.txt"
    for line in table.read_text().splitlines()[1:]:
        kind, path, *reason = line.split()
        place, _, name = path.replace("torch.", "torch2rust.", 1).rpartition(".")
        if kind == "member":
            module, _, cls = place.rpartition(".")
            parent = getattr(importlib.import_module(module), cls)
        else:
            parent = importlib.import_module(place)
        with pytest.raises(torch2rust.NotInTorch2rust) as error:
            getattr(parent, name)
        assert (" ".join(reason) if reason else " yet") in str(error.value), path


def test_inherited_missing_members_keep_the_defining_error():
    with pytest.raises(torch2rust.NotInTorch2rust, match=r"torch\.Tensor\.align_as"):
        torch2rust.nn.Parameter.align_as
    with pytest.raises(torch2rust.NotInTorch2rust, match=r"torch\.nn\.Module\.compile.*TorchScript"):
        torch2rust.nn.Linear.compile
    assert not hasattr(torch2rust.nn.Buffer, "align_as")
    assert torch2rust.nn.Parameter.erf is torch2rust.Tensor.erf
    assert torch2rust.nn.Buffer.erf is torch2rust.Tensor.erf
