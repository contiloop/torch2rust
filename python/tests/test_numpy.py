# SPDX-License-Identifier: BSD-3-Clause
"""Memory that tensors share with arrays."""

import gc
import subprocess
import sys
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
import torch2rust
from compare import same

TYPES = ["float32", "float64", "float16", "int64", "int32", "int16", "int8", "uint8", "uint16", "uint32", "uint64", "bool"]


@pytest.mark.parametrize("name", TYPES)
def test_types(name):
    data = np.array([0, 1, 1], dtype=name)

    def there_and_back(m):
        x = m.from_numpy(data)
        back = x.numpy()
        return x.clone(), str(back.dtype), back.tolist(), back.shape

    same(there_and_back)


def test_memory_is_shared(m):
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = m.from_numpy(array)
    x[0, 0] = 5
    array[1, 1] = 7
    assert array[0, 0] == 5 and x[1, 1] == 7 and x.stride() == (3, 1)
    y = m.arange(6.0).reshape(2, 3)
    view = y.t().numpy()
    view[2, 1] = 100
    assert y[1, 2] == 100 and view.shape == (3, 2) and view.flags.writeable
    assert m.ones(2).numpy().tolist() == [1.0, 1.0]
    assert m.empty(0, 3).numpy().shape == (0, 3) and m.tensor(2.5).numpy().shape == ()
    assert m.from_numpy(np.empty((0, 2))).shape == (0, 2)
    assert m.from_numpy(np.array(3.5)).item() == 3.5


def test_threads_write_through_one_borrowed_storage():
    array = np.zeros(32768, dtype=np.float32)
    tensor = torch2rust.from_numpy(array)

    def increment(view):
        for _ in range(32):
            view.add_(1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(increment, [tensor.view(-1) for _ in range(4)]))
    assert np.all(array == 4 * 32)


def test_views_of_arrays():
    array = np.arange(24.0).reshape(4, 6)
    for view in (array[::2], array[:, 1::2], array.T, array[1:, 2:], np.broadcast_to(array[0], (3, 6)).copy()):
        same(lambda m: m.from_numpy(view).clone())
        same(lambda m: m.from_numpy(view).stride())


def test_each_side_keeps_the_memory(m):
    array = np.ones(1000, dtype=np.float32)
    gone = weakref.ref(array)
    x = m.from_numpy(array)[10:20]
    del array
    gc.collect()
    assert gone() is not None and x.sum() == 10
    del x
    gc.collect()
    assert gone() is None
    y = m.ones(1000)
    view = y.numpy()[5:]
    del y
    gc.collect()
    np.ones(1000)
    assert view.sum() == 995


ERRORS = [
    lambda m: m.from_numpy([1, 2]),
    lambda m: m.from_numpy(np.arange(4.0)[::-1]),
    lambda m: m.from_numpy(np.array(["a"])),
    lambda m: m.from_numpy(np.array([object()])),
    lambda m: m.from_numpy(np.array([1.0]).astype(">f8")),
    lambda m: m.ones(2, requires_grad=True).numpy(),
    lambda m: m.ones(2, requires_grad=True).numpy(force=True).tolist(),
    lambda m: m.ones(2, requires_grad=True).detach().numpy().tolist(),
    lambda m: m.ones(2, dtype=m.bfloat16).numpy(),
    lambda m: m.ones(2, device="meta").numpy(),
    lambda m: m.from_numpy(np.ones(2, dtype=[("a", "f4"), ("b", "f4")])["b"]),
]


@pytest.mark.parametrize("i", range(len(ERRORS)))
def test_errors(i):
    same(ERRORS[i])


def test_a_tensor_on_the_gpu_is_no_array():
    device = "cuda" if torch2rust.cuda.is_available() else "mps"
    if device == "mps" and not (torch.backends.mps.is_available() and torch2rust.backends.mps.is_available()):
        pytest.skip("there is no GPU")
    same(lambda m: m.ones(2, device=device).numpy())
    same(lambda m: m.ones(2, device=device).numpy(force=True).tolist())


def test_a_program_without_gradients_can_have_the_array(m):
    x = m.ones(2, requires_grad=True)
    with m.no_grad():
        assert x.numpy().tolist() == [1.0, 1.0]


def test_an_array_that_cannot_be_written(m):
    code = f"""
import warnings, numpy as np, {m.__name__} as m
array = np.ones(2); array.flags.writeable = False
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    x = m.from_numpy(array); m.from_numpy(array)
assert len(caught) == 1 and "not writable" in str(caught[0].message)
assert m.tensor(array).tolist() == [1.0, 1.0]
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_functions_of_numpy(m):
    x = m.tensor([1.0, 4.0])
    assert np.asarray(x).tolist() == [1.0, 4.0]
    assert np.asarray(x, dtype=np.float64).dtype == np.float64
    assert np.add(np.ones(2), x.numpy()).tolist() == [2.0, 5.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert isinstance(np.sqrt(x), m.Tensor) and np.sqrt(x).tolist() == [1.0, 2.0]


def test_the_memory_of_an_array_cannot_move(m):
    x = m.ones(2)
    array = x.numpy()
    with pytest.raises(RuntimeError):
        x.resize_(100000)
    assert array.tolist() == [1.0, 1.0]


def test_numpy_is_not_needed():
    code = """
import sys
sys.modules["numpy"] = None
import torch2rust as torch
x = torch.tensor([[1, 2.5]]) * 2
assert x.tolist() == [[2.0, 5.0]] and repr(x) == "tensor([[2., 5.]])" and torch.zeros(2, 3)[0].sum().item() == 0
try:
    x.numpy()
except RuntimeError as error:
    assert "Numpy is not available" in str(error)
else:
    raise AssertionError
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_the_package_does_not_import_numpy():
    code = "import sys, torch2rust; assert 'numpy' not in sys.modules and 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "mix",
    [
        lambda x, y: x + y,
        lambda x, y: y + x,
        lambda x, y: torch2rust.stack([x, y]),
        lambda x, y: torch.stack([y, x]),
        lambda x, y: torch.sin(x),
        lambda x, y: torch2rust.nn.Linear(2, 2)(y),
        lambda x, y: torch.nn.Linear(2, 2)(x),
        lambda x, y: x.add_(y),
    ],
)
def test_tensors_of_pytorch_need_a_conversion(mix):
    """Not a recursion without end."""
    x, y = torch2rust.ones(2), torch.ones(2)
    # Python replaces the message where both sides of an operator refuse.
    with pytest.raises(TypeError, match="from_numpy|unsupported operand"):
        mix(x, y)
    # The error leaves nothing behind.
    assert (x + torch2rust.from_numpy(y.numpy())).tolist() == [2.0, 2.0]
    assert isinstance(torch2rust.Tensor.__torch_function__(torch2rust.sin, (torch2rust.Tensor,), (x,)), torch2rust.Tensor)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_views_and_numpy(dtype):
    array = np.array([[1 + 3j, 4 - 2j]], dtype=dtype)
    x = torch2rust.from_numpy(array)
    y = x.conj()
    assert y.is_conj() and y.imag.is_neg()
    with pytest.raises(RuntimeError):
        y.numpy()
    with pytest.raises(RuntimeError):
        y.imag.numpy()
    np.testing.assert_array_equal(y.numpy(force=True), array.conj())
    assert x.H.tolist() == array.conj().T.tolist()
    y.imag.fill_(2)
    np.testing.assert_array_equal(array.imag, -2)
    assert x.tolist() == array.tolist()
    assert x[0, 1].item() == array[0, 1]


@pytest.mark.parametrize("dtype", ["complex32", "complex64", "complex128"])
def test_complex_numbers(dtype):
    import pickle

    def run(m):
        x = m.tensor([1 + 2j, -3.5 - 4j], dtype=getattr(m, dtype))
        view = x.conj()
        # PyTorch cannot unpickle its own complex32 UntypedStorage. Compare the
        # round trip with the logical values of its view in that case.
        if m is torch2rust or dtype != "complex32":
            view = pickle.loads(pickle.dumps(view))
        return str(x), x.tolist(), x[1].item(), view.tolist()

    assert run(torch2rust) == run(torch)


def test_complex_storage_only_needs_component_alignment():
    # NumPy may place the first pair four bytes from the start of an allocation.
    components = np.arange(33, dtype=np.float32)[1:]
    array = components.view(np.complex64)
    x = torch2rust.from_numpy(array)
    assert x.data_ptr() == array.ctypes.data
    assert x.clone().tolist() == array.tolist()
    assert x.flip([0]).tolist() == array[::-1].tolist()
    assert torch2rust.view_as_complex(torch2rust.from_numpy(components).view(-1, 2)).tolist() == array.tolist()
