# SPDX-License-Identifier: BSD-3-Clause
"""The CUDA-only ATen names must not run on CPU or Metal."""

import pytest
import torch
import torch2rust


def inputs(lib, device):
    def values(*shape):
        return lib.arange(torch.Size(shape).numel(), dtype=lib.float32, device=device).reshape(shape) / 16

    x, w, bias = values(1, 2, 4, 4), values(2, 2, 2, 2), values(2)
    z, grid = values(1, 2, 3, 3), values(1, 3, 3, 2)
    theta = values(1, 2, 3)
    pad, step = [0, 0], [1, 1]
    return {
        "cudnn_convolution": (x, w, pad, step, step, 1, False, True, False),
        "cudnn_convolution_transpose": (x, w, pad, pad, step, step, 1, False, True, False),
        "cudnn_convolution_relu": (x, w, bias, step, pad, step, 1),
        "cudnn_convolution_add_relu": (x, w, z, 0.5, bias, step, pad, step, 1),
        "cudnn_grid_sampler": (x, grid),
        "cudnn_affine_grid_generator": (theta, 1, 2, 3, 3),
    }


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cuda_only_names(device):
    if device == "mps" and not all(lib.mps.is_available() for lib in (torch, torch2rust)):
        pytest.skip("Metal unavailable")
    actual = inputs(torch2rust, device)
    for name, args in inputs(torch, device).items():
        with pytest.raises(NotImplementedError) as error:
            getattr(torch, name)(*args)
        with pytest.raises(type(error.value)):
            getattr(torch2rust, name)(*actual[name])


@pytest.mark.skipif(not (torch.cuda.is_available() and torch2rust.cuda.is_available()),
                    reason="requires PyTorch and torch2rust CUDA")
def test_cuda_vendor_values_and_gradients():
    def evaluate(lib):
        differentiable = {
            "cudnn_convolution": (0, 1),
            "cudnn_convolution_transpose": (0, 1),
            "cudnn_grid_sampler": (0, 1),
            "cudnn_affine_grid_generator": (0,),
        }
        for name, arguments in inputs(lib, "cuda").items():
            # The descriptors share source tensors. Keep fused inference
            # calls independent of the differentiation in earlier calls.
            args = [t.detach() if isinstance(t, lib.Tensor) else t for t in arguments]
            leaves = [args[i].requires_grad_() for i in differentiable.get(name, ())]
            output = getattr(lib, name)(*args)
            yield name, output
            if leaves:
                output.sum().backward()
                for i, leaf in enumerate(leaves):
                    yield f"{name} gradient {i}", leaf.grad

    for (name, ref), (key, actual) in zip(evaluate(torch), evaluate(torch2rust), strict=True):
        assert name == key and actual.device.type == "cuda"
        assert str(actual.dtype) == str(ref.dtype)
        torch.testing.assert_close(torch.tensor(actual.detach().cpu().tolist(), dtype=ref.dtype),
                                   ref.detach().cpu(), msg=name)


def test_mkldnn_dense_cpu():
    def run(lib):
        x = lib.arange(32, dtype=lib.float32).reshape(1, 2, 4, 4).requires_grad_()
        w = lib.arange(16, dtype=lib.float32).reshape(2, 2, 2, 2).requires_grad_()
        b = lib.ones(2, requires_grad=True)
        y = lib.mkldnn_convolution(x, w, b, [0, 0], [1, 1], [1, 1], 1)
        y.sum().backward()
        return y, x.grad, w.grad, b.grad

    if not torch.backends.mkldnn.is_available():
        with pytest.raises(RuntimeError) as exc:
            run(torch)
        with pytest.raises(type(exc.value), match="not compiled with MKLDNN support"):
            run(torch2rust)
        return
    for ref, actual in zip(run(torch), run(torch2rust), strict=True):
        torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=ref.dtype), ref)
