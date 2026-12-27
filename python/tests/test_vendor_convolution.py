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
