# SPDX-License-Identifier: BSD-3-Clause
"""Record the MPS-only max_pool2d_backward contract on a Mac.

From the repository root run `PYTHONPATH=tests/parity python -m suites.autograd.convolution`
with PyTorch 2.12.1 to refresh the adjacent JSON. The Rust
coverage test also consumes the recording on hosts without Metal.
"""

import json
from pathlib import Path

import torch


def max_pool2d_backward_mps():
    assert torch.__version__.split("+")[0] == "2.12.1" and torch.backends.mps.is_available()
    x = torch.arange(16, dtype=torch.float32, device="mps").reshape(1, 1, 4, 4)
    grad = torch.arange(1, 5, dtype=torch.float32, device="mps").reshape(1, 1, 2, 2)
    dx, dgrad = x.flip(-2), grad.flip(-1)

    def apply(g, image):
        return torch.ops.aten.max_pool2d_backward(g, image, [2, 2], [2, 2], [0, 0], [1, 1], False)

    def values(tensor):
        return tensor.detach().cpu().flatten().tolist()

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual
        y = apply(dual(grad, dgrad), dual(x, dx))
        primal, tangent = torch.autograd.forward_ad.unpack_dual(y)
        record = dict(version=torch.__version__, device=primal.device.type, input=values(x),
                      grad_output=values(grad), input_tangent=values(dx), grad_tangent=values(dgrad),
                      output=values(primal), tangent=values(tangent))

    image = x.detach().requires_grad_()
    y = apply(grad, image)
    record["node"] = type(y.grad_fn).__name__
    (derivative,) = torch.autograd.grad(y.sum(), image, create_graph=True)
    record["self_gradient"] = values(derivative)
    record["self_requires_grad"] = derivative.requires_grad
    upstream = grad.detach().requires_grad_()
    try:
        torch.autograd.grad(apply(upstream, x).sum(), upstream)
    except RuntimeError as error:
        record["grad_output_error"] = str(error)
    else:
        raise AssertionError("PyTorch accepted the unsupported derivative")
    return record


if __name__ == "__main__":
    Path(__file__).with_name("max_pool2d_backward_mps.json").write_text(
        json.dumps(max_pool2d_backward_mps(), indent=2) + "\n"
    )
