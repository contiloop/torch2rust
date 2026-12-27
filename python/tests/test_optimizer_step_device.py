# SPDX-License-Identifier: BSD-3-Clause
"""Adam counters at initialization, checkpoint load and the next update."""

import io

import pytest
import torch
import torch2rust
from compare import both_have_mps, check


def advance(m, opt, p):
    p.grad = m.ones_like(p)
    opt.step()


@pytest.mark.parametrize("name", ["Adam", "AdamW"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("fused", [None, False, True])
def test_first_step(name, device, fused):
    if device == "mps" and not both_have_mps():
        pytest.skip("MPS required in both libraries")

    def run(m):
        p = m.nn.Parameter(m.ones(2, device=device))
        unused = m.nn.Parameter(m.ones_like(p))
        opt = getattr(m.optim, name)([p, unused], fused=fused, amsgrad=True)
        advance(m, opt, p)
        assert unused not in opt.state
        count = opt.state[p]["step"]
        first = count.clone()
        advance(m, opt, p)
        assert opt.state[p]["step"] is count
        file = io.BytesIO()
        m.save(opt.state_dict(), file)
        saved = torch.load(io.BytesIO(file.getvalue()), map_location="cpu", weights_only=True)
        q = torch.nn.Parameter(torch.ones(2))
        resumed = getattr(torch.optim, name)([q, torch.nn.Parameter(torch.ones_like(q))])
        resumed.load_state_dict(saved)
        advance(torch, resumed, q)
        return first, opt.state[p], p.detach(), resumed.state[q]

    check(run(torch), run(torch2rust))


@pytest.mark.parametrize("name", ["Adam", "AdamW"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("mode", ["ordinary", "fused", "capturable"])
@pytest.mark.parametrize("legacy", [False, True])
def test_restore_step(name, device, mode, legacy):
    if device == "mps" and not both_have_mps():
        pytest.skip("MPS required in both libraries")

    p = torch.nn.Parameter(torch.ones(2))
    opt = getattr(torch.optim, name)([p], fused=mode == "fused", amsgrad=True)
    advance(torch, opt, p)
    saved = opt.state_dict()
    saved["param_groups"][0]["capturable"] = mode == "capturable"
    state = saved["state"][0]
    state["step"] = int(state["step"]) if legacy else state["step"].double()
    file = io.BytesIO()
    torch.save(saved, file)

    def resume(m):
        q = m.nn.Parameter(m.ones(2, device=device))
        restored = getattr(m.optim, name)([q], fused=mode != "fused")
        restored.load_state_dict(m.load(io.BytesIO(file.getvalue()), weights_only=True))
        count = restored.state[q]["step"]
        before = count.clone()
        # Neither CPU nor MPS supports graph capture.
        if mode != "capturable":
            advance(m, restored, q)
            assert restored.state[q]["step"] is count
        return before, restored.state[q], q.detach()

    check(resume(torch), resume(torch2rust))
