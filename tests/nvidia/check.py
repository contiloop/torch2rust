# SPDX-License-Identifier: BSD-3-Clause
import sys

import torch
import torch2rust

def special(module):
    x = module.tensor([float("inf"), -float("inf"), float("nan"), -0.0, 0.0], device="cuda")
    return [op(x).cpu().tolist() for op in (module.exp, module.tanh, module.log, module.sqrt)]


if "--check" in sys.argv:
    assert all(hasattr(m, op) for m in (torch, torch2rust) for op in ("square", "exp", "log", "tanh", "sqrt"))
elif "special" in sys.argv:
    expected, actual = (torch.tensor(special(m)) for m in (torch, torch2rust))
    torch.testing.assert_close(actual, expected, equal_nan=True, atol=1e-4, rtol=1e-4)
    assert torch.equal(actual[expected == 0].signbit(), expected[expected == 0].signbit())
else:
    assert torch.cuda.device_count() == torch2rust.cuda.device_count()
    for i in range(torch.cuda.device_count()):
        props = torch2rust.cuda.get_device_properties(i)
        expected = torch.cuda.get_device_properties(i)
        for field in ("name", "major", "minor", "total_memory", "multi_processor_count"):
            assert getattr(props, field) == getattr(expected, field), field
        with torch2rust.cuda.device(i):
            assert torch2rust.cuda.current_device() == i
            assert torch2rust.cuda.get_device_capability() == torch.cuda.get_device_capability(i)
            free, total = torch2rust.cuda.mem_get_info()
            assert 0 <= free <= total and total == props.total_memory
            default = torch2rust.cuda.current_stream()
            stream = torch2rust.cuda.Stream()
            with torch2rust.cuda.stream(stream):
                assert stream == torch2rust.cuda.current_stream()
                start = stream.record_event(torch2rust.cuda.Event(enable_timing=True))
                values = torch2rust.ones(37, device="cuda")
                end = stream.record_event(torch2rust.cuda.Event(enable_timing=True))
                end.synchronize()
                assert end.query() and start.elapsed_time(end) >= 0
            assert torch2rust.cuda.current_stream() == default
            with torch2rust.cuda.device_of(values):
                assert torch2rust.cuda.current_device() == i
            stats = torch2rust.cuda.memory_stats()
            assert stats["allocated_bytes.all.current"] >= values.numel() * values.element_size()
    states = torch2rust.cuda.get_rng_state_all()
    torch2rust.cuda.manual_seed_all(123)
    torch2rust.cuda.set_rng_state_all(states)
    assert len(states) == torch2rust.cuda.device_count()
    assert [s.tolist() for s in states] == [s.tolist() for s in torch2rust.cuda.get_rng_state_all()]
    if torch.cuda.device_count() > 1:
        for module in (torch, torch2rust):
            original = module.cuda.current_device()
            try:
                module.cuda.set_device(1)
                x = module.arange(12, device="cuda").reshape(3, 4)
                assert x.device.index == 1
                y = x.t().to("cuda:0")
                assert y.cpu().tolist() == x.t().cpu().tolist()
                assert module.cuda.current_device() == 1
                try:
                    x + y.t()
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("mixed device addition succeeded")
            finally:
                module.cuda.set_device(original)
    else:
        print("Multi-GPU copies skipped, only one CUDA device visible")
    for dtype in ("bool", "uint8", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64",
                  "float16", "bfloat16", "float32", "float64"):
        def copy(module):
            x = module.arange(12).reshape(3, 4).to(getattr(module, dtype))
            return x.t().to("cuda").cpu().tolist()
        assert copy(torch) == copy(torch2rust), dtype
        print(dtype, "copy")
    for function in ("square", "exp", "log", "tanh"):
        def compute(module):
            x = module.arange(1, 13, dtype=module.float32, device="cuda").requires_grad_()
            y = getattr(module, function)(x)
            y.sum().backward()
            return y.detach().cpu().tolist(), x.grad.cpu().tolist()
        torch.testing.assert_close(torch.tensor(compute(torch2rust)), torch.tensor(compute(torch)), rtol=1e-4, atol=1e-4)
        print(function, "and gradient")
    for dtype in ("complex32", "complex64", "complex128"):
        def complex_copy(module):
            x = module.tensor([[1+2j, 3-4j], [5+6j, 7-8j]], dtype=getattr(module, dtype), device="cuda")
            y = x.t().conj()
            if module.cuda.device_count() > 1:
                y = y.to("cuda:1")
            return y.clone().cpu().tolist()
        assert complex_copy(torch) == complex_copy(torch2rust), dtype
        src = torch2rust.tensor([1+2j, 3-4j] * 4096, dtype=getattr(torch2rust, dtype), device="cuda")
        index = torch2rust.zeros(src.numel(), dtype=torch2rust.int64, device="cuda")
        out = torch2rust.zeros(1, dtype=getattr(torch2rust, dtype), device="cuda")
        out.scatter_(0, index, src)
        assert out.item() in torch.tensor([1+2j, 3-4j], dtype=getattr(torch, dtype)).tolist()
        print(dtype, "conjugate copy and repeated scatter")
    torch2rust.cuda.reset_accumulated_memory_stats()
    live = torch2rust.empty(1024, device="cuda")
    stats = torch2rust.cuda.memory_stats_as_nested_dict()
    assert stats["allocated_bytes"]["all"]["allocated"] >= live.numel() * live.element_size()
