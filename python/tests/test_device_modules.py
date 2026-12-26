# SPDX-License-Identifier: BSD-3-Clause
"""Device-independent entry points and synchronous CPU streams."""
import pytest
import torch
import torch2rust


def test_cpu_module():
    for name in ("is_available", "is_initialized", "current_device", "device_count"):
        assert getattr(torch2rust.cpu, name)() == getattr(torch.cpu, name)()
    for m in (torch, torch2rust):
        original = m.cpu.current_stream()
        new = m.cpu.Stream()
        with m.cpu.stream(new):
            assert m.cpu.current_stream() is new
            event = m.cpu.Event()
            event.record()
            assert event.query()
            new.wait_event(event)
        assert m.cpu.current_stream() is original


def test_accelerator():
    a = torch2rust.accelerator
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    assert a.device_count() == torch.accelerator.device_count()
    assert a.current_device_index() == torch.accelerator.current_device_index()
    assert str(a.current_accelerator()) == str(torch.accelerator.current_accelerator())
    assert {str(t) for t in a.get_device_capability()["supported_dtypes"]} == {
        str(t) for t in torch.accelerator.get_device_capability()["supported_dtypes"]
    }
    with a.device_index(0):
        a.synchronize()
    assert a.memory_allocated() == torch2rust.mps.current_allocated_memory()


def test_cuda_stats_uninitialized():
    if not torch2rust.cuda.is_initialized():
        assert torch2rust.cuda.memory.memory_stats_as_nested_dict() == {}


def test_mps_device_information():
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    for name in ("get_name", "get_core_count", "is_macos13_or_newer"):
        assert getattr(torch2rust.backends.mps, name)() == getattr(torch.backends.mps, name)()
    for major in (14, 15, 26, 99):
        assert torch2rust.backends.mps.is_macos_or_newer(major, 0) == torch.backends.mps.is_macos_or_newer(major, 0)
    for m in (torch, torch2rust):
        assert m.get_device_module("mps") is m.mps
        assert m.get_device_module("cpu") is m.cpu
        assert m.get_device_module() is m.mps
    assert torch2rust.get_device(torch2rust.ones(1)) == torch.get_device(torch.ones(1))
    assert str(torch2rust.get_default_device()) == str(torch.get_default_device())


def test_mps_allocator_peaks():
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    a = torch2rust.accelerator
    a.empty_cache()
    a.reset_peak_memory_stats()
    before = a.memory_allocated()
    x = torch2rust.empty(8192, device="mps")
    assert a.memory_allocated() >= before + x.numel() * x.element_size()
    assert a.max_memory_allocated() >= a.memory_allocated()
    del x
    a.empty_cache()
    assert a.memory_allocated() == before
    a.reset_peak_memory_stats()
    assert a.max_memory_allocated() == before


@pytest.mark.parametrize("device", ["meta", "mps"])
def test_default_device(device):
    if device == "mps" and not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")

    def run(m):
        cpu = m.ones(3, device="cpu")
        try:
            m.set_default_device(device)
            return [str(m.get_default_device()), str(m.zeros(3).device),
                    str(m.tensor([2]).device), str(m.empty_like(cpu).device),
                    str(m.ones(2, device="cpu").device)]
        finally:
            m.set_default_device(None)

    assert run(torch2rust) == run(torch)


def test_allocator_accumulated_bytes():
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    a = torch2rust.accelerator
    a.empty_cache()
    a.reset_accumulated_memory_stats()
    before = a.memory_allocated()
    x = torch2rust.empty(2048, device="mps")
    delta = a.memory_allocated() - before
    assert a.memory_stats()["allocated_bytes.all.allocated"] == delta
    del x
    a.empty_cache()
    assert a.memory_stats()["allocated_bytes.all.freed"] == delta
    a.reset_accumulated_memory_stats()
    assert a.memory_allocated() == before
    assert a.memory_stats()["allocated_bytes.all.allocated"] == 0
