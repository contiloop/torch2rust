# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch
import torch2rust


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_anomaly(lib):
    with pytest.warns(UserWarning, match="Anomaly Detection"):
        context = lib.autograd.detect_anomaly()
    with context:
        assert lib.is_anomaly_enabled()
        x = lib.tensor([0.0], requires_grad=True)
        with pytest.warns(UserWarning, match="Traceback of forward call"):
            with pytest.raises(RuntimeError, match="nan"):
                (x / x).sum().backward()
    assert not lib.is_anomaly_enabled()
    with lib.autograd.set_detect_anomaly(True, check_nan=False):
        assert lib.is_anomaly_enabled() and not lib.is_anomaly_check_nan_enabled()
    with lib.autograd.grad_mode.set_multithreading_enabled(False):
        assert not lib.autograd.is_multithreading_enabled()
    assert lib.autograd.is_multithreading_enabled()
