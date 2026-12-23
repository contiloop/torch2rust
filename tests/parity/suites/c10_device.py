# SPDX-License-Identifier: BSD-3-Clause
"""Parsing of device strings and the numbers of device types."""

import torch
from parity import Case

STRINGS = [
    "cpu", "cuda", "mps", "meta", "xla", "hip", "ve", "fpga", "maia", "lazy", "vulkan", "hpu",
    "mtia", "ipu", "xpu", "opengl", "opencl", "ideep", "mkldnn", "privateuseone",
    "cpu:0", "cpu:1", "cuda:0", "cuda:1", "mps:0", "cuda:12", "cuda:127", "cuda:128", "cuda:300",
    "privateuseone:2",
    "", ":", ":1", "cuda:", "cuda:01", "cuda:00", "cuda:-1", "cuda:1a", "cuda:1:1", "cuda :1",
    "CPU", "gpu", "metal", "cu da", "_x:1", "cuda1", "cuda:99999999999",
]  # fmt: skip


def cases():
    for text in STRINGS:
        fails = False
        try:
            torch.device(text)
        except RuntimeError:
            fails = True

        def parse(text=text):
            device = torch.device(text)
            index = -1 if device.index is None else device.index
            return torch.tensor(list(str(device).encode()) + [index])

        yield Case(f"parse {text!r}", "device", parse, args={"text": text}, fails=fails)
