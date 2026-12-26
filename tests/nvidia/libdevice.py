# SPDX-License-Identifier: BSD-3-Clause
"""Use Triton's copy inside the rental image. No redistribution or toolkit download."""
import hashlib
from importlib.metadata import distribution
from pathlib import Path

source = distribution("triton").locate_file("triton/backends/nvidia/lib/libdevice.10.bc")
data = source.read_bytes()
if hashlib.sha256(data).hexdigest() != "5c2fae37c86e68c3a38605a95f512d7d12d5f3db986310be47f57304aa72a5ee":
    raise SystemExit("unexpected libdevice in the PyTorch image")
path = Path("tools/nvvm/libdevice/libdevice.10.bc")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(data)
print(source, len(data), "bytes")
