# SPDX-License-Identifier: BSD-3-Clause
"""Read only the compressed libdevice member from NVIDIA's 21,172,353-byte wheel."""
import hashlib
import urllib.request
import zlib
from pathlib import Path

URL = ("https://files.pythonhosted.org/packages/25/1f/faf9b791027ebd6354be68700da3c3d8a3b3db3bdcf2f8070f2e6871a7f1/"
       "nvidia_cuda_nvcc_cu12-12.6.85-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl")
START, SIZE = 20875026, 277355
DIGEST = "8c593e48547f85458b6bfbed93a2e6b05484644ccc6b429bb0d8424e06a68b6c"
path = Path("tools/nvvm/libdevice/libdevice.10.bc")
if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
    request = urllib.request.Request(URL, headers={"Range": f"bytes={START}-{START + SIZE - 1}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status == 200:
            response.read(START)
        data = zlib.decompress(response.read(SIZE), -15)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise SystemExit("wrong libdevice checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
print(path, path.stat().st_size, "bytes")
