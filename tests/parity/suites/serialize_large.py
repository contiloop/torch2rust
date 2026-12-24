# SPDX-License-Identifier: BSD-3-Clause
"""Archives with records of 4 GB and more, and with records behind them.

PyTorch only reserves the place for the data (``skip_data``), so the files take no space on the disk.
The outputs are the bytes in front of the large record and those behind it.
"""

import tempfile
from pathlib import Path

import torch
from parity import Case
from suites import serialize_pt


def cases():
    # A size of 2^32 - 1 already needs the larger fields.
    for size in (2**32 - 2, 2**32 - 1, 5 * 2**30):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "large.pt"
            value = {"large": torch.empty(size, dtype=torch.uint8), "small": torch.empty(2)}
            with torch.serialization.skip_data():
                torch.save(value, path)
            start = torch._C.PyTorchFileReader(str(path)).get_record_offset("data/0")
            with path.open("rb") as file:
                head = file.read(start)
                file.seek(start + size)
                tail = file.read()
        yield Case(
            f"{size} bytes",
            "large",
            lambda parts=(head, tail): [serialize_pt.as_tensor(part) for part in parts],
            args={"zeros": size},
        )
