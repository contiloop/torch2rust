# SPDX-License-Identifier: BSD-3-Clause
"""Keep CPU case selection (including gradient sampling) off the rental."""
import importlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parity"))
os.environ["TORCH2RUST_PREPARE_CUDA"] = "1"
suite, destination = sys.argv[1:]
folder = Path(destination) / suite
folder.mkdir(parents=True, exist_ok=True)
torch.backends.mkldnn.set_flags(False)
torch.manual_seed(0)
for case in importlib.import_module(f"suites.{suite}").cases():
    (folder / f"{case.name}.json").write_text(json.dumps(case.args).replace('"mps"', '"cuda"'))
    print(suite, case.name, len(case.args.get("calls", [])))
