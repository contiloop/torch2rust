#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail
export RUSTFLAGS="--remap-path-prefix=$PWD=/torch2rust --remap-path-prefix=$CARGO_HOME/registry/src=/cargo"
bundle=target/nvidia
mkdir -p "$bundle"/{bin,tools}
git -c safe.directory="$PWD" archive HEAD | tar -x -C "$bundle"
git -c safe.directory="$PWD" rev-parse HEAD > "$bundle/commit"
uv python install 3.12 3.14.11
python=$(uv python find 3.12)
uv pip install --python "$python" --target "$bundle/tools/cli" --compile-bytecode --only-binary :all: --require-hashes -r tests/nvidia/cli.txt
"$python" -m compileall -q --invalidation-mode unchecked-hash -f "$bundle/tools/cli"
uv export --project tests/nvidia --locked --no-emit-project -o "$bundle/requirements.txt" >/dev/null
uv run --no-project --python "$python" --with pip==25.3 python -m pip download --only-binary :all: \
    --require-hashes -r "$bundle/requirements.txt" -d "$bundle/wheels"
PYTHONPATH="$bundle/tools/cli" "$python" "$bundle/tools/cli/bin/vastai" destroy instance --help | grep -- '--yes'
cargo xtask data
cp -r data "$bundle/"
cargo test --locked --release --no-run --features cuda \
    -p torch2rust-gpu -p torch2rust-autograd -p torch2rust -p torch2rust-capi \
    --test cuda_switch --test commands --test ops --test special_values --test without_matrix_blocks \
    --test gpu --test gpu_convolutions --test first_use --test cuda \
    --test mnist_cnn --test mnist_mlp --test char_gpt --message-format=json-render-diagnostics > target/programs.json
python3 - <<'PY'
import json, shutil
for line in open("target/programs.json"):
    item = json.loads(line)
    if item.get("executable") and item["target"]["kind"] == ["test"]:
        name = item["target"]["name"]
        package = item["manifest_path"].split("/")[-2]
        if name == "ops" and package != "torch2rust-gpu":
            continue
        if package == "torch2rust-capi":
            name = "c_" + name
        shutil.copy(item["executable"], "target/nvidia/bin/" + name)
PY
cp target/release/deps/libtorch2rust_c.so "$bundle/bin/"
for source in examples/c/mnist_mlp.c crates/torch2rust-capi/tests/programs/{mnist_steps,cuda}.c; do
    cc -std=c11 -O2 -Icrates/torch2rust-capi/include "$source" -L"$bundle/bin" -ltorch2rust_c -lm -pthread \
        -o "$bundle/bin/$(basename "$source" .c).exe"
done
cargo xtask python --cuda
cp -r target/python "$bundle/target-python"
# Fix the calls on the CPU once. Only the rented GPU can supply their answers.
uv sync --locked --python 3.14.11 --no-python-downloads
cargo test --locked --release -p torch2rust-gpu --features cuda --lib weight_gradient_keeps_rounding_error -- --nocapture
for suite in gpu_aten_ops gpu_ops gpu_autograd_ops; do
    .venv/bin/python tests/nvidia/prepare.py "$suite" "$bundle/calls"
done
# Compress the similar LLVM copies together. A gzip wrapper keeps the bootstrap usable on plain Ubuntu.
(cd "$bundle" && tar -cf - bin target-python | zstd --long=29 -12 -o programs.tar.zst)
cp /usr/bin/zstd "$bundle/tools/"
(cd "$bundle" && sha256sum bin/* target-python/torch2rust/*.so tools/zstd wheels/* programs.tar.zst | tee files.sha256)
tar -C "$bundle" --exclude=./bin --exclude=./target-python -czf nvidia.tar.gz .
stat -c '%n %s bytes' nvidia.tar.gz
sha256sum nvidia.tar.gz | tee SHA256SUMS
