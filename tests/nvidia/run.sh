#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Run from the unpacked bundle with Ubuntu 22.04's /usr/bin/python3.
set -euo pipefail
[[ ${1:-} =~ ^[1-9][0-9]{0,2}$ ]] || { echo 'usage: run.sh MINUTES [--dry] [PART ...]'; exit 2; }
seconds=$(($1 * 60))
shift
dry=0
if [[ ${1:-} == --dry ]]; then dry=1; shift; fi

# Do this before any unpacking, dependency installation or hardware check. A repeat never
# postpones an existing deadline. The CLI and its dependencies are already in the bundle.
export PYTHONPATH="$PWD/tools/cli"
export PYTHONDONTWRITEBYTECODE=1
if (( dry )); then
    echo "dry: after $seconds seconds: vastai destroy instance CONTAINER_ID --yes"
else
    [[ ${CONTAINER_ID:-} =~ ^[0-9]+$ && -n ${CONTAINER_API_KEY:-} ]] || { echo 'Missing instance credentials'; exit 2; }
    export VAST_API_KEY="$CONTAINER_API_KEY"
    nohup setsid bash -c '
        sleep "$1"
        for retry in 1 2 3; do
            timeout 25 /usr/bin/python3 tools/cli/bin/vastai destroy instance "$CONTAINER_ID" --yes
            sleep 5
        done
    ' deadline "$seconds" </dev/null >/dev/null 2>&1 &
    guard=$!
    shown=$(timeout 30 /usr/bin/python3 tools/cli/bin/vastai show instance "$CONTAINER_ID" --quiet 2>/dev/null) || shown=
    [[ $shown == "$CONTAINER_ID" ]] && kill -0 "$guard" || { echo 'Cannot verify the instance deadline. Destroy externally now.'; exit 2; }
fi
unset CONTAINER_API_KEY VAST_API_KEY
exec 9>run.lock
flock -n 9 || { echo 'This bundle is already running'; exit 2; }
mkdir -p results
trap 'tar -czf results.tar.gz results' EXIT
/usr/bin/python3 tools/cli/bin/vastai destroy instance --help | grep -- '--yes'
/usr/bin/python3 tools/cli/bin/vastai show instance --help >/dev/null
unset PYTHONPATH
export PATH="$PWD/tools:$PATH" CUDA_PATH="$PWD/tools"
export TORCH2RUST_TEST_ROOT="$PWD" TORCH2RUST_TEST_BIN="$PWD/bin"
export LD_LIBRARY_PATH="$PWD/bin:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/target-python" HAS_CUDA=1
unset TORCH2RUST_EXPERIMENTAL_CUDA
ulimit -c 0
if [[ ! -f unpacked ]]; then
    zstd -dc --long=29 programs.tar.zst | tar -xf -
    touch unpacked
fi
sha256sum -c files.sha256
{
    date -u
    cat commit
    grep -m1 'model name' /proc/cpuinfo
    if command -v nvidia-smi >/dev/null; then
        timeout 10 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo 'nvidia-smi failed'
    fi
} | tee results/machine
/usr/bin/python3 tests/nvidia/libdevice.py
uv --version
timeout 480 uv sync --project tests/nvidia --locked --no-build --python 3.14.11 --managed-python
python=tests/nvidia/.venv/bin/python
if (( dry )); then
    "$python" tests/nvidia/jobs.py --check
    "$python" -m pytest -q python/tests/test_module.py -k cuda
fi
export TORCH2RUST_EXPERIMENTAL_CUDA=1
"$python" -c 'import torch, torch2rust
assert torch.__version__ == "2.12.1+cu126" and torch2rust.backends.cuda.is_built()
print(torch.__version__, torch.version.cuda)
if not (torch.cuda.is_available() and torch2rust.cuda.is_available()):
    print("No usable NVIDIA GPU")
    raise SystemExit(77)
print(torch.cuda.get_device_name(0))' >results/status || { code=$?; cat results/status; exit "$code"; }
cat results/status
if (( dry )); then exit 0; fi
"$python" tests/nvidia/jobs.py "$((seconds - SECONDS - 90))" "$@"
