#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Run from the unpacked bundle on Ubuntu 22.04.
set -euo pipefail
[[ ${1:-} =~ ^[1-9][0-9]{0,2}$ ]] || { echo 'usage: run.sh MINUTES [--dry] [PART ...]'; exit 2; }
seconds=$(($1 * 60))
shift
dry=0
if [[ ${1:-} == --dry ]]; then dry=1; shift; fi

# Do this before any unpacking, dependency installation or hardware check. A repeat never
# postpones an existing deadline. The CLI and its dependencies are already in the bundle.
export PYTHONPATH="$PWD/tools/cli"
if (( dry )); then
    echo "dry: after $seconds seconds: vastai destroy instance CONTAINER_ID --yes"
else
    # vast.ai gives these to the first process, and a command over SSH does not inherit them.
    while IFS= read -r -d '' line; do
        case $line in CONTAINER_ID=*|CONTAINER_API_KEY=*) export "$line" ;; esac
    done </proc/1/environ
    [[ ${CONTAINER_ID:-} =~ ^[0-9]+$ && -n ${CONTAINER_API_KEY:-} ]] || { echo 'Missing instance credentials'; exit 2; }
    # The original watchdog is still running on reconnect. Leave time to fetch its results.
    now=$(date +%s)
    if [[ -f deadline ]]; then
        read -r end <deadline
        [[ $end =~ ^[0-9]+$ ]] || exit 2
        if (( end < now + seconds )); then seconds=$((end - now)); fi
        (( seconds > 0 )) || { echo 'Deadline expired. Confirm deletion externally.'; exit 2; }
    fi
    export VAST_API_KEY="$CONTAINER_API_KEY"
    nohup setsid bash -c '
        sleep "$1"
        for retry in {1..20}; do
            timeout 240 tools/python/bin/python3 tools/cli/bin/vastai destroy instance "$CONTAINER_ID" --yes
            sleep 5
        done
    ' deadline "$seconds" </dev/null >/dev/null 2>&1 &
    guard=$!
    echo "$((now + seconds))" >deadline
    # The first start of the CLI took 40 seconds on a rented machine, because it compiles its imports.
    shown=$(timeout 240 tools/python/bin/python3 tools/cli/bin/vastai show instance "$CONTAINER_ID" --quiet 2>/dev/null) || shown=
    [[ $shown == "$CONTAINER_ID" ]] && kill -0 "$guard" || { echo 'Cannot verify the instance deadline. Destroy externally now.'; exit 2; }
fi
unset CONTAINER_API_KEY VAST_API_KEY
export PYTHONDONTWRITEBYTECODE=1
exec 9>run.lock
flock -n 9 || { echo 'This bundle is already running'; exit 2; }
mkdir -p results
trap 'tar -czf results.tar.gz results' EXIT
tools/python/bin/python3 tools/cli/bin/vastai destroy instance --help | grep -- '--yes'
tools/python/bin/python3 tools/cli/bin/vastai show instance --help >/dev/null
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
tools/python/bin/python3 tests/nvidia/libdevice.py
uv --version
remaining=$((seconds - SECONDS - 90))
(( remaining > 0 )) || { echo 'No time left for installation'; exit 124; }
timeout "$remaining" uv sync --project tests/nvidia --locked --no-build --python "$PWD/tools/python/bin/python3" --no-python-downloads
python=tests/nvidia/.venv/bin/python
if (( dry )); then
    "$python" -m pytest -q tests/nvidia/test_jobs.py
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
