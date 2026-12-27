#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Run from the unpacked bundle on the PyTorch 2.12.1 CUDA 12.6 image.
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
            timeout 15 python3 -IS tests/nvidia/instance.py destroy 2>/dev/null ||
                timeout 240 python3 tools/cli/bin/vastai destroy instance "$CONTAINER_ID" --yes
            sleep 5
        done
    ' deadline "$seconds" </dev/null >/dev/null 2>&1 &
    guard=$!
    echo "$((now + seconds))" >deadline
    # The first start of the CLI took 40 seconds on a rented machine, because it compiles its imports.
    if timeout 15 python3 -IS tests/nvidia/instance.py show 2>/dev/null; then
        shown=$CONTAINER_ID
    else
        shown=$(timeout 240 python3 tools/cli/bin/vastai show instance "$CONTAINER_ID" --quiet 2>/dev/null) || shown=
    fi
    [[ $shown == "$CONTAINER_ID" ]] && kill -0 "$guard" || { echo 'Cannot verify the instance deadline. Destroy externally now.'; exit 2; }
fi
unset CONTAINER_API_KEY VAST_API_KEY
export PYTHONDONTWRITEBYTECODE=1
exec 9>run.lock
flock -n 9 || { echo 'This bundle is already running'; exit 2; }
mkdir -p results
trap 'tar -czf results.tar.gz results' EXIT
if (( dry )); then
    python3 tools/cli/bin/vastai destroy instance --help | grep -- '--yes'
    python3 tools/cli/bin/vastai show instance --help >/dev/null
fi
unset PYTHONPATH
export PATH="$PWD/tools:$PATH" CUDA_PATH="$PWD/tools"
export TORCH2RUST_TEST_ROOT="$PWD" TORCH2RUST_TEST_BIN="$PWD/bin"
export LD_LIBRARY_PATH="$PWD/bin:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/target-python:$PWD/tools/packages" HAS_CUDA=1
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
python3 -c 'import sys, torch, numpy
assert sys.version_info[:2] == (3, 12) and torch.__version__ == "2.12.1+cu126", (sys.version, torch.__version__)
print(sys.version, torch.__version__, numpy.__version__)'
if [[ ! -f installed ]]; then
    python3 -m pip install --no-index --disable-pip-version-check --no-compile --no-deps --require-hashes \
        --find-links wheels --target tools/packages -r requirements.txt
    mkdir -p tests/nvidia/.venv/bin
    ln -sf "$(command -v python3)" tests/nvidia/.venv/bin/python
    touch installed
fi
python=tests/nvidia/.venv/bin/python
"$python" tests/nvidia/libdevice.py
# Check the library the C programs load, independently of Rust and Python.
bin/cuda.exe with
if (( dry )); then
    "$python" -m pytest -q -rs tests/parity tests/nvidia
    "$python" tests/nvidia/jobs.py --check
    for suite in gpu_aten_ops gpu_ops gpu_autograd_ops; do
        "$python" tests/nvidia/prepare.py "$suite" /tmp/check-calls
    done
    diff -qr calls /tmp/check-calls
    "$python" -m pytest -q python/tests/test_module.py -k cuda
    "$python" -m pytest -q python/tests/test_cuda_devices.py::test_second_device_training_inputs_on_cpu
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
