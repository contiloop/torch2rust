# SPDX-License-Identifier: BSD-3-Clause
"""Worker processes of a ``DataLoader``, for each way in which Python can start them. The programs are in
``worker_programs.py``. Each has a time limit, so that one that hangs fails."""

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch2rust

PROGRAMS = Path(__file__).resolve().parent / "worker_programs.py"
METHODS = ["fork", "spawn", "forkserver"]
# Every program takes a few seconds at most.
SECONDS = 90

needs_gpu = pytest.mark.skipif(
    not (sys.platform == "darwin" and torch2rust.backends.mps.is_available()), reason="this machine has no GPU of Apple"
)


def start(method, name, module="torch2rust"):
    environment = {**os.environ, "TESTED_MODULE": module, "PYTHONFAULTHANDLER": "1", "PYTHONWARNINGS": "ignore"}
    command = [sys.executable, str(PROGRAMS), method, name]
    # A group of its own, so that everything it has started can be ended.
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment, start_new_session=True)


def kill_group(program):
    try:
        os.killpg(program.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run(method, name, module="torch2rust"):
    program = start(method, name, module)
    try:
        output, errors = program.communicate(timeout=SECONDS)
    except subprocess.TimeoutExpired:
        kill_group(program)
        pytest.fail(f"{name} hangs with {method}:\n{program.communicate()[1][-3000:]}")
    assert program.returncode == 0, errors[-3000:]
    return json.loads(output.splitlines()[-1])


def is_running(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
    return bool(state.strip()) and not state.startswith("Z")


def wait_until_gone(pids, seconds=15):
    limit = time.monotonic() + seconds
    while any(is_running(pid) for pid in pids):
        assert time.monotonic() < limit, "a worker is left"
        time.sleep(0.05)


# What PyTorch prints does not depend on how its workers start, so `fork`, the fastest way, is enough.
@pytest.mark.parametrize("name", ["batches", "seeds", "info", "iterable", "options", "exceptions", "contents", "large_orders", "nested"])
def test_like_pytorch(name):
    programs = [("fork", name, "torch"), *((method, name) for method in METHODS)]
    with ThreadPoolExecutor() as pool:
        expected, *results = pool.map(lambda program: run(*program), programs)
    assert dict(zip(METHODS, results)) == dict.fromkeys(METHODS, expected)


@pytest.mark.parametrize("name", ["killed", "killed_between_batches", "timeout", "leaving", "many_batches", "not_picklable", "threads_in_copy", "arrays_with_the_memory_of_a_tensor"])
def test_programs(name):
    with ThreadPoolExecutor() as pool:
        for method, result in zip(METHODS, pool.map(lambda method: run(method, name), METHODS)):
            check_program(method, name, result)


def check_program(method, name, result):
    results = {
        "killed": ["RuntimeError", "RuntimeError", 12],
        "killed_between_batches": "RuntimeError",
        "timeout": "RuntimeError",
        "leaving": True,
        "many_batches": [150, True],
        "arrays_with_the_memory_of_a_tensor": [True, True],
        "threads_in_copy": [[600.0**3]] * 4,
    }
    if name == "not_picklable":
        # The exception of `pickle` depends on the version of Python.
        assert result in ("PicklingError", "AttributeError", "TypeError"), method
    else:
        assert result == results[name], method


def test_copies_while_threads_compute():
    assert run("fork", "other_threads") == [15 * 16, 4]


@needs_gpu
@pytest.mark.parametrize("method", METHODS)
def test_gpu(method):
    if method == "fork":
        assert run(method, "gpu") == "RuntimeError"
    else:
        assert run(method, "gpu") == [[[0.0, 0.0]], [[1.0, 1.0]]]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("which", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_interruption(method, which):
    """Whatever ends the main process, the workers end as well. Ctrl-C reaches all of them."""
    program = start(method, "interrupted")
    try:
        pids = json.loads(program.stdout.readline())
        assert len(pids) == 2 and all(is_running(pid) for pid in pids)
        time.sleep(0.1)
        if which == signal.SIGINT:
            os.killpg(program.pid, which)
        else:
            program.send_signal(which)
        program.wait(timeout=SECONDS)
        assert program.returncode != 0
        wait_until_gone(pids)
        errors = program.stderr.read()
        # Only the main process says that it was interrupted.
        assert errors.count("KeyboardInterrupt") <= 1 + (method != "fork"), errors
    finally:
        kill_group(program)


@pytest.mark.parametrize("method", METHODS)
def test_end_of_the_program(method):
    program = start(method, "end")
    try:
        pids = json.loads(program.stdout.readline())
        assert program.wait(timeout=SECONDS) == 0, program.stderr.read()
        wait_until_gone(pids)
        assert not program.stderr.read()
    finally:
        kill_group(program)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux shows shared memory as files")
def test_nothing_is_left_in_shared_memory():
    before = set(os.listdir("/dev/shm"))
    for method in METHODS:
        run(method, "leaving")
    left = {name for name in set(os.listdir("/dev/shm")) - before if "t2r" in name or "torch" in name}
    assert not left
