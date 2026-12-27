# SPDX-License-Identifier: BSD-3-Clause
"""Run with .venv/bin/python -m pytest xtask/test_parallel.py."""

import sys

import pytest

from parallel import DEFAULT, capacity, commands, execute, limits, plan


def test_cpu_and_memory_quotas_apply_to_the_whole_machine(tmp_path):
    (tmp_path / "cpu.max").write_text("5375999 100000")
    (tmp_path / "memory.max").write_text(str(36 << 30))
    (tmp_path / "memory.current").write_text(str(12 << 30))
    assert limits(tmp_path, 56, 290) == (53, 24)
    (tmp_path / "cpu.max").write_text("max 100000")
    (tmp_path / "memory.max").write_text("max")
    assert limits(tmp_path, 12, 8) == (12, 8)
    assert capacity(53, 290, 100, 3) == [18, 18, 17]
    assert capacity(53, 24, 100, 3) == [5, 5]
    assert capacity(53, 290, 26, 3) == [53]
    with pytest.raises(ValueError):
        capacity(53, 4, 100, 3)
    with pytest.raises(ValueError):
        capacity(53, 290, 3, 3)


def test_every_part_has_a_separate_cargo_target_and_budget(tmp_path):
    assert set(DEFAULT) == {"checks", "python", "rust"}
    assert [commands(name)[-1] for name in DEFAULT] == list(DEFAULT)
    parts = (*DEFAULT, "cuda-build", "training", "linking")
    jobs = plan(parts, tmp_path)
    assert len({job.target for job in jobs}) == len(jobs)
    assert next(j for j in jobs if j.name == "python").target == tmp_path / "target/parallel/python"
    assert "--no-run" in commands("cuda-build")
    for bad in [("rust", "rust"), ("bogus",), ()]:
        with pytest.raises(ValueError):
            plan(bad, tmp_path)


def test_ready_work_refills_a_slot_and_failures_remain_visible(tmp_path):
    # The first child waits for the third. A barrier between waves would time out.
    jobs = plan(DEFAULT, tmp_path)
    marker = tmp_path / "ready"
    wait = """import time, pathlib, sys
end = time.monotonic() + 10
while not pathlib.Path(sys.argv[1]).exists():
    assert time.monotonic() < end
    time.sleep(.02)
"""
    scripts = [wait, "raise SystemExit(7)", "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()"]
    for job, script in zip(jobs, scripts):
        job.argv = [sys.executable, "-c", script, str(marker)]
    assert execute(jobs, [3, 2], tmp_path) == {DEFAULT[1]: 7}
    assert marker.exists()
    assert all((tmp_path / f"{name}.log").exists() for name in DEFAULT)


def test_failed_launch_does_not_block_remaining_commands(tmp_path):
    jobs = plan(("rust", "python"), tmp_path)
    jobs[0].argv = [str(tmp_path / "missing")]
    jobs[1].argv = [sys.executable, "-c", "import os; print(os.environ['CARGO_BUILD_JOBS'])"]
    assert execute(jobs, [2], tmp_path) == {"rust": 127}
    assert (tmp_path / "python.log").read_text().strip() == "2"

def test_cached_outputs_cannot_silently_consume_the_next_build_budget(tmp_path):
    jobs = plan(("rust", "checks"), tmp_path)
    for job in jobs:
        job.argv = [sys.executable, "-c", "pass"]
    free = iter([24, 7])
    assert execute(jobs, [2], tmp_path, lambda: next(free)) == {"checks": 1}
    assert not (tmp_path / "checks.log").exists()


def test_reclaimable_memory_and_legacy_limits(tmp_path):
    (tmp_path / "memory.max").write_text(str(24 << 30))
    (tmp_path / "memory.current").write_text(str(22 << 30))
    (tmp_path / "memory.stat").write_text(f"file {18 << 30}\ninactive_file {12 << 30}\n")
    assert limits(tmp_path, 16, 64) == (16, 14)
    assert limits(tmp_path, 16, 8) == (16, 8)
    (tmp_path / "memory.max").unlink()
    (tmp_path / "memory.limit_in_bytes").write_text(str(24 << 30))
    (tmp_path / "memory.usage_in_bytes").write_text(str(22 << 30))
    (tmp_path / "cpu.cfs_quota_us").write_text("360000")
    (tmp_path / "cpu.cfs_period_us").write_text("100000")
    assert limits(tmp_path, 32, 64) == (3, 14)


def test_detached_launcher_restores_interrupts_and_cleans_children(tmp_path):
    # A background shell can ignore Ctrl-C. The interruption tests in test_workers.py
    # must still be able to interrupt their own process group.
    import os
    import signal
    import subprocess
    import time
    from pathlib import Path

    program = """
import os, signal, sys
from pathlib import Path
from parallel import execute, plan
signal.signal(signal.SIGINT, signal.SIG_IGN)
folder = Path(sys.argv[1])
jobs = plan(("rust", "checks"), folder)
jobs[0].argv = [sys.executable, "-c", "import os,signal;os.kill(os.getpid(),signal.SIGINT)"]
jobs[1].argv = [sys.executable, "-c", '''
import os, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(30)
''', str(folder / "pid")]
print(execute(jobs, [2], folder))
"""
    proc = subprocess.Popen([sys.executable, "-c", program, str(tmp_path)],
                            cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "pid").exists() or not (tmp_path / "pid").read_text():
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(.02)
        pid = int((tmp_path / "pid").read_text())
        proc.send_signal(signal.SIGHUP)
        output, _ = proc.communicate(timeout=8)
        assert "rust exit 0 " not in output
        assert "checks" in output and "129" in output
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_hardware_is_opt_in_and_cannot_share_a_target_with_a_running_build(tmp_path):
    from parallel import environment

    hardware, = plan(["cuda-test"], tmp_path)
    build, = plan(["cuda-build"], tmp_path)
    assert build.target == hardware.target
    with pytest.raises(ValueError):
        plan(["cuda-test", "cuda-build"], tmp_path)
    assert "--no-run" not in hardware.argv
    assert {"commands", "special_values"} <= set(hardware.argv)
    env = environment(hardware, 8)
    assert env["TORCH2RUST_EXPERIMENTAL_CUDA"] == env["TORCH2RUST_TEST_CUDA_REQUIRED"] == "1"
    for job in plan((*DEFAULT, "cuda-build"), tmp_path):
        env = environment(job, 8)
        assert "TORCH2RUST_TEST_CUDA_REQUIRED" not in env
        assert "TORCH2RUST_EXPERIMENTAL_CUDA" not in env


def test_training_can_be_shared_without_building_the_same_example_twice(tmp_path):
    jobs = plan(("training",), tmp_path)
    assert [job.argv for job in jobs] == [
        ["cargo", "xtask", "training", language] for language in ("rust", "c", "python")
    ]
    assert len({job.target for job in jobs}) == 3
    assert plan(["training-python"], tmp_path) == [jobs[2]]
    with pytest.raises(ValueError):
        plan(["training", "training-rust"], tmp_path)
