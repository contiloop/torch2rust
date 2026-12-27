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
    assert len({job.target for job in jobs}) == len(parts)
    assert next(j for j in jobs if j.name == "python").target == tmp_path / "target"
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
