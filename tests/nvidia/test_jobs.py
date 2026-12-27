# SPDX-License-Identifier: BSD-3-Clause
"""Exercise real process exits and the report without a GPU."""
import json
import sys
from pathlib import Path

import pytest

import jobs


def test_resume_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    commands = {
        "good": "print('3 calls, 1 skipped, 0 wrong')",
        "bad": "print('different: {1}'); print('2 calls, 0 skipped, 1 wrong'); exit(1)",
        "crash": "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
        "hang": "import time; time.sleep(20)",
        "later": "print('last')",
        "omitted": "exit(1)",
    }
    plan = [("part" if name != "omitted" else "other", name, [sys.executable, "-c", source], 1, {})
            for name, source in commands.items()]
    monkeypatch.setattr(jobs, "jobs", lambda: plan)
    monkeypatch.setattr(sys, "argv", ["jobs.py", "20", "part"])
    for _ in range(2):
        try:
            jobs.main()
        except SystemExit as error:
            assert error.code == 1
        else:
            raise AssertionError("a crash must fail the run")
        report = json.loads((jobs.RESULTS / "summary.json").read_text())
        assert report == dict(compared=4, equal=3, different=1, not_supported=1, crashed=["crash", "hang"],
                              failed=["bad"], not_run=["omitted"], no_comparisons=[], completed=["good", "later"],
                              skipped_tests={}, different_by_job={"good": 0, "bad": 1})
        assert (jobs.RESULTS / "differences.txt").read_text() == "bad {1}"
        assert (jobs.RESULTS / "hang.exit").read_text().strip() == "124"
        monkeypatch.setattr(jobs, "run", lambda *args: sys.exit("repeated a finished job"))


def test_families_overlap_and_finish_before_measurement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    source = """
from pathlib import Path
import time, sys
Path(sys.argv[1]).touch()
while not Path(sys.argv[2]).exists():
    time.sleep(.01)
print('1 calls, 0 skipped, 0 wrong')
"""
    plan = [("operators", f"gpu_ops.{a}", [sys.executable, "-c", source, a, b], 3,
             {"TORCH2RUST_TEST_FAMILY": a}) for a, b in (("a", "b"), ("b", "a"))]
    check = "from pathlib import Path; assert len(list(Path('results').glob('*.exit'))) == 2"
    plan.append(("bench", "last", [sys.executable, "-c", check], 3, {}))
    monkeypatch.setattr(jobs, "jobs", lambda: plan)
    monkeypatch.setattr(sys, "argv", ["jobs.py", "10"])
    jobs.main()
    assert json.loads((jobs.RESULTS / "summary.json").read_text())["equal"] == 2


def test_operator_jobs_require_every_kernel_test_and_its_arguments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    calls = Path("calls", "gpu_ops")
    calls.mkdir(parents=True)
    (calls / "products.json").write_text('{"calls":[]}')
    names = {
        "bin/ops": {"every_family_has_a_test", "rowwise_prune_uses_device_memory", "gpu_ops::products"},
        "bin/gpu": {"every_family_has_a_test", "every_gradient_is_compared", "gradients_move_between_devices"},
        "bin/without_matrix_blocks": {"gpu_ops::products"},
    }
    moves = Path("calls", "gpu_autograd_ops", "moves.json")
    moves.parent.mkdir()
    moves.write_text('{"moves":[]}')
    plan = list(jobs.kernel_jobs(names))
    commands = {tuple(command): env for _, _, command, _, env in plan}
    assert commands["bin/ops", "--exact", "rowwise_prune_uses_device_memory"] == {}
    assert commands["bin/gpu", "--exact", "gradients_move_between_devices"] == {"TORCH2RUST_TEST_FAMILY": "moves"}
    for binary in ("bin/ops", "bin/without_matrix_blocks"):
        assert commands[binary, "--exact", "gpu_ops::products"] == {"TORCH2RUST_TEST_FAMILY": "products"}
    assert len({job[1] for job in plan}) == len(plan)
    jobs.check_coverage(plan, names)
    with pytest.raises(AssertionError, match="rowwise_prune"):
        jobs.check_coverage([job for job in plan if "rowwise_prune" not in job[2][-1]], names)
    (calls / "products.json").unlink()
    with pytest.raises(AssertionError, match="products"):
        jobs.check_coverage(plan, names)


def test_skipped_comparisons_do_not_count_as_success(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    for name, counts in [("empty", (0, 0, 0)), ("skips", (2, 2, 0)), ("wrong", (1, 0, 1))]:
        command = [sys.executable, "-c", "print('%d calls, %d skipped, %d wrong')" % counts]
        jobs.run(name, command, 5, {})
    report = jobs.summarize([("operators", name, [], 5, {}) for name in ("empty", "skips", "wrong")])
    assert report["completed"] == []
    assert report["no_comparisons"] == ["empty", "skips"]
    assert report["failed"] == ["wrong"]
    assert report["compared"] == 1 and report["not_supported"] == 2
    monkeypatch.setattr(jobs, "jobs", lambda: [("operators", "skips", [], 5, {})])
    monkeypatch.setattr(sys, "argv", ["jobs.py", "20", "skips"])
    with pytest.raises(SystemExit) as error:
        jobs.main()
    assert error.value.code == 1


def test_absent_family_counts_fail_even_if_the_program_exits_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    command = [sys.executable, "-c", "print('running 1 test')"]
    plan = []
    for family in ("moves", "binary"):
        env = {"TORCH2RUST_TEST_FAMILY": family}
        jobs.run(family, command, 5, env)
        plan.append(("gradients", family, command, 5, env))
    report = jobs.summarize(plan)
    assert report["failed"] == ["binary"] and report["completed"] == ["moves"]


def test_family_device_slots_respect_the_existing_visibility_order():
    # Test the scheduling arithmetic without claiming that a CUDA kernel ran.
    assert jobs.family_devices(2, None) == ["0", "1"] * 5
    assert jobs.family_devices(2, "3,1") == ["3", "1"] * 5
    assert jobs.family_devices(2, "GPU-a,GPU-b") == ["GPU-a", "GPU-b"] * 5
    assert jobs.family_devices(2, "2,0,-1,7") == ["2", "0"] * 5
    for count, visible in [(0, ""), (1, "4"), (1, None)]:
        assert jobs.family_devices(count, visible) == [None] * 10
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        jobs.family_devices(2, "3")


def test_command_skips_are_reported_without_hiding_a_missing_gpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    plan = []
    for name, reason in (("commands", "requires MPS"), ("missing", "because this machine has no GPU for torch2rust")):
        jobs.run(name, [sys.executable, "-c", f"print('test empty ... skipped, {reason}')"], 5, {})
        plan.append(("smoke", name, [], 5, {}))
    report = jobs.summarize(plan)
    assert report["skipped_tests"] == {"commands": ["test empty ... skipped, requires MPS"],
                                       "missing": ["test empty ... skipped, because this machine has no GPU for torch2rust"]}
    assert report["failed"] == ["missing"]


def test_successful_neighbor_cannot_hide_skipped_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    # Pytest returns zero if it collected tests but skipped every one.
    test = tmp_path / "test_unavailable.py"
    test.write_text('import pytest\n\ndef test_device():\n    pytest.skip("no second GPU")\n')
    plan = [
        ("part", "checked", [sys.executable, "-c", "print('1 calls, 0 skipped, 0 wrong')"], 5, {}),
        ("part", "unsupported", [sys.executable, "-c", "print('1 calls, 1 skipped, 0 wrong')"], 5, {}),
        ("part", "device", [sys.executable, "-m", "pytest", "-v", "-rs", str(test)], 30, {}),
    ]
    monkeypatch.setattr(jobs, "jobs", lambda: plan)
    monkeypatch.setattr(sys, "argv", ["jobs.py", "60", "part"])
    with pytest.raises(SystemExit) as error:
        jobs.main()
    assert error.value.code == 1
    report = json.loads((jobs.RESULTS / "summary.json").read_text())
    assert report["completed"] == ["checked"]
    assert report["no_comparisons"] == ["unsupported", "device"]
    assert "no second GPU" in " ".join(report["skipped_tests"]["device"])


def test_partial_records_survive_a_crash(tmp_path, monkeypatch):
    from compare_runs import compare

    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    source = """import os, signal
print('different: {"op":"exp"}', flush=True)
os.kill(os.getpid(), signal.SIGTERM)
"""
    commands = {
        "broken": source,
        "finished": """print('different: {"op":"log"}')
print("4 calls, 1 skipped, 1 wrong")
raise SystemExit(101)""",
    }
    plan = []
    for job, code in commands.items():
        command = [sys.executable, "-c", code]
        jobs.run(job, command, 5, {})
        plan.append(("operators", job, command, 5, {"TORCH2RUST_TEST_FAMILY": job}))
    summary = jobs.summarize(plan)
    assert summary["crashed"] == ["broken"] and summary["failed"] == ["finished"]
    assert (summary["compared"], summary["equal"], summary["different"]) == (3, 2, 1)
    report = compare(jobs.RESULTS, jobs.RESULTS)
    assert "crashed (1 recorded)" in report
    assert "| `finished` | `log` | 1 | 1 | 1 |" in report


def test_standalone_programs_report_skipped_devices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs.RESULTS.mkdir()
    reasons = {"copies": "Multi-GPU copies skipped, only one CUDA device visible",
               "python_epochs": "skipped: there is no device mps"}
    for name, line in reasons.items():
        jobs.run(name, [sys.executable, "-c", f"print({line!r})"], 5, {})
    summary = jobs.summarize([("smoke", name, [], 5, {}) for name in reasons])
    assert summary["skipped_tests"] == {name: [line] for name, line in reasons.items()}
    assert summary["completed"] == list(reasons)
