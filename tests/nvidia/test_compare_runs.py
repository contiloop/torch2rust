# SPDX-License-Identifier: BSD-3-Clause
"""A repeated family or operator does not establish a repeated input."""

import json

import pytest

from compare_runs import compare


def save(folder, calls, **statuses):
    folder.mkdir()
    summary = dict(different=len(calls), completed=[], failed=[], crashed=[], not_run=[], no_comparisons=[])
    (folder / "summary.json").write_text(json.dumps(summary | statuses))
    (folder / "differences.txt").write_text("\n".join(f"{job} {json.dumps(call)}" for job, call in calls))


def test_repeats_preserve_job_input_and_multiplicity(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    job = "gpu_ops.attentions"
    alternate = "without_matrix_blocks." + job
    call = {"op": "attention", "args": {"size": [2, 3], "stride": [3, 1]}}
    reordered = {"args": {"stride": [3, 1], "size": [2, 3]}, "op": "attention"}
    changed = {"op": "attention", "args": {"size": [2, 3], "stride": [1, 2]}}
    save(before, [(job, call), (alternate, call)], failed=[job, alternate])
    save(after, [(job, reordered), (job, reordered), (job, changed)], failed=[job], not_run=[alternate])
    report = compare(before, after)
    assert f"| `{job}` | `attention` | 1 | 3 | 1 |" in report
    assert f"| `{alternate}` | `attention` | 1 | not run |" in report


@pytest.mark.parametrize("state, label", [
    ("crashed", "crashed"), ("no_comparisons", "no comparisons"), ("failed", "failed"),
    ("not_run", "not run"), ("completed", "0"), ("absent", "absent"),
])
def test_an_absent_difference_is_not_a_pass(tmp_path, state, label):
    before, after = tmp_path / "before", tmp_path / "after"
    save(before, [("g", {"op": "sort"})], failed=["g"])
    save(after, [], **({} if state == "absent" else {state: ["g"]}))
    assert f"| `g` | `sort` | 1 | {label} |" in compare(before, after)


def test_incomplete_evidence_is_rejected(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    save(before, [], different=1)
    save(after, [])
    with pytest.raises(ValueError, match="different"):
        compare(before, after)


def test_other_operator_still_differs_in_a_finished_job(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    job = "gpu_aten_ops.variants"
    fixed = (job, {"op": "nonzero_static.out"})
    unfixed = (job, {"op": "sort"})
    save(before, [fixed, unfixed], failed=[job], different_by_job={job: 2})
    save(after, [unfixed], failed=[job], different_by_job={job: 1})
    report = compare(before, after)
    assert f"| `{job}` | `nonzero_static.out` | 1 | 0 | 0 |" in report
    assert f"| `{job}` | `sort` | 1 | 1 | 1 |" in report


def test_old_timeout_log_keeps_partial_differences(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    call = ("interrupted", {"op": "gamma"})
    save(before, [call], failed=["interrupted"])
    save(after, [call, ("other", {"op": "sort"})], failed=["other"], crashed=["interrupted"], different=1)
    report = compare(before, after)
    assert "| `interrupted` | `gamma` | 1 | crashed (1 recorded) | 1 |" in report
    assert "| `other` | `sort` | absent | 1 | 0 |" in report


def test_partial_log_cannot_cover_a_missing_record_elsewhere(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    save(before, [])
    save(after, [("crash", {"op": "gamma"})], failed=["other"], crashed=["crash"], different_by_job={"other": 1})
    with pytest.raises(ValueError, match="different"):
        compare(before, after)
