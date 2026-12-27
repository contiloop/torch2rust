# SPDX-License-Identifier: BSD-3-Clause
"""Compare the recorded calls of two NVIDIA runs, preserving separate kernel paths."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def read(folder):
    summary = json.loads((folder / "summary.json").read_text())
    status = {job: key.replace("_", " ") for key in
              ("completed", "failed", "crashed", "no_comparisons", "not_run") for job in summary[key]}
    calls = defaultdict(Counter)
    recorded = Counter()
    for line in (folder / "differences.txt").read_text().splitlines():
        job, raw = line.split(" ", 1)
        spec = json.loads(raw)
        op = spec["op"]
        if not all(re.fullmatch(r"[a-zA-Z0-9_.:]+", label) for label in (job, op)):
            raise ValueError(f"{folder}: invalid job or operator name")
        calls[job, op][json.dumps(spec, sort_keys=True)] += 1
        recorded[job] += 1
    reported = summary.get("different_by_job")
    if reported is None:
        # Older runs only have a grand total. Accept a surplus only when
        # the records from interrupted jobs account for it exactly.
        reported = recorded if recorded.total() == summary["different"] else {
            job: n for job, n in recorded.items() if status.get(job) != "crashed"
        }
    if sum(reported.values()) != summary["different"] or any(recorded[job] != n for job, n in reported.items()):
        raise ValueError(f"{folder}: different count does not match recorded calls")
    for job in recorded:
        if job not in reported and status.get(job) not in ("crashed", "failed"):
            raise ValueError(f"{folder}: no different count for {job}")
        if job in reported and status.get(job) == "failed":
            # The job reported counts and failed on other operators. An
            # absent operator has zero recorded differences in that job.
            status[job] = "counted"
    return status, calls


def count(status, job, entries):
    state = status.get(job, "absent")
    if entries:
        if state in ("crashed", "failed"):
            return f"{state} ({entries.total()} recorded)"
        return entries.total()
    return 0 if state in ("completed", "counted") else state


def compare(before, after):
    previous, old = read(before)
    current, new = read(after)
    rows = [
        "# NVIDIA differences by recorded call",
        "",
        "A repeat has the same job and complete JSON call description. Changed inputs and kernel paths count separately.",
        "Zero means no difference was recorded for this operator in a job with results. Its inputs may have changed.",
        "Records printed before an interruption are labeled separately and can still identify a repeated call.",
        "",
        "| Job | Operator | Earlier | Later | Repeated |",
        "| --- | --- | --- | --- | --- |",
    ]
    repeated = 0
    for job, op in sorted(old.keys() | new.keys()):
        a, b = old[job, op], new[job, op]
        matches = (a & b).total()
        repeated += matches
        rows.append(f"| `{job}` | `{op}` | {count(previous, job, a)} | {count(current, job, b)} | {matches} |")
    rows.extend(["", f"Repeated call descriptions, counting duplicates up to their earlier frequency: {repeated}.",
                 "Consult both summaries for skips, crashes, missing jobs and failures without call records."])
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(compare(args.before, args.after))
