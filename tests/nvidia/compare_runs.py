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
    for line in (folder / "differences.txt").read_text().splitlines():
        job, raw = line.split(" ", 1)
        spec = json.loads(raw)
        op = spec["op"]
        if not all(re.fullmatch(r"[a-zA-Z0-9_.:]+", label) for label in (job, op)):
            raise ValueError(f"{folder}: invalid job or operator name")
        calls[job, op][json.dumps(spec, sort_keys=True)] += 1
    if sum(group.total() for group in calls.values()) != summary["different"]:
        raise ValueError(f"{folder}: different count does not match recorded calls")
    return status, calls


def count(status, job, entries):
    if entries:
        return entries.total()
    state = status.get(job, "absent")
    return 0 if state == "completed" else state


def compare(before, after):
    previous, old = read(before)
    current, new = read(after)
    rows = [
        "# NVIDIA differences by recorded call",
        "",
        "A repeat has the same job and complete JSON call description. Changed inputs and kernel paths count separately.",
        "Zero means the job completed without a recorded difference for this operator. Its inputs may have changed.",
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
