# SPDX-License-Identifier: BSD-3-Clause
"""Exercise real process exits and the report without a GPU."""
import json
import sys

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
                              failed=["bad"], not_run=["omitted"], completed=["good", "later"])
        assert (jobs.RESULTS / "differences.txt").read_text() == "bad {1}"
        assert (jobs.RESULTS / "hang.exit").read_text().strip() == "124"
        monkeypatch.setattr(jobs, "run", lambda *args: sys.exit("repeated a finished job"))
