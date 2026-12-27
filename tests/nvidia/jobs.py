# SPDX-License-Identifier: BSD-3-Clause
"""One process group per job. Keep completed logs after an interruption."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RESULTS = Path("results")
PYTHON = sys.executable
FLAGS = ["--nocapture", "--test-threads=1", "--include-ignored"]
SUITES = {"gpu_aten_ops": "ops", "gpu_ops": "ops", "gpu_autograd_ops": "gpu"}


def jobs():
    yield "special", "gpu_convolutions", ["bin/gpu_convolutions"], 240, {}
    yield "smoke", "commands", ["bin/commands"], 180, {}
    yield "smoke", "cuda", ["bin/cuda"], 30, {"TORCH2RUST_EXPERIMENTAL_CUDA": "0"}
    yield "smoke", "switch", ["bin/cuda_switch", "--skip", "with_the_feature::"], 30, {}
    yield "smoke", "first_use", ["bin/first_use"], 60, {}
    yield "smoke", "copies", [PYTHON, "tests/nvidia/check.py"], 60, {}
    for suite, binary in SUITES.items():
        part = "gradients" if binary == "gpu" else "operators"
        if part == "gradients":
            yield "special", "pytorch_special", [PYTHON, "tests/nvidia/check.py", "special"], 60, {}
            yield "special", "special_values", ["bin/special_values"], 180, {}
        for file in sorted(Path("calls", suite).glob("*.json")):
            family = file.stem
            test = family if binary == "gpu" else f"{suite}::{family}"
            if family == "moves":
                test = "gradients_move_between_devices"
            yield part, f"{suite}.{family}", [f"bin/{binary}", "--exact", test], 600, {"TORCH2RUST_TEST_FAMILY": family}
    for test in ("group_norm_of_a_frozen_input", "a_random_mask_applies_to_the_gradient", "long_attention_agrees_with_the_cpu"):
        yield "gradients", test, ["bin/gpu", "--exact", test], 180, {}
    for program in ("mnist_mlp", "mnist_cnn", "char_gpt", "c_mnist_mlp"):
        yield "training", program, [f"bin/{program}"], 600, {}
    yield "training", "python_epochs", [PYTHON, "python/tests/examples.py"], 900, {}
    yield "python", "bindings", [PYTHON, "-m", "pytest", "-v", "-rs", "python/tests/test_examples.py",
                                 "python/tests/test_nn_module.py::test_to", "python/tests/test_module.py",
                                 "python/tests/test_opinfo.py", "-k", "cuda"], 300, {}
    yield "python", "copies_and_display", [PYTHON, "-m", "pytest", "-v", "-rs",
        "python/tests/test_numpy.py::test_a_tensor_on_the_gpu_is_no_array",
        "python/tests/test_repr.py::test_devices", "python/tests/test_tensor.py::test_copies_on_a_gpu",
        "python/tests/test_tensor.py::test_half_is_true_for_an_output_of_uint8"], 120, {}
    for name in ("mnist_mlp", "mnist_cnn", "char_gpt", "matmul"):
        yield "bench", f"bench.{name}", [PYTHON, "tests/nvidia/measure.py", name], 180, {}


def check(plan):
    names = {}
    for path in sorted(Path("bin").iterdir()):
        if path.suffix in (".so", ".exe"):
            subprocess.run(["ldd", path], check=True)
            continue
        output = subprocess.check_output([path, "--list"], text=True, timeout=20)
        names[str(path)] = {line.removesuffix(": test") for line in output.splitlines() if line.endswith(": test")}
        print(path, len(names[str(path)]), "tests")
        assert names[str(path)]
    for binary in ("cuda", "cuda_switch", "first_use"):
        subprocess.run(["bin/" + binary, "--skip", "with_the_feature::"], check=True, timeout=90)
    subprocess.run(["bin/mnist_mlp.exe", "--help"], check=True)
    assert subprocess.run(["bin/mnist_steps.exe"]).returncode == 2
    checked = set()
    for _, name, command, _, _ in plan:
        if command[0].startswith("bin/"):
            tests = names[command[0]]
            if "--exact" in command:
                assert command[-1] in tests, name
        elif command[1] == "-m":
            subprocess.run([*command, "--collect-only"], check=True)
        elif command[1] not in checked:
            subprocess.run([*command, "--check"], check=True, timeout=60)
            checked.add(command[1])
    for suite in SUITES:
        assert list(Path("calls", suite).glob("*.json"))
    covered = {command[-1] for _, _, command, _, _ in plan if command[0] == "bin/gpu"}
    assert names["bin/gpu"] - covered == {"every_gradient_is_compared", "every_family_has_a_test"}
    for test in names["bin/ops"] - {"every_family_has_a_test"}:
        suite, family = test.split("::")
        assert Path("calls", suite, family + ".json").exists()


def run(name, command, limit, env):
    print(name, limit, "seconds available", flush=True)
    if command[0].startswith("bin/"):
        command = [*command, *FLAGS]
    with (RESULTS / f"{name}.log").open("w") as log:
        start = time.monotonic()
        process = subprocess.Popen(command, env=os.environ | env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = 124
        print("seconds", round(time.monotonic() - start, 2), "exit", code, file=log)
    (RESULTS / f"{name}.exit").write_text(f"{code}\n")


def summarize(plan):
    summary = dict(compared=0, equal=0, different=0, not_supported=0, crashed=[], failed=[], not_run=[], completed=[])
    differences = []
    for _, name, _, _, _ in plan:
        status = RESULTS / f"{name}.exit"
        if not status.exists():
            summary["not_run"].append(name)
            continue
        code = int(status.read_text())
        log = (RESULTS / f"{name}.log").read_text(errors="replace")
        if code < 0 or code == 124:
            summary["crashed"].append(name)
        elif code or "running 0 tests" in log or "skipped, because" in log:
            summary["failed"].append(name)
        else:
            summary["completed"].append(name)
        for total, skipped, wrong in re.findall(r"(\d+) calls, (\d+) skipped, (\d+) wrong", log):
            compared = int(total) - int(skipped)
            summary["compared"] += compared
            summary["equal"] += compared - int(wrong)
            summary["different"] += int(wrong)
            summary["not_supported"] += int(skipped)
        for line in log.splitlines():
            if "different: {" in line:
                differences.append(name + " " + line.split("different: ", 1)[1])
    (RESULTS / "differences.txt").write_text("\n".join(differences))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    plan = list(jobs())
    if sys.argv[1] == "--check":
        summarize(plan)
        return check(plan)
    end = time.monotonic() + int(sys.argv[1])
    wanted = set(sys.argv[2:])
    unknown = wanted - {key for part, name, *_ in plan for key in (part, name)}
    if unknown:
        raise SystemExit(f"unknown selection {unknown}")
    selected = {name for part, name, *_ in plan if not wanted or wanted.intersection((part, name))}
    pending = [job for job in plan if job[1] in selected and not (RESULTS / f"{job[1]}.exit").exists()]

    def execute(job):
        _, name, command, limit, env = job
        remaining = int(end - time.monotonic())
        if remaining > 0:
            run(name, command, min(limit, remaining), env)

    # Recheck numerical differences and dispatch first. Keep training and timing
    # isolated, and let only the coordinator write the shared report.
    priority = ("gpu_ops.convolutions", "gpu_aten_ops.normalizations", "gpu_aten_ops.poolings",
                "gpu_aten_ops.batch_norms", "gpu_aten_ops.attentions", "gpu_aten_ops.matrices",
                "gpu_aten_ops.clamps", "gpu_aten_ops.unary", "gpu_aten_ops.softmaxes",
                "gpu_autograd_ops.normalizations")
    families = [job for job in pending if "TORCH2RUST_TEST_FAMILY" in job[4]]
    first_family = families[0] if families else None
    families.sort(key=lambda job: priority.index(job[1]) if job[1] in priority else len(priority))
    for job in pending:
        if job is first_family:
            with ThreadPoolExecutor(max_workers=10) as pool:
                for future in as_completed([pool.submit(execute, item) for item in families]):
                    future.result()
                    summarize(plan)
        elif "TORCH2RUST_TEST_FAMILY" not in job[4]:
            execute(job)
            summarize(plan)
    summary = summarize(plan)
    print(json.dumps(summary))
    if selected.intersection(summary["crashed"] + summary["failed"] + summary["not_run"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
