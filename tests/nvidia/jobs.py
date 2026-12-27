# SPDX-License-Identifier: BSD-3-Clause
"""One process group per job. Keep completed logs after an interruption."""
import json
import os
import queue
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RESULTS = Path("results")
PYTHON = sys.executable
FAMILY_WORKERS = 10
FLAGS = ["--nocapture", "--test-threads=1", "--include-ignored"]
SUITES = ("gpu_aten_ops", "gpu_ops", "gpu_autograd_ops")

# The two inventory checks load every family at once. The trial checks the inventory
# against the individual jobs instead, before the bundle reaches a GPU.
INVENTORY = {
    "bin/ops": {"every_family_has_a_test"},
    "bin/gpu": {"every_family_has_a_test", "every_gradient_is_compared"},
    "bin/without_matrix_blocks": set(),
}


def tests_in(binary):
    output = subprocess.check_output([binary, "--list"], text=True, timeout=20)
    tests = {line.removesuffix(": test") for line in output.splitlines() if line.endswith(": test")}
    assert tests, binary
    return tests


def kernel_jobs(names):
    for binary, inventory in INVENTORY.items():
        part = "gradients" if binary == "bin/gpu" else "operators"
        for test in sorted(names[binary] - inventory):
            command = [binary, "--exact", test]
            if binary == "bin/gpu":
                suite = "gpu_autograd_ops"
                family = "moves" if test == "gradients_move_between_devices" else test
                if not Path("calls", suite, family + ".json").exists():
                    # Standalone tests such as the dropout mask construct their own inputs.
                    yield part, test, command, 180, {}
                    continue
            elif "::" in test:
                suite, family = test.split("::", 1)
            else:
                yield part, test, command, 180, {}
                continue
            prefix = "without_matrix_blocks." if binary == "bin/without_matrix_blocks" else ""
            yield part, f"{prefix}{suite}.{family}", command, 600, {"TORCH2RUST_TEST_FAMILY": family}


def check_coverage(plan, names):
    assert len({job[1] for job in plan}) == len(plan), "duplicate job names"
    for binary, inventory in INVENTORY.items():
        covered = {command[-1] for _, _, command, _, _ in plan if command[0] == binary}
        assert covered == names[binary] - inventory, (binary, covered ^ (names[binary] - inventory))
    planned = {name for _, name, _, _, env in plan if "TORCH2RUST_TEST_FAMILY" in env}
    for name in planned:
        suite, family = name.split(".")[-2:]
        assert Path("calls", suite, family + ".json").is_file(), name
    for suite in SUITES:
        for file in Path("calls", suite).glob("*.json"):
            assert f"{suite}.{file.stem}" in planned, file


def jobs():
    yield "special", "gpu_convolutions", ["bin/gpu_convolutions"], 240, {}
    yield "smoke", "commands", ["bin/commands"], 180, {}
    yield "smoke", "cuda", ["bin/cuda"], 30, {"TORCH2RUST_EXPERIMENTAL_CUDA": "0"}
    yield "smoke", "switch", ["bin/cuda_switch", "--skip", "with_the_feature::"], 30, {}
    yield "smoke", "first_use", ["bin/first_use"], 60, {}
    yield "smoke", "copies", [PYTHON, "tests/nvidia/check.py"], 60, {}
    yield from kernel_jobs({binary: tests_in(binary) for binary in INVENTORY})
    yield "special", "pytorch_special", [PYTHON, "tests/nvidia/check.py", "special"], 60, {}
    yield "special", "special_values", ["bin/special_values"], 180, {}
    for program in ("mnist_mlp", "mnist_cnn", "char_gpt", "c_mnist_mlp"):
        yield "training", program, [f"bin/{program}"], 600, {}
    yield "training", "python_epochs", [PYTHON, "python/tests/examples.py"], 900, {}
    yield "python", "bindings", [PYTHON, "-m", "pytest", "-v", "-rs", "python/tests/test_examples.py",
                                 "python/tests/test_nn_module.py::test_to", "python/tests/test_module.py",
                                 "python/tests/test_opinfo.py", "python/tests/test_gradient_precision.py",
                                 "-k", "cuda"], 300, {}
    yield "python", "cuda_devices", [PYTHON, "-m", "pytest", "-v", "-rs",
        "python/tests/test_cuda_devices.py",
        "tests/parity/test_gpu_cuda.py::test_cuda_attention_matches_the_original_mask_call",
        "tests/parity/test_gpu_cuda.py::test_cuda_index_fill_reports_the_failing_gradient_and_recovers"], 600, {}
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
        names[str(path)] = tests_in(path)
        print(path, len(names[str(path)]), "tests")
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
    check_coverage(plan, names)


def run(name, command, limit, env):
    print(name, limit, "seconds available", flush=True)
    if command[0].startswith("bin/"):
        command = [*command, *FLAGS]
    with (RESULTS / f"{name}.log").open("w") as log:
        if "CUDA_VISIBLE_DEVICES" in env:
            print("CUDA_VISIBLE_DEVICES", env["CUDA_VISIBLE_DEVICES"], file=log, flush=True)
        start = time.monotonic()
        process = subprocess.Popen(command, env=os.environ | env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = 124
        print("seconds", round(time.monotonic() - start, 2), "exit", code, file=log)
    # A concurrent summary must never see a partially written exit code.
    status = RESULTS / f"{name}.exit"
    pending = status.with_suffix(".tmp")
    pending.write_text(f"{code}\n")
    pending.replace(status)


def summarize(plan):
    summary = dict(compared=0, equal=0, different=0, not_supported=0, crashed=[], failed=[], not_run=[],
                   no_comparisons=[], completed=[], skipped_tests={}, different_by_job={})
    differences = []
    for _, name, command, _, env in plan:
        status = RESULTS / f"{name}.exit"
        if not status.exists():
            summary["not_run"].append(name)
            continue
        code = int(status.read_text())
        log = (RESULTS / f"{name}.log").read_text(errors="replace")
        skips = [line for line in log.splitlines() if "skipped, requires " in line or "skipped, because " in line
                 or line.startswith(("SKIPPED [", "skipped: ", "Multi-GPU copies skipped, "))]
        pytest_job = command[1:3] == ["-m", "pytest"]
        pytest_empty = pytest_job and not re.search(r"\b[1-9]\d* passed\b", log)
        counts = [tuple(map(int, match)) for match in re.findall(r"(\d+) calls, (\d+) skipped, (\d+) wrong", log)]
        family = env.get("TORCH2RUST_TEST_FAMILY")
        missing_counts = family and family != "moves" and not counts
        if code < 0 or code == 124:
            summary["crashed"].append(name)
        elif code or missing_counts or "running 0 tests" in log or "skipped, because" in log:
            summary["failed"].append(name)
        elif any(wrong for _, _, wrong in counts):
            summary["failed"].append(name)
        elif pytest_empty or (counts and all(total == skipped for total, skipped, _ in counts)):
            summary["no_comparisons"].append(name)
            if pytest_empty or any(total for total, _, _ in counts):
                skips.append("No selected test or comparison ran")
        else:
            summary["completed"].append(name)
        if skips:
            summary["skipped_tests"][name] = skips
        # The process can exit after printing a difference but before its
        # totals. Only a printed total contributes to the comparison counts.
        if counts:
            summary["different_by_job"][name] = sum(wrong for _, _, wrong in counts)
        for total, skipped, wrong in counts:
            compared = total - skipped
            summary["compared"] += compared
            summary["equal"] += compared - wrong
            summary["different"] += wrong
            summary["not_supported"] += skipped
        for line in log.splitlines():
            if "different: {" in line:
                differences.append(name + " " + line.split("different: ", 1)[1])
    (RESULTS / "differences.txt").write_text("\n".join(differences))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def family_devices(count, visible):
    """Give each worker one GPU from the original mask, in visibility order."""
    if count < 2:
        return [None] * FAMILY_WORKERS
    ids = [str(i) for i in range(count)] if visible is None else [
        entry.strip() for entry in visible.split(",")[:count]
    ]
    if len(ids) != count or any(name in ("", "-1") for name in ids):
        raise ValueError("CUDA_VISIBLE_DEVICES does not match the visible GPU count")
    return [ids[i % count] for i in range(FAMILY_WORKERS)]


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

    def execute(job, device=None):
        _, name, command, limit, env = job
        if device is not None:
            env = env | {"CUDA_VISIBLE_DEVICES": device}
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
            # Only these independent comparisons may be pinned to one card.
            # Device tests, training and timing keep the original process mask.
            import torch

            slots = queue.SimpleQueue()
            for device in family_devices(torch.cuda.device_count(), os.environ.get("CUDA_VISIBLE_DEVICES")):
                slots.put(device)

            def compare_family(item):
                device = slots.get()
                try:
                    execute(item, device)
                finally:
                    slots.put(device)

            with ThreadPoolExecutor(max_workers=FAMILY_WORKERS) as pool:
                for future in as_completed([pool.submit(compare_family, item) for item in families]):
                    future.result()
                    summarize(plan)
        elif "TORCH2RUST_TEST_FAMILY" not in job[4]:
            execute(job)
            summarize(plan)
    summary = summarize(plan)
    # Some gradient families have zero inputs by construction. A family
    # with inputs that were all skipped is a gap even if its neighbor passed.
    all_skipped = set(summary["no_comparisons"]).intersection(summary["skipped_tests"])
    print(json.dumps(summary))
    if selected & all_skipped or not selected.intersection(summary["completed"]) or selected.intersection(
        summary["crashed"] + summary["failed"] + summary["not_run"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
