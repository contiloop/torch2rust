# SPDX-License-Identifier: BSD-3-Clause
"""Share a prepared Linux checkout between independent builds and tests."""

import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ("rust", "python", "checks")
TRAINING = ("training-rust", "training-c", "training-python")
EXTRA = ("training", *TRAINING, "linking", "cuda-build", "cuda-test")
DISK_PER_BUILD = 15
RESERVE = 4
CANCEL_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
LINUX = sys.platform.startswith("linux")


def limits(group, cpus, memory):
    """Apply one cgroup's limits, allowing the kernel to reclaim inactive file pages."""
    if (group / "cpu.max").exists():
        quota, period = (group / "cpu.max").read_text().split()
    elif (group / "cpu.cfs_quota_us").exists():
        quota = (group / "cpu.cfs_quota_us").read_text().strip()
        period = (group / "cpu.cfs_period_us").read_text()
    else:
        quota = "max"
    if quota not in ("max", "-1"):
        cpus = min(cpus, max(1, int(quota) // int(period)))
    for maximum, current in (("memory.max", "memory.current"),
                             ("memory.limit_in_bytes", "memory.usage_in_bytes")):
        if not (group / maximum).exists():
            continue
        ceiling = (group / maximum).read_text().strip()
        if ceiling != "max":
            used = int((group / current).read_text())
            stat = group / "memory.stat"
            if stat.exists():
                fields = dict(line.split() for line in stat.read_text().splitlines())
                cached = fields.get("total_inactive_file", fields.get("inactive_file", "0"))
                used = max(0, used - int(cached))
            memory = min(memory, max(0, int(ceiling) - used) >> 30)
    return cpus, memory


def groups(root, membership):
    for line in membership.splitlines():
        _, controllers, path = line.split(":", 2)
        mounts = [root] if not controllers else [
            root / name for name in {controllers, *controllers.split(",")}
            if {"cpu", "memory"}.intersection(name.split(","))
        ]
        for mount in mounts:
            group = mount / path.lstrip("/")
            if ".." not in group.parts:
                while group != mount:
                    yield group
                    group = group.parent
            yield mount


def resources():
    cpus = len(os.sched_getaffinity(0))
    lines = Path("/proc/meminfo").read_text().splitlines()
    memory = next(int(line.split()[1]) >> 20 for line in lines if line.startswith("MemAvailable:"))
    root = Path("/sys/fs/cgroup")
    # A container can see its own group as /, or a path below the mount.
    for group in groups(root, Path("/proc/self/cgroup").read_text()):
        cpus, memory = limits(group, cpus, memory)
    return cpus, memory


def capacity(cpus, memory, disk, count):
    """Reserve 4 GiB of RAM and disk. Allow 2 GiB per compiler and 15 GiB per active build."""
    workers = min(cpus, (memory - RESERVE) // 2)
    if workers < 1 or disk < DISK_PER_BUILD + RESERVE:
        raise ValueError("need at least one CPU, 6 GiB available RAM and 19 GiB free disk")
    slots = min(count, max(1, workers // 4), (disk - RESERVE) // DISK_PER_BUILD)
    return [workers // slots + (i < workers % slots) for i in range(slots)]


def commands(name):
    if name == "cuda-build":
        return ["cargo", "test", "--locked", "-p", "torch2rust-gpu", "-p", "torch2rust-autograd",
                "--features", "torch2rust-gpu/cuda", "--no-run"]
    if name == "cuda-test":
        return ["cargo", "test", "--locked", "--no-fail-fast", "-p", "torch2rust-gpu",
                "--features", "cuda", "--test", "commands", "--test", "special_values",
                "--", "--nocapture", "--test-threads=1"]
    if name in DEFAULT:
        return ["cargo", "xtask", "verify", name]
    if name in TRAINING:
        return ["cargo", "xtask", "training", name.removeprefix("training-")]
    if name == "linking":
        return ["cargo", "xtask", name]
    raise ValueError(f"unknown part {name}")


@dataclass
class Job:
    name: str
    argv: list[str]
    target: Path


def plan(parts, root):
    # The three release builds have different features and can spend minutes
    # linking only one binary. Queue them independently so idle cores can help.
    parts = [item for name in parts for item in (TRAINING if name == "training" else (name,))]
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("choose at least one part and list each only once")
    if "cuda-build" in parts and "cuda-test" in parts:
        raise ValueError("choose cuda-build for compilation or cuda-test for hardware")
    target = root / "target/parallel"
    return [Job(name, commands(name), target / ("cuda-build" if name == "cuda-test" else name))
            for name in parts]


def environment(job, workers):
    # Training runs a single example at a time. Other parts run multiple test programs.
    threads = str(workers if job.name in TRAINING else min(workers, 2))
    env = dict(os.environ, CARGO_TARGET_DIR=str(job.target), CARGO_BUILD_JOBS=str(workers),
               CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0",
               TORCH2RUST_TEST_JOBS=str(max(1, workers // 4)), RUST_TEST_THREADS=str(min(2, max(1, workers // 2))),
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               RAYON_NUM_THREADS=str(workers), PYTHONDONTWRITEBYTECODE="1")
    for key in ("TORCH2RUST_EXPERIMENTAL_CUDA", "TORCH2RUST_TEST_CUDA_REQUIRED", "HAS_CUDA"):
        env.pop(key, None)
    if job.name == "cuda-test":
        env.update(TORCH2RUST_EXPERIMENTAL_CUDA="1", TORCH2RUST_TEST_CUDA_REQUIRED="1")
    return env


def drain(children, leader):
    # Only this single-threaded supervisor reaps these children. Between reading
    # their IDs and signalling them, even a child that exits retains its PID.
    # Each exit can transfer another generation to us, including new sessions.
    deadline = time.monotonic() + 5
    notified = set()
    while True:
        try:
            while True:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if not pid:
                    break
                notified.discard(pid)
                if pid == leader.pid:
                    leader.returncode = os.waitstatus_to_exitcode(status)
        except ChildProcessError:
            return
        now = time.monotonic()
        if now >= deadline + 5:
            raise TimeoutError("job descendants remain after SIGKILL")
        sig = signal.SIGKILL if now >= deadline else signal.SIGTERM
        for pid in map(int, children.read_text().split()):
            if sig == signal.SIGTERM and pid in notified:
                continue
            try:
                os.kill(pid, sig)
                notified.add(pid)
            except ProcessLookupError:
                pass
        time.sleep(.02)


def supervise(argv):
    """Own one job's orphans without adopting children of other jobs or the caller."""
    import ctypes

    interrupted = []
    for sig in CANCEL_SIGNALS:
        signal.signal(sig, lambda sig, frame: interrupted.append(sig))
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    # Refuse to launch if procfs reports IDs in a different PID namespace
    # or the kernel lacks the children file or PR_SET_CHILD_SUBREAPER.
    children = Path("/proc/thread-self/children")
    if int(os.readlink("/proc/self")) != os.getpid() or children.read_text().strip():
        raise RuntimeError("expected a matching procfs and no existing children")
    PR_SET_CHILD_SUBREAPER = 36
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, ctypes.c_ulong(1)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"PR_SET_CHILD_SUBREAPER: {os.strerror(error)}")
    if interrupted:
        return 128 + interrupted[0]
    try:
        leader = subprocess.Popen(argv, start_new_session=True)
    except OSError as error:
        print(f"failed to start: {error}", file=sys.stderr)
        return 127
    try:
        while not interrupted and leader.poll() is None:
            time.sleep(.05)
    finally:
        drain(children, leader)
    if interrupted:
        return 128 + interrupted[0]
    code = leader.returncode
    return code if code >= 0 else 128 - code


def start(job, workers, logs):
    env = environment(job, workers)
    argv = job.argv
    if LINUX:
        argv = [sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--supervise", *argv]
    with (logs / f"{job.name}.log").open("w") as output:
        return subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)


def send_group(pid, sig):
    try:
        os.killpg(pid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # A Darwin process group containing only zombies can reject a signal-zero probe.
        if sys.platform == "darwin" and sig == 0:
            return False
        raise


def stop(children):
    if LINUX:
        # Give each supervisor time to finish its own bounded TERM/KILL loop.
        for child in children:
            child.terminate()
        for child in children:
            code = child.wait()
            if code not in (0, -signal.SIGTERM, 128 + signal.SIGTERM):
                print(f"supervisor {child.pid} exit {code}, check the job log", file=sys.stderr)
        return
    # The leader can exit before its compiler or a Python worker.
    pending = [child for child in children if send_group(child.pid, signal.SIGTERM)]
    deadline = time.monotonic() + 5
    while pending and time.monotonic() < deadline:
        for child in pending:
            child.poll()
        pending = [child for child in pending if send_group(child.pid, 0)]
        if pending:
            time.sleep(.05)
    for child in pending:
        send_group(child.pid, signal.SIGKILL)
    for child in children:
        child.wait()


def execute(jobs, budgets, logs, space=None):
    """Reuse a finished job's CPU budget immediately. Report every failed job."""
    waiting = list(jobs)
    free = list(budgets)
    running = {}
    failed = {}
    interrupted = []

    def cancel(sig, frame):
        # Finish registering a starting process before cleaning up. Setting a real handler
        # also clears SIG_IGN inherited from a non-interactive background shell on exec.
        interrupted.append(sig)

    previous = {sig: signal.signal(sig, cancel) for sig in CANCEL_SIGNALS}
    try:
        while (waiting or running) and not interrupted:
            while waiting and free and not interrupted:
                # Completed jobs keep their caches. Recheck disk before taking more work.
                if space and space() < RESERVE + DISK_PER_BUILD * (1 + len(running)):
                    if running:
                        break
                    for job in waiting:
                        print(f"{job.name} blocked by low disk space", file=sys.stderr)
                        failed[job.name] = 1
                    waiting.clear()
                    break
                job = waiting.pop(0)
                workers = free.pop(0)
                print(f"start {job.name} with {workers} build jobs", flush=True)
                try:
                    child = start(job, workers, logs)
                except OSError as error:
                    print(f"{job.name} failed to start: {error}", file=sys.stderr)
                    failed[job.name] = 127
                    free.append(workers)
                    continue
                running[child] = job.name, workers, time.monotonic()
            for child in list(running):
                code = child.poll()
                if code is None:
                    continue
                if not LINUX and send_group(child.pid, 0):
                    stop([child])
                name, workers, started = running.pop(child)
                free.append(workers)
                print(f"{name} exit {code} in {time.monotonic() - started:.1f}s", flush=True)
                if code or interrupted:
                    failed[name] = code or 128 + interrupted[0]
            if running:
                time.sleep(.2)
    finally:
        try:
            stop(running)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    if interrupted:
        incomplete = [job.name for job in waiting] + [name for name, _, _ in running.values()]
        for name in incomplete:
            failed[name] = 128 + interrupted[0]
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="show the allocation without building")
    parser.add_argument("--jobs", type=int, help="cap the total number of compiler jobs")
    parser.add_argument("--parts", nargs="+", choices=(*DEFAULT, *EXTRA), default=DEFAULT)
    args = parser.parse_args()
    if not LINUX:
        parser.error("use a Linux build host (run MPS tests separately on a Mac)")
    try:
        jobs = plan(args.parts, ROOT)
        cpus, memory = resources()
        disk = shutil.disk_usage(ROOT).free >> 30
        if args.jobs is not None:
            cpus = min(cpus, args.jobs)
        budgets = capacity(cpus, memory, disk, len(jobs))
    except ValueError as error:
        parser.error(str(error))
    logs = ROOT / "target/parallel/logs"
    print(f"{memory} GiB available RAM, {disk} GiB free disk, build jobs per slot {budgets}")
    for job in jobs:
        print(f"{job.name}  {' '.join(job.argv)}  {job.target}")
    if args.plan:
        return 0
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a parallel run already owns this checkout")
        print(f"logs in {logs}")
        failed = execute(jobs, budgets, logs, lambda: shutil.disk_usage(ROOT).free >> 30)
    if failed:
        print(f"failed parts {failed}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    if LINUX and sys.argv[1:2] == ["--supervise"]:
        sys.exit(supervise(sys.argv[2:]))
    sys.exit(main())
