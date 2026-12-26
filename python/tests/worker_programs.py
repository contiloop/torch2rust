# SPDX-License-Identifier: BSD-3-Clause
"""Programs with worker processes, which ``test_workers.py`` starts: ``worker_programs.py <module> <method>
<name>``. Each prints what it finds out as JSON. A process of its own can hang, be interrupted and leave
something behind without harm to the other tests.

Workers that are started as new programs import this file, so the datasets are here.
"""

import importlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time

import numpy as np

torch = importlib.import_module(os.environ.get("TESTED_MODULE", "torch2rust"))
data = torch.utils.data


class Numbers(data.Dataset):
    def __init__(self, n=12, size=(2,)):
        self.n, self.size = n, size

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return torch.full(self.size, float(index)), index


class Info(Numbers):
    """What a worker says about itself."""

    def __getitem__(self, index):
        info = data.get_worker_info()
        return index, info.id, info.num_workers, info.seed, torch.get_num_threads(), os.getpid(), info.dataset is self


class Randoms(Numbers):
    """Random numbers of every generator that programs use."""

    def __getitem__(self, index):
        return torch.rand(3), torch.randint(0, 1000, (2,)), torch.tensor(np.random.rand(2)), random.random()


class Stream(data.IterableDataset):
    def __iter__(self):
        info = data.get_worker_info()
        return iter(range(info.id, 11, info.num_workers) if info else range(11))


class Slow(Numbers):
    def __getitem__(self, index):
        time.sleep(0.2 if index < 100 else 100)
        return index


class OwnError(Exception):
    def __init__(self, one, two):
        super().__init__(one, two)


class Failing(Numbers):
    def __getitem__(self, index):
        if index == 5:
            {}["the key"]
        if index == 6:
            raise ValueError("bad value")
        if index == 7:
            raise OwnError(1, 2)
        if index == 8:
            raise StopIteration
        if index == 9:

            class Local(Exception):
                pass

            raise Local("nobody finds this class")
        return index


class Dying(Numbers):
    def __getitem__(self, index):
        if index == 3:
            os.kill(os.getpid(), signal.SIGKILL)
        if index == 100:
            sys.exit(3)
        return index


class OnTheGpu(Numbers):
    """Uses the GPU in the worker."""

    def __getitem__(self, index):
        return (torch.ones(2, device="mps") * index).cpu()


class Shared(Numbers):
    """What can be in a batch: large and small tensors, views, parameters, and the same tensor twice."""

    def __getitem__(self, index):
        base = torch.arange(200_000, dtype=torch.float32) + index
        return base

    @staticmethod
    def collate(items):
        x = torch.stack(items)
        return {
            "whole": x,
            "view": x[:, ::2],
            "transposed": x.t(),
            "row": x[0],
            "few": x[:, :3],
            "none": x[:0],
            "integers": x.to(torch.int64),
            "half": x.to(torch.bfloat16),
            "complex": torch.complex(x, -x),
            "complex_double": torch.complex(x[:, :8].double(), x[:, :8].double()),
            **{name: x[:, :8].to(getattr(torch, name)) for name in ("float16", "int8", "int16", "uint16", "uint32", "uint64")},
            "parameter": torch.nn.Parameter(x[:1]),
            # A copy, because an array with the memory of `x` ends a worker of PyTorch on Linux: sending `x`
            # moves its elements to shared memory, and the array still points to where they were.
            # `arrays_with_the_memory_of_a_tensor` has that case for torch2rust.
            "array": x[:2].numpy().copy(),
            "number": torch.tensor(3),
            "text": "batch",
        }


def give_seed(worker_id):
    """``worker_init_fn``"""
    info = data.get_worker_info()
    info.dataset.size = (worker_id + 1,)


def fail_at_start(worker_id):
    raise RuntimeError(f"worker {worker_id} does not start")


def loader(dataset, **options):
    options = {"num_workers": 2, "multiprocessing_context": METHOD, **options}
    return data.DataLoader(dataset, **options)


def plain(value):
    """As JSON has it."""
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def pids_of(iterator):
    return [worker.pid for worker in iterator._workers]


def running(pids):
    """Those of the processes that still run."""
    states = subprocess.run(["ps", "-o", "pid=,stat=", "-p", ",".join(map(str, pids))], capture_output=True, text=True, check=False)
    lines = [line.split() for line in states.stdout.splitlines()]
    return [int(pid) for pid, state in lines if not state.startswith("Z")]


def open_files():
    return len(os.listdir("/dev/fd"))


def error_of(call):
    try:
        call()
    except Exception as error:  # noqa: BLE001
        return type(error).__name__, str(error)
    return None


# --- Programs


def batches():
    """The order, whatever the number of workers is."""
    torch.manual_seed(1)
    results = []
    for workers in (0, 1, 3):
        for options in (dict(batch_size=5), dict(batch_size=5, drop_last=True), dict(batch_size=None), dict(batch_size=2, shuffle=True)):
            context = METHOD if workers else None
            chosen = loader(Numbers(), num_workers=workers, multiprocessing_context=context, generator=torch.Generator().manual_seed(4), **options)
            results.append([plain(batch) for _ in range(2) for batch in chosen])
    return results


def seeds():
    torch.manual_seed(7)
    results = [plain(b) for _ in range(2) for b in loader(Randoms(6), batch_size=1)]
    # The main process has its own numbers.
    return results, torch.rand(2).tolist()


def info():
    results = [plain(b) for b in loader(Info(6), batch_size=1, num_workers=3)]
    pids = {b[5][0] for b in results}
    assert len(pids) == 3 and os.getpid() not in pids
    assert all(b[4] == [1] for b in results), "a worker computes with one thread"
    torch.manual_seed(0)
    first = [b[3][0] for b in map(plain, loader(Info(4), batch_size=1))]
    return [b[0] + b[1] + b[2] + b[6] for b in results], [seed - first[0] for seed in first]


def iterable():
    results = []
    for options in (dict(batch_size=2), dict(batch_size=3, drop_last=True), dict(batch_size=None), dict(batch_size=1, num_workers=4), dict(batch_size=2, persistent_workers=True)):
        chosen = loader(Stream(), **options)
        results.append([[plain(b) for b in chosen] for _ in range(2)])
    return results


def options():
    results = []
    chosen = loader(Numbers(6), batch_size=2, worker_init_fn=give_seed, prefetch_factor=1)
    results.append([plain(b) for b in chosen])
    chosen = loader(Numbers(6), persistent_workers=True)
    pids = []
    for epoch in range(3):
        iterator = iter(chosen)
        pids.append(pids_of(iterator))
        # The second epoch ends early, and the third must not see what is left of it.
        results.append([plain(next(iterator)) for _ in range(2 if epoch == 1 else 6)])
    assert pids[0] == pids[1] == pids[2]
    del iterator
    chosen = loader(Numbers(9), in_order=False, num_workers=3)
    results.append(sorted(plain(b)[1] for b in chosen))
    return results


def exceptions():
    iterator, results = iter(loader(Failing(11), batch_size=None)), []
    while True:
        try:
            results.append(plain(next(iterator)))
        except StopIteration:
            break
        except Exception as error:  # noqa: BLE001
            text = str(error)
            results.append([type(error).__name__, text.splitlines()[0], "Traceback" in text, "__getitem__" in text])
    results.append(error_of(lambda: list(loader(Numbers(), worker_init_fn=fail_at_start)))[0])
    results.append(error_of(lambda: list(loader(Numbers(4), batch_size=2, collate_fn=broken_collate)))[0])
    return results


def broken_collate(items):
    raise TypeError("cannot collate")


def lambda_collate(items):
    return lambda: items


def not_picklable():
    """A batch that cannot go to another process is an error of the batch, and not a hang."""
    return error_of(lambda: list(loader(Numbers(2), collate_fn=lambda_collate)))[0]


def killed():
    iterator = iter(loader(Dying(8), batch_size=1))
    pids = pids_of(iterator)
    kind, text = error_of(lambda: list(iterator))
    assert "exited unexpectedly" in text, text
    results = [kind]
    # The others are gone too, and another loader works.
    assert not running(pids)
    kind, text = error_of(lambda: list(loader(Dying(101), sampler=[0, 100], batch_size=1)))
    assert "exited unexpectedly" in text, text
    results.append(kind)
    results.append(len(list(loader(Numbers()))))
    return results


def killed_between_batches():
    iterator = iter(loader(Numbers(40), persistent_workers=True))
    next(iterator)
    for pid in pids_of(iterator):
        os.kill(pid, signal.SIGKILL)
    kind, text = error_of(lambda: list(iterator))
    assert "exited unexpectedly" in text and "SIGKILL" in text, text
    assert error_of(lambda: next(iterator))[0] == "RuntimeError"
    return kind


def timeout():
    start = time.time()
    kind, text = error_of(lambda: list(loader(Slow(200), sampler=[100], batch_size=1, timeout=1)))
    assert "timed out" in text and time.time() - start < 20, text
    return kind


def leaving():
    """Neither leaving a loop early nor deleting the loader or its iterator leaves a process or an open file."""
    for batch in loader(Numbers(100, (300, 300)), batch_size=4):
        break
    del batch
    before = open_files()
    for persistent in (False, True):
        for _ in range(3):
            chosen = loader(Numbers(100, (300, 300)), batch_size=4, num_workers=3, persistent_workers=persistent)
            iterator = iter(chosen)
            batch = next(iterator)
            pids = pids_of(iterator)
            assert running(pids) == sorted(pids) and len(pids) == 3
            del iterator, chosen
            assert not running(pids)
    # A batch stays when its worker is gone.
    assert batch[0][1].eq(1).all()
    del batch
    assert open_files() <= before, f"{open_files()} instead of {before}"
    # In a loop with an exception, the frame of the trace has the iterator.
    iterator = iter(loader(Numbers(100)))
    pids = pids_of(iterator)
    try:
        for batch in iterator:
            del iterator
            raise KeyError("in the loop")
    except KeyError:
        pass
    assert not running(pids)
    return True


def many_batches():
    """Files are closed as soon as a batch is there, so their number does not grow with those that are kept."""
    import resource

    resource.setrlimit(resource.RLIMIT_NOFILE, (64, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    kept = list(loader(Numbers(150, (100, 200)), batch_size=1))
    return len(kept), all(x.eq(i).all().item() for i, (x, _) in enumerate(kept))


def contents():
    chosen = loader(Shared(4), batch_size=2, collate_fn=Shared.collate)
    (batch, other), results = list(chosen), []
    for name, value in batch.items():
        if isinstance(value, torch.Tensor):
            values = torch.view_as_real(value) if value.is_complex() else value
            total = values.double().sum(dim=(0, 1)).tolist() if value.is_complex() else values.double().sum().item()
            results.append([name, list(value.shape), str(value.dtype), type(value).__name__, value.requires_grad, total])
        elif isinstance(value, np.ndarray):
            results.append([name, list(value.shape), str(value.dtype), float(value.sum(dtype=np.float64))])
        else:
            results.append([name, type(value).__name__])
    # The memory belongs to the main process now.
    batch["whole"].zero_()
    batch["whole"] += 1
    assert batch["whole"].sum().item() == 400_000 and other["whole"][0, 0].item() == 2.0
    return results


def array_and_tensor(items):
    x = torch.stack(items)
    return x, x[:2].numpy(), x[:, 5:].numpy()


def arrays_with_the_memory_of_a_tensor():
    chosen = loader(Shared(4), batch_size=2, collate_fn=array_and_tensor)
    return [bool((x.numpy() == a).all() and (x[:, 5:].numpy() == b).all() and a[1, 7] == 8 + 2 * i) for i, (x, a, b) in enumerate(chosen)]


def large_orders():
    """The numbers of a large batch do not fit into the socket while the workers send batches that do not
    fit either."""
    chosen = loader(range(400_000), batch_size=50_000, collate_fn=echo, prefetch_factor=4)
    return [len(batch) for batch in chosen]


def echo(items):
    return items


def other_threads():
    """Threads compute, allocate and draw random numbers while the workers start, also with the tensors of
    the dataset."""
    dataset, stop, finished = Table(), threading.Event(), []

    def work():
        while not stop.is_set():
            dataset.x.add_(0.0)
            torch.rand(200, 200) @ torch.rand(200, 200)
            y = torch.rand(50, 50, requires_grad=True)
            y.register_hook(lambda grad: grad * 2)
            (y * y).sum().backward()
        finished.append(True)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(4)]
    for thread in threads:
        thread.start()
    count = 0
    for _ in range(ROUNDS):
        count += sum(len(b) for b in loader(dataset, batch_size=4, num_workers=4))
    stop.set()
    for thread in threads:
        thread.join()
    return count, len(finished)


ROUNDS = 15


class Table(data.Dataset):
    def __init__(self):
        self.x = torch.ones(300, 300)

    def __len__(self):
        return 16

    def __getitem__(self, index):
        # Writes to memory that other threads used when the copy was made, and to that of the allocator.
        self.x[index].mul_(1.0)
        return (self.x @ self.x).sum() + torch.rand(1).item() * 0


def gpu():
    """The GPU of a Mac in a worker, after the main process has used it."""
    torch.ones(2, device="mps").add(1).cpu()
    if METHOD == "fork":
        kind, text = error_of(lambda: list(loader(OnTheGpu(2))))
        assert "Cannot re-initialize MPS in forked subprocess" in text, text
        return kind
    return [plain(b) for b in loader(OnTheGpu(2))]


def nested():
    """A loader in a worker, which `multiprocessing` forbids."""
    return error_of(lambda: list(loader(Nested(1))))[0]


class Nested(Numbers):
    def __getitem__(self, index):
        return list(loader(Numbers(2)))


def threads_in_copy():
    """A worker can compute with several threads again."""
    results = [plain(b) for b in loader(Threads(4), batch_size=1)]
    return results


class Threads(Numbers):
    def __getitem__(self, index):
        torch.set_num_threads(4)
        x = torch.ones(600, 600)
        return (x @ x).sum().item()


def interrupted():
    """Waits for a signal in the middle of an epoch. The test looks at what is left."""
    iterator = iter(loader(Slow(90), batch_size=1))
    next(iterator)
    print(json.dumps(pids_of(iterator)), flush=True)
    for _ in iterator:
        pass


def end():
    """Ends while the workers are busy."""
    chosen = loader(Slow(90), batch_size=1, persistent_workers=True)
    iterator = iter(chosen)
    next(iterator)
    print(json.dumps(pids_of(iterator)), flush=True)
    globals()["kept"] = iterator, chosen


if __name__ == "__main__":
    METHOD = sys.argv[1]
    result = globals()[sys.argv[2]]()
    if sys.argv[2] not in ("interrupted", "end"):
        print(json.dumps(result))
else:
    # A worker that was started as a new program.
    METHOD = "spawn"
