# Operations

## Set up a machine

Needed first: Rust 1.99.1 with rustfmt and clippy, [uv](https://docs.astral.sh/uv/), git, a C compiler (the Command Line
Tools on a Mac), about 25 GB of free disk. A Mac with macOS 15 and an Apple processor for `mps`; Linux on x86-64 works
without it.

```sh
git clone https://github.com/contiloop/torch2rust && cd torch2rust
cargo xtask setup     # Python 3.14 with PyTorch 2.12.1 in .venv, the source of PyTorch in .cache, cargo-deny
cargo xtask data      # MNIST and Tiny Shakespeare in data/, with SHA-256; tests and examples need them
cargo xtask verify    # every check; has to print "every check passed"
```

`setup` comes before `verify`, which uses `.venv`. It installs nothing outside of the folder, except that uv may put a Python
3.14 into its own folder in the home directory if the system has none. If `rustc` has another version, it stops and says how
to get the right one. Deleting `.venv`, `.cache`, `data` and `target` returns to a fresh clone.

## Commands

| command | what it does | when |
| --- | --- | --- |
| `cargo xtask verify` | format, clippy, all tests in Rust, Python and C, generated files, licences, advisories | before each commit on `main`; 4 to 10 minutes on an M4 Pro |
| `cargo xtask inventory [--check]` | record or compare the PyTorch inventory without building our package | after a change to the reference or the discovery rules |
| `cargo xtask names [--check]` | build the debug package, check coverage, print totals and write or compare Python errors | after adding a name or changing a list |
| `cargo test -p torch2rust-cpu` | the tests of one crate | while working |
| `cargo xtask linking` | registration with fat LTO and shared libraries | after a change of the registration or the profiles |
| `cargo xtask training` | three epochs of the examples in Rust, C and Python next to PyTorch; at most 0.5 points apart | after a change of kernels, gradients or optimizers |
| `cargo xtask portmap` | writes `port/map.csv` | after a change of the first lines of a file; commit the map |
| `cargo xtask header` | writes the header for C and `abi.txt` | after a change of the C interface; refuses a break without a new `T2R_ABI_VERSION` |
| `cargo xtask licences` | writes `THIRD_PARTY_LICENSES` | after a change of dependencies |
| `cargo xtask python [--debug]` | the Python package in `target/python` or `target/python-debug` | then set `PYTHONPATH` to it |
| `cargo xtask capi [--archive]` | libraries for C in `target/capi` | |
| `cargo xtask bench [name…] [--save]` | measures next to PyTorch | see below |
| `cargo xtask version [new]` | prints or changes the version everywhere | |
| `cargo xtask crates` | makes the packages for crates.io and trains with them outside of the repository | before a release |

`target` grows to 15 GB and more during `verify`. Delete it when disk gets short; expected values in `target/parity` are
made again.

## Parallel builds

At the start of a batch, list what can run now and which checks need the same device or output folder.
Start independent compilations on Linux while the Mac runs MPS tests. Use the same commit for all parts of a
verification. Check `git rev-parse HEAD` on each host. Keep the checkout unchanged until its jobs finish.

On a prepared Linux checkout, run `cargo xtask setup` and `cargo xtask data` once. Inspect the allocation first.

```sh
.venv/bin/python xtask/parallel.py --plan
.venv/bin/python xtask/parallel.py
```

The default runs the three parts of `cargo xtask verify`. Each part has a separate Cargo target, a build job limit
and a cap on concurrent test processes. A free slot takes the next part immediately, even when another part failed.
Read the exit codes and `target/parallel/logs/<part>.log` before reusing that checkout. One failing or blocked part
makes the run fail. Verify test counts, skips and hardware in the logs.

For a full batch, add the independent link and training checks. Include CUDA compilation on a prepared x86-64
Linux host with its build prerequisites. This step only compiles the GPU and autograd tests. Run the
[NVIDIA comparisons](#prepare-a-run-on-an-nvidia-gpu) on hardware separately.

```sh
.venv/bin/python xtask/parallel.py --parts rust python checks cuda-build linking training
```

The runner expands `training` into `training-rust`, `training-c` and `training-python`. They can link and train
independently. Each can also be assigned to a different host. The individual commands are `cargo xtask training rust`,
`cargo xtask training c` and `cargo xtask training python`. Without an argument `cargo xtask training` still runs
all three in order. Keep the example datasets in place for every part.

On a host with NVIDIA hardware, use `cuda-test` in place of `cuda-build` to run the command and special-value
tests immediately after compiling them. Only this part opts in to experimental CUDA. It fails if the Rust backend
cannot open a device. It reuses the CUDA build cache. Keep the rest of the GPU comparisons and the PTX check
in the verification record separately.

The runner uses process affinity and cgroup v1 or v2 quotas. It reserves 4 GiB each of RAM and disk, estimates 2 GiB per
compiler and 15 GiB of disk per simultaneous build, and checks free space before launching more work. Use
`--jobs N` to lower the total compiler budget when the host also generates GPU references. Watch actual memory
and disk use. These estimates cannot enforce a hard limit. Use one runner per checkout and retain its build caches
between runs. Each part builds in `target/parallel/<part>`. A custom `CARGO_TARGET_DIR` also moves the Python
package under that target. Interrupting the runner stops the process groups it launched. Regenerate tracked files
once on the trusted machine. Run measurements on an otherwise idle device.

Use available hosts first. When independent work would wait longer than preparing another authorized machine,
split `--parts` between machines, for example `rust python checks` and `cuda-build linking training`. Give each job
one owner and record the commit, assigned host, status and next step. Check the remaining budget including traffic
and disk across all active rentals before adding one. Set independent deletion deadlines locally and remotely
for each instance. Send only public source and public dependencies. Keep credentials and private state off the host.
Collect text results, release each rental as soon as its queue is empty, and confirm deletion and final charges.
The runner itself never provisions a machine. A local Mac covers MPS while Linux checks run. A duplicate hosted
Mac run is optional for manual verification.

## Account for a new name

`port/inventory.txt` records each schema in the vendored YAML and each public Python path, including aliases and inherited
class members. If a function and an importable module share a path, `torch.autograd.gradcheck()` denotes the function
and `=torch.autograd.gradcheck` the module alone. The generator imports every public submodule of the reference wheel.
TensorBoard, PyYAML and urllib3 in the locked development environment let it import optional tools. An import failure fails the scan. A final `darwin` or `linux`
marks a path specific to one system. For a difference reported by CI, check both wheels or the conditional definition,
update `SYSTEM_ONLY` in `port/inventory.py`, then regenerate. A run on either system checks the shared inventory.

An `alias` row points to the public definition of an object. If that path is private, the generator chooses the path
with the fewest parts, then the fewest characters, then the first alphabetically. Primitive constants keep their own
paths because Python can share their storage. A `class` row lists public bases in method resolution order, followed
by the members it defines or overrides after `:`. Members from private bases appear on the first public class that
exposes them. `: =torch.Tensor` reuses a long list of spellings without implying inheritance.

1. Find the path in `port/pending/*.txt`. Delete the entry when implemented. Delete the file when empty.
   A bare operator covers all overloads. `concat.out` covers one, and `=concat` covers the unsuffixed definition alone.
   A module or class covers its whole subtree. When only some children are ready, replace it with the remaining names.
   Use `=torch.sparse` for the module name alone when children belong to different lists.
   A defining path covers its missing aliases and inherited members. Once it works, list any alias or subclass
   member still missing separately. A second entry for the same status fails. For example, implementing `erf`
   only changes the pointwise list. Parameters inherit the tensor method. For `nn.LSTM`, split the
   `torch.nn.modules.rnn` entry in the layers list.
2. Run `cargo xtask names`. It asks codegen for selected overloads, excluding unsupported stubs, and imports our built
   package to check Python lookups. Each path must be supported, pending or deferred exactly once. A duplicate, an
   unknown entry or a gap fails the command. The counts include everything below a listed module or class.
3. Rebuild with `cargo xtask python --debug`, then run
   `PYTHONPATH=target/python-debug .venv/bin/python python/tools/stubs.py`. Commit the updated lists and generated files.

Only the maintainer can approve additions to `port/later.txt`. Each section gives the reason users see. When no pending
entries remain, the same check requires every inventory path to be implemented or explicitly deferred.

## Environment variables

| variable | values | effect |
| --- | --- | --- |
| `TORCH2RUST_CPU_CAPABILITY` | `default`, `neon`, `sme2`, `avx2`, `avx512` | uses at most these instructions, to test other kernels; one that the processor lacks is not used |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | a number above 0 | threads; the second wins. Without them, one for each performance core |
| `TORCH2RUST_EXPERIMENTAL_CUDA` | `1` | switches `cuda` on. `0` or nothing means off, and another value prints a warning |
| `CUDA_PATH` | a folder | the CUDA Toolkit, if it is not in a usual place |

## Checks on GitHub

`verify.yml` runs on Linux and macOS for each push to `main` and for pull requests.
A manual run uses Linux by default. Run the Mac checks locally, including the tests that need MPS.
To request a hosted Mac as well, append `-f include_macos=true` to this command.

```sh
gh workflow run verify.yml --ref <branch>
```

| job | shows |
| --- | --- |
| `verify checks` on macOS and Linux | format, lints, Rust public names, reference inventory, coverage tests, PyTorch comparisons and NVIDIA runner tests, generated files and dependencies |
| `verify rust` on both | workspace tests including C programs, parity and documentation |
| `verify python` on both | package tests, coverage, Python errors and type hints |
| `instructions` | the kernels without vector instructions, with AVX2, and on one thread |
| `linking`, `training` on both | the two commands |
| `cuda` | compiles the feature and translates all kernels to PTX. Nothing runs on a GPU |

Run one part with `cargo xtask verify checks`, `cargo xtask verify rust` or `cargo xtask verify python`.
With no argument, the command runs all three and shares a build between them.

- Hosted macOS jobs can wait for a runner. Record the local results separately when a job is cancelled.
  Investigate actual test failures before counting the corresponding check as passed.
- A new push to `main` cancels the run of the push before. That is no failure, but its macOS result is lost.
- A hosted Mac can expose different MPS capabilities to the two libraries. Check both before comparing on MPS.
- Regenerate and commit `port/map.csv` before pushing a branch, or `verify` fails for that alone.

## Prepare a run on an NVIDIA GPU

Only part of the experimental backend has run on NVIDIA hardware. Keep it off outside the tests.
Review the [recurring errors](tracking/error-memory.md). A Linux build host can run the CPU checks and
compile CUDA in parallel from a public commit. When using a prebuilt bundle, run the CPU checks before renting.

```sh
.venv/bin/python -m pytest -q -rs tests/parity tests/nvidia
cargo xtask python --debug
PYTHONPATH="$PWD/target/python-debug" .venv/bin/python -m pytest -q python/tests/test_cuda_devices.py::test_second_device_training_inputs_on_cpu
```

### From source on an authorized Linux build host

Verify the commit and both deletion deadlines first. The source build needs the project toolchain,
public dependency downloads and an accessible CUDA libdevice. On the PyTorch image described below,
run the existing libdevice check from a dedicated build directory inside the checkout.

```sh
mkdir -p target/parallel/device
(cd target/parallel/device && python3 ../../../tests/nvidia/libdevice.py)
export CUDA_PATH="$PWD/target/parallel/device/tools"
.venv/bin/python xtask/parallel.py --parts rust python checks cuda-test
```

Run the following after the hardware part releases its Cargo target. This also checks kernel coverage
and PTX compilation. A missing driver, a device-specific skip and a completed comparison are different
outcomes. Record each separately. The source build needs its own rental deadlines and cleanup.

```sh
CARGO_BUILD_JOBS=10 CARGO_TARGET_DIR="$PWD/target/parallel/cuda-build" cargo test --locked -p torch2rust-gpu --features cuda --lib
```

### From the NVIDIA workflow bundle

Run `gh workflow run nvidia.yml --ref BRANCH` or push to `nvidia/*`. Before renting, check the green run's commit
and download its artifact on the Mac. In a fresh folder under the checkout, run

```sh
gh run download RUN_ID -n nvidia
shasum -a 256 -c SHA256SUMS
../tests/nvidia/send.sh -i IDENTITY -k KNOWN_HOSTS root@HOST PORT 45
tar -xOzf results.tar.gz results/summary.json
tar -xOzf results.tar.gz results/differences.txt
```

Choose `pytorch/pytorch:2.12.1-cuda12.6-cudnn9-runtime` on x86-64 with SSH, NVIDIA driver access and 25 GB free.
Use a 3090 or 4090 and [driver 560.35.05 or newer](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html).
The image supplies Python 3.12, PyTorch 2.12.1+cu126, NumPy and Triton's libdevice. GitHub builds on Ubuntu 22.04
for LLVM, bundles the remaining wheels and tries the programs in the rental image without network access.
Only the [instance check and deletion](https://docs.vast.ai/api-reference/hello-world) need HTTPS on the rental.
Each falls back to the bundled CLI. Omit `-i` or `-k` to use the usual SSH identity or known hosts.

Set an independent deletion deadline outside the instance **before transfer**. The remote timer starts after upload,
uses the instance's own key and survives SSH disconnects. A failed identity check stops the run. Destroy the instance
externally at once if this happens, and confirm deletion after every run. The script reserves the last 90 seconds
for retrieval. Reconnecting cannot extend the first deadline. Only the public archive goes over SSH.

Append any of `smoke operators special gradients training python bench` or a job such as `gpu_aten_ops.binary`,
`gpu_ops.products` or `gpu_autograd_ops.unary`. Up to ten families run together, each with a 600 second limit and the same overall
deadline. On two visible GPUs, five workers use each card. A free worker takes the next family, and its log
records the GPU selection. Device tests, training and timing retain the original visibility order.
With no selection all run, measurements last and alone. Run the same command
to resume within one instance and commit. Each finished job has a log and an exit file, including failures. A timeout
is 124. The summary counts comparisons in the three parity suites, including repeat runs with matrix blocks disabled.
A family with no calls or with every call skipped appears under `no_comparisons`. Inspect these entries before
claiming coverage. A family that fails to print its counts fails the job. The separate device transfer test
checks each move directly and reports its result as a program. Unsupported calls
include the documented GPU exclusions and missing number types. The family logs name them. A mismatch fails the job
and records the call. Exit 77 means no usable GPU. The workflow expects it only in `--dry` mode.
Inspect `skipped_tests` for device-specific skips and pytest reasons. A selected job that skipped all
its inputs or ran pytest without a passing test makes the run fail even if another job passed.
An empty gradient family stays in `no_comparisons`. Keep the summary and differences
together for [comparison with the previous run](tracking/error-memory.md#comparing-two-runs).
Record real attempts, including incomplete ones, in [the run log](tracking/nvidia-runs.md).

## Measuring

1. Close other programs and look at `uptime`: the load average should be below 2. Two busy cores change results by a tenth.
2. `cargo xtask bench` compiles everything, then both programs take turns for nine rounds, and the table has the medians.
   Names choose the rows: `cargo xtask bench matmul/f32`.
3. `--save` replaces the table in `benches/RESULTS.md` and the rows of the README. Linux has tables of its own.
4. Compare an old and a new program in turns when the difference is below 10 %. A run after the other says little.
5. Write down what was tried without success in `benches/RESULTS.md`, or somebody will try it again.

Do not measure in GitHub's jobs: several virtual machines share a processor, and which processor it is depends on chance.

## Release

`release.yml` builds every file, tries each one on a machine without Rust, and prints sizes and SHA-256. It can be started
by hand and runs for branches `check/release-*`. It cannot publish. `RELEASING.md` has the commands with which the
maintainer publishes, in this order: draft on GitHub, crates.io, PyPI, then the draft becomes public.

- crates.io accepts five crates with a new name at once and then one every ten minutes. A stage that adds more needs that time.
- The Linux job compiles LLVM for about 30 minutes when its version has changed, and takes it from a cache otherwise.
- Files for macOS are built with `MACOSX_DEPLOYMENT_TARGET=14.0`, those for Linux in the container `manylinux_2_28`.
