# torch2rust

PyTorch 2.12.1 (commit `7269437d`) ported to pure Rust, file by file, for people who run PyTorch programs in Python,
train in Rust without Python, or call it from C. The final scope is all of PyTorch: 7,685 source files and 2,691 operator
definitions, released in stages. Stage 1, version 0.1.0, trains MLPs, CNNs and transformer encoders on CPUs and on the GPU
of a Mac. Development uses an M4 Pro Mac and temporary Linux build hosts, including hosts with NVIDIA GPUs.

## Project structure

```text
.
├── CLAUDE.md                      → this page, for Claude Code
├── AGENTS.md                      → the same page for other agents
├── docs/                          → for whoever changes the code (docs-site/ is for users)
│   ├── architecture.md            → parts, direction of dependencies, the way of a call
│   ├── business-rules.md          → what tensors, gradients, modules, optimizers and files must do
│   ├── security.md                → files that nobody trusts, unsafe code, secrets
│   ├── standards.md               → rules whose violation fails a check or breaks a promise
│   ├── engineering-notes.md       → traps, with symptom, cause and response
│   ├── operations.md              → setup, checks, measurements, release
│   ├── contracts.md               → what Rust, Python, C and files promise to their users
│   └── tracking/
│       ├── status.md              → what works, what was verified, what remains
│       ├── findings.md            → known problems that are not solved
│       └── decisions/
│           ├── index.md           → list of the decisions
│           └── NNNN-*.md          → one decision each, with what it rules out
├── crates/
│   ├── torch2rust/AGENTS.md            → the crate for users: names and registration
│   ├── torch2rust-c10/AGENTS.md        → storage, locks, types, errors, allocators
│   ├── torch2rust-aten/AGENTS.md       → tensors, operators without numbers, dispatcher
│   ├── torch2rust-autograd/AGENTS.md   → graph and backward pass
│   ├── torch2rust-nn/AGENTS.md         → modules, losses, functional
│   ├── torch2rust-optim/AGENTS.md      → SGD, Adam, AdamW
│   ├── torch2rust-macros/AGENTS.md     → #[derive(Module)]
│   ├── torch2rust-codegen/AGENTS.md    → code from native_functions.yaml and derivatives.yaml
│   ├── torch2rust-cpu/AGENTS.md        → CPU kernels, matrix products, thread pool
│   ├── torch2rust-gpu/AGENTS.md        → kernels for mps and cuda, command queue
│   ├── torch2rust-serialize/AGENTS.md  → .pt and safetensors
│   ├── torch2rust-data/AGENTS.md       → datasets, samplers, DataLoader with threads
│   ├── torch2rust-capi/AGENTS.md       → the interface for C and its header
│   └── torch2rust-parity/AGENTS.md     → compares with PyTorch, for tests only
├── python/AGENTS.md                    → the Python package
└── xtask/AGENTS.md                     → `cargo xtask`: setup, checks, benchmarks, release files
```

## Rules that hold always

1. **PyTorch 2.12.1 is the answer.** Expected values come from running it, never from a person. Do not widen a tolerance,
   drop a case or change a reference to make a test pass. If PyTorch itself is wrong or less exact, prove it with exact
   arithmetic and write the reason into the test.
2. **Every kernel is our own Rust.** No libtorch, Accelerate, MPSGraph, MPS, BLAS, MKL, oneDNN, cuBLAS or cuDNN, and no
   Metal or CUDA source, even where a kernel stays slower than PyTorch. Publish the slower number instead.
3. **A file never runs code.** The `.pt` reader knows a fixed list of names. A longer list needs the maintainer's consent.
4. **Say what nobody has verified.** Only part of the CUDA suite has run on NVIDIA hardware. Keep CUDA off by default
   while differences remain. Report skips and the exact scope tested. See `docs/tracking/nvidia-runs.md`.
5. **Publishing belongs to the maintainer.** An upload to crates.io or PyPI and a GitHub Release need their consent each
   time, and they alone type the tokens. A version on crates.io can never be replaced.

## Before you work

- Always: `docs/standards.md`, `docs/engineering-notes.md`, and the `AGENTS.md` of each crate that you touch.
- An operator or kernel: `docs-site/port-an-operator.md`, then the original files in `.cache/pytorch`.
- A lock, a thread, `fork` or the GPU queue: the sections "Locks and threads" and "GPU" in `docs/engineering-notes.md`.
  These mistakes hang or corrupt memory only now and then, so tests can miss them.
- The file readers: `docs/security.md`.
- A public name in Rust, Python or C: `docs/contracts.md`.
- Speed: "Measuring" in `docs/operations.md`, and what was tried before in `benches/RESULTS.md`.
- A kernel that `cuda` gets: the rules for NVIDIA in `crates/torch2rust-gpu/src/command.rs`. Test on an NVIDIA host.

## Share the build machines

- At the start of each batch, list independent builds, tests and their prerequisites. Check the current machines,
  memory, disk and authorized rental limits. Use a prepared Linux host for compilation as soon as work is ready.
  Keep the Mac available for MPS, short checks and generating files. Separate benchmarks from competing loads.
- Follow [parallel builds](docs/operations.md#parallel-builds) for the runner, assignment across hosts and cleanup.
  Send a tested commit and the exact commands to the person coordinating builds. Reuse results for that commit.
  Start the next independent job as soon as a slot opens. Report failures and unrun work explicitly.
- Review [recurring errors](docs/tracking/error-memory.md) before each run. On a repeat, update its existing entry.

## When you find a problem

Tell the maintainer at once and stop, if one of these holds:

- a kernel reads or writes outside of its tensors, or two threads can touch the same memory while one writes
- a file makes the reader run code, or reserve memory that has nothing to do with the size of the file
- a result or a gradient differs from PyTorch and no test names the difference
- something was uploaded, or a secret or private text is in the repository or in a log

Everything else that you cannot solve goes into `docs/tracking/findings.md`.
