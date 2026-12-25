# Security

torch2rust is a library in the process of its user. It has no login, no server and no network connection, so there are no
accounts, roles or access logs. Three things need protection: the process from files that anybody could have written, memory
from our `unsafe` code, and the packages that people install.

## Files that nobody trusts

`.pt` and safetensors files are untrusted input. An attacker may control every byte.

- **No code runs.** A `.pt` file contains a pickle, which in Python can call any function. Our reader is a small machine
  with a fixed list of names: tensors, storages and their types, `OrderedDict`, `Size`, `device`, data types and
  `Parameter`. Every name on it is also on PyTorch's own list for `weights_only=True`. Another name is an
  `UnpicklingError` that says the name, and nothing looks it up. A program cannot add names.
- `weights_only=False` is a `NotImplementedError`, and must not become a switch that runs code.
- **No old formats.** Files from before PyTorch 1.6, tar files among them, are refused with a hint how to convert them. The
  vulnerability CVE-2025-32434 came through that path.
- **Sizes are compared with the file before memory is reserved.** What a file can make the reader allocate is limited in
  proportion to its size, also when one object is used in many places. Values can be nested 128 deep and tensors have at
  most 64 dimensions, so a file cannot overflow the stack.
- Checksums in the zip archive are not verified, as in PyTorch. They would not stop an attacker.
- **Not allowed:** names from the file as paths, symbolic links that the reader follows out of the archive, or reading a
  part of the file whose position the file gives without comparing it with the length.
- **Failure:** the error is `RuntimeError` for a broken `.pt` archive, `ValueError` for safetensors, `UnpicklingError` for
  the pickle. No panic, no partial result, no temporary file left after loading.

When saving, the old file is replaced only after the new one is complete. Permissions stay, and a read-only file is
refused.

## Unsafe code

- Only c10, cpu, gpu, capi and `python/` may contain it. aten, autograd, nn, optim, data and serialize forbid it, and
  `torch2rust` denies it but for the static that registers the backends.
- Each block has a `// SAFETY:` comment, which a lint demands. It must say why the code is right, not what it does.
- A kernel takes its memory from the locked storages and must not read or write outside of its tensors, whatever arguments
  the user passes. Kernels on the GPU run without bounds checks, so each compares indices that come from a tensor with the
  size.
- What the shape part of an operator has checked must still hold when the kernel runs. Every generated call is inside
  `with_arguments`, and `KernelOperands::lock` and `TensorIterator::lock` fail if another thread has changed an argument
  since, and keep it as it is meanwhile (`crates/torch2rust-c10/src/core/arguments.rs`). The call then starts again. A kernel that gets its memory in
  another way has no such protection.
- `StorageGuard::slice::<bool>` fails on a byte other than 0 and 1, because such a `bool` would be undefined behaviour.
- C can pass wrong pointers and lengths. The library checks NULL and negative lengths. It cannot notice a pointer that was
  freed, and the header says so.

## Packages

- Crates come only from crates.io (`deny.toml` refuses others). `cargo deny` checks licences and known vulnerabilities with
  each `verify`.
- `Cargo.lock` and `uv.lock` pin every version. The data for the examples and the source of LLVM are checked against a
  SHA-256 in the repository.
- `release.yml` pins its actions by commit and the container of the wheels by digest. It has no token that could publish.
- The wheel, the C archives and the crates contain `LICENSE` and `NOTICE`. Binaries also have `THIRD_PARTY_LICENSES`.
- A test looks for the home folder of a person in every released file.

## Tokens and private text

- Tokens for crates.io and PyPI exist only during a release. The maintainer makes them with the narrowest scope and an
  expiry, types them at the prompt of `cargo login` or `twine`, and deletes them afterwards. They must not be in a file, a
  command, an environment variable of the repository, or a message to an agent.
- The repository, its checks and their logs are public. No names of people, paths of a machine or notes from private
  conversations go into a commit, a branch, a workflow or a report on GitHub.

## `cuda`

The device is switched off, because untested kernels could return wrong numbers without an error. A program has to switch
it on itself (`TORCH2RUST_EXPERIMENTAL_CUDA=1` or `enable_experimental()`), and the first use prints a warning. A crate
that enables the Cargo feature `cuda` for others does not switch it on.
