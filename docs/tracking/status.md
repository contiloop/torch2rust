# Status

Stage 1 of the port, version 0.1.0, was published on 25 December 2026. 819 of the 7,685 files are started: 107 `ported`, 126
`merged`, 247 `replaced`, 339 `partial`.

## Work toward 0.2.0

The development branch adds division rounded down, remainder, padding, indexing, more number types and
gradient support. [NVIDIA testing](nvidia-runs.md) is incomplete. CUDA remains off by default.
Linux hosts can now share [compilation and verification](../operations.md#parallel-builds). Each checkout has
an independent queue, per-part logs and separate Cargo targets. The three training languages can be assigned
individually. Local MPS runs still supply Apple hardware evidence.

On the integration candidate, the reduced-precision optimizer and convolution fixes passed their targeted
checks. The [NVIDIA comparison](error-memory.md#parallel-linux-and-nvidia-run-on-27-december-utc)
and [remaining integration failures](findings.md#integration-checks-on-the-development-candidate)
are tracked separately. The tables below describe the published version.

## Works and is verified in 0.1.0

"Verified" means that tests compare it with PyTorch 2.12.1 on this kind of machine.

| part | macOS 15, M4 Pro | Linux x86-64 on GitHub |
| --- | --- | --- |
| 228 operators in 547 forms, with gradients, on the CPU | verified | verified, with AVX2 and AVX-512 on AMD |
| the same on `mps`, without `sort`, `topk`, `cumsum`, `cumprod`, `prod`, `multinomial`, `unfold` | verified | – |
| layers: linear, convolution over 1 and 2 dimensions, pooling, batch, layer and group norm, embedding, dropout, attention, transformer encoder, 6 activations, softmax, 5 losses | verified | verified on the CPU |
| SGD, Adam, AdamW | verified | verified on the CPU |
| `.pt` and safetensors in both directions, damaged and hostile files | verified | verified |
| datasets, samplers, `DataLoader` with threads (Rust) and processes (Python) | verified | verified |
| Python package, abi3 for 3.10 and later | verified with 3.14; wheel tried with 3.10 and 3.14 | same |
| C interface with 696 functions | verified, also with AddressSanitizer and `leaks` | verified, also with AddressSanitizer and LeakSanitizer |
| three epochs of `mnist_mlp` and `mnist_cnn` within 0.5 points of PyTorch | verified in all languages that have the example | verified on the CPU |
| packages for crates.io and PyPI, archives for C | built and tried by `release.yml` | same |

## Built, not verified

- **`cuda`:** compiled on Linux, all kernels translated to PTX. The 0.1.0 release had no NVIDIA hardware tests.
- **macOS 14**, for which the files are built. Only macOS 15 was available.
- **M1 to M3:** neither correctness nor speed was looked at on one. Large matrix products are probably slower than in
  PyTorch, because these processors have no SME2.
- **AVX-512 on Intel processors:** only the benchmarks ran there, not the tests.
- **Speed on an idle Mac.** The tables of the Mac are from before the last changes of the CPU kernels, and the table of the
  Python package is empty.

## Release 0.1.0

All files come from commit `4e82815`, which has the tag `v0.1.0`.

| where | what | tried after publishing |
| --- | --- | --- |
| [PyPI](https://pypi.org/project/torch2rust/) | wheels for macOS and Linux, and the source | the wheel for macOS |
| [crates.io](https://crates.io/crates/torch2rust) | 12 crates | `cargo add torch2rust` on macOS |
| [GitHub](https://github.com/contiloop/torch2rust/releases/tag/v0.1.0) | archives for C on macOS and Linux | the archive for macOS |

- The wheel for macOS was built on the maintainer's Mac, because GitHub had no Mac free. All other files are from the
  workflow `release`, which tried those for Linux before.
- The speed was published as preliminary. The maintainer decided not to measure again for this version.

## Remaining, in this order

1. **What new users miss first:** `//` and `%`, `optim.lr_scheduler`, `F.pad`, `F.interpolate`, `F.normalize`, mixed
   precision.
2. **The rest of the operators** (1,289 names), all `nn` modules and optimizers, extended GPU number types,
   linear algebra, FFT, sparse tensors, `autograd.Function`, hooks for all modules, Windows.
3. **The compiler:** `torch.fx`, `torch.export`, functorch, `torch.compile`. How to port the part that reads Python bytecode
   is a decision for the maintainer when this stage begins.
4. **Distributed training.**
5. **Quantization.**
6. **Profiler, ONNX, nativert, TorchScript, Vulkan.**

The dispatcher already has all dispatch keys of PyTorch with their numbers and order, for stages 2 to 5. Inserting one later
would change every registration.
