# Known problems

Each entry: when it happens and what you see, what suffers, why it is not solved, what could solve it.

## CUDA comparisons are incomplete

- **When:** a program switches on experimental CUDA. The [hardware runs](nvidia-runs.md) cover only parts
  of the code on RTX 3090 and RTX 3060 Ti cards. CUDA is off by default.
- **Suffers:** the run on `19f2a8c` found 178 differences in 76,909 comparisons. They include reduced-precision
  interpolation and its gradients, convolution gradients, random masks, sorting, embedding errors, normalization,
  prefix sums and out variants. See the [call counts](error-memory.md#parallel-linux-and-nvidia-run-on-27-december-utc).
- **Why not solved:** 177 call descriptions match the preceding targeted run. Their causes still need checking
  against the recorded values, error kinds and layouts. The bitwise gradient job made zero comparisons.
  Verify the MPS-only interpolation proof separately. Rerun all comparisons and training on the same build
  before deciding whether to enable CUDA.
- **Known difference:** for integer `minimum` and `maximum` with narrower outputs, PyTorch CUDA converts
  the inputs before comparing them. torch2rust compares first. Inspect these cases and overlapping writes
  separately in the CUDA results.
- **Known by reading:** `div` with `rounding_mode="floor"` differs from PyTorch by up to 2.4e-7 of the value for quotients
  above 4 million.

## CUDA cumulative sums of reduced-precision inputs

The two million-element calls in `gpu_ops.prefix_scans` on `fe21f8b` still require comparison
against the unmodified PyTorch output. The separate arithmetic check does not change that result.
On two GPUs, each of ten repeats per type differed from the first PyTorch 2.12.1+cu126 call.
The largest change between runs was 0.5 for float16 and 22 for bfloat16.

Each stored input is an integer multiple of 1/256. The largest absolute integer prefix is 3,647
for either input. Every interval sum used by the Rust pairwise scan therefore has magnitude at
most 7,294 in these units, within the exact integer range of float32. Rounding just once to the
output type gives the following comparison against one captured CUDA result per type.

| Type | Same value | Smaller absolute error with one rounding | Different value at equal error | Maximum original error | Maximum error with one rounding |
| --- | ---: | ---: | ---: | ---: | ---: |
| float16 | 6 | 999,994 | 0 | 193.4453125 | 0.00390625 |
| bfloat16 | 30 | 999,969 | 1 | 691.1484375 | 0.03125 |

At bfloat16 index 39 the exact sum was −13.59375, halfway between −13.5625 and −13.625.
The two results have equal absolute error. The count of improvements excludes this point.
The CUDA scan adds in the original dtype. Its [block scan](https://github.com/NVIDIA/cccl/blob/v2.5.0/cub/cub/block/block_scan.cuh)
and inter-block prefix propagation can round before the final cast. In both captures, every departure
from adding one more stored value to the previous rounded prefix occurred at a multiple of 30.

Run [scan_precision.py](../../tests/parity/scan_precision.py) with a folder containing both captured
JSON arrays. Run [test_cuda_prefix_precision.py](../../python/tests/test_cuda_prefix_precision.py)
on NVIDIA to verify the actual Rust result at every position. The table describes the integer
proof, not a new hardware run of the Rust kernel.

## Integration checks on the development candidate

- On `efdda66`, `python/tests/test_operators.py::test_calls[short_time]` reports 72 differences in
  complex128 STFT and ISTFT calls. Shape, dtype and other metadata agree. The largest measured
  absolute difference was 4.19e-15 on the M4 Pro and 5.41e-15 on x86-64 Linux. The generic comparison
  falls back to exact equality for this dtype. Keep the original cases and checks while investigating
  the backend arithmetic. The dedicated FFT and STFT tests pass on both hosts.
- MPS variants of `reflection_pad3d.out` and `sum.IntList_out` differ in stride and byte conversion
  respectively. PyTorch preserved the output stride [4, 1, 8, 32] on Metal, whereas its CPU path
  changed it to [64, 16, 4, 1]. Casting a negative float to uint8 directly on Metal also differed
  from reducing a singleton dimension into uint8. Check the output layout and conversion separately.
- The MPS gradient suite reported six convolution and eleven interpolation differences. The six
  additional STFT input-conversion failures cleared in a separate hardware recheck after `0b42d4c`.
  These measurements concern the integration candidate. CUDA has its own reference and results above.

## Large matrix products on M1 to M3

- **When:** `float32` products above about 256x256 on a processor without SME2.
- **Suffers:** probably slower than PyTorch, which uses a unit that Apple does not document. In a trial on the M4 Pro, NEON
  alone reached 944 GFLOPS where PyTorch had 2,570.
- **Why not solved:** no such Mac, and the project does not call Accelerate.

## Kernels with 512-bit vectors on x86-64

- **When:** `gelu`, `tanh`, `log`, `sin` on a processor with AVX-512.
- **Suffers:** 0.4 to 0.5 times the speed of PyTorch. The step of `char_gpt` on an Intel Xeon is level with PyTorch (0.98).
- **Why not solved:** only the matrix products have 512-bit code. The vector layer in `crates/torch2rust-cpu/src/native/cpu/vec` would need a level
  for AVX-512, and a machine to measure it on.

## Sums over columns on x86-64

- **When:** `sum(0)` of 1000x1000 `float32`, and the gradient of batch norm.
- **Suffers:** 0.6 to 0.7 times the speed of PyTorch.
- **Why not solved:** the cause was not found. Vector width does not explain it, because the ratio is the same with AVX2.

## Attributes of modules in Python

- **When:** programs that read or set attributes of modules in a hot loop, or call empty modules (484 against 170 ns).
- **Suffers:** very small models. The examples are still faster than in PyTorch.
- **Why not solved:** `Module` is a Python class with methods in Rust. It was not looked into.

## Speed on virtual machines depends on the processor

- **When:** batch norm's gradient and layer norm on AMD EPYC became up to 1.4 times slower with the last change, which made
  them faster on Intel.
- **Why not solved:** the order of the loops helps one and costs the other. It would need a choice for each processor.

## Differences from PyTorch in rare calls

- `all.out` and `any.out` into `uint8` treat 0.5 as true; PyTorch makes 0 of it on the CPU.
- `tril_` and `triu_` on a tensor that overlaps itself are refused.
- `addmv` with a 0-d `self` and an empty matrix returns the shape `[0]`, PyTorch `[]`.
- An infinite pixel reaches all pixels of its tile in a 3x3 convolution on `mps`, not only its nine neighbours.
- `2 - x` has the node `SubBackward0` in place of `RsubBackward1`.
- **Suffers:** programs that depend on exactly these. **Why not solved:** each would cost speed or a kernel of its own, and
  nobody has asked for it.

## No signatures for functions in Python

- **When:** `inspect.signature` or an editor asks for a function of `nn.functional`, `nn.init` or `clip_grad_norm_`.
- **Suffers:** help in editors without the type hints. The classes have signatures, and the `.pyi` files have all.
- **Why not solved:** several of these functions have more than one form, which a signature cannot say. Those with one could
  get theirs in `Binding::definition` (`python/src/binding.rs`).

## A killed process leaves a temporary file

- **When:** the process is killed while it saves. A file `.torch2rust-*.tmp` stays next to the target.
- **Suffers:** disk space only. The old file is intact.
- **Why not solved:** the rename needs a file with a name. Linux has files without one that can get a name later; for macOS
  no such way was found.

## macOS on GitHub

- **When:** at busy times. A job ends with "not acquired by Runner", or waits for more than an hour.
- **Suffers:** a commit can be on `main` with its macOS result missing.
- **Why not solved:** outside of the project. Repeat the jobs, and rely on `verify` on a Mac.

## GPU kernels are compiled again in each program

- **When:** at the first use of each kernel after a start. The first of a few small calls took 81 ms on an M4 Pro, and 0.9 ms
  when the kernels were there. A group of tests with hundreds of kernels takes minutes on an NVIDIA GPU.
- **Suffers:** short programs and the first steps of a training.
- **Why not solved:** kernels on disk are code. Whoever can change them runs code in the program, so the maintainer left it for
  after 0.2.0.
- **What could solve it:** a cache that the program switches on with a private folder of its own: no links, no folder that
  others can write to, whole files put in place by renaming, a key of the kernel, the versions of torch2rust and CubeCL, the
  GPU and its driver, and a limit for the size. Metal has binary archives. For `cuda`, CubeCL 0.11.4 cannot load compiled
  kernels yet.

## Reduced precision interpolation gradients on MPS

On an M4 Pro, PyTorch 2.12.1 and Rust differed beyond tolerance at 751 of 5,328 positions
in 12 gpu_aten_ops calls and 6 gpu_ops calls. These were float16 and bfloat16 gradients of
bicubic and trilinear interpolation. The Rust kernel accumulates in float32 and rounds once.
PyTorch's UpSample.metal rounds each contribution before adding it atomically in the storage type.

Run `cargo test -p torch2rust-gpu --test ops -- upsamplings interpolation_proof --nocapture`.
The test keeps the original MPS results, errors, metadata and tolerance. On a values mismatch
it reconstructs the stored gradient including strides, forms the rational interpolation weights,
and checks every element against the exact sum with the original tolerance. For every disputed
element it additionally requires strictly smaller error than MPS by integer comparison. All 751
passed that check. The two groups still skip 1 and 8 calls respectively under their existing rules.

Run `.venv/bin/python -m pytest -s tests/parity/test_interpolation_precision.py` to isolate
rounding effects. For the 18 calls above, rounding coordinates to float32 changed 10 final
reduced values. Rounding the combined weights changed 0 more and rounding the products changed 1.
Casting each contribution to storage precision changed 1,782 positions. Accumulating in storage
precision changed 2,969 and reversing that addition order changed 3,538. Each count compares
adjacent experiments, so the sets overlap. In eight real PyTorch MPS repetitions with fixed inputs,
614 positions changed in one run. Counts from repeated runs can vary. The controlled orders do
not reconstruct the hardware schedule or identify the exact sequence of rounding for each output.
