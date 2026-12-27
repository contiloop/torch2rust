# Recurring errors and checks before a run

Check the matching row before changing a kernel, generating reference calls or starting a GPU rental.
When an error returns, add the new commit, the smallest failing call and the outcome of its regression test
to the same row. Keep an unconfirmed cause open. The [hardware log](nvidia-runs.md) records the machines,
coverage and cost of each run.

## Checks that caught real errors

| Symptom and smallest example | Cause and repair | How to check before going further |
| --- | --- | --- |
| A Python constructor receives a class with no tensor storage. | A Python type check alone does not establish the native layout. Check inheritance from `TensorBase` with `PyType_IsSubtype` under the GIL before allocation, including when restoring a saved class. | Run the parameter and subclass cases in `python/tests/test_autograd.py` on the rebuilt extension with `PYTHONMALLOC=debug`. Confirm unrelated classes raise `TypeError` and tensor subclasses preserve storage and gradients. |
| A CUDA nearest-neighbor resize in one dimension changes the gaps of a strided output. | PyTorch 2.12.1 addresses the output as contiguous. For these reference calls compute into a packed output, then copy into the view. This also applies to the exact variant and both gradient destinations. | Check all four cases in `tests/parity/test_gpu_cuda.py` and run `nearest1d_out_preserves_every_gap_of_the_destination` on hardware. The latter passed on CUDA at `a9b80c5`. |
| CTC target labels or embedding bag metadata would address elements outside the tensor. | PyTorch 2.12.1 assumes valid label and bag indices in parts of its native code. Validate each active target prefix, index and backward mapping before accessing storage. | Use valid inputs for parity. Check bad indices, lengths and offsets only on the guarded Rust path. Keep a separate padding case for unused labels. |
| The Python operator suite requires exact equality for every complex STFT value. | New complex dtypes fell through to the integer comparison. Use the existing component precision from the contracts, preserving explicit tolerances. | `test_shared_complex_comparison` checks both sides of PyTorch’s default threshold and the exact override for each complex type. Run the `short_time` operator cases as well. |
| Rust and Python builds wait for each other, read an old shared library, or launch too many test processes. | Concurrent builds used the same Cargo target or counted all host cores in each process. Run the [Linux allocation](../operations.md#parallel-builds) on a pinned checkout. Keep device tests separate from CPU-only builds. | Check the plan, disk and memory headroom. Match one log and exit code to every part. Run `xtask/test_parallel.py` for resource limits, separate output paths, slot reuse and failure propagation. |
| `test_interruption` returns success for SIGINT on fork, spawn and forkserver. | A detached shell passed ignored SIGINT through the runner. Install real signal handlers before starting each process group and stop the whole group on cancellation (`1349545`). | Run the detached-launch regression and `python/tests/test_workers.py::test_interruption` on Linux. Confirm that a failed or interrupted part cannot produce an overall success. |
| A release check spends minutes compiling one binary while other languages wait. | The training command used to build and run Rust, then C, then Python. The Linux runner now queues the three languages independently (`680594a`). | Inspect `--plan --parts training` and check all three exit codes. Allocate the individual parts to different hosts if memory or disk limits parallelism. |
| The command and special-value checks appear to pass on a machine without an accessible NVIDIA device. | An optional GPU test may return early. The `cuda-test` part requires a usable CUDA device and records platform-specific skips separately (`9f23f7e`). | The real GPU FFT test passed on two visible cards. With visibility disabled for that process, the same check failed with exit 101 and the missing-device diagnostic. |
| The threaded dataset copy test times out after 90 seconds on Linux. | This happened once during concurrent verification of `efdda66`. Cause open. Three isolated repetitions and the subsequent worker suite passed, with three MPS-only skips. | Keep the original timeout. Record other work, worker method and exit codes before rerunning `test_copies_while_threads_compute`. Separate this failure from ignored SIGINT. |
| A convolution layer has the right shape but different initial weights with the same seed. | The AVX2 uniform generator needs a single rounding of the multiply and add (`3b153d2`). | Run `test_uniform_initialization_rounding` and `test_convolution_nd.py` on x86-64 as well as on the Mac. |
| RMSprop diverges at step 9 with bfloat16 and momentum. | The foreach path casts the scalar before multiplying the buffer. The ordinary tensor path preserves the scalar through multiplication (`7946059`). | Compare the buffers at each step for both foreach settings and both reduced types in `test_adaptive_optim.py`. |
| An FFT round trip passes but direct comparisons fail for a transformed middle axis. | A backend collapses and restores batch axes in a different order. Keep the explicit real and complex axis order in `7cf60e5`. | Compare sizes, strides, dtypes and values including resized outputs. Exercise `test_fft_batch_layout`, STFT round trips and the public FFT suites on both x86 and CUDA. |
| A generated C test can read beyond its argument array for a tensor plus a list of tensors, as in `histogramdd`. | The list needs a length slot. Allocate and decode outputs in schema order (`619c424`). Compare the argument count with the generated wrapper before entering C (`67e34f1`). | Run `cargo test -p torch2rust-capi --test operators`. Check the generated counts for all overloads. The three histogram wrappers used 10, 9 and 10 slots. |
| PyTorch 2.12.1 can crash on CPU `rrelu_with_noise.out` in training with input `[2, 3]` and output `[0]`. | The training kernel writes before resizing. Prepare a full output and validate both output and noise storage before dispatch (`6cd7b5f`, `5893ecb`). | Run [the buffer checks](../../tests/parity/test_reference_buffers.py) before generating any references. Never run the unsafe call to reproduce it. |
| A single `float32` step separates two `float64` outputs for integer inputs. Examples include `atan(1)`, `atan2(3, 11)` and `asinh(10)`. | The operator computes in the promoted type before copying to `out`. Libraries can round differently. Keep the raw result unless rational bounds prove the other result closer (`cf2b008`, `51bb588`). | Run [the rounding proofs](../../tests/parity/test_atan_precision.py) and the C operators on x86-64 Linux as well as macOS. Preserve strides, types and errors. Check that a larger discrepancy still fails. |
| A training test on `cuda:1` fails before its first loss. | The MNIST MLP expects a row of 784 pixels. Its test passed `[64, 1, 28, 28]`. Share the input builder with a CPU training step (`1e18f94`). | The NVIDIA trial runs [both training fixtures](../../python/tests/test_cuda_devices.py) on CPU. Check the full 20 MLP and 6 GPT steps on two GPUs. |
| The Rust test sees CUDA but the C executable says CUDA was not compiled. | A CPU build can replace a shared library under the same Cargo target. Keep the CUDA library next to the matching test binaries as in [the bundle](../../tests/nvidia/build.sh). | The trial runs `bin/cuda.exe with` against the bundled library (`0792a22`). Check `ldd bin/mnist_steps.exe` if that fails. A CUDA startup warning must appear exactly once for the CUDA steps. Extra stderr still fails (`1d05b23`). |
| A CUDA command job exits successfully but reports no GPU. | One test needs MPS. It printed the generic missing-GPU message even with both NVIDIA devices available. The command now names the missing backend (`1d05b23`). | Inspect `skipped_tests`, `no_comparisons`, `not_run` and the program logs. The [runner tests](../../tests/nvidia/test_jobs.py) also exercise a genuinely missing GPU and missing counts. |
| A timeout after the first difference prevents a comparison of the rest of the run. | The job printed a call before it could print its totals. Keep these partial records separate from the completed counts (`b6b7d3c`). | Run [the report tests](../../tests/nvidia/test_compare_runs.py) and the [process tests](../../tests/nvidia/test_jobs.py). Check that a partial record cannot hide a missing record in another job. |
| Values match but sizes or strides differ on CUDA, including `unique_dim` and `nonzero_static.out`. | CUDA selects slices on their original axis. A resized nonzero output exposes the dimension-major buffer. Empty inputs and preallocated outputs take different paths (`a64f097`). | Exercise the interior axis, empty inverse, resized and preallocated outputs. Run `gpu_aten_ops.distinct_values`, `gpu_aten_ops.fixed_nonzero` and `gpu_aten_ops.variants`. |
| Attention returns a tensor where PyTorch raises an error, or the reduced-precision result or its first gradient differs. | A singleton key axis can acquire stride zero when expanded. Flash attention rounds the shifted exponentials and uses the saved output for the gradient. Preserve double precision on the other paths (`ea69749`). | Run `gpu_ops.attentions` with both matrix implementations, `gpu_aten_ops.attentions` and `gpu_autograd_ops.attentions`. Keep the original mask and gradient weights. |
| Calling `attention_by_parts` directly gives a type error on half inputs. | The GPU caller widened all three inputs. The helper widened only the query and key on the ordinary path. Widen the value before either product (`d7c5570`). | Run `cargo test -p torch2rust-cpu --test aten_ops attention_by_parts_accepts_unpromoted_values`. The reference backend accepted the mixed types. The CPU kernel reproduced the error. |

## GPU 옵티마이저를 수정할 때

| 재현 조건 | 원인과 수정 | 다시 실행할 검사 |
| --- | --- | --- |
| 학습률이나 스텝 수가 갱신할 매개변수, 기울기 또는 누적값의 일부를 참조한다. | 여러 GPU 스레드가 같은 값을 읽을 때 출력과 겹칠 수 있다. 같은 저장 공간을 쓰는 스칼라만 갱신 전에 한 번 복사한다. 서로 다른 GPU의 입력은 실행 전에 거부한다. | `cargo test -p torch2rust-aten --test fused_operands`와 `cargo test -p torch2rust-gpu --test commands fused_optimizers -- --nocapture`를 실행한다. 서로 다른 GPU에 놓인 입력은 NVIDIA GPU 두 대에서 확인한다. |
| 검사 중에 `set_data`로 저장 공간이 바뀌거나 두 출력이 같은 주소에서 시작한다. | `460ff47`에서 같은 메타데이터로 저장 공간을 대조하고 명령을 만든다. 두 출력이 겹치면 각각 복사한 값을 사용한다. 여러 원소를 한 위치에 써야 하는 출력은 갱신 전에 거부한다. | 위 검사에서 다른 매개변수와 공유하는 스텝, 저장 공간 교체와 겹치는 출력 사례가 모두 실행됐는지 확인한다. |
| Adam이나 AdamW를 복원한 직후와 첫 업데이트 직후에 스텝의 장치나 자료형이 다르다. | 복원할 때 체크포인트에 저장된 매개변수 그룹 설정을 읽는다. `fused`나 `capturable`이 켜진 그룹은 스텝 텐서를 매개변수가 있는 장치로 옮긴다. | `python/tests/test_optimizer_step_device.py`로 숫자 형식의 이전 파일과 텐서 형식 모두 확인한다. Rust의 `state` 검사는 PyTorch가 실제로 복원한 장치와 대조한다. |
| Mac에서 bfloat16의 `clamp_min`이나 `clamp_max` 경계가 0이 된다. | 한쪽 경계만 주면 경곗값이 float16 비트로 저장됐다. `61a273c`에서 반대쪽에 무한대 경계를 주어 양쪽 경계를 처리하는 코드를 사용한다. | `python/tests/test_normalize.py`에서 작은 경곗값과 영벡터의 출력 및 기울기를 확인한다. |

## What repeated on NVIDIA

The [previous run](nvidia-runs.md) at `a09eea1` retained job totals. Of its 37 jobs with differences,
14 also reported differences at `7812662`. The other 23 ran comparisons with zero differences.
The older record cannot identify individual calls. For example, `gpu_aten_ops.sorting` previously skipped
all 150 calls. Its four later differences were the first evidence for those cases.

| Jobs that failed in both runs | What to inspect first in the later log |
| --- | --- |
| `gpu_aten_ops.embeddings`, `overlaps`, `variants` in the same suite | Error kinds for embedding backward, sort outputs that share storage, and the size and stride of each result |
| `gpu_ops.attentions`, `gpu_ops.normalizations` | Expanded mask strides, rounding before the value product, and reduced precision in group normalization |
| `gpu_autograd_ops.attentions`, `convolutions`, `padding`, `poolings` in the same suite | First derivatives, layout, saved outputs and the order of reduced-precision accumulation |
| `gpu_autograd_ops.gamma_functions`, `indexed_updates`, `variants` in the same suite | Forward derivatives of gamma functions and tensor-valued `index_fill` |
| `gpu_autograd_ops.transcendental`, `gpu_autograd_ops.unary` | Second derivatives of `asinh` and `tanh`. A proof for a first derivative covers only that derivative. |

Rerunning all 21 comparison jobs with differences at `7812662` reproduced **175 of 175** recorded call
descriptions. This includes 43 differences on the separate path with matrix blocks disabled. The same
recorded arguments can trigger different errors, so compare the failing stage and actual output before
assigning a common cause. The gradients job for `bits` made zero comparisons.

### Recheck after the repairs

On `ea69749` the same 21 jobs compared 20,067 calls, with 350 skips. Five jobs cleared, including both
matrix paths for attention. The two variant jobs each lost one `nonzero_static.out` difference.
All 96 remaining differences matched earlier call descriptions. The scope grew by 18 test calls and one
previously skipped call ran. Eight additional jobs had no differences. This was a targeted recheck.

| Jobs with differences | Calls still different | Next check |
| --- | ---: | --- |
| `gpu_aten_ops.dropout_variants` | 15 | Compare generator state, mask, scale and result separately. |
| `gpu_aten_ops.embeddings` | 10 | All ten have empty indices of shape `[0]` or `[2, 0]` and `scale_grad_by_freq=True`. PyTorch raises `AcceleratorError` on the CUDA frequency path. Check both backward operators with scaling on and off. On recurrence at `fe21f8b`, 16 additional bag calls needed an initialized terminal size for `include_last_offset=True` and -1 for empty CUDA max winners. Run the two `cuda_em` tests in `commands` and both embedding parity suites. |
| `gpu_aten_ops.overlaps` and `gpu_aten_ops.sorting` | 8 + 4 | Separate stable sort into shared output storage from tie order. Recheck the alias protection and the unstable 32-key network (`88230a22`) independently on NVIDIA. In one descending bool sort both sides returned the same values, with indices `[0, 1, 2]` and `[0, 2, 1]`. |
| `gpu_aten_ops.variants` and its path without matrix blocks | 13 + 13 | Group the same inputs by overload, error kind and output layout. |
| `gpu_ops.normalizations` and `gpu_ops.prefix_scans` | 1 + 2 | Inspect bfloat16 group normalization on `[2, 4, 5]` with two groups. For the two million-element cumulative sums, retain raw PyTorch CUDA values and run the [separate integer check](findings.md#cuda-cumulative-sums-of-reduced-precision-inputs). |
| Gradient jobs for convolution, padding and pooling | 2 + 8 + 1 | Keep the first derivative weights and layout. The average pool uses float64, strides `[42, 1, 6, 2]`, padding `[0, 1]` and divisor 3. |
| Gradient jobs for gamma, indexed updates and variants | 12 + 2 + 1 | Check forward-mode errors for half and bfloat16 gamma functions. The tensor-valued `index_fill` cases use indices `[-1, 2]` on axis 1 of a `[2, 4]` tensor. |
| Gradient jobs for transcendental and unary functions | 2 + 2 | Check half second derivatives on the original views. The logged `asinh` input has strides `[7, 2]` and offset 1. The `tanh` input has strides `[1, 2, 1, 1]`. |

### Parallel Linux and NVIDIA run on 27 December UTC

The same 26 jobs on two RTX 3060 Ti cards compared 22,425 calls with PyTorch 2.12.1+cu126 and
skipped 318 on each run. The first build had 493 differences, `4e31ba7` had 188 and `19f2a8c` had 178.
The previous 96 came from a different selection. Keep it separate.

The call report matched 177 of the last 178 to `4e31ba7`. The additional call was the input gradient of
`upsample_bilinear2d` with float16 input shaped [2, 3, 4, 5], output [7, 6] and `align_corners=False`.
Check accumulation order across repeated GPU runs before treating a different set of failing calls as a fix.

| Jobs on `19f2a8c` | Differences | Recheck |
| --- | ---: | --- |
| `gpu_aten_ops.variants` and the same job without matrix blocks | 44 + 44 | Keep both paths. Compare out tensors, including Lanczos, nearest and trilinear interpolation, histograms and the real inverse FFT. |
| `upsamplings` in ATen, GPU operators and gradients | 16 + 14 + 12 | Check reduced precision, atomic additions and storage layout. |
| `gpu_aten_ops.dropout_variants` and `embeddings` | 15 + 10 | Record the mask and generator state. Check the device error with empty indices. |
| `gpu_aten_ops.overlaps` and `sorting` | 8 + 4 | At `fe21f8b`, sorting a 3 × 4 view at offset 1 into a view of the same storage with strides (1, 1) could overwrite keys during the preliminary copy. Read the original keys into private storage, serialize repeated output writes and keep the gather and scatter in separate GPU kernels for aliased copies. A zero stride on a singleton dimension still needs a copy. Run `shared_storage_sort_and_copy` with joining on and off. Verify independent tie-order cases separately. |
| `gpu_autograd_ops.convolutions` | 8 | Separate input, weight and bias gradients. |
| `gpu_ops.normalizations` and `prefix_scans` | 1 + 2 | Retain the original dtype and reduction order. |

Extending the same build to 191 jobs produced the same 178 call records. The separate FFT core and
public jobs, gamma, indexed updates, padding, pooling, unary and transcendental gradient jobs had zero
differences. The bitwise gradient group still made zero comparisons. A Metal-only interpolation proof
used the generic missing-GPU message, which the runner classified as a failure. The targeted test now
names MPS explicitly. Verify it on a Mac and keep the skip visible on NVIDIA.

## Comparing two runs

Save `summary.json` and `differences.txt` from the same completed run together. Keep each commit in a
separate folder. Run [compare_runs.py](../../tests/nvidia/compare_runs.py) with the earlier folder first.

```sh
.venv/bin/python tests/nvidia/compare_runs.py earlier/results later/results > repeated.md
```

The report matches the full job name and JSON call, including argument layouts and gradient selection.
It counts duplicate calls only as many times as they appeared on both sides. The runner records the
printed totals in `different_by_job`. The report checks them against each job's records. An interrupted
job can leave individual calls without a total. These keep their interruption label and do not increase
the number of completed comparisons. A zero in a job with other differences means this operator had no
recorded difference. Check the original reproducer before closing an issue because inputs can change.
Record unresolved cases in [known problems](findings.md). Keep raw logs and access details out of this file.
