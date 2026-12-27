# Traps and mechanisms

Each item: what you see, why, what to do.

Before generating calls or renting a GPU, use the [recurring errors and checks](tracking/error-memory.md).
Add a reproducer and a regression check there when the same kind of error returns.

## Comparing with PyTorch

- **PyTorch's own `float32` result is outside of the tolerance.** Its sums over many numbers lose digits: norms of 40,000
  elements, weight gradients of convolutions (up to 7e-4 away), clipping with order 0.5. → Let PyTorch compute the expected
  value in `float64` for that call (`in_float64` in the suites) and write down the error of both sides. Check first that
  ours is the closer one.
- **Losses of two correct trainings drift apart.** Adam divides tiny gradients by their own size, which enlarges rounding
  errors: PyTorch in `float32` is up to 1.2e-1 away from PyTorch in `float64` after 100 steps of the CNN. → Compare all 100
  steps in `float64`, and the first 50 in `float32`.
- **PyTorch has two paths with different results.** The vector loop turns -1.0 into 0 for `uint8` and the loop for the rest
  gives 255; `float64` to `int32` out of range wraps or saturates. → Look at tensors of 1 and of 100 elements before you
  believe one of them. Known cases are in `docs-site/coming-from-pytorch.md`.
- **PyTorch crashes or aborts the process.** On `mps`, some gradients of convolutions and average pooling do,
  `native_batch_norm.out` with an output of another size, and attention with a mask and `is_causal`. → `aborts_on_mps` in
  `tests/parity/suites/gpu_aten_ops.py` takes the CPU result for them. On the CPU, `tril` and `triu` of a batch with gaps
  write outside of their memory. → `crashes` in `gpu_aten/shapes.py` leaves these calls out, so nothing compares them.
- **`Module.to("mps", non_blocking=True)` of PyTorch gives wrong gradients**, and a worker of its `DataLoader` crashes on
  Linux when a tensor and an array of one batch share memory. → Tests avoid both on the PyTorch side.
- **PyTorch 2.12.1 crashes in `rrelu_with_noise_out_cpu`.** The training kernel writes one value per
  input element without resizing the output. It also writes the noise as a flat array. Generate training
  outputs with the input shape and check both buffers before calling PyTorch. For an undersized output,
  compare the Rust resize with a valid PyTorch functional call using the same seed.
- **A suite passes although nothing was compared.** Two equal errors count as equal. → After writing a case, print its
  result once. `coverage` and `gradcheck` in the autograd tests fail when a formula is compared with nothing.
- **A meta tensor differs from a real one in PyTorch**, because Python versions of the shape functions replace those in C++
  for `device="meta"`. → `aten_ops.py` removes the Python versions first.
- **Expected values are old.** They are cached in `target/parity` for each suite and made again when the suite or a suite
  that it imports changes, including their family modules. After a change of the environment, delete the folder.
- **Random tests on x86 fail by the last bit.** Bits are equal to PyTorch only on Apple systems, where both call the same
  `sin` and `cos`. → Compare with the tolerance elsewhere.

## Tests

- **29 tests fail together, now and then.** One test that uses a tensor without registering a backend ran first and left the
  dispatcher empty for the whole program. → Register in each test. To find the culprit, run every test alone, in a program
  of its own.
- **A test of the default generator fails rarely.** Another test drew from it at the same time. → Take the mutex in
  `crates/torch2rust-autograd/tests/common/gradients.rs` or that in `crates/torch2rust-parity/src/calls.rs`.
- **`leaks` gives up or reports a hash table of CubeCL** on macOS. It is a static `LazyLock`, which is no leak. The test
  repeats up to five times and excepts only that.
- **`debug` builds of the CPU crate are fast**, because its profile has `opt-level = 3`. The other crates are not optimized,
  so do not measure in a debug build.

## Handles

- **`x.clone()` copies the data**, as in PyTorch. In Rust that hides the trait `Clone`, so a harmless looking clone in a
  loop costs a full copy. → Use `x.shallow_clone()` for another handle.
- **`nn::Parameter::new(t)` is another tensor than `t`.** The Python package needs the constructor that takes an existing
  leaf.
- **A tensor that Python dropped comes back with its attributes.** The address in `PyObjectSlot` is only a note. Attributes
  and hooks wait there while Rust holds the tensor. A weak reference to the first object stays dead, and `id` can differ.

## Locks and threads

- **Two tensors made with `from_numpy(a)` race.** Each call wraps the same bytes in a separate storage with its own
  lock. → Import the array once and make views of that tensor. Coordinate direct array access with tensor operations
  whenever either side writes. The same rule applies to `t2r_tensor_from_blob`.

- **A kernel crashes when another thread calls `x.set_data` or `module.to`.** The shape part looked at one state of the
  tensor and the kernel at another. Locks of storages do not help, because the tensor has another storage afterwards. →
  `KernelOperands::lock` and `TensorIterator::lock` compare the arguments with those at the beginning of the call, which
  starts again if they differ. So an operator can run twice until its first kernel has written to an argument: before
  that, it must not have an effect that lasts. Do not read a tensor of a kernel in another way. `replaced_data.rs` in the tests of `torch2rust-cpu` makes the race.
- **"a kernel changes the shape of an argument while it holds the memory".** A kernel resizes or restrides an argument
  under its own lock, which would wait forever. → Change the shape before `lock`.
- **Two threads wait for each other although addresses are sorted.** Both are inside `with_data` and use the tensor of the
  other. `lock_storages` finds that circle and returns `Runtime` after about 30 ms. It cannot see a closure that joins a
  thread.
- **Python hangs.** A thread held the lock of the interpreter while it waited for one of ours, or asked for the interpreter
  while it had one of ours. → Everything that computes, waits or locks runs in `exceptions::without_gil`, and hooks run
  between nodes, never under a lock.
- **A forked process hangs at its first tensor.** The copy has the locks of threads that do not exist in it, and there are
  too many to release: every storage and tensor, the allocators, generators, the GPU queue, and a table in `parking_lot`.
  → A copy is made only while no other thread is inside (`crates/torch2rust-c10/src/util/fork.rs`). Each language enters through
  `fork::enter`. A Rust program that computes in threads and forks itself has to do so as well. `std::thread::park` and a
  thread start of the standard library also hang in a copy; the pool avoids both.
- **Convolutions were 10 % slower on an idle Mac than on a busy one.** Threads that woke up on an efficiency core went back
  to sleep and woke up there again. → In convolutions they now watch for a performance core while tasks are left. Measure a
  change of the pool at low load as well.
- **The result depends on the number of threads.** Partial sums must have fixed borders. → Divide by size, not by
  `get_num_threads()`.

## CPU kernels

- **A kernel for AVX2 is ten times too slow.** Rust compiles a closure as a function of its own, without the instructions of
  the function around it, and then calls every instruction. → Write `inlined!(|x| …)` for closures in vector kernels.
  `tests::no_instruction_is_a_function` finds what you missed, on x86 only.
- **A register is destroyed after SME2 code.** `smstart` and `smstop` clear the vector registers. → Save `d8` to `d15` by
  hand. Check that the vector length is 512 bits before the kernel runs.
- **`is_aarch64_feature_detected!("sme2")` does not compile** with stable Rust. → `sysctlbyname` with
  `hw.optional.arm.FEAT_SME2`.
- **More threads do not speed up a matrix product on an M4.** There are two SME units, one for each cluster of cores. Small
  products up to about 200x200 are fastest on one thread.
- **A fresh result costs more than its computation.** The system gives memory page by page: an addition of a million numbers
  takes 213 µs with new memory and 51 µs with used memory. → The CPU allocator keeps up to 1 GiB. Its blocks hold old bytes,
  so `zeros` has to fill them, and a `bool` must be read as `u8 != 0`.
- **Threads slow each other down in a gradient.** They wrote to one cache line, which has 128 bytes on Apple processors.
- **A release build takes minutes in one crate.** `join` on an array of about 20 constant strings did that in LLVM. A
  `match` avoids it.

## GPU

- **A guard against infinity or NaN has no effect.** CubeCL replaces `x * 0` and `x - x` by 0, which is wrong for these
  numbers and for the sign of a zero. → Write the guard as a comparison, as in `crates/torch2rust-gpu/src/native/ReduceOps.rs`, and test the kernel
  with infinite numbers and NaN (`special_values.rs` in its tests).
- **A kernel is right but its caller sees old numbers.** Commands wait in the queue, which may move one past another that
  shares no memory with it. → Bind every buffer that a kernel writes with `.write`.
- **Joining changes a result.** It must not: `gpu_ops` and the autograd programs compare joined and separate runs bit by
  bit. Switch it with `torch2rust_gpu::commands::set_joining`.
- **The first call takes 10 to 60 ms**, because Metal compiles the kernel. A joined kernel is compiled in the background
  after the fourth time, for at most 256 combinations. → Leave the first steps out of a measurement.
- **3x3 convolutions lose digits.** With matrix blocks they use Winograd's method. The gradient of the weight adds its products with the error
  of each sum, or it misses the tolerance from 64 channels on. An infinite pixel spreads over its tile of 2x2 or 4x4.
- **Without matrix blocks**, `GradEach` accumulates one row at a time. For 16×40×18×19 with 40 outputs
  it divides 288 rows into five parts, with 48 into four. Rounding the running sum after each row gave
  relative errors of 3.6e-7 and 2.7e-4 respectively. Keep the residual between rows. The Mac test disables
  matrix blocks in a child process. The PTX test checks that the compiler keeps the subtractions.
- **A training loop that reads the loss in each step is slow.** One wait for the GPU costs about 100 µs. → Add up the losses
  on the device and read the sum.
- **The feature `metal-native`** of the gpu crate sends `mps` through CubeCL's runtime, which `cuda` uses. It is the only way
  to run that path here.
- **An index out of range has the name of another operator** in its message, for example `scatter_add` for max pooling,
  because the backward pass is made of others.

## `cuda`

- **First calls take minutes on NVIDIA.** A runtime launch checks each new program before returning.
  CubeCL 0.11.4 defines it, its LLVM backend emits PTX, then the driver loads it. The PTX test reports summed
  worker times for the first two stages without a driver or the real device library. The runtime uses
  in-process caching. CubeCL's persistent store needs both the Cargo feature `persistence` and the configuration
  `compilation.cache`, both off here. The runner leaves the driver's own cache alone. Reusing PTX across
  processes would also require a stable kernel key and compatible build, GPU and driver. The LLVM backend
  rejects precompiled text. For comparisons, run families in parallel and keep runtime sizes out of kernel keys.
- **A 3×3 weight gradient differs on NVIDIA for 70 inputs and 72 outputs.** The convolution suite uses
  multiples of 1/256. The scalar kernel returned the exact sums of products in all 45,360 positions.
  The float32 CUDA reference was outside the tolerance in 69. Use the suite's marked float64 calculation
  on the reference GPU as well as the CPU. Keep the original float32 metadata.

- **Building it downloads LLVM** (32 MB, 219 MB unpacked, into `~/.cache/tracel` and
  `~/Library/Application Support/tracel`), also with `--offline`. On macOS the build failed when it was tried. → Leave it to GitHub.
- **NVIDIA differs from Apple in ways that no Mac shows:** at most 65,535 groups in the second and third direction, threads
  of a group that run apart after a loop, no blocks of `f32` for matrix products, buffers that must not overlap. The rules
  are in `crates/torch2rust-gpu/src/command.rs`. The job `cuda` translates every kernel to PTX and checks the text.
- **The LLVM that CubeCL downloads needs glibc 2.34**, but our Linux wheels promise 2.28. → `.github/scripts/llvm.sh`
  compiles the same version in the container of the wheels, with GCC 8.

## Generated code

- **A C test has fewer argument slots than its wrapper reads.** A tensor list takes a pointer and a length,
  including when it follows another result in a tuple. For `histogramdd`, the histogram and the bin edges
  occupy three output slots. Check the generated slot count before passing the argument array to C.
- **Two operators get one name.** Codegen rejects collisions. Give the overload a distinct name in
  `rust/naming.rs`, as for `scatter.reduce` (`scatter_with_reduce`), so `scatter_reduce.two` keeps `scatter_reduce`.
- **An operator without its own autograd kernel** consists of others (`linear`, `matmul`, `max_pool2d`). A GPU kernel for the
  whole operator would leave out its gradient.
- **A commit does not build elsewhere, because new files are missing.** A pattern such as `data` in `.gitignore` also hides
  every `utils/data`. → Begin patterns for the top folder with `/`.

## Python package

- **A new name is unknown although it is built.** `missing_names.txt` still lists it. → Remove its pending entry,
  run `cargo xtask names`, rebuild and run `python/tools/stubs.py`.
- **PyO3 classes cannot be combined as bases**, and `pickle` needs extra code for each. → Classes that programs inherit from
  are made by `type()` in `python/src/class.rs`.
- **Type hints differ between Python versions.** The lists may contain only names that all versions from 3.10 on have.

## Releases

- **`cargo package` tests an old crate.** Cargo keeps an unpacked copy of the same version in its registry folder. →
  `cargo xtask crates` uses a new folder and removes such copies.
- **Two of our crates need each other for tests**, which stops `cargo publish`. → Development dependencies between them have
  a path and no version.
- **Rust 1.99 warns about the name `cast`,** which the standard library will take. A public trait method should not have a
  name that the standard library may add to numbers.

## Checklist: a new operator

1. The original files in `.cache/pytorch`, for the CPU, `mps` and CUDA.
2. The name in the family file under `torch2rust-codegen/src/selection/`; the compiler lists the missing functions.
3. Calls in the family file under `tests/parity/suites/aten/`: shapes, types, empty, views, broadcasting, wrong arguments.
4. Shape, reference kernel, CPU kernel, GPU kernel or `WITHOUT_GPU_KERNEL`, gradient.
5. `cargo xtask header`, build the Python package and run its two tools, `cargo xtask portmap`.
6. `cargo xtask verify`. Then look into the output for the number of calls that were compared, and for new skipped ones.
