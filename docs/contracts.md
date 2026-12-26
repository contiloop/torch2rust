# What users can rely on

The version begins with 0, so a new second number may change any interface below. A new third number only corrects mistakes.
All packages have the same version.

## All languages

- **Reference:** names, arguments, defaults, shapes, strides, types and kinds of errors are those of PyTorch 2.12.1.
- **Result:** for `float32` within 1e-5 on the CPU and 1e-4 on a GPU, times the size of the number if that is above 1. Not
  equal bit by bit.
- **Reduced floats on CPU.** Comparisons use an absolute tolerance of 1e-5 and a relative tolerance of 1e-3
  for `float16` or 1.6e-2 for `bfloat16`. Supported types depend on the operator and device.
- **Complex numbers on CPU.** `complex32` uses relative tolerance 1e-3 and absolute tolerance 1e-5. For `complex64`
  they are 1.3e-6 and 1e-5, and for `complex128` both are 1e-7. Operator support for `complex32` is limited.
  On GPUs both tolerances are 1e-4 for `complex64`. The other complex tolerances are unchanged.
  MPS rejects `complex128`. CUDA is experimental, off by default, and complex kernels await hardware tests.
- **Devices:** `cpu`, `mps` (Apple processor and macOS 15), `cuda` (off, limited hardware testing). A lacking operator is an
  error.
- **Missing parts:** an operator without a kernel is a `NotImplementedError` with its name.
- **Threads:** every object can be used by several threads. Writes through one storage are exclusive, including
  writes to borrowed memory. If any access writes, the caller must coordinate direct NumPy or C access and calls
  through separate storages over the same bytes.
- **Systems:** macOS 14 on Apple processors, Linux on x86-64 with glibc 2.28, both and later. Elsewhere it may compile from
  source and then uses plain kernels.

## Warnings

Rust and C print the category and message to standard error by default. A process handler can replace this,
and a Rust thread can override it. Handlers run on the caller after locks are released, including on failure.
Once-only sites are shared by all threads. `set_warn_always(true)` makes them report every time. Python uses
the interpreter's warning filters, including conversion to exceptions.

## Errors

| kind in Rust | status in C | exception in Python | when |
| --- | ---: | --- | --- |
| `Runtime` | 1 | `RuntimeError` | shapes that do not fit, devices that differ, a graph that was used, a broken `.pt` archive |
| `Index` | 2 | `IndexError` | a dimension or an index out of range |
| `Value` | 3 | `ValueError` | a wrong setting, a broken safetensors file |
| `Type` | 4 | `TypeError` | a wrong type of argument, `float64` on `mps`, NULL in C where something is needed |
| `NotImplemented` | 5 | `NotImplementedError` | something that PyTorch has and torch2rust does not |
| `OutOfMemory` | 6 | `torch2rust.OutOfMemoryError`, a `RuntimeError` | after the cache was emptied and a second try failed |
| `Assertion` | 7 | `AssertionError` | `cuda` before it is switched on |
| `Key` | 8 | `KeyError` | an unknown name in a container |
| `Attribute` | 9 | `AttributeError` | |
| `Io` | 10 | `OSError`, `FileNotFoundError` | the system could not read or write |
| `Unpickling` | 11 | `pickle.UnpicklingError` | a name in a `.pt` file that is not allowed, an old format |
| `Internal` | 12 | `RuntimeError` | a panic, which is a bug of torch2rust |
| `Accelerator` | 13 | `AcceleratorError` | an invalid index reported when waiting for a CUDA command |

0 is success in C. A number never gets another meaning.

## Rust: crate `torch2rust`

- **Call:** `use torch2rust as torch;`, and every path of Python follows. No function has to be called first.
- **Input:** `f` takes what Python requires, `f_opts` also a structure `FOpts` with the defaults of PyTorch.
- **Output and errors:** `f` returns the result and panics with PyTorch's message. `try_f` returns `Result<_, Error>` with
  `kind()` and `message()`.
- **Overloads:** one form has the plain name. The others add the name of the overload in `native_functions.yaml`:
  `sum`, `sum_dim_intlist`. A number in place of a second tensor adds `_scalar`.
- **Division and remainder.** `a.floor_divide(&b)` rounds down. `&a % &b`, `&a % n` and `n % &b` use
  `remainder`. Use `fmod` for the remainder after rounding the quotient toward zero. An integer divisor
  of zero on the CPU gives a `Runtime` error when computing an integer quotient or remainder.
- **Special functions.** The `special` module has the functions of `torch.special`.
- **Complex elements.** Use `Complex<f16>`, `Complex<f32>` or `Complex<f64>` with `Tensor::from_slice`.
- **Handles:** `shallow_clone()` is the same tensor again, `clone()` copies the numbers.
- **Memory:** `with_data` and `with_data_mut` give a slice of a contiguous CPU tensor of the matching type. Another type is
  a `Type` error, and a tensor on a GPU, with gaps, or with an unresolved conjugate or negative flag gives a `Runtime` error.
  Call `resolve_conj()` or `resolve_neg()` first. The resolved copy has its own storage. `to_vec` and `item` read logical values.
- **Models:** a structure with `#[derive(Module)]` and an implementation of `Forward<Input>`.
- **Oldest Rust:** `rust-version` in `Cargo.toml`, 1.95.
- The crates `torch2rust-*` are parts without a promise. Programs use only `torch2rust`.

## Python: package `torch2rust`

- **Call:** `import torch2rust as torch`. A program for PyTorch changes only the lines that import it.
- **Missing names** raise an error that is a `NotImplementedError` and an `AttributeError`, so `hasattr` is `False`.
  Python makes an `ImportError` of it in `from torch2rust.nn import LSTM`.
- **One wheel** for each system works on Python 3.10 and later. NumPy is optional.
- `from_numpy` and `.numpy()` share memory. The thread rules above apply.
- Long computations give up the lock of the interpreter.
- CPU DLPack capsules transfer a shared storage reference once. The last consumer releases it. Dropping an
  unused capsule releases it too. Only use capsules from a trusted producer. The same thread rules apply as for NumPy.
- Apart from DLPack exchange, a tensor of PyTorch in a function of torch2rust is a `TypeError`, and the other way round as well. Packages that import PyTorch, such as torchvision, still use PyTorch;
  NumPy arrays go between them.

## C: `torch2rust.h`

- **Call:** each function returns a `t2r_status`. Results go to the last arguments. After an error they
  are NULL or 0, so they can be freed in any case.
- **Errors:** `t2r_last_error()` has the text of the last error of this thread, valid until its next call. No panic and no
  exception reaches the program.
- **Ownership:** the program frees each pointer that a function has written, once, with the function that the header names.
  NULL can be freed. No function takes over an argument.
- **Names:** `t2r_` and the name of the operator in Rust. All arguments are given; NULL stands for one that Python would
  leave out, where the header allows it.
- **Complex numbers.** `t2r_complex64` and `t2r_complex128` store `re` followed by `im`. Use `t2r_scalar_complex`
  and `t2r_scalar_as_complex` for scalar arguments and results. `t2r_tensor_to_data` copies logical values.
- **Versions:** a program needs the library with the `T2R_ABI_VERSION` of its header. `t2r_abi_version()` tells the one of
  the library. The number rises whenever a declaration changes or disappears. New functions do not raise it.
- Not in C: `.pt` files, the state of optimizers, `nn.init`, clipping of gradients, hooks, the `DataLoader`.

## Files

| | reads | writes | refuses |
| --- | --- | --- | --- |
| `.pt` | what `torch.save` of 1.6 or later wrote from tensors, numbers, texts, lists, tuples, dictionaries | what `torch.load(weights_only=True)` opens | code, own classes, sets, bytes, standalone complex scalars, compressed archives, older formats |
| safetensors | the format of the package `safetensors` | the same bytes as the package | sizes that do not fit the file |

A `.pt` archive preserves complex tensors of all three precisions and their conjugate and negative flags.
Safetensors supports `complex64`. NumPy shares `complex64` and `complex128` memory. Resolve lazy flags before
sharing an array or use `.numpy(force=True)` to allow a copy.

`map_location` takes a name, a device or pairs of them. A function is not supported.
