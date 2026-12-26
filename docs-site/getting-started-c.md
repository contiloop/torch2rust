# Getting started in C

Download `torch2rust-c-<version>-<system>.tar.gz` from the
[releases](https://github.com/contiloop/torch2rust/releases) and unpack it. There is one for macOS 14 or later on Apple
processors and one for Linux on x86-64 with glibc 2.28 or later. It has:

- `include/torch2rust.h`, the header
- `lib/`, a dynamic and a static library, of which a program needs one
- `example/mnist_mlp.c`, a program that trains a network to read digits
- `README.md`, with the commands that compile the example with either library

## A first program

```c
#include <stdio.h>
#include "torch2rust.h"

int main(void) {
    float numbers[] = {1, 2, 3, 4};
    int64_t sizes[] = {2, 2};
    t2r_tensor *x = NULL, *y = NULL;
    t2r_status status =
        t2r_tensor_from_data(numbers, sizeof numbers, sizes, 2, T2R_FLOAT32, &x);
    if (status == T2R_OK) status = t2r_matmul(x, x, &y);
    if (status == T2R_OK) status = t2r_tensor_to_data(y, T2R_FLOAT32, numbers, sizeof numbers);
    if (status == T2R_OK) {
        printf("%g %g\n%g %g\n", numbers[0], numbers[1], numbers[2], numbers[3]);
    } else {
        fprintf(stderr, "error %d: %s\n", (int)status, t2r_last_error());
    }
    t2r_tensor_free(x);
    t2r_tensor_free(y);
    return status;
}
```

With the unpacked folder as `DIR`, which has to be an absolute path after `-rpath`:

```sh
cc -std=c11 -IDIR/include program.c -LDIR/lib -ltorch2rust_c -Wl,-rpath,DIR/lib -o program
```

## Rules

- **Every function returns a status**, and writes its results to its last arguments. `t2r_last_error()` has the message
  of the last error on this thread.
- **What a function gives belongs to the program**, which frees it with the function that the header names, such as
  `t2r_tensor_free`. What the program passes to a function still belongs to the program.
- **C has no default values**, so a function takes all arguments of the operator. Where NULL is allowed, it stands for
  the argument that Python would leave out.
- **Names** are those of the operators in Rust with `t2r_` in front: `t2r_softmax`, `t2r_sum_dim_intlist`.

The first page of the header has all of the rules.

The interface can change while the version begins with 0. `T2R_ABI_VERSION` in the header is raised whenever that would
break a program, and `t2r_abi_version()` tells which one the library has.

C has the operators, automatic differentiation, the layers with `Sequential`, the losses, the optimizers and files in
the format safetensors. It has no `DataLoader` and does not read `.pt` files.

## Warnings

By default the library writes the category and message to standard error, for example
`UserWarning: Initializing zero-element tensors is a no-op`. Some warnings appear once per process.
Use `t2r_set_warning_handler(callback, context)` to receive warnings on the calling thread.

```c
static void callback(const char* category, const char* message, void* context) {
    fprintf((FILE*)context, "%s: %s\n", category, message);
}
```

The strings last for the callback. Calls from several threads can overlap. Keep the callback and context
alive until you replace them and all calls that could use them have returned. Passing
`t2r_set_warning_handler(NULL, NULL)` restores the default.
