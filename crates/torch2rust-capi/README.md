# torch2rust for programs in C

[torch2rust](https://github.com/contiloop/torch2rust) is PyTorch 2.12.1 ported to pure Rust. This is its
interface for C, as a library for one system: macOS 14 or later with an Apple processor, or Linux on x86-64 with
glibc 2.28 or later.

| | |
| --- | --- |
| `include/torch2rust.h` | the header; its first page has the rules, and a comment explains each function |
| `lib/` | the dynamic library and the static one, of which a program needs one |
| `example/mnist_mlp.c` | trains a network to read digits |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES` | the licenses of torch2rust, of PyTorch and of the software that is compiled in |

## The example

Run these commands in this folder. They download the images of MNIST:

```sh
mkdir -p data/mnist
for name in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
    curl -fsS "https://ossci-datasets.s3.amazonaws.com/mnist/$name-ubyte.gz" | gunzip > "data/mnist/$name-ubyte"
done
```

With the dynamic library, which the program finds by the path after `-rpath`:

```sh
cc -std=c11 -O2 -Iinclude example/mnist_mlp.c -Llib -ltorch2rust_c -Wl,-rpath,"$PWD/lib" -o mnist_mlp
./mnist_mlp --epochs 1
```

With the static library, a program runs alone. It needs some libraries of the system.

On macOS:

```sh
cc -std=c11 -O2 -Iinclude example/mnist_mlp.c lib/libtorch2rust_c.a -framework Metal \
    -framework Foundation -framework CoreFoundation -framework IOKit -lobjc -liconv -o mnist_mlp_static
./mnist_mlp_static --epochs 1
```

On Linux:

```sh
cc -std=c11 -O2 -Iinclude example/mnist_mlp.c lib/libtorch2rust_c.a \
    -lstdc++ -lm -ldl -lpthread -o mnist_mlp_static
./mnist_mlp_static --epochs 1
```

`./mnist_mlp --help` lists the options. `--device mps` trains on the GPU of a Mac, which needs macOS 15.
