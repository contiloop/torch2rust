# SPDX-License-Identifier: BSD-3-Clause
"""Operators called as a user calls them. ``crates/torch2rust-cpu/benches/ops.rs`` has the same."""

import torch
from harness import serve
from torch.nn import functional as F

torch.manual_seed(0)
torch.set_grad_enabled(False)
SIZES = [1, 100, 10_000, 1_000_000]
benchmarks = {}


def bench(name):
    def add(prepare):
        benchmarks[name] = prepare

    return add


def rand(*size):
    return torch.rand(size)


def elementwise(name, sizes, call):
    """``call`` gets two tensors with numbers from 0 to 1."""
    for size in sizes:

        def prepare(size=size):
            x, y = rand(size), rand(size)
            return lambda: call(x, y)

        benchmarks[f"{name}_{size}"] = prepare


def matrix(name, shape, call):
    def prepare():
        x = rand(*shape)
        return lambda: call(x)

    benchmarks[f"{name}_{shape[0]}x{shape[1]}"] = prepare


elementwise("add", SIZES, lambda x, y: x + y)
elementwise("add_", SIZES, lambda x, y: x.add_(y))
elementwise("add_scalar", SIZES, lambda x, y: x + 1.0)
elementwise("mul", SIZES, lambda x, y: x * y)
elementwise("mul_scalar_", SIZES, lambda x, y: x.mul_(0.999))
elementwise("div", SIZES[1:], lambda x, y: x / y)
elementwise("sqrt", SIZES[1:], lambda x, y: x.sqrt())
elementwise("lt", SIZES[1:], lambda x, y: x < y)
elementwise("relu", SIZES, lambda x, y: x.relu())
elementwise("exp", SIZES, lambda x, y: x.exp())
elementwise("log", SIZES[1:], lambda x, y: x.log())
elementwise("tanh", SIZES[1:], lambda x, y: x.tanh())
elementwise("sigmoid", SIZES[1:], lambda x, y: x.sigmoid())
elementwise("gelu", SIZES[1:], lambda x, y: F.gelu(x))
elementwise("gelu_tanh", SIZES[1:], lambda x, y: F.gelu(x, approximate="tanh"))
elementwise("silu", SIZES[1:], lambda x, y: F.silu(x))
elementwise("sin", SIZES[1:], lambda x, y: x.sin())
elementwise("pow_2", SIZES[1:], lambda x, y: x.pow(2))
elementwise("pow_1.7", SIZES[1:], lambda x, y: x.pow(1.7))


@bench("add_row")
def add_row():
    x, y = rand(1000, 1000), rand(1000)
    return lambda: x + y


@bench("add_column")
def add_column():
    x, y = rand(1000, 1000), rand(1000, 1)
    return lambda: x + y


@bench("add_bias_64x10")
def add_bias():
    x, y = rand(64, 10), rand(10)
    return lambda: x + y


@bench("add_transposed")
def add_transposed():
    x, y = rand(1000, 1000), rand(1000, 1000).t()
    return lambda: x + y


for shape in [(64, 10), (1000, 1000)]:
    matrix("sum", shape, lambda x: x.sum())
    matrix("sum_rows", shape, lambda x: x.sum(1))
    matrix("sum_columns", shape, lambda x: x.sum(0))
    matrix("mean", shape, lambda x: x.mean())
    matrix("max", shape, lambda x: x.max())
    matrix("max_rows", shape, lambda x: x.max(1))
    matrix("argmax_rows", shape, lambda x: x.argmax(1))
    matrix("argmax_columns", shape, lambda x: x.argmax(0))
    matrix("softmax", shape, lambda x: x.softmax(1))
    matrix("log_softmax", shape, lambda x: x.log_softmax(1))
matrix("softmax_columns", (1000, 1000), lambda x: x.softmax(0))
matrix("var", (1000, 1000), lambda x: x.var())
matrix("norm", (1000, 1000), lambda x: x.norm())
matrix("cumsum", (1000, 1000), lambda x: x.cumsum(1))


@bench("nll_loss_64x10")
def nll_loss():
    x, target = rand(64, 10).log(), torch.arange(64) % 10
    return lambda: F.nll_loss(x, target)


@bench("cross_entropy_64x10")
def cross_entropy():
    x, target = rand(64, 10), torch.arange(64) % 10
    return lambda: F.cross_entropy(x, target)


@bench("mse_loss_64x10")
def mse_loss():
    x, target = rand(64, 10), rand(64, 10)
    return lambda: F.mse_loss(x, target)


for size in [100, 1_000_000]:

    @bench(f"clone_{size}")
    def clone(size=size):
        x = rand(size)
        return lambda: x.clone()

    @bench(f"copy__{size}")
    def copy_(size=size):
        x, y = rand(size), rand(size)
        return lambda: x.copy_(y)

    @bench(f"zeros_{size}")
    def zeros(size=size):
        return lambda: torch.zeros(size)

    @bench(f"fill__{size}")
    def fill_(size=size):
        x = rand(size)
        return lambda: x.fill_(3.0)


@bench("copy_transposed_1000x1000")
def copy_transposed():
    x, y = rand(1000, 1000), rand(1000, 1000)
    return lambda: x.copy_(y.t())


@bench("copy_transposed_64x784")
def copy_transposed_small():
    x, y = rand(64, 784), rand(784, 64)
    return lambda: x.copy_(y.t())


@bench("uint8_to_float_64x784")
def uint8_to_float():
    x = (rand(64, 784) * 256).to(torch.uint8)
    return lambda: x.to(torch.float32)


@bench("float_to_double_1000x1000")
def float_to_double():
    x = rand(1000, 1000)
    return lambda: x.to(torch.float64)


for mode in ("constant", "reflect", "replicate", "circular"):
    @bench(f"pad_{mode}_8x32x64x64")
    def pad(mode=mode):
        x = rand(8, 32, 64, 64)
        return lambda: torch.nn.functional.pad(x, (1, 1, 1, 1), mode)


@bench("index_select_rows")
def index_select_rows():
    x, index = rand(10_000, 784), torch.arange(64) * 131
    return lambda: x.index_select(0, index)


@bench("index_select_columns")
def index_select_columns():
    x, index = rand(1000, 784), torch.arange(64) * 11
    return lambda: x.index_select(1, index)


@bench("index_rows")
def index_rows():
    x, index = rand(10_000, 784), torch.arange(64) * 131
    return lambda: x[index]


@bench("gather_1000x100")
def gather():
    x, index = rand(1000, 784), (torch.arange(100_000) * 7 % 784).view(1000, 100)
    return lambda: x.gather(1, index)


@bench("scatter_add_1000x100")
def scatter_add():
    x, y, index = rand(1000, 784), rand(1000, 100), (torch.arange(100_000) * 7 % 784).view(1000, 100)
    return lambda: x.scatter_add_(1, index, y)


@bench("masked_fill_1000x1000")
def masked_fill():
    x = rand(1000, 1000)
    mask = x > 0.5
    return lambda: x.masked_fill_(mask, 2.0)


@bench("where_1000x1000")
def where():
    x, y = rand(1000, 1000), rand(1000, 1000)
    mask = x > 0.5
    return lambda: torch.where(mask, x, y)


# The updates of the optimizers for the first layer of the MNIST example.
@bench("sgd_add_784x128")
def sgd_add():
    x, y = rand(784, 128), rand(784, 128)
    return lambda: x.add_(y, alpha=-1e-3)


@bench("adam_lerp_784x128")
def adam_lerp():
    x, y = rand(784, 128), rand(784, 128)
    return lambda: x.lerp_(y, 0.1)


@bench("adam_addcmul_784x128")
def adam_addcmul():
    x, y = rand(784, 128), rand(784, 128)
    return lambda: x.addcmul_(y, y, value=1e-3)


@bench("adam_addcdiv_784x128")
def adam_addcdiv():
    x, y, z = rand(784, 128), rand(784, 128), rand(784, 128) + 1
    return lambda: x.addcdiv_(y, z, value=-1e-3)


@bench("cat_4x64x784")
def cat():
    parts = [rand(64, 784) for _ in range(4)]
    return lambda: torch.cat(parts)


@bench("cat_columns_4x1000x100")
def cat_columns():
    parts = [rand(1000, 100) for _ in range(4)]
    return lambda: torch.cat(parts, 1)


@bench("tril_1000x1000")
def tril():
    x = rand(1000, 1000)
    return lambda: x.tril()


for size in [100, 10_000, 1_000_000]:

    @bench(f"sort_{size}")
    def sort(size=size):
        x = rand(size)
        return lambda: x.sort()


@bench("topk_10_of_10000")
def topk():
    x = rand(10_000)
    return lambda: x.topk(10)


@bench("rand_64x784")
def rand_():
    x = rand(64, 784)
    return lambda: x.uniform_()


@bench("randn_64x784")
def randn():
    x = rand(64, 784)
    return lambda: x.normal_()


@bench("randperm_60000")
def randperm():
    return lambda: torch.randperm(60_000)


@bench("arange_1000")
def arange():
    return lambda: torch.arange(1000)


@bench("view")
def view():
    x = rand(64, 784)
    return lambda: x.view(-1)


@bench("item")
def item():
    x = rand(1)
    return lambda: x.item()


@bench("mm_1x1")
def mm_small():
    x, y = rand(1, 1), rand(1, 1)
    return lambda: x.mm(y)


@bench("mnist_linear_64x784x128")
def linear():
    x, weight, bias = rand(64, 784), rand(128, 784), rand(128)
    return lambda: F.linear(x, weight, bias)


for shape in [(32, 64, 128), (64, 512, 1024)]:
    size = "x".join(map(str, shape))

    def norm(shape=shape):
        x, weight, bias = rand(*shape), rand(shape[-1]), rand(shape[-1])
        return x, [shape[-1]], weight, bias

    @bench(f"layer_norm_{size}")
    def layer_norm(norm=norm):
        arguments = norm()
        return lambda: F.layer_norm(*arguments)

    @bench(f"layer_norm_backward_{size}")
    def layer_norm_backward(norm=norm):
        x, length, weight, bias = norm()
        _, mean, rstd = torch.native_layer_norm(x, length, weight, bias, 1e-5)
        backward = torch.ops.aten.native_layer_norm_backward
        return lambda: backward(x, x, length, mean, rstd, weight, bias, [True] * 3)


@bench("group_norm_32x64x32x32")
def group_norm():
    x, weight, bias = rand(32, 64, 32, 32), rand(64), rand(64)
    return lambda: F.group_norm(x, 8, weight, bias)


@bench("embedding_32x64x128")
def embedding():
    weight, index = rand(65, 128), (torch.arange(32 * 64) * 7 % 65).view(32, 64)
    return lambda: F.embedding(index, weight)


@bench("embedding_backward_32x64x128")
def embedding_backward():
    grad, index = rand(32, 64, 128), (torch.arange(32 * 64) * 7 % 65).view(32, 64)
    backward = torch.ops.aten.embedding_dense_backward
    return lambda: backward(grad, index, 65, -1, False)


for name, shape, options in [
    ("32x4x64x32", (32, 4, 64, 32), {}),
    ("causal_32x4x64x32", (32, 4, 64, 32), {"is_causal": True}),
    ("1x12x1024x64", (1, 12, 1024, 64), {}),
    ("causal_1x12x1024x64", (1, 12, 1024, 64), {"is_causal": True}),
]:

    @bench(f"attention_{name}")
    def attention(shape=shape, options=options):
        q, k, v = (rand(*shape) for _ in range(3))
        return lambda: F.scaled_dot_product_attention(q, k, v, **options)

    @bench(f"attention_backward_{name}")
    def attention_backward(shape=shape, options=options):
        q, k, v = (rand(*shape) for _ in range(3))
        out, sums = torch._scaled_dot_product_flash_attention_for_cpu(q, k, v, **options)
        backward = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward
        return lambda: backward(q, q, k, v, out, sums, 0.0, options.get("is_causal", False))

serve(benchmarks)
