# SPDX-License-Identifier: BSD-3-Clause
"""Reference selection can be checked with real PyTorch calls before a CUDA run."""
import json
import math
from fractions import Fraction
from itertools import product

import pytest
import torch
from suites import aten_ops, autograd_ops, gpu_cuda
from suites.aten_ops import T, V, call


def gradients(example, offset=0, *, device="cpu"):
    arrays = []

    def store(grad):
        if grad is not None:
            arrays.append(gpu_cuda.as_array(grad))
            return [offset + len(arrays), list(grad.stride())]

    return autograd_ops.gradients(example, store, device=device), arrays


@pytest.mark.parametrize("dtype", ["float32", "bool", "int64"])
def test_scatter_candidates_preserve_scalar_types(dtype):
    src = V([-0.0, 1.0], dtype)
    example = call("scatter.src", "cpu", self=T([1], dtype), dim=0, index=V([0, 0]), src=src)
    result = aten_ops.run_on(example, "cpu")
    gpu_cuda.candidates(example, result)
    zero, one = result["results"][0]["candidates"][0]
    kind = float if dtype == "float32" else int
    assert type(zero) is type(one) is kind
    if kind is float:
        assert math.copysign(1, zero) < 0


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_results_stay_as_returned(dtype):
    x = T([1, 2, 9, 8], dtype)
    for example in (
        call("scaled_dot_product_attention", "cpu", query=x, key=x, value=x),
        call("native_group_norm", "cpu", input=x, weight=None, bias=None, N=1, C=2, HxW=72, group=2, eps=1e-5),
    ):
        result = aten_ops.run_on(example, "cpu")
        assert "results" in result
        original = [record["values"] for record in result["results"]]
        gpu_cuda.logical_values(example, result)
        assert all(record["values"] is values for record, values in zip(result["results"], original, strict=True))


def test_attention_alignment_preserves_mask_and_strides():
    q = T([1, 2, 3, 4])
    v = dict(q, offset=7, stride=[24, 4, 8, 1])
    mask = T([3, 1], "bool")
    example = call("scaled_dot_product_attention", "cpu", query=q, key=q, value=v, attn_mask=mask)
    safe = gpu_cuda.safe_call(example)
    assert safe["args"]["attn_mask"] is mask
    value = aten_ops.make(safe["args"]["value"], "cpu")
    assert value.storage_offset() % 4 == 0
    torch.testing.assert_close(value, aten_ops.make(v, "cpu"), check_stride=True, atol=0, rtol=0)
    assert v["offset"] == 7
    assert gpu_cuda.safe_call(safe) is safe


@pytest.mark.parametrize("op", ["tanh", "tanh_"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_first_tanh_derivatives_use_the_exact_product(op, dtype):
    # The reduced unary family uses the six values checked in test_gradient_precision.py.
    spec = dict(T([2, 3, 1, 1], dtype), stride=[1, 2, 1, 1])
    example = dict(call(op, "cpu", self=spec), requires_grad=["self"])
    result, arrays = gradients(example, offset=10)
    original = arrays.copy()
    _, (saved,) = autograd_ops.forward(example, True)
    weight = autograd_ops.weight(saved, 19)
    gpu_cuda.exact_gradients(example, result, arrays, 10, device="cpu")
    second = result["second"]["self"][0] - 11
    if dtype == "bfloat16":
        assert arrays[second] is original[second]
    for stage in ("first", "graph_first"):
        index = result[stage]["self"][0] - 11
        assert arrays[index] is not original[index]
        data, bf16 = arrays[index]
        grad = torch.from_numpy(data)
        if bf16:
            grad = grad.view(torch.bfloat16)
        wide = weight.double() * (1 - saved.double().square())
        for g, y, product in zip(*(t.flatten().tolist() for t in (weight, saved, wide)), strict=True):
            assert Fraction(product) == Fraction(g) * (1 - Fraction(y) ** 2)
        assert torch.equal(grad, wide.to(saved.dtype))


@pytest.mark.parametrize("op", ["tanh", "tanh_"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires PyTorch CUDA tanh_backward"
))])
def test_half_tanh_second_backward_rounds_only_the_last_product_once(op, device):
    spec = dict(T([2, 3, 1, 1], "float16"), stride=[1, 2, 1, 1])
    example = dict(call(op, "cpu", self=spec), requires_grad=["self"])
    result, arrays = gradients(example, offset=10, device=device)
    index = result["second"]["self"][0] - 11
    _, (output,) = autograd_ops.forward(example, True, device)
    y = output.detach()
    # derivatives.yaml differentiates tanh_backward with respect to its saved
    # output. Each multiply here is a separate half operation in that graph.
    g = autograd_ops.weight(y, 19)
    v = autograd_ops.weight(y, 23)
    incoming = v * ((-2 * y) * g)
    staged = incoming * (1 - y.square())
    wide = incoming.double() * (1 - y.double().square())
    rounded = wide.half()
    errors = []
    for u, saved, full, once, steps in zip(
        *(t.flatten().tolist() for t in (incoming, y, wide, rounded, staged)), strict=True
    ):
        exact = Fraction(u) * (1 - Fraction(saved) ** 2)
        assert Fraction(full) == exact
        errors.append(abs(Fraction(steps) - exact) - abs(Fraction(once) - exact))
    assert min(errors) >= 0 and errors[1] > 0
    # Exercise the individual scalar_t operations from BinaryMiscBackwardOpsKernels.cu.
    if device == "cuda":
        assert torch.equal(torch.from_numpy(arrays[index][0]), staged.cpu())
    else:
        arrays[index] = gpu_cuda.as_array(staged)
    gpu_cuda.exact_gradients(example, result, arrays, 10, device=device)
    assert torch.equal(torch.from_numpy(arrays[index][0]), rounded.cpu())
    # A discrepancy outside that rounding path must remain visible.
    other = torch.nextafter(staged, torch.full_like(staged, torch.inf))
    arrays[index] = gpu_cuda.as_array(other)
    gpu_cuda.exact_gradients(example, result, arrays, 10, device=device)
    assert torch.equal(torch.from_numpy(arrays[index][0]), other.cpu())


@pytest.mark.parametrize("op", ["asinh", "arcsinh"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires PyTorch CUDA half rsqrt and pow")
def test_half_asinh_second_backward_rounds_the_square_before_cubing(op):
    spec = dict(T([2, 3], "float16"), stride=[7, 2], offset=1)
    example = dict(call(op, "cpu", self=spec), requires_grad=["self"])
    leaves, (output,) = autograd_ops.forward(example, True, "cuda")
    x = leaves["self"]
    g, v = (autograd_ops.weight(output, period) for period in (19, 23))
    first, = torch.autograd.grad(output, x, g, create_graph=True)
    second, = torch.autograd.grad(first, x, v)
    y = (x.square() + 1).rsqrt()
    staged = y * y * y
    assert torch.equal(y.pow(3), staged)
    assert not torch.equal(staged, y.float().pow(3).half())
    assert torch.equal(second, ((-0.5 * (v * g)) * staged) * (2 * x))


def test_marked_convolution_only_replaces_weight_values():
    from suites.gpu.convolution import convolutions

    (example,) = (item for item in convolutions() if item.get("in_float64"))
    example["device"] = "cpu"
    result = aten_ops.run_as_it_is(example, "cpu")
    dx, dw, db = result["results"]
    originals = [record.copy() for record in (dx, dw, db)]
    gpu_cuda.logical_values(example, result, device="cpu")
    assert dx["values"] is originals[0]["values"]
    assert db["values"] is originals[2]["values"]
    assert dw == originals[1] | {"values": dw["values"]}
    assert dw["values"] is not originals[1]["values"]
    # Every product is an integer multiple of 1/65536. Sum the overlapping
    # pixels with integer arithmetic at the position identified in gpu/convolution.py.
    x, dy = (aten_ops.make(example["args"][key], "cpu") for key in ("input", "grad_output"))
    pixels = (x[:, 14, :-1] * 256).long()
    upstream = (dy[:, 40, 1:] * 256).long()
    exact = Fraction((pixels * upstream).sum().item(), 256**2)
    value = torch.tensor(dw["values"]).reshape(dw["size"])[40, 14, 0, 1]
    assert Fraction(value.item()) == exact


def test_errors_and_crash_guards():
    q = T([1, 2, 3, 4])
    example = call("scaled_dot_product_attention", "cpu", query=q, key=q, value=q, attn_mask=T([5, 7]))
    result = aten_ops.run_as_it_is(gpu_cuda.safe_call(example), "cpu")
    assert "error" in result
    assert gpu_cuda.logical_values(example, result) is result
    interval = call("range.out_", "cpu", start=1, end=3, out=T([3]))
    assert aten_ops.run_as_it_is(gpu_cuda.safe_call(interval), "cpu") == aten_ops.run_as_it_is(interval, "cpu")
    prune = call("_rowwise_prune", "cpu", weight=T([2, 2]), mask=V([True, False], "bool"))
    assert gpu_cuda.case("guards", [interval, prune]).args["calls"] == [interval]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mixed_group_norm_keeps_the_original_gradients(dtype):
    example = dict(call("native_group_norm", "cpu", input=T([1, 2, 3, 4], dtype), weight=T([2]),
                        bias=T([2]), N=1, C=2, HxW=12, group=2, eps=1e-5),
                   requires_grad=["input", "weight", "bias"])
    result, arrays = gradients(example)
    assert result["first"]["weight"] and result["first"]["input"]
    original = arrays.copy()
    gpu_cuda.exact_gradients(example, result, arrays, 0)
    assert all(a is b for a, b in zip(arrays, original, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA hardware")
def test_cuda_attention_matches_the_original_mask_call():
    q = T([1, 2, 32, 8])
    example = call("scaled_dot_product_attention", "cpu", query=q, key=q, value=q, attn_mask=T([32, 1], "bool"))
    original = aten_ops.run_as_it_is(example, "cuda")
    (records,) = gpu_cuda.case("attention", [example]).run()
    assert json.loads(bytes(records.tolist())) == [original]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS without float64")
def test_failed_double_calculation_cannot_become_an_operator_error():
    from suites.gpu.convolution import convolutions

    (example,) = (item for item in convolutions() if item.get("in_float64"))
    result = aten_ops.run_as_it_is(dict(example, device="cpu"), "cpu")
    weight = result["results"][1]["values"]
    # PyTorch on MPS refuses the double inputs. A failed reference must
    # stop generation even though the original float32 call succeeded.
    with pytest.raises(TypeError, match="float64"):
        gpu_cuda.logical_values(example, result, device="mps")
    assert result["results"][1]["values"] is weight


def test_unmarked_convolution_gradients_stay_as_returned():
    example = dict(call("conv2d", "cpu", input=T([1, 2, 3, 4]), weight=T([3, 2, 2, 2])),
                   requires_grad=["input", "weight"])
    result, arrays = gradients(example)
    assert result["second"]["weight"] and result["second"]["input"]
    original = arrays.copy()
    gpu_cuda.exact_gradients(example, result, arrays, 0)
    assert all(a is b for a, b in zip(arrays, original, strict=True))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_attention_gradients_keep_the_original_precision(dtype):
    x = T([1, 2, 9, 8], dtype)
    example = dict(call("scaled_dot_product_attention", "cpu", query=x, key=x, value=x),
                   requires_grad=["query", "key", "value"])
    result, arrays = gradients(example)
    assert result["first"]["value"] and result["graph_first"]["query"]
    original = arrays.copy()
    gpu_cuda.exact_gradients(example, result, arrays, 0)
    assert all(a is b for a, b in zip(arrays, original, strict=True))


@pytest.mark.parametrize("padding", [[0, 0], [1, 1]])
def test_pooling_reference_only_changes_padded_channels_last_values(padding):
    x = T([2, 3, 4, 5], "float32", "channels_last")
    y = torch.ops.aten.avg_pool2d(aten_ops.make(x, "cpu"), [3, 3], [1, 1], padding)
    example = call("avg_pool2d_backward", "cpu", grad_output=T(y.shape), self=x, kernel_size=[3, 3],
                   stride=[1, 1], padding=padding, ceil_mode=False, count_include_pad=True, divisor_override=None)
    result = aten_ops.run_as_it_is(example, "cpu")
    original = result["results"][0].copy()
    gpu_cuda.logical_values(example, result, device="cpu")
    assert result["results"][0] == original
    assert (result["results"][0]["values"] is not original["values"]) == any(padding)


@pytest.mark.parametrize("size,stride", [
    ([2, 1, 3, 4], [12, 1, 4, 1]),
    ([2, 3, 1, 1], [3, 1, 3, 3]),
    ([2, 2, 3, 4], [48, 2, 16, 4]),
])
@pytest.mark.parametrize("out", [False, True])
def test_padded_average_pool_uses_suggested_format(size, stride, out):
    x = dict(T(size), stride=stride)
    # With a 3x3 window, stride 1 and padding 1, the top left pixel
    # belongs to min(H,2)*min(W,2) windows. The CUDA NHWC loop starts
    # from h=w=0 instead of h=w=1, visiting just one. A divisor of 1
    # makes the count exact even for a single pixel.
    upstream = torch.ones(size)
    args = dict(self=x, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], ceil_mode=False,
                count_include_pad=True, divisor_override=1, grad_output=V(upstream.tolist(), "float32"))
    if out:
        args["grad_input"] = T(size)
    example = call("avg_pool2d_backward.grad_input" if out else "avg_pool2d_backward", "cpu", **args)
    result = aten_ops.run_as_it_is(example, "cpu")
    original = result["results"][0].copy()
    gpu_cuda.logical_values(example, result, device="cpu")
    record = result["results"][0]
    assert record["values"] is not original["values"]
    assert record["values"][0] == min(size[2], 2) * min(size[3], 2)
    assert record == original | {"values": record["values"]}
    assert gpu_cuda.row_copy(aten_ops.make(x, "cpu")).stride() == torch.empty(size).stride()


@pytest.mark.parametrize("size,requested,output", [
    ([2, 1, 3, 8], [2, 3], [2, 3, 1, 1]),
    ([3, 4, 7, 3], [1, 1], [5, 1, 4, 1]),
])
def test_adaptive_pool_guard_checks_the_two_wrong_sizes_without_dispatch(size, requested, output):
    x = T(size, "float32", "channels_last")
    example = call("adaptive_avg_pool2d.out", self=x, output_size=requested, out=T(output))
    if output[1] == 1:
        example["args"]["out"]["stride"] = [4, 4, 1, 1]
    assert gpu_cuda.fault(example)
    example["args"]["out"] = T(size[:2] + requested, "float32", "channels_last")
    assert gpu_cuda.fault(example) is None
    example["args"]["self"] = T(size)
    example["args"]["out"] = T(output)
    assert gpu_cuda.fault(example) is None


@pytest.mark.parametrize("op,changed", [
    ("_softmax_backward_data.out", {"grad_input"}),
    ("avg_pool2d_backward.grad_input", {"grad_input"}),
    ("adaptive_avg_pool2d.out", {"out"}),
    ("max_pool2d_with_indices.out", {"out"}),
    ("max_pool2d_with_indices.out", {"indices"}),
    ("max_pool2d_with_indices_backward.grad_input", {"grad_input"}),
])
def test_packed_writes_replace_only_the_strided_result(op, changed):
    # A transpose stays within the same four elements. A packed write
    # to logical (0,1) lands at offset 1, but the view reads offset 2.
    x = V([[[[1, 2], [4, 8]]]], "float32")
    grad = V([[[[2, 4], [8, 16]]]], "float32")
    indices = V([[[[0, 1], [2, 3]]]])
    args = dict(self=x, kernel_size=[1, 1], stride=[1, 1], padding=[0, 0], ceil_mode=False)
    if op.startswith("_softmax"):
        args = dict(grad_output=grad, output=V([[[[0.5, 0.5], [0.5, 0.5]]]], "float32"),
                    dim=-1, input_dtype={"dtype": "float32"})
    elif op.startswith("adaptive"):
        # The CPU implementation restrides 4D outputs explicitly.
        x = V([[[1, 2], [4, 8]]], "float32")
        args = dict(self=x, output_size=[2, 2])
    elif op.startswith("avg"):
        args.update(grad_output=grad, count_include_pad=True, divisor_override=None)
    else:
        args.update(dilation=[1, 1])
        if "backward" in op:
            args.update(grad_output=grad, indices=indices)
    for name in gpu_cuda.PACKED_OUTPUTS[op]:
        args[name] = T(x["size"], "int64" if name == "indices" else "float32")
    example = call(op, "cpu", **args)
    packed = aten_ops.run_as_it_is(example, "cpu")["results"]
    for name in changed:
        example["args"][name]["stride"][-2:] = [1, 2]
    result = aten_ops.run_as_it_is(example, "cpu")
    before = [record.copy() for record in result["results"]]
    gpu_cuda.logical_values(example, result, device="cpu")
    for name, record, original, expected in zip(gpu_cuda.PACKED_OUTPUTS[op], result["results"], before, packed, strict=True):
        values = expected["values"]
        assert values[1] != values[2]
        assert record == original | {"values": values}
        assert (record["values"] is not original["values"]) == (name in changed)
        assert all(type(x) is (int if name == "indices" else float) for x in record["values"])


def test_four_dimensional_adaptive_pool_resize_retains_strides():
    # AdaptiveAveragePooling.cu uses resize_ without a memory format on
    # the row-major path. Check the exact resize and the resulting addresses.
    size = [1, 2, 2, 2]
    spec = dict(T(size), stride=[8, 4, 1, 2])
    out = aten_ops.make(spec, "cpu")
    out.resize_(size)
    record = aten_ops.describe(out, [], True)
    assert gpu_cuda.needs_packed_output(spec, record, torch.contiguous_format)
    assert out[0, 0, 0, 1].storage_offset() == 2
    assert out.flatten()[1] != out.as_strided([out.numel()], [1])[1]
    out.resize_([1, 2, 1, 2])
    assert not gpu_cuda.needs_packed_output(spec, aten_ops.describe(out, [], True), torch.contiguous_format)


def test_prepared_calls_reject_unsafe_buffers_before_starting_cuda():
    # A bundle loads calls directly from JSON, without aten_ops.family.
    sample = call("rrelu_with_noise.out", "cpu", self=T([2, 3]), noise=T([2, 3]), training=True, out=T([0]))
    with pytest.raises(ValueError, match="out is too small"):
        gpu_cuda.case("variants", [sample])


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("mode", ["reflection", "replication"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_padding_gradient_rounds_the_full_sum(dims, mode, dtype):
    spec = T([2] + [4] * dims, dtype)
    example = dict(call(f"{mode}_pad{dims}d", "cpu", self=spec, padding=[1, 2] * dims), requires_grad=["self"])
    result, arrays = gradients(example, offset=10)
    original = arrays.copy()
    metadata = json.dumps(result)
    _, (output,) = autograd_ops.forward(example, True)
    upstream = autograd_ops.weight(output, 19)
    # In each axis the padded coordinates -1..5 map to input coordinates 0..3.
    axis = [1, 0, 1, 2, 3, 2, 1] if mode == "reflection" else [0, 0, 1, 2, 3, 3, 3]
    sums = [Fraction() for _ in range(math.prod(spec["size"]))]
    for point in product(*(range(n) for n in output.shape)):
        index = point[0]
        for coordinate in point[1:]:
            index = 4 * index + axis[coordinate]
        sums[index] += Fraction(upstream[point].item())
    # Each addend is a multiple of 2^-13 with magnitude <= 2. Even the
    # largest partial sum (27 terms) is exactly representable in float32.
    assert all((v * 8192).is_integer() and abs(v) <= 2 for v in upstream.flatten().tolist())
    exact = torch.tensor([float(v) for v in sums], dtype=torch.float64)
    assert all(Fraction(v) == q for v, q in zip(exact.tolist(), sums, strict=True))
    rounded = exact.to(output.dtype)
    for direction in (-math.inf, math.inf):
        neighbor = torch.nextafter(rounded, torch.full_like(rounded, direction))
        for q, v, adj in zip(sums, rounded.tolist(), neighbor.tolist(), strict=True):
            assert abs(q - Fraction(v)) <= abs(q - Fraction(adj))
    gpu_cuda.exact_gradients(example, result, arrays, 10, device="cpu")
    assert json.dumps(result) == metadata
    assert arrays[result["second"]["self"][0] - 11] is original[result["second"]["self"][0] - 11]
    for stage in ("first", "graph_first"):
        index = result[stage]["self"][0] - 11
        data, bf16 = arrays[index]
        assert bf16 == (dtype == "bfloat16")
        actual = torch.from_numpy(data).view(output.dtype)
        assert list(actual.shape) == spec["size"]
        assert torch.equal(actual.flatten(), rounded)
    raw = torch.from_numpy(original[0][0]).view(output.dtype).flatten()
    i = {("reflection", 2): 9, ("reflection", 3): 6, ("replication", 2): 28, ("replication", 3): 0}[mode, dims]
    print(example["op"], dtype, "elements", len(sums), "index", i, "exact", sums[i],
          "rounded", rounded[i].item(), "CPU sequential", raw[i].item())


def test_padded_pool_gradient_uses_the_forward_windows():
    spec = T([3, 2, 7, 3], "float64", "channels_last")
    example = dict(call("avg_pool2d", "cpu", self=spec, kernel_size=[3, 2], stride=[2, 2], padding=[0, 1],
                        ceil_mode=False, count_include_pad=False, divisor_override=3), requires_grad=["self"])
    result, arrays = gradients(example, offset=10)
    metadata = json.dumps(result)
    original = arrays.copy()
    _, (output,) = autograd_ops.forward(example, True)
    upstream = autograd_ops.weight(output, 19)
    gpu_cuda.exact_gradients(example, result, arrays, 10, device="cpu")
    assert json.dumps(result) == metadata
    assert result["first"]["self"][1] == spec["stride"]
    assert arrays[1] is original[1]
    data, bf16 = arrays[0]
    actual = torch.from_numpy(data)
    assert not bf16 and actual.dtype == output.dtype and list(actual.shape) == spec["size"]
    differences = 0
    for n, c, h, w in product(*(range(s) for s in actual.shape)):
        value = actual[n, c, h, w].item()
        # Forward window (y,x) covers rows 2y..2y+2 and columns 2x-1..2x.
        # AveragePool2d.cu NHWC backward incorrectly uses 2x..2x+1.
        rows = [y for y in range(output.size(2)) if 2 * y <= h <= 2 * y + 2]
        terms = [Fraction(upstream[n, c, y, (w + 1) // 2].item()) / 3 for y in rows]
        shifted = [Fraction(upstream[n, c, y, w // 2].item()) / 3 for y in rows]
        exact = sum(terms)
        wrong = sum(map(float, shifted))
        assert value == sum(map(float, terms))
        if wrong != value:
            assert abs(Fraction(value) - exact) < abs(Fraction(wrong) - exact)
            differences += 1
    print("pool elements", actual.numel(), "shifted differences", differences,
          "index 1 exact", Fraction(upstream[0, 0, 0, 1].item()) / 3, "rounded", actual.flatten()[1].item())
    assert differences == actual.numel() // 3
    assert arrays[0] is not original[0]


def test_spatial_gradients_outside_the_proof_keep_original_arrays():
    for example in (
        call("reflection_pad2d", "cpu", self=T([2, 4, 4], "float16"), padding=[1, 1, 1, 1]),
        call("replication_pad3d", "cpu", self=T([2, 4, 4, 4]), padding=[1, 2] * 3),
        call("avg_pool2d", "cpu", self=T([3, 2, 7, 3], "float64"), kernel_size=[3, 2], stride=[2, 2],
             padding=[0, 1], ceil_mode=False, count_include_pad=False, divisor_override=3),
    ):
        example["requires_grad"] = ["self"]
        result, arrays = gradients(example)
        assert result["first"]["self"]
        original = arrays.copy()
        gpu_cuda.exact_gradients(example, result, arrays, 0, device="cpu")
        assert all(a is b for a, b in zip(arrays, original, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA hardware")
def test_cuda_index_fill_reports_the_failing_gradient_and_recovers():
    # Negative indices wrap in index_fill. The value derivative instead
    # calls index_select, which rejects them on PyTorch 2.12.1 CUDA.
    def example(indices):
        return dict(call("index_fill.int_Tensor", "cpu", self=T([2, 4]), dim=1,
                         index=T([2], "int64", value=indices), value=T([])),
                    requires_grad=["self", "value"])

    records, *arrays = gpu_cuda.case("indexed_updates", [example([-1, 2]), example([0, 2])], gradients=True).run()
    invalid, valid = json.loads(bytes(records.tolist()))
    assert "outputs" in invalid and "error" not in invalid
    assert invalid["first"]["error"] == "AcceleratorError"
    assert "device-side assert" in invalid["first"]["message"]
    assert valid["first"]["self"] and valid["first"]["value"] and arrays


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_fft_checks_input_precision_on_the_device_before_dispatch():
    """CPU half FFT fails. MPS half FFT works and conversion of a complex double fails first."""
    from suites import gpu_aten_ops

    half = call("_fft_r2c", self=T([4], "float16"), dim=[0], normalization=0, onesided=True)
    half["device"] = "cpu"
    assert aten_ops.run_on(half, "cpu")["error"] == "RuntimeError"
    measured = aten_ops.run_on(half, "mps")
    assert measured["results"][0]["dtype"] == "complex32"
    assert gpu_aten_ops.run_call(half) == measured

    wide = call("_fft_c2c.out", self=T([1], "complex128"), out=T([0], "complex128"),
                dim=[0], forward=True, normalization=1)
    wide["device"] = "cpu"
    assert aten_ops.run_on(wide, "cpu")["results"][0]["dtype"] == "complex128"
    with pytest.raises(TypeError) as error:
        aten_ops.run_on(wide, "mps")
    assert gpu_aten_ops.run_call(wide) == {"error": "TypeError", "message": str(error.value)}


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_stft_gradient_preserves_the_device_conversion_error():
    example = call("stft.center", self=T([2, 36], "complex128"), n_fft=5, hop_length=2,
                   center=True, normalized=True, return_complex=True, window=T([5], "float32"))
    case = autograd_ops.family("short_time", [example], on_mps=True)
    request, = case.args["calls"]
    direct, _ = gradients(request, device="mps")
    assert direct["error"] == "TypeError"
    cpu, _ = gradients(request)
    assert "first" in cpu
    records, *_ = case.run()
    assert json.loads(bytes(records.tolist())) == [direct]


@pytest.mark.parametrize("name", ["upsample_nearest1d", "_upsample_nearest_exact1d"])
@pytest.mark.parametrize("backward", [False, True])
def test_nearest1d_cuda_reference_preserves_gaps(name, backward):
    # Test the preparation on CPU. The native CUDA call with the view is unsafe.
    # Only ever pass the actual operator a contiguous output.
    source = torch.arange(48, dtype=torch.float32).view(2, 3, 8)
    storage = torch.full((72,), -1.0)
    view = storage.as_strided((2, 3, 5), (33, 11, 2), 1)
    if backward:
        name += "_backward"
        args = dict(grad_output=source, output_size=[8], input_size=[2, 3, 5], scales=None)
        key, overload = "grad_input", "grad_input"
    else:
        args = dict(self=source, output_size=[5], scales=None)
        key, overload = "out", "out"
    operator = getattr(torch.ops.aten, name)
    expected = storage.clone()
    expected.as_strided(view.size(), view.stride(), 1).copy_(operator.default(**args))

    def checked(**kwargs):
        assert kwargs[key].is_contiguous()
        assert kwargs[key].untyped_storage().data_ptr() != storage.untyped_storage().data_ptr()
        return getattr(operator, overload)(**kwargs)

    result = aten_ops.cuda_reference(name + "." + overload, checked, args | {key: view})
    assert result is view
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)

def test_spatial_sampling_keeps_cpu_fallback_separate_from_device_references():
    from suites.aten.convolution import spatial_sampling
    from suites.gpu_aten.convolution import aborts_on_mps

    calls = spatial_sampling()
    gradients = autograd_ops.family("spatial_sampling", calls, reduced=True).args["calls"]
    for group in (calls, gradients):
        skipped = {c["op"] for c in group if gpu_cuda.fault(c)}
        assert skipped == {"_grid_sampler_2d_cpu_fallback", "_grid_sampler_2d_cpu_fallback_backward"}
        for name in skipped:
            example = next(c for c in group if c["op"] == name)
            assert aborts_on_mps(example)
            assert any(c["op"] == name.replace("_grid_sampler_2d_cpu_fallback", "grid_sampler_2d")
                       and not gpu_cuda.fault(c) for c in group)
    for example in calls:
        if gpu_cuda.fault(example):
            assert example["device"] == "cpu"
            assert aten_ops.run_call(example)["results"]
