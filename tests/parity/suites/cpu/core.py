# SPDX-License-Identifier: BSD-3-Clause

"""Small cross-type cases, including calls expected to fail on the CPU."""

import torch
from suites.cpu_ops import call, exact

REDUCED = (torch.float16, torch.bfloat16)
SMALL_SIGNED = (torch.int8, torch.int16)
WIDE_UNSIGNED = (torch.uint16, torch.uint32, torch.uint64)
CPU_TYPES = (*REDUCED, torch.float32, torch.float64, *SMALL_SIGNED, torch.int32, torch.int64,
             torch.uint8, *WIDE_UNSIGNED, torch.bool, torch.complex32, torch.complex64, torch.complex128)


def numeric_types():
    # Make the values without consuming the shared generator. A short row,
    # a vector loop with a remainder, and a view with gaps in both dimensions.
    for dtype in CPU_TYPES:
        layouts = [(3, 1, ""), (67, 1, ""), (67, 2, "")]
        if dtype.is_complex:
            layouts += [(3, 1, flag) for flag in ("conj", "neg", "both")]
        for n, step, flag in layouts:
            raw = torch.arange(3 * n * step).view(3, -1)
            x = (raw % 5 + 1).to(dtype)[:, ::step]
            y = (raw % 3 + 1).to(dtype)[:, ::step]
            if flag:
                x.imag.copy_(y.real)
                if flag in ("conj", "both"):
                    x = x.conj()
                if flag in ("neg", "both"):
                    x = torch._neg_view(x)
            for name in ("add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge"):
                yield call(name + ".Tensor", self=x, other=y)
            for name in ("maximum", "minimum", "logical_and", "logical_or"):
                yield call(name, self=x, other=y)
            for name in ("abs", "neg", "sign", "square", "ceil", "floor", "round", "sqrt", "rsqrt", "exp",
                         "log", "log1p", "sin", "cos", "tanh", "reciprocal", "sigmoid", "relu", "silu", "gelu",
                         "logical_not", "nonzero", "sum", "prod", "mean", "max", "min", "any", "all"):
                yield call(name, self=x)
            yield call("clamp", self=x, min=1, max=3)
            yield call("where.self", condition=y.bool(), self=x, other=y)
            yield call("addcmul", self=x, tensor1=x, tensor2=y)
            yield call("addcdiv", self=x, tensor1=x, tensor2=y)
            for dim in (0, 1):
                for name in ("cumsum", "cumprod", "argmin", "argmax", "min.dim", "max.dim", "prod.dim_int"):
                    yield call(name, self=x, dim=dim)
                yield call("sum.dim_IntList", self=x, dim=[dim])
                yield call("mean.dim", self=x, dim=[dim])
                for name in ("_softmax", "_log_softmax"):
                    yield call(name, self=x, dim=dim, half_to_float=False)
                yield call("sort.stable", self=x, stable=True, dim=dim, descending=False)
            yield call("mm", self=x, mat2=y.t())
            yield call("addmm", self=x[:, :3], mat1=x, mat2=y.t())
            yield call("bmm", self=x[None], mat2=y.t()[None])
            yield call("baddbmm", self=x[None, :, :3], batch1=x[None], batch2=y.t()[None])
            yield call("mv", self=x, vec=y[0])
            yield call("addmv", self=x[:, 0], mat=x, vec=y[0])
            yield call("dot", self=x[0], tensor=y[0])
            index = torch.tensor([2, 0, 1])
            yield call("index_select", self=x, dim=0, index=index)
            yield call("index.Tensor", self=x, indices=[index])
            yield call("index_add", self=x, dim=0, index=index, source=y)
            yield call("flip", self=x, dims=[0, 1])
            yield call("triu", self=x)
            yield call("tril", self=x)
            yield from more_numeric(x, y, index)
        yield from layer_types(dtype)


def more_numeric(x, y, index):
    dtype = x.dtype
    out = torch.empty_like(x)
    for name in ("isnan", "isfinite", "amin", "amax", "log_sigmoid_forward", "leaky_relu", "linalg_vector_norm"):
        yield call(name, self=x)
    for name in ("var.correction", "std.correction"):
        yield call(name, self=x, dim=[1], correction=0)
    yield call("round.decimals", self=x, decimals=1)
    yield call("pow.Scalar", self=2, exponent=y)
    yield call("pow.Tensor_Tensor", self=x, exponent=y)
    yield call("pow.Tensor_Scalar", self=x, exponent=2)
    yield call("div.Tensor_mode", self=x, other=y, rounding_mode="trunc")
    yield call("div.Scalar_mode", self=x, other=2, rounding_mode="floor")
    yield call("lerp.Tensor", self=x, end=y, weight=y)
    yield call("clamp.Tensor", self=x, min=y, max=x)
    yield call("clamp.Tensor", self=x, min=y, max=None)
    yield call("clamp.Tensor", self=x, min=None, max=y)
    yield call("mse_loss", self=x, target=y, reduction=0)
    for name in ("gelu_backward", "silu_backward"):
        yield call(name, self=x, grad_output=y)
    yield call("leaky_relu_backward", self=x, grad_output=y, negative_slope=0.1, self_is_result=False)
    for name in ("tanh_backward", "sigmoid_backward"):
        yield call(name, grad_output=y, output=x)
    yield call("threshold_backward", grad_output=y, self=x, threshold=1)
    yield call("threshold_backward.grad_input", grad_output=y, self=x, threshold=1, grad_input=out)
    for name in ("_softmax_backward_data", "_log_softmax_backward_data"):
        yield call(name, grad_output=y, output=x, dim=1, input_dtype=dtype)
    yield call("softmax.int_out", self=x, dim=1, out=out)
    yield call("sub.out", self=x, other=y, out=out)
    yield call("sum.IntList_out", self=x, dim=[0], out=out[0])
    yield call("cumsum.out", self=x, dim=0, out=out)
    yield call("mm.out", self=x, mat2=y.t(), out=out[:, :3])
    yield call("sort", self=x, dim=0, descending=True)
    yield call("sort.values_stable", self=x, stable=True, dim=1, descending=False, values=out, indices=torch.empty_like(x, dtype=torch.long))
    yield call("topk", self=x, k=1, dim=0, largest=True, sorted=True)
    yield call("cat", tensors=[x, y], dim=1)
    yield call("stack", tensors=[x, y], dim=0)
    yield call("clone", self=x)
    yield call("roll", self=x, shifts=[1], dims=[0])
    for name in ("tril.out", "triu.out"):
        yield call(name, self=x, out=out)
    yield call("index.Tensor_out", self=x, indices=[index], out=out)
    yield call("index_select.out", self=x, index=index, dim=0, out=out)
    places = index[:, None].expand_as(x)
    yield call("gather", self=x, dim=0, index=places)
    yield call("gather.out", self=x, dim=0, index=places, out=out)
    yield call("index_put_", self=x, indices=[index], values=y, accumulate=False)
    yield call("index_add_", self=x, dim=0, index=index, source=y)
    yield call("scatter_.src", self=x, dim=0, index=places, src=y)
    yield call("scatter_.value", self=x, dim=0, index=places, value=2)
    yield call("scatter_add_", self=x, dim=0, index=places, src=y)
    yield call("masked_fill_.Scalar", self=x, mask=y.bool(), value=2)
    yield call("add_.Tensor", self=x, other=y)
    yield call("mul_.Tensor", self=x, other=y)
    yield call("mul_.Scalar", self=x, other=0.05)
    yield call("addcmul_", self=x, tensor1=y, tensor2=y)
    yield call("addcdiv_", self=x, tensor1=y, tensor2=y)
    yield call("lerp_.Scalar", self=x, end=y, weight=0.5)
    yield call("addmm_", self=out[:, :3], mat1=x, mat2=y.t(), beta=0)
    yield call("exp_", self=x)
    yield call("tril_", self=x)
    yield call("copy_", self=x, src=y)
    yield call("fill_.Scalar", self=x, value=1)
    yield call("zero_", self=x)


def layer_types(dtype):
    yield call("arange.start_step", start=0, end=19, step=2, dtype=dtype)
    yield call("linspace", start=0, end=6, steps=13, dtype=dtype)
    x = torch.arange(24).remainder(4).reshape(3, 8).to(dtype)
    w = torch.ones(8, dtype=dtype)
    grad = torch.ones_like(x)
    target = torch.tensor([0, 2, 1])
    yield call("embedding", weight=x, indices=target)
    yield call("embedding_dense_backward", grad_output=grad, indices=target, num_weights=3, padding_idx=-1, scale_grad_by_freq=False)
    yield call("embedding_dense_backward", grad_output=grad, indices=torch.tensor([1, 1, 2]), num_weights=3, padding_idx=-1, scale_grad_by_freq=True)
    yield call("binary_cross_entropy_with_logits", self=x, target=grad, reduction=1)
    yield call("cross_entropy_loss", self=x, target=target, weight=None, reduction=1)
    for suffix in ("", "2d"):
        args = dict(self=x if not suffix else x[:, :, None, None], target=target if not suffix else target[:, None, None],
                    weight=None, reduction=1, ignore_index=-100)
        yield call(f"nll_loss{suffix}_forward", **args)
        yield call(f"nll_loss{suffix}_backward", **args, grad_output=w[0], total_weight=w[0])
    image = x.view(1, 1, 3, 8)
    kernel = torch.ones(2, 1, 2, 2, dtype=dtype)
    yield call("conv2d", input=image, weight=kernel, bias=None)
    yield call("conv2d", input=image, weight=kernel, bias=None, dilation=[2, 2])
    yield call("convolution_backward", grad_output=torch.ones(1, 2, 1, 6, dtype=dtype), input=image, weight=kernel,
               bias_sizes=[2], stride=[1, 1], padding=[0, 0], dilation=[2, 2], transposed=False, output_padding=[0, 0],
               groups=1, output_mask=[True] * 3)
    yield call("convolution_backward", grad_output=torch.ones(1, 2, 2, 7, dtype=dtype), input=image, weight=kernel,
               bias_sizes=[2], stride=[1, 1], padding=[0, 0], dilation=[1, 1], transposed=False, output_padding=[0, 0],
               groups=1, output_mask=[True] * 3)
    yield call("_adaptive_avg_pool2d", self=image, output_size=[2, 4])
    yield call("_adaptive_avg_pool2d_backward", self=image, grad_output=image[:, :, :2, :4])
    opts = dict(self=image, kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], ceil_mode=False)
    yield call("avg_pool2d", **opts)
    yield call("max_pool2d_with_indices", **opts)
    dy = torch.ones(1, 1, 1, 4, dtype=dtype)
    yield call("avg_pool2d_backward", grad_output=dy, **opts, count_include_pad=True, divisor_override=None)
    yield call("max_pool2d_with_indices_backward", grad_output=dy, **opts, dilation=[1, 1],
               indices=torch.tensor([[[[1, 3, 5, 7]]]]))
    yield call("scaled_dot_product_attention", query=image, key=image, value=image)
    params = dict(input=x, weight=w)
    # Each channel is constant, so x - mean is exactly zero and the output
    # must equal the bias. For x=3 the x86 float32 path gives 1.000030517578125
    # from x*scale + (bias - mean*scale). The double path rounds to 1, as
    # does centering before scaling here. Use the batch_norms comparison.
    yield call("native_batch_norm", exact(dtype), **params, bias=w, running_mean=None, running_var=None, training=True, momentum=0.1, eps=1e-5)
    yield call("native_layer_norm", **params, normalized_shape=[8], bias=w, eps=1e-5)
    yield call("native_group_norm", **params, bias=w, N=3, C=8, HxW=1, group=1, eps=1e-5)
    opts = dict(**params, grad_out=grad, output_mask=[True] * 3)
    yield call("native_batch_norm_backward", **opts, running_mean=None, running_var=None, save_mean=w, save_invstd=w, train=True, eps=1e-5)
    yield call("native_layer_norm_backward", **opts, mean=w[:3, None], rstd=w[:3, None], normalized_shape=[8], bias=w)
    yield call("native_group_norm_backward", **opts, mean=w[:3, None], rstd=w[:3, None], N=3, C=8, HxW=1, group=1)
    yield call("eye.m", n=3, m=5, dtype=dtype)
    yield call("any.dim", self=x, dim=1)
    yield call("all.dim", self=x, dim=0)
    yield call("lerp.Scalar", self=x, end=grad, weight=0.5)
    yield call("max_pool2d", self=image, kernel_size=[2, 2])
    values = dict(query=image, key=image, value=image)
    yield call("_scaled_dot_product_flash_attention_for_cpu", **values)
    if not dtype.is_floating_point:
        # Floating versions use real saved statistics in reduced_layers and attentions.
        yield call("_scaled_dot_product_flash_attention_for_cpu_backward", **values, grad_out=image,
                   out=image, logsumexp=torch.ones(1, 1, 3), dropout_p=0., is_causal=False)
