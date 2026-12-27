# SPDX-License-Identifier: BSD-3-Clause

import torch
from suites.aten_ops import COMPUTED, FLOATS, INF, R, SHAPES, STORED, T, a_dim, any_layout, call, dtype, out_for, some_dims


def reductions():
    for _ in range(90):
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        rank, keep = len(a["size"]), R.random() < 0.5
        dims = some_dims(rank)
        to = R.choice([None, None, dtype("float64"), dtype("int64"), dtype("float32")])
        yield call("sum.dim_IntList", self=a, dim=R.choice([None, dims, dims]), keepdim=keep, dtype=to)
        yield call("sum", self=a, dtype=to)
        yield call("mean.dim", self=a, dim=R.choice([None, dims]), keepdim=keep, dtype=to)
        yield call("mean", self=a, dtype=to)
        yield call("prod.dim_int", self=a, dim=a_dim(rank), keepdim=keep, dtype=to)
        yield call("cumsum", self=a, dim=a_dim(rank), dtype=to)
        yield call("cumsum_", self=a, dim=a_dim(rank), dtype=to)
        yield call("cumprod", self=a, dim=a_dim(rank))
        for name in ["amax", "amin"]:
            yield call(name, self=a, dim=dims, keepdim=keep)
        for name in ["argmax", "argmin"]:
            yield call(name, self=a, dim=R.choice([None, a_dim(rank)]), keepdim=keep)
        for name in ["max", "min"]:
            yield call(f"{name}.dim", self=a, dim=a_dim(rank), keepdim=keep)
        for name in ["all", "any"]:
            yield call(f"{name}.dim", self=a, dim=a_dim(rank), keepdim=keep)
            yield call(name, self=a)
            yield call(f"{name}.dims", self=a, dim=R.choice([None, dims]), keepdim=keep)
        for name in ["norm.ScalarOpt_dim", "linalg_vector_norm"]:
            order = {"p" if name[0] == "n" else "ord": R.choice([2, 1, 0, INF, -INF, 3])}
            yield call(name, self=a, dim=dims, keepdim=keep, **order)
        yield call("linalg_vector_norm", self=a, ord=2, dim=None, dtype=to)
        out = out_for([], COMPUTED)
        yield call("sum.IntList_out", self=a, dim=dims, keepdim=keep, dtype=to, out=out)
        yield call("mean.out", self=a, dim=dims, keepdim=keep, dtype=to, out=out)
        yield call("amax.out", self=a, dim=dims, keepdim=keep, out=out)
        yield call("all.out", self=a, dim=a_dim(rank), keepdim=keep, out=out)
        plain = T(a["size"], R.choice(COMPUTED))
        options = {"dim": R.choice([None, dims]), "keepdim": keep}
        for name in ["std", "var"]:
            yield call(f"{name}.correction", "cpu", True, self=plain, correction=R.choice([None, 0, 1, 2]), **options)
            yield call(f"{name}.dim", "cpu", True, self=plain, unbiased=R.random() < 0.5, **options)
            yield call(name, "cpu", True, self=plain, unbiased=True)
        for name in ["max", "min", "prod"]:
            yield call(name, "cpu", True, self=plain)
        yield call("max.unary_out", "cpu", True, self=plain, out=out)


def softmaxes():
    for _ in range(40):
        a = T(R.choice(SHAPES), R.choice(FLOATS + ["int64", "float16"]), any_layout())
        dim = a_dim(len(a["size"]))
        for name in ["softmax.int", "log_softmax.int"]:
            yield call(name, self=a, dim=dim, dtype=R.choice([None, dtype("float64")]))
        for name in ["_softmax", "_log_softmax"]:
            yield call(name, self=a, dim=dim, half_to_float=False)
        for name in ["_softmax_backward_data", "_log_softmax_backward_data"]:
            yield call(name, grad_output=a, output=a, dim=dim, input_dtype=dtype(a["dtype"]))


def sorting():
    for _ in range(50):
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        dim = a_dim(len(a["size"]))
        yield call("sort", self=a, dim=dim, descending=True)
        yield call("sort.stable", self=a, stable=True, dim=dim)
        yield call("topk", self=a, k=R.choice([0, 1, 2, 4]), dim=dim)




def cumprod_backward(size, dim, a):
    yield call("cumprod_backward", "cpu", grad=a, input=T(size, "float64", value=[1.0 + 0.1 * (i % 5) for i in range(torch.Size(size).numel())]),
               dim=dim, output=a)  # fmt: skip


def norms(a, size):
    yield call("norm.Scalar", self=a, p=R.choice([1, 2, INF]))
    yield call("norm.ScalarOpt_dtype", self=a, p=2, dtype=dtype("float64"))
    yield call("norm.ScalarOpt_dim_dtype", self=a, p=2, dim=some_dims(len(size)), keepdim=False, dtype=dtype("float64"))


ON_CPU = """_log_softmax_backward_data _softmax_backward_data all.dim all.dims amax amin any.dim any.dims argmax argmin
cumprod cumsum linalg_vector_norm max.dim mean.dim min.dim norm.ScalarOpt_dim norm.ScalarOpt_dim_dtype
prod.dim_int sort.stable std.correction sum.dim_IntList topk var.correction""".split()


def order_aliases():
    for shape in ([], [0], [2, 3], [2, 0, 3]):
        x = T(shape)
        yield call("argsort", "cpu", self=x, dim=-1)
        yield call("argsort.stable", "cpu", self=x, stable=True, dim=0, descending=True)
        yield call("argsort.stable_out", "cpu", self=x, stable=True, out=T(shape, "int64"))
        yield call("msort", "cpu", self=x)
        yield call("msort.out", "cpu", self=x, out=T(shape))
        yield call("cumprod_", "cpu", self=x, dim=-1)
    x = T([7], value=[3.0, 0.0, -0.0, 3.0, 2.0, 3.0, 2.0])
    yield call("argsort.stable", "cpu", self=x, stable=True)


def reduction_helpers():
    for kind in ("float32", "float64", "float16", "bfloat16", "complex64", "complex128", "int64"):
        x = T([2, 3], kind)
        yield call("native_norm", "cpu", self=x, p=2)
        yield call("native_norm.ScalarOpt_dim_dtype", "cpu", self=x, p=None, dim=[0, 1],
                   keepdim=False, dtype=None)
    for shape in ([], [0], [1], [2, 3]):
        x = T(shape)
        yield call("argwhere", "cpu", self=x)
        yield call("is_nonzero", "cpu", self=x)
        for size in ([], [1], shape, [7]):
            yield call("sum_to_size", "cpu", self=x, size=size)
        for name in ("_is_all_true", "_is_any_true"):
            yield call(name, "cpu", self=T(shape, "bool"))
            yield call(name, "cpu", self=x)
    for dims in ([0], [1, 0], [0, 1, 2], [1, 1]):
        x = T([2, 3, 4])
        yield call("frobenius_norm.dim", "cpu", self=x, dim=dims)
        yield call("frobenius_norm.out", "cpu", self=x, dim=dims, keepdim=True, out=T([0]))


def sums_with_dims():
    for shape, dims in (([], [0]), ([0, 3], [0]), ([2, 3, 4], [0, -1]), ([2, 3], [1, 1])):
        x = T(shape)
        for name in ("logsumexp", "special_logsumexp", "nansum", "nanmean"):
            yield call(name, "cpu", self=x, dim=dims)
            yield call(name + ".out", "cpu", self=x, dim=dims, keepdim=True, out=T([0]))
        yield call("count_nonzero.dim_IntList", "cpu", self=x, dim=dims)
        yield call("count_nonzero", "cpu", self=x)
        yield call("dist", "cpu", self=x, other=T([]), p=2)


def running_extrema():
    for name in ("cummax", "cummin"):
        for x in (T([]), T([0]), T([2, 3]), T([5], value=[3, 3, 1, 1, 3])):
            yield call(name, "cpu", self=x, dim=-1)
            yield call(name + ".out", "cpu", self=x, dim=-1, values=T([0]), indices=T([0], "int64"))
        yield call(name, "cpu", self=T([2, 3]), dim=2)
    yield call("cummaxmin_backward", "cpu", grad=T([3]), input=T([3]), indices=T([3], "int64", value=[0, 0, 2]), dim=0)


def paired_statistics():
    for name in ("std_mean", "var_mean"):
        for shape, dims in (([3, 4], [1]), ([2, 3, 4], [0, -1]), ([0], [0]), ([], [0])):
            x = T(shape)
            yield call(name, "cpu", self=x, unbiased=False)
            yield call(name + ".dim", "cpu", self=x, dim=dims, unbiased=True, keepdim=True)
            yield call(name + ".correction", "cpu", self=x, dim=dims, correction=0)


def paired_extrema():
    for shape, dim in (([], 0), ([0], 0), ([0, 3], 1), ([3, 4], -1), ([2, 3, 4], 1)):
        x = T(shape)
        yield call("aminmax", "cpu", self=x)
        yield call("aminmax", "cpu", self=x, dim=dim, keepdim=True)
        yield call("aminmax.out", "cpu", self=x, dim=dim, min=T([0]), max=T([0]))
        yield call("_aminmax", "cpu", self=x)
        yield call("_aminmax.dim", "cpu", self=x, dim=dim)


def order_statistics():
    for shape in ([], [0], [2, 0, 3], [2, 3], [2, 4]):
        x = T(shape)
        for name in ("median", "nanmedian"):
            yield call(name, "cpu", self=x)
            yield call(name + ".dim", "cpu", self=x, dim=-1)
            yield call(name + ".dim_values", "cpu", self=x, dim=-1, keepdim=True, values=T([0]), indices=T([0], "int64"))
        for name, extra in (("kthvalue", {"k": 1}), ("mode", {})):
            yield call(name, "cpu", self=x, dim=-1, **extra)
            yield call(name + ".values", "cpu", self=x, dim=-1, keepdim=True, values=T([0]), indices=T([0], "int64"), **extra)
    for name in ("median.dim", "nanmedian.dim", "mode"):
        yield call(name, "cpu", self=T([6], value=[2, 1, 2, 5, 1, 6]), dim=0)
    yield call("kthvalue", "cpu", self=T([3]), k=4)


def integration():
    for name in ("trapezoid", "trapz", "cumulative_trapezoid"):
        for n in (0, 1, 5):
            y = T([2, n, 3])
            yield call(name + ".dx", "cpu", y=y, dx=0.25, dim=1)
            yield call(name + ".x", "cpu", y=y, x=T([n]), dim=1)
            yield call(name + ".x", "cpu", y=y, x=T([n, 1]), dim=1)
        yield call(name + ".x", "cpu", y=T([3]), x=T([2]))
    for dim in (-1, 0, 1, 2, 3):
        yield call("norm_except_dim", "cpu", v=T([2, 3, 4]), pow=2, dim=dim)

    yield from weight_norms()


def weight_norms():
    # The original fused kernels assume that g and norms have the exact
    # channel count. Malformed buffers are tested only in Rust.
    for dtype in ("float32", "float64", "float16", "bfloat16"):
        v = T([2, 3, 4], dtype)
        for dim, shape in ((-1, []), (0, [2, 1, 1]), (1, [1, 3, 1]), (2, [1, 1, 4])):
            g = T(shape, dtype)
            yield call("_weight_norm", "cpu", v=v, g=g, dim=dim)
            if dim in (0, 2):
                yield call("_weight_norm_interface", "cpu", v=v, g=g, dim=dim)
                saved = "float32" if dtype in ("float16", "bfloat16") else dtype
                norms = T(shape, saved, value=[1.25 + i for i in range(shape[dim])])
                for op in ("_weight_norm_interface_backward", "_weight_norm_differentiable_backward"):
                    yield call(op, "cpu", grad_w=v, saved_v=v, saved_g=g, saved_norms=norms, dim=dim)


def distinct_values():
    # CPU unique_consecutive alone uses the flat kernel for an explicit zero.
    # Exercise the unrequested ATen outputs that Python hides.
    vector = T([4], value=[2, 2, 1, 2])
    for name in ("unique_dim", "unique_dim_consecutive", "unique_consecutive"):
        for dim in (0, -1):
            for inverse, counts in ((False, False), (True, False), (False, True), (True, True)):
                yield call(name, "cpu", self=vector, dim=dim, return_inverse=inverse,
                           return_counts=counts)
    for x in (T([]), T([0]), T([2, 3], value=[2, 2, 1, 2, 2, 1]), T([2, 0])):
        for inverse, counts in ((True, True), (False, False)):
            options = dict(self=x, return_inverse=inverse, return_counts=counts)
            yield call("_unique", "cpu", self=x, return_inverse=inverse)
            yield call("_unique2", "cpu", **options)
            yield call("unique_consecutive", "cpu", **options)
            if x["size"]:
                for name in ("unique_dim", "unique_dim_consecutive", "unique_consecutive"):
                    yield call(name, "cpu", dim=-1, **options)

    # Distinct slices on an interior axis, with the first slice sorted last.
    x = T([2, 3, 2], value=[4, 1, 4, 1, 2, 3, 0, 5, 0, 5, 6, 7])
    for name in ("unique_dim", "unique_dim_consecutive", "unique_consecutive"):
        yield call(name, "cpu", self=x, dim=1, return_inverse=True, return_counts=True)


def binary_search():
    for n in (0, 1, 5):
        boundaries = T([n], value=[1, 2, 2, 3, 5][:n])
        x = T([2, 3], value=[0, 1, 2, 3, 5, 6])
        for right in (False, True):
            yield call("bucketize.Tensor", "cpu", self=x, boundaries=boundaries, right=right)
            yield call("bucketize.Scalar", "cpu", self=2, boundaries=boundaries, right=right)
            yield call("bucketize.Tensor_out", "cpu", self=x, boundaries=boundaries, right=right, out=T([0], "int64"))
            yield call("searchsorted.Tensor", "cpu", sorted_sequence=boundaries, self=x, right=right)
            yield call("searchsorted.Scalar", "cpu", sorted_sequence=boundaries, self=2, right=right)
            yield call("searchsorted.Scalar_out", "cpu", sorted_sequence=boundaries, self=2, right=right, out=T([], "int64"))
            yield call("searchsorted.Tensor_out", "cpu", sorted_sequence=boundaries, self=x, right=right, out_int32=True, out=T([0], "int32"))
    seq = T([2, 3], value=[2, 1, 3, 4, 5, 1])
    sorter = T([2, 3], "int64", value=[1, 0, 2, 2, 0, 1])
    for side in ("left", "right", "invalid"):
        yield call("searchsorted.Tensor", "cpu", sorted_sequence=seq, self=T([2, 4]), side=side, sorter=sorter)


def fixed_nonzero():
    for shape in ([], [0, 2], [2, 3]):
        for n in (-1, 0, 1, 9):
            x = T(shape)
            yield call("nonzero_static", "cpu", self=x, size=n, fill_value=5)
            yield call("nonzero_static.out", "cpu", self=x, size=n, out=T([0], "int64"))

    # Compare resizing with reusing the requested shape and strides.
    x = T([2, 3], value=[0, 1, 0, 0, 1, 1])
    for out in (T([0], "int64"), T([4, 2], "int64"), dict(T([4, 2], "int64"), stride=[1, 4])):
        yield call("nonzero_static.out", "cpu", self=x, size=4, fill_value=-7, out=out)


def log_scan():
    for x in (T([]), T([0]), T([3, 4]), T([2, 3], "int64"), T([4], value=[-900, -800, 800, 900])):
        for name in ("logcumsumexp", "_logcumsumexp"):
            yield call(name, "cpu", self=x, dim=-1)
            yield call(name + ".out", "cpu", self=x, dim=0, out=T([0], x["dtype"]))


def weighted_statistics():
    for size in ([], [4], [2, 4], [2, 3, 4]):
        x = T(size)
        yield call("corrcoef", "cpu", self=x)
        yield call("cov", "cpu", self=x, correction=0)
        yield call("cov", "cpu", self=x, fweights=T([4], "int64", value=[1, 2, 0, 3]))
        yield call("cov", "cpu", self=x, aweights=T([4], value=[0.5, 1.5, 2.0, 3.0]))
    for values in ([], [3, 1, 0, 1], [2, -1]):
        x = T([len(values)], "int64", value=values)
        yield call("bincount", "cpu", self=x, minlength=2)
        yield call("bincount", "cpu", self=x, weights=T([len(values)]))


def quantiles():
    for name in ("quantile", "nanquantile"):
        for mode in ("linear", "lower", "higher", "nearest", "midpoint"):
            # Distinct values avoid unstable-sort tie ambiguity in quantile derivatives.
            x = T([2, 3, 4], value=[((i * 7 + 3) % 24) * 0.25 - 2.75 for i in range(24)])
            yield call(name, "cpu", self=x, q=T([2], value=[0.25, 0.8]), interpolation=mode, dim=1, keepdim=True)
            yield call(name + ".scalar", "cpu", self=x, q=0.5, interpolation=mode)
            yield call(name + ".scalar_out", "cpu", self=x, q=0.25, interpolation=mode, dim=0, out=T([0]))
        yield call(name, "cpu", self=T([]), q=T([], value=[0.5]), dim=0)
        yield call(name, "cpu", self=T([0]), q=T([1]))
        yield call(name + ".out", "cpu", self=T([3, 2]), q=T([0]), dim=1, out=T([0]))


def bin_counts():
    for dtype in ("uint8", "int8", "int16", "int32", "int64", "bool", "float32"):
        x = T([5], dtype, value=[1, 0, 1, 1, 0])
        yield call("bincount", "cpu", self=x, minlength=5)
    x = T([5], "int32", value=[3, 2, 3, 0, 3])
    for w in (T([5], "int32"), T([5], "float64"), T([5], "float16"), T([4])):
        # CPU promotes half and integer weights to double. MPS preserves half and int32.
        yield call("bincount", "cpu", self=x, weights=w) | {"device_reference": True}
    yield call("bincount", "cpu", self=x, minlength=-1)
    yield call("bincount", "cpu", self=T([2, 3], "int64"))


def renorm_cases():
    for size, p, dim, limit in (([3, 4], 2, 0, 0.5), ([2, 3, 4], 1.5, -2, 1.0),
                                ([0, 3], 1, 1, 0), ([2], 2, 0, 1), ([2, 2], 0, 0, 1),
                                ([2, 2], 1, 0, -1), ([2, 3], 2, 2, 1)):
        args = dict(self=T(size), p=p, dim=dim, maxnorm=limit)
        yield call("renorm", "cpu", **args)
        yield call("renorm_", "cpu", **args)
        yield call("renorm.out", "cpu", **args, out=T([0]))


def histograms():
    for x in (T([0]), T([2, 3], value=[-1, 0, 1, 2, 3, 4]), T([3], value=[1, 1, 1])):
        for lo, hi in ((0, 0), (0, 3), (2, 1)):
            yield call("histc", "cpu", self=x, bins=3, min=lo, max=hi)
            yield call("histc.out", "cpu", self=x, bins=3, min=lo, max=hi, out=T([0]))
        for mode, bins in (("bin_ct", 3), ("bins_tensor", T([4], value=[0, 1, 2, 4]))):
            for density in (False, True):
                args = dict(self=x, bins=bins, density=density, weight=T(x["size"]) if density else None)
                yield call("histogram." + mode, "cpu", **args)
                yield call("histogram." + mode + "_out", "cpu", **args, hist=T([0]), bin_edges=T([0]))
    x = T([4, 2], value=[0, 0, 1, 1, 2, 3, 0, 2])
    for density in (False, True):
        args = dict(self=x, weight=T([4], value=[1, 2, 3, 4]), density=density)
        for name in ("_histogramdd_bin_edges", "_histogramdd_from_bin_cts", "histogramdd"):
            yield call(name, "cpu", bins=[2, 3], range=[0.0, 2.0, 0.0, 3.0], **args)
        yield call("histogramdd.int_bins", "cpu", bins=3, **args)
        edges = [T([3], value=[0, 1, 2]), T([3], value=[0, 1, 3])]
        for name in ("histogramdd.TensorList_bins", "_histogramdd_from_bin_tensors"):
            yield call(name, "cpu", bins=edges, **args)


def segments():
    x = T([4, 2], value=[1, 0, 1, 3, 4, 2, 0, 1])
    for mode in ("sum", "mean", "max", "min", "prod"):
        for spec in (dict(lengths=T([3], "int64", value=[2, 0, 2])),
                     dict(offsets=T([4], "int32", value=[0, 2, 2, 4]), initial=0.5)):
            yield call("segment_reduce", "cpu", data=x, reduce=mode, **spec)
            arguments = dict(data=x, reduce=mode, grad=T([3, 2]), output=T([3, 2]), **spec)
            yield call("_segment_reduce_backward", "cpu", **arguments)
        yield call("segment_reduce", "cpu", data=T([2, 3, 2]), reduce=mode, axis=-2,
                   lengths=T([2, 2], "int64", value=[1, 2, 3, 0]))
    for lengths in ([1, -1, 4], [3], [0, 4]):
        yield call("segment_reduce", "cpu", data=x, reduce="sum", lengths=T([len(lengths)], "int64", value=lengths))
    yield call("segment_reduce", "cpu", data=T([0, 2]), reduce="mean", lengths=T([2], "int64", value=[0, 0]))
    yield call("segment_reduce", "cpu", data=x, reduce="sum", indices=T([4], "int64"))


def masked_probabilities():
    for dt in FLOATS:
        shape = [2, 2, 3, 3]
        x = T(shape, dt)
        mask = T(shape, "bool", value=[0, 1, 0] * 12)
        for dim in (0, -1):
            for name in ("special_softmax", "special_log_softmax"):
                yield call(name, "cpu", self=x, dim=dim, dtype=dtype("float64"))
            yield call("_masked_softmax", "cpu", self=x, mask=mask, dim=dim, mask_type=2)
            yield call("_masked_softmax_backward", "cpu", grad_output=T(shape, dt),
                       output=x, mask=mask, dim=dim)
        for kind, rows in [(0, 3), (1, 2)]:
            compact = T([rows, 3], "bool", value=[0, 1, 0] * rows)
            for dim in (1, 3):
                yield call("_masked_softmax", "cpu", self=x, mask=compact, dim=dim, mask_type=kind)
        yield call("_masked_softmax", "cpu", self=x, mask=T([2, 3], "bool"), mask_type=2)
        yield call("_masked_softmax", "cpu", self=x, mask=T(shape, dt), mask_type=2)
        yield call("_masked_softmax_backward", "cpu", grad_output=x, output=x, mask=T([3], "bool"))
