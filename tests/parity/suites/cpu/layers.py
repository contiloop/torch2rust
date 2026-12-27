# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.cpu_ops import FLOATS, INF, NAN, call, exact, real, whole


def losses():
    for dtype in FLOATS:
        for rows, classes in [(1, 1), (5, 3), (64, 10), (20_011, 7)]:
            x, target = real(rows, classes, dtype=dtype), whole(rows, low=0, high=classes)
            weight = real(classes, dtype=dtype).abs() + 0.1
            for reduction, w in itertools.product([0, 1, 2], [None, weight]):
                more = {"weight": w, "reduction": reduction, "ignore_index": 1}
                yield call("nll_loss_forward", self=x, target=target, **more)
                yield call("cross_entropy_loss", self=x, target=target, weight=w, reduction=reduction, label_smoothing=0.1)
                grad = real(rows, dtype=dtype) if reduction == 0 else real(1, dtype=dtype)[0]
                total = torch.tensor(3.0, dtype=dtype)
                yield call("nll_loss_backward", grad_output=grad, self=x, target=target, total_weight=total, **more)
        x, target = real(3, 5, 40, 50, dtype=dtype), whole(3, 40, 50, low=0, high=5)
        for reduction in [0, 1, 2]:
            more = {"weight": None, "reduction": reduction, "ignore_index": 2}
            yield call("nll_loss2d_forward", self=x, target=target, **more)
            yield call("nll_loss2d_forward", self=x.permute(0, 1, 3, 2), target=target.permute(0, 2, 1), **more)
            grad = real(3, 40, 50, dtype=dtype) if reduction == 0 else real(1, dtype=dtype)[0]
            total = torch.tensor(9.0, dtype=dtype)
            yield call("nll_loss2d_backward", grad_output=grad, self=x, target=target, total_weight=total, **more)
        for reduction, ignored in itertools.product([0, 1, 2], [-100, 1]):
            more = {"weight": torch.tensor([0.5, 0.7, 2], dtype=dtype), "reduction": reduction, "ignore_index": ignored}
            yield call("nll_loss_forward", self=torch.tensor([-3, 1.3, 9], dtype=dtype), target=torch.tensor(1), **more)
        yield call("nll_loss_forward", self=real(4, 3), target=torch.tensor([0, 1, 3, 2]), weight=None, reduction=1, ignore_index=-100)
        yield call("binary_cross_entropy_with_logits", self=real(4099, dtype=dtype, scale=9.0), target=real(4099, dtype=dtype).sigmoid())


def batch_norms():
    for dtype, size in itertools.product(FLOATS, [(2, 1), (64, 100), (7, 3, 5), (20, 33, 9, 11), (2, 5, 70, 65)]):
        # A mean that is much larger than the deviations, as pixels and activations have it.
        x, channels = real(*size, dtype=dtype) + 3, size[1]
        weight, bias, mean = (real(channels, dtype=dtype) for _ in range(3))
        var = real(channels, dtype=dtype).abs() + 0.1
        grad = real(*size, dtype=dtype)
        for training, affine in itertools.product([True, False], [True, False]):
            some = {"weight": weight, "bias": bias} if affine else {"weight": None, "bias": None}
            options = {"input": x, "running_mean": mean, "running_var": var}
            yield call("native_batch_norm", exact(dtype), **options, **some, training=training, momentum=0.1, eps=1e-5)
            _, save_mean, save_invstd = torch.native_batch_norm(x, some["weight"], some["bias"], mean.clone(), var.clone(), training, 0.1, 1e-5)
            saved = {"save_mean": save_mean, "save_invstd": save_invstd}
            yield call("native_batch_norm_backward", exact(dtype), grad_out=grad, **options, **saved, weight=some["weight"], train=training, eps=1e-5, output_mask=[True] * 3)


def normalizations():
    # Lengths around the size of vectors and of the parts of a sum, and enough rows for several threads.
    shapes = [(3, 1), (5, 7), (2, 17), (90, 128), (3, 1025), (2, 5000), (1000, 9)]
    for dtype, (rows, length) in itertools.product(FLOATS, shapes):
        for shift in [0.0, 100.0]:
            # Far from zero, few digits are left for the distance from the mean.
            exactly = {"in_float64": True} if dtype == torch.float32 else {}
            checks = exactly if shift else {}
            x = real(rows, length, dtype=dtype) + shift
            weight, bias = real(length, dtype=dtype), real(length, dtype=dtype)
            for w, b in [(None, None), (weight, bias)] if shift else itertools.product([None, weight], [None, bias]):
                options = {"normalized_shape": [length], "weight": w, "bias": b}
                yield call("native_layer_norm", checks, input=x, **options, eps=1e-5)
                if shift:
                    continue
                _, mean, rstd = torch.native_layer_norm(x, [length], w, b, 1e-5)
                grad = {"grad_out": real(rows, length, dtype=dtype), "input": x, "mean": mean, "rstd": rstd}
                wanted = [True, w is not None, b is not None]
                # The original adds up the rows in the type of the elements.
                yield call("native_layer_norm_backward", exactly, **grad, **options, output_mask=wanted)
    for dtype, (n, c, h, w) in itertools.product(FLOATS, [(2, 8, 5, 7), (3, 6, 33, 10), (16, 32, 3, 3), (1, 2, 90, 111), (64, 12, 1, 1)]):
        for groups, order in itertools.product([1, 2, c], [torch.contiguous_format, torch.channels_last]):
            x = real(n, c, h, w, dtype=dtype).contiguous(memory_format=order)
            weight, bias = real(c, dtype=dtype), real(c, dtype=dtype)
            sizes = {"N": n, "C": c, "HxW": h * w, "group": groups}
            # See `aten_ops`: one element for each group is where the original loses digits.
            exactly = {"in_float64": True} if dtype == torch.float32 else {}
            checks = exactly if groups * h * w == c else {}
            for one, other in [(None, None), (weight, bias), (weight, None), (None, bias)]:
                yield call("native_group_norm", checks, input=x, weight=one, bias=other, **sizes, eps=1e-5)
            _, mean, rstd = torch.native_group_norm(x, weight, bias, n, c, h * w, groups, 1e-5)
            grad = real(n, c, h, w, dtype=dtype).contiguous(memory_format=order)
            grads = {"grad_out": grad, "input": x, "mean": mean, "rstd": rstd, "weight": weight}
            # The original adds the elements of a channel one after the other.
            yield call("native_group_norm_backward", exactly, **grads, **sizes, output_mask=[True, True, True])


def embeddings():
    for dtype, (rows, width) in itertools.product(FLOATS, [(7, 3), (65, 128), (3000, 5), (20, 1000)]):
        weight = real(rows, width, dtype=dtype)
        for size, kind in [((5,), torch.int64), ((4, 60), torch.int64), ((3, 100), torch.int32)]:
            indices = whole(*size, dtype=torch.int64, low=0, high=rows).to(kind)
            yield call("embedding", weight=weight, indices=indices)
            grad = real(*size, width, dtype=dtype)
            for padding, by_frequency in [(-1, False), (3, False), (-1, True), (3, True)]:
                options = {"num_weights": rows, "padding_idx": padding, "scale_grad_by_freq": by_frequency}
                yield call("embedding_dense_backward", grad_output=grad, indices=indices, **options)


def attentions():
    # The kernel divides the query into blocks of 64 and the key into blocks of 512.
    shapes = [(2, 3, 5, 7, 8), (3, 4, 64, 64, 32), (1, 2, 65, 63, 5), (1, 1, 130, 1030, 4), (1, 4, 1, 600, 16)]
    for dtype, (batch, heads, length, places, width) in itertools.product(FLOATS, shapes):
        q = real(batch, heads, length, width, dtype=dtype)
        k, v = (real(batch, heads, places, width, dtype=dtype) for _ in range(2))
        # As a module makes them: the heads are neighbours in memory.
        folded = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v)]
        mask = whole(length, places, dtype=torch.bool)
        mask[length // 2] = False
        added = real(batch, 1, length, places, dtype=dtype)
        for (query, key, value), options in itertools.product(
            [(q, k, v), folded], [{}, {"is_causal": True}, {"attn_mask": mask}, {"attn_mask": added, "scale": 0.3}, {"attn_mask": mask[:, :1]}]
        ):
            yield call("scaled_dot_product_attention", query=query, key=key, value=value, **options)
            if "attn_mask" in options and mask.dtype == torch.bool:
                chosen = options["attn_mask"]
                chosen = torch.zeros(chosen.shape, dtype=dtype).masked_fill(~chosen, -INF) if chosen.dtype == torch.bool else chosen
                options = options | {"attn_mask": chosen}
            out, sums = torch._scaled_dot_product_flash_attention_for_cpu(query, key, value, **options)
            grad = real(*q.shape, dtype=dtype)
            arguments = {"grad_out": grad, "query": query, "key": key, "value": value, "out": out, "logsumexp": sums}
            options = {"is_causal": False} | options
            yield call("_scaled_dot_product_flash_attention_for_cpu_backward", **arguments, dropout_p=0.0, **options)
        if heads == 4:
            shared = {"key": k[:, :2], "value": v[:, :2], "enable_gqa": True}
            yield call("scaled_dot_product_attention", query=q, **shared)
    # Scores that only an exact maximum keeps finite, and numbers that are none. ``float32`` holds these scores
    # exactly. If they were rounded, the exponentials would enlarge the error beyond the tolerance, in PyTorch
    # as well.
    q, k = (whole(1, 1, count, 20, dtype=torch.float32, low=-9, high=10) for count in (70, 600))
    v = real(1, 1, 600, 20)
    yield call("scaled_dot_product_attention", {"in_float64": True}, query=q, key=k, value=v, scale=0.25)
    k[0, 0, 550, 3] = NAN
    yield call("scaled_dot_product_attention", query=q, key=k, value=v, scale=0.25)


def reduced_layers():
    for dtype in (torch.float16, torch.bfloat16):
        for m, n in [(3, 5), (17, 65)]:
            x = real(m, n, dtype=dtype)
            y = real(m, n, dtype=dtype)
            w = real(n, dtype=dtype)
            yield call("mm", self=x, mat2=y.t())
            yield call("addmm", self=w, mat1=x.t(), mat2=y)
            yield call("mv", self=x, vec=w)
            yield call("dot", self=x[0], tensor=w)
            yield call("bmm", self=x[None], mat2=y.t()[None])
            for dim in [0, 1]:
                yield call("_softmax", self=x, dim=dim, half_to_float=False)
                yield call("_log_softmax", self=x, dim=dim, half_to_float=False)
                for name, out in [("_softmax_backward_data", x.softmax(dim)), ("_log_softmax_backward_data", x.log_softmax(dim))]:
                    yield call(name, grad_output=y, output=out, dim=dim, input_dtype=dtype)
            opts = dict(input=x, normalized_shape=[n], weight=w, bias=w)
            yield call("native_layer_norm", **opts, eps=1e-5)
            _, mean, rstd = torch.native_layer_norm(x, [n], w, w, 1e-5)
            yield call("native_layer_norm_backward", **opts, grad_out=y, mean=mean, rstd=rstd, output_mask=[True] * 3)
            yield call("native_batch_norm", input=x, weight=w, bias=w, running_mean=None, running_var=None, training=True, momentum=0.1, eps=1e-5)
            yield call("native_group_norm", input=x, weight=w, bias=w, N=m, C=n, HxW=1, group=1, eps=1e-5)
            indices = torch.arange(m) % 2
            yield call("embedding", weight=x, indices=indices)
            yield call("embedding_dense_backward", grad_output=y, indices=indices, num_weights=m, padding_idx=-1, scale_grad_by_freq=False)
            yield call("nll_loss_forward", self=x, target=indices, weight=w, reduction=1, ignore_index=-100)
            yield call("cross_entropy_loss", self=x, target=indices, weight=None, reduction=1)
            q, k, v = (a[None, None] for a in (x, y, x))
            yield call("scaled_dot_product_attention", query=q, key=k, value=v)
            yield call("_scaled_dot_product_flash_attention_for_cpu", query=q, key=k, value=v)
            out, sums = torch._scaled_dot_product_flash_attention_for_cpu(q, k, v)
            yield call("_scaled_dot_product_flash_attention_for_cpu_backward", grad_out=k, query=q, key=k, value=v, out=out, logsumexp=sums, dropout_p=0.0, is_causal=False)
            image = x.view(1, 1, m, n)
            weight = real(3, 1, 3, 3, dtype=dtype)
            yield call("conv2d", input=image, weight=weight, bias=None, padding=[1, 1])
            yield call("avg_pool2d", self=image, kernel_size=[2, 2])
            yield call("max_pool2d_with_indices", self=image, kernel_size=[2, 2])

        # Index 2 loses its small term. Ignoring index 16 lets the large terms
        # cancel before index 18. The carry at 32 protects that small term.
        x = torch.zeros(35, 2, dtype=dtype)
        x[1, 1], x[17, 1] = 8192, -8192
        x[2, 0], x[18, 0] = 1, 1
        x[33, 1], x[34, 1] = 8192, -8192
        target = torch.arange(35) % 2
        target[16], target[34] = -100, 1
        weight = torch.tensor([0.3, 1.7], dtype=dtype)
        yield call("nll_loss_forward", self=x, target=target, weight=weight, reduction=2, ignore_index=-100)
        image = x.view(5, 1, 7, 2).movedim(-1, 1)
        for w in (weight, None):
            yield call("nll_loss2d_forward", self=image, target=target.view(5, 1, 7), weight=w, reduction=1, ignore_index=-100)
