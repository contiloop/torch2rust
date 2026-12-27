# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites.gpu_ops import LAYOUTS, T, V, call, indices


def losses():
    for dtype in ("float16", "bfloat16"):
        args = dict(self=T([5, 7], dtype), target=V([0, 2, 5, 3, 1]), weight=None, reduction=1, ignore_index=-100)
        yield call("nll_loss_forward", **args)
        yield call("nll_loss_backward", grad_output=V(1.0, dtype), total_weight=V(5.0, dtype), **args)
    shapes = [[1, 3], [64, 10], [1025, 7], [3, 5, 40, 50]]
    shapes = list(itertools.product(shapes, LAYOUTS)) + [([33_000, 3], LAYOUTS[0]), ([2, 3, 130, 130], LAYOUTS[0])]
    for (size, layout), reduction in itertools.product(shapes, [0, 1, 2]):
        rows = size[:1] + size[2:]
        target = indices(rows, size[1])
        name = "nll_loss_forward" if len(size) == 2 else "nll_loss2d_forward"
        for weight in [None, T([size[1]]) | {"offset": 40}]:
            x = T(size, layout=layout)
            arguments = {"self": x, "target": target, "weight": weight, "reduction": reduction, "ignore_index": 1}
            yield call(name, **arguments)
            grad = T(rows) if reduction == 0 else V(2.0, "float32")
            total = V(1.5, "float32")
            backward = name.replace("forward", "backward")
            yield call(backward, grad_output=grad, **arguments, total_weight=total)


def batch_norms():
    for dtype in ("float16", "bfloat16"):
        x = T([2, 3, 4, 5], dtype)
        yield call("native_batch_norm", input=x, running_mean=None, running_var=None, weight=None, bias=None,
                   training=True, momentum=0.1, eps=1e-5)
    # The parts of a channel have 8192 elements.
    for size in [(2, 3), (64, 100), (7, 3, 5), (5, 33, 9, 11), (4, 5, 64, 65), (3, 2, 100, 90)]:
        x, one = T(size), T([size[1]])
        # The variance is a shifted part of the numbers, all of which are positive there.
        running = {"running_mean": one, "running_var": T([size[1]]) | {"offset": 600}}
        for training, affine in itertools.product([True, False], [True, False]):
            some = {"weight": one, "bias": one} if affine else {"weight": None, "bias": None}
            yield call("native_batch_norm", input=x, **running, **some, training=training, momentum=0.1, eps=1e-5)


def normalizations():
    for dtype in ("float16", "bfloat16"):
        x = T([2, 4, 5], dtype)
        yield call("native_layer_norm", input=x, normalized_shape=[5], weight=None, bias=None, eps=1e-5)
        yield call("native_group_norm", input=x, N=2, C=4, HxW=5, group=2, weight=None, bias=None, eps=1e-5)
        yield call("native_layer_norm_backward", grad_out=x, input=x, normalized_shape=[5], weight=None, bias=None,
                   mean=T([2, 4, 1], dtype), rstd=T([2, 4, 1], dtype), output_mask=[True, False, False])
    # Up to 511 elements, a plane has a row, and 8 planes from then on. Up to 256 elements, a group has 32 rows.
    sizes = [(3, 1), (7, 31), (90, 128), (5, 511), (4, 512), (2, 5000), (3000, 10), (31, 33), (32, 65), (33, 256), (33, 257)]
    for (rows, length), layout in itertools.product(sizes, LAYOUTS):
        x, weight, bias = T([rows, length], layout=layout), T([length]) | {"offset": 5}, T([length]) | {"offset": 9}
        for w, b in [(None, None), (weight, bias), (weight, None), (None, bias)]:
            options = {"normalized_shape": [length], "weight": w, "bias": b}
            yield call("native_layer_norm", input=x, **options, eps=1e-5)
            grads = {"grad_out": T([rows, length], layout=layout) | {"offset": 3}, "input": T([rows, length])}
            statistics = {"mean": T([rows, 1]), "rstd": T([rows, 1])}
            wanted = [True, w is not None, b is not None]
            yield call("native_layer_norm_backward", **grads, **options, **statistics, output_mask=wanted)
    for n, c, h, w in [(2, 8, 5, 7), (3, 6, 33, 10), (1, 2, 90, 111), (64, 12, 1, 1), (2, 70, 1, 3)]:
        for groups, mask in itertools.product([1, 2, c], [[True, True, True], [True, True, False], [False, False, True]]):
            x, weight, bias = T([n, c, h, w]), T([c]) | {"offset": 5}, T([c]) | {"offset": 9}
            sizes = {"N": n, "C": c, "HxW": h * w, "group": groups}
            arguments = {"input": x, "weight": weight if mask[1] else None, "bias": bias if mask[2] else None}
            yield call("native_group_norm", **arguments, **sizes, eps=1e-5) | {"in_float64": True}
            grads = {"grad_out": T([n, c, h, w]) | {"offset": 3}, "input": x, "weight": weight}
            statistics = {"mean": T([n, groups]), "rstd": T([n, groups])}
            yield call("native_group_norm_backward", **grads, **statistics, **sizes, output_mask=mask) | {"in_float64": True}


def embeddings():
    for (rows, width), size in itertools.product([(7, 3), (65, 128), (3000, 5)], [[5], [32, 64], [3, 1000]]):
        index = indices(size, rows)
        yield call("embedding", weight=T([rows, width]), indices=index)
        for padding, by_frequency in [(-1, False), (3, False), (-1, True), (3, True)]:
            options = {"num_weights": rows, "padding_idx": padding, "scale_grad_by_freq": by_frequency}
            yield call("embedding_dense_backward", grad_output=T([*size, width]), indices=index, **options)


def attentions():
    for dtype in ("float16", "bfloat16"):
        x = T([1, 2, 9, 8], dtype)
        yield call("scaled_dot_product_attention", query=x, key=x, value=x)
    # Tiles have 32 places. The sizes are on both sides of that, and of the widths that have other kernels.
    shapes = [(2, 3, 33, 40, 8), (2, 4, 64, 64, 32), (1, 2, 65, 63, 5), (1, 1, 130, 300, 64), (1, 2, 1, 100, 96), (2, 1, 31, 32, 128),
              (1, 2, 70, 90, 128), (1, 1, 40, 50, 168), (1, 1, 40, 50, 200), (1, 1, 35, 33, 169)]  # fmt: skip
    # Narrow tiles have 8 places, and those of a key with at least 256 places have 64.
    shapes += [(1, 2, 7, 40, 16), (1, 2, 8, 40, 16), (1, 2, 9, 31, 16), (1, 1, 12, 255, 8), (1, 1, 12, 256, 8), (1, 1, 9, 257, 12)]
    for batch, heads, length, places, width in shapes:
        folded = lambda n: T([batch, heads, n, width]) | {"stride": [heads * n * width, width, heads * width, 1]}
        q, k = T([batch, heads, length, width]), T([batch, heads, places, width])
        added = T([batch, 1, length, places])
        for query, key in [(q, k), (folded(length), folded(places))]:
            value = dict(key, offset=7)
            for options in [{}, {"is_causal": True}, {"attn_mask": T([length, places], "bool")}, {"attn_mask": added, "scale": 0.3}, {"attn_mask": T([length, 1], "bool")}]:
                yield call("scaled_dot_product_attention", query=query, key=key, value=value, **options)

    # Efficient attention checks the last stride after expanding the bias.
    # A singleton key needs no expansion. A singleton query axis may broadcast.
    q = T([1, 2, 3, 8])
    for places in (1, 5):
        k = T([1, 2, places, 8])
        for mask in (T([1, 1, 3, 1]), T([3, 1], "bool"), T([1, places])):
            yield call("scaled_dot_product_attention", query=q, key=k, value=k, attn_mask=mask)


def fused_recurrent_cells():
    from suites import gpu_cuda

    if not gpu_cuda.HAS_DOUBLE:
        return
    for has_bias in (True, False):
        for name, gates in (("gru", 3), ("lstm", 4)):
            g = T([2, gates * 3])
            b = T([gates * 3]) if has_bias else None
            h = T([2, 3])
            args = dict(input_gates=g, hidden_gates=g, input_bias=b, hidden_bias=b)
            if name == "gru":
                yield call("_thnn_fused_gru_cell", hx=h, **args)
                yield call("_thnn_fused_gru_cell_backward", grad_hy=h, workspace=T([2, 15]), has_bias=has_bias)
            else:
                yield call("_thnn_fused_lstm_cell", cx=h, **args)
                for grad_hy, grad_cy in ((h, h), (h, None), (None, h)):
                    yield call("_thnn_fused_lstm_cell_backward_impl", grad_hy=grad_hy, grad_cy=grad_cy,
                               cx=h, cy=h, workspace=g, has_bias=has_bias)
