# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.aten_ops import FLOATS, R, T, V, a_mask, an_image_layout, any_layout, call, json_number, out_for, pairs, with_own_choices, with_own_numbers


def losses():
    from suites.aten.ctc import alignments
    yield from alignments()
    from suites.aten.losses import composites, margins, point_losses
    yield from composites()
    yield from point_losses()
    yield from margins()
    for _ in range(60):
        n, c = R.choice([1, 3]), R.choice([2, 4])
        reduction = R.choice([0, 1, 2])
        lead = R.choice([[], [n], [n], [n], [n, 2], [n, 2, 3], [n, 2, 2, 2]])
        size = [lead[0], c, *lead[1:]] if lead else [c]
        target = T(lead if R.random() < 0.9 else [2], "int64", value=None)
        labels = [R.randrange(c) for _ in range(torch.Size(target["size"]).numel())]
        if labels and R.random() < 0.4:
            labels[0] = -100
        target["value"] = labels
        weight = R.choice([None, None, T([c], "float64", value=[0.5 + i for i in range(c)]), T([c + 1], "float64")])
        logits = T(size, "float64", R.choice(["contiguous", "contiguous", "permuted"]))
        shared = dict(target=target, weight=weight, reduction=reduction)
        for smoothing in [0.0, 0.1]:
            yield call("cross_entropy_loss", "cpu", self=logits, label_smoothing=smoothing, **shared)
        yield call("cross_entropy_loss", "cpu", self=logits, ignore_index=1, **shared)
        soft = dict(shared, target=T(size, "float64", value=[0.1 * (i % 7) for i in range(torch.Size(size).numel())]))
        yield call("cross_entropy_loss", "cpu", self=logits, label_smoothing=R.choice([0.0, 0.1]), **soft)
        yield call("nll_loss_nd", "cpu", self=logits, **shared)
        if len(size) <= 2:
            yield call("nll_loss_forward", self=logits, ignore_index=-100, **shared)
            grad = T([] if reduction or len(size) == 1 else [size[0]], "float64")
            yield call("nll_loss_backward", grad_output=grad, self=logits, ignore_index=-100, total_weight=T([], "float64"), **shared)
            yield call("nll_loss", "cpu", self=logits, **shared)
        if len(size) == 4:
            yield call("nll_loss2d", "cpu", self=logits, **shared)
    for a, b in pairs(40, FLOATS):
        reduction = R.choice([0, 1, 2])
        for device in ["meta", "cpu"]:
            yield call("mse_loss", device, self=a, target=b, reduction=reduction)
            yield call("l1_loss", device, self=a, target=b, reduction=reduction)
        third = R.choice([None, T(b["size"], "float64")])
        options = dict(weight=third, pos_weight=R.choice([None, third]), reduction=reduction)
        yield call("binary_cross_entropy_with_logits", "cpu", self=a, target=b, **options)
        yield call("mse_loss_backward", "cpu", grad_output=T([], a["dtype"]), self=a, target=b, reduction=reduction)


@with_own_choices
def batch_norms():
    for _ in range(200):
        n, c = R.choice([1, 2, 3, 5]), R.choice([1, 2, 3, 6])
        size = [n, c, *R.choice([[], [4], [3, 4], [3, 4], [2, 3, 2]])]
        kind = R.choice(FLOATS)
        if R.random() < 0.08:
            size[R.randrange(len(size))] = 0
            c = size[1]
        layout = an_image_layout() if len(size) == 4 else any_layout()
        x = T(size, kind, layout)

        def each(first, layouts=("contiguous", "contiguous", "stepped"), count=c):
            count += R.random() < 0.02
            return T([count], kind, R.choice(layouts)) if first is None else T([count], kind, value=[first + 0.25 * i for i in range(count)])

        weight, bias = R.choice([None, each(None), each(None)]), R.choice([None, each(None), each(None)])
        training = R.random() < 0.6
        has_running = R.random() < (0.7 if training else 0.95)
        mean, var = (each(-0.5), each(0.5)) if has_running else (None, None)
        settings = dict(training=training, momentum=R.choice([0.1, 0.0, 1.0, 0.7]), eps=R.choice([1e-5, 1e-3, 0.5]))
        inputs = dict(input=x, weight=weight, bias=bias, running_mean=mean, running_var=var)

        def changing(name, **arguments):
            result = call(name, "cpu", **arguments)
            return result | ({"changes": ["running_mean", "running_var"]} if has_running else {})

        yield changing("batch_norm", **inputs, **settings, cudnn_enabled=True)
        index = changing("_batch_norm_impl_index", **inputs, **settings, cudnn_enabled=True)
        # Without elements, nobody writes to the statistics.
        yield index | ({"without_values": True} if 0 in size else {})
        # The original does not check the sizes in these.
        if any(t and t["size"] != [c] for t in (weight, bias, mean, var)) or (c == 0 or (not training and not has_running)):
            continue
        yield changing("native_batch_norm", **inputs, **settings)
        outs = {name: out_for([c], [kind]) if training else T([0], kind) for name in ["save_mean", "save_invstd"]}
        yield changing("native_batch_norm.out", **inputs, **settings, out=out_for(size, [kind]), **outs)
        if 0 in size:
            continue
        saved = dict(save_mean=each(-0.25), save_invstd=each(0.75)) if training else dict(save_mean=T([0], kind), save_invstd=T([0], kind))
        if any(t["size"] not in ([c], [0]) for t in saved.values()):
            continue
        del inputs["bias"]
        mask = [R.random() < 0.8 for _ in range(3)]
        grad = T(size, kind, R.choice([layout, "contiguous"]))
        yield call("native_batch_norm_backward", "cpu", grad_out=grad, **inputs, **saved, train=training, eps=settings["eps"], output_mask=mask)

    yield from norm_variants()


@with_own_numbers(15)
def normalizations():
    shapes = [[2, 3, 4], [2, 3], [4], [2, 1, 4], [5, 1], [1, 7], [2, 0, 3], [0, 3], [3, 0], [2, 3, 2, 3]]
    for _ in range(110):
        size, kind = R.choice(shapes), R.choice(FLOATS * 4 + ["int64"])
        over = size[R.randrange(len(size)) :]
        x = T(size, kind, any_layout())
        other = kind if R.random() < 0.95 else R.choice(FLOATS)
        weight = T(over, other, any_layout()) if R.random() < 0.7 else None
        bias = T(over if R.random() < 0.95 else [2], kind, any_layout()) if R.random() < 0.7 else None
        options = {"normalized_shape": over, "weight": weight, "bias": bias, "eps": R.choice([1e-5, 1e-5, 0.1])}
        yield call("layer_norm", "cpu", input=x, **options)
        yield call("native_layer_norm", "cpu", input=x, **options)
        ones = size[: len(size) - len(over)] + [1] * len(over)
        # The first operator returns them contiguous, and the original does not look.
        statistics = {"mean": T(ones, kind), "rstd": T(ones, kind)}
        grad = {"grad_out": T(size, kind, any_layout()), "input": x, "normalized_shape": over}
        wanted = [R.random() < 0.8, weight is not None and R.random() < 0.8, bias is not None and R.random() < 0.8]
        yield call("native_layer_norm_backward", "cpu", **grad, **statistics, weight=weight, bias=bias, output_mask=wanted)
    x = T([2, 3])
    for wrong in [[], [2], [3, 2], [1, 2, 3], [2, 3, 1]]:
        yield call("layer_norm", "cpu", input=x, normalized_shape=wrong)
    yield call("layer_norm", "cpu", input=T([]), normalized_shape=[1])
    yield call("layer_norm", "cpu", input=T([2, 3], "float16"), normalized_shape=[3], weight=T([3], "float64"))

    shapes = [[2, 4, 3], [2, 4], [1, 4, 2, 3], [2, 4, 3, 2], [2, 6, 2, 2], [3, 4, 1], [0, 4, 2], [2, 4, 0], [2, 0, 3], [1, 6, 1, 1]]
    for _ in range(110):
        size, kind = R.choice(shapes), R.choice(FLOATS * 4 + ["int64"])
        n, c, rest = size[0], size[1], torch.Size(size[2:]).numel()
        groups = R.choice([g for g in [1, 2, 3, 4, 6] if c % g == 0] * 4 + [0, 5, -1])
        x = T(size, kind, any_layout())
        other = kind if R.random() < 0.95 else R.choice(FLOATS)
        weight = T([c if R.random() < 0.95 else c + 1], other, any_layout()) if R.random() < 0.7 else None
        bias = T([c], kind, any_layout()) if R.random() < 0.7 else None
        options = {"weight": weight, "bias": bias, "eps": R.choice([1e-5, 1e-5, 0.1])}
        # The original computes `scale * x + (bias - scale * mean)`. If all elements of a group are the same, the
        # scale is large, and digits get lost: a weight of 1 and a bias of 0.75 give 0.74999.
        exactly = {"in_float64": True}
        yield call("group_norm", "cpu", input=x, num_groups=groups, **options) | exactly
        if groups < 1 or c % groups:
            continue
        x = T(size, kind, R.choice(["contiguous", "contiguous", "channels_last"]))
        numbers = {"N": n, "C": c, "HxW": rest, "group": groups}
        # Its caller has made the parameters contiguous, and the original does not look.
        plain = {"weight": weight and T(weight["size"], other), "bias": bias and T([c], kind), "eps": options["eps"]}
        yield call("native_group_norm", "cpu", input=x, **plain, **numbers) | exactly
        statistics = {"mean": T([n, groups], kind), "rstd": T([n, groups], kind)}
        weight = T([c], kind)  # Without it, the original has no model for the other gradients.
        grad = {"grad_out": dict(x), "input": x, **statistics, "weight": weight}
        # With channels last, the original writes the gradient of the input in any case, and crashes without one.
        wanted = [len(size) == 4 or R.random() < 0.7, *a_mask(2)]
        yield call("native_group_norm_backward", "cpu", **grad, **numbers, output_mask=wanted)
    yield call("group_norm", "cpu", input=T([4]), num_groups=1)
    yield call("native_group_norm", "cpu", input=T([2, 4, 3]), weight=None, bias=None, N=2, C=4, HxW=2, group=2, eps=1e-5)


@with_own_numbers(16)
def embeddings():
    from suites.aten.embedding_bag import bags
    yield from bags()
    for p in (1.0, 2.0):
        yield call("embedding_renorm_", "cpu", self=T([4, 3], "float64"), indices=V([1, 3, 1]), max_norm=0.75, norm_type=p)
    for _ in range(120):
        rows, width, kind = R.choice([1, 4, 7]), R.choice([1, 3, 5, 0]), R.choice(FLOATS * 3 + ["int64", "bool"])
        size = R.choice([[], [1], [3], [6], [2, 3], [2, 2, 2], [0], [2, 0]])
        count = torch.Size(size).numel()
        index_type = R.choice(["int64"] * 6 + ["int32"] * 2 + ["float32", "uint8"])
        low, high = R.choice([(0, rows)] * 12 + [(-1, 1), (rows, rows + 1)])
        numbers = [R.randrange(low, high) for _ in range(count)]
        numbers = numbers if index_type != "uint8" else [abs(number) for number in numbers]
        indices = T(size, index_type, value=numbers)
        by_frequency, padding = R.random() < 0.3, R.choice([-1, -1, 0, rows - 1, rows])
        shared = {"indices": indices, "padding_idx": padding, "scale_grad_by_freq": by_frequency}
        yield call("embedding", "cpu", weight=T([rows, width], kind, any_layout()), **shared)
        # With numbers outside the table and `scale_grad_by_freq`, the original writes outside its memory.
        if by_frequency and (low, high) != (0, rows):
            continue
        grad = T([*size, width], R.choice(FLOATS), any_layout())
        yield call("embedding_dense_backward", "cpu", grad_output=grad, num_weights=rows, **shared)
        yield call("embedding_backward", "cpu", grad=grad, num_weights=rows, **shared, sparse=False)
    for wrong in [[4], [2, 3, 4], []]:
        yield call("embedding", "cpu", weight=T(wrong), indices=V([0, 1]))
    yield call("embedding_dense_backward", "cpu", grad_output=T([2, 3]), indices=V([0, 1, 1]), num_weights=4, padding_idx=-1, scale_grad_by_freq=False)


def an_attention():
    """The arguments of ``scaled_dot_product_attention``, most of which fit."""
    batch, heads, length, places, width = R.choice([1, 2]), R.choice([1, 2, 4]), R.choice([1, 3, 5]), R.choice([1, 4, 5]), R.choice([1, 2, 5])
    lead = R.choice([[batch, heads]] * 5 + [[heads], [], [1, batch, heads]])
    kind = R.choice(["float32", "float64"])
    layout = lambda: R.choice(["contiguous", "contiguous", "permuted", "stepped", "expanded"])
    options = {}
    key_lead = list(lead)
    if len(lead) == 2 and R.random() < 0.15:
        options["enable_gqa"] = True
        key_lead[1] = R.choice([1, 2, 4])
    values = width if R.random() < 0.9 else width + 1
    arguments = {
        "query": T([*lead, length, width], kind, layout()),
        "key": T([*key_lead, places, width], kind, layout()),
        "value": T([*key_lead, places, values], kind, layout()),
    }
    draw = R.random()
    if draw < 0.2:
        options["is_causal"] = True
    elif draw < 0.75:
        shape = R.choice([[length, places], [length, places], [1, places], [length, 1], [*lead, length, places], [*lead[:1], *[1] * len(lead[1:]), length, places]])
        mask = T(shape, R.choice(["bool", "bool", kind, "float32"]), layout())
        if mask["dtype"] == "bool" and R.random() < 0.5:
            # Some places of the query see nothing.
            seen = [R.random() < 0.6 and row % 3 != 1 for row in range(torch.Size(shape[:-1]).numel()) for _ in range(shape[-1])]
            mask = T(shape, "bool", value=seen)
        options["attn_mask"] = mask
    if R.random() < 0.3:
        options["scale"] = R.choice([0.5, 1.0, -0.7, 0.0])
    return arguments, options


@with_own_numbers(17)
def attentions():
    for shape in ([1, 2, 3, 4], [2, 3, 4], [1, 2, 0, 4]):
        x = T(shape, "float32", value=[0.] * torch.Size(shape).numel())
        yield call("_fused_sdp_choice", "cpu", query=x, key=x, value=x)
        yield call("_fused_sdp_choice", "cpu", query=x, key=x, value=x, dropout_p=0.2)
    for _ in range(260):
        arguments, options = an_attention()
        yield call("scaled_dot_product_attention", "cpu", **arguments, **options, dropout_p=R.choice([0.0] * 5 + [0.3]))
        if R.random() < 0.3 or ("is_causal" in options and options.get("scale", 1.0) <= 0):
            yield call("_scaled_dot_product_attention_math", "cpu", **arguments, **options)
        if R.random() < 0.5 and arguments["query"]["size"][-1] == arguments["value"]["size"][-1] and "enable_gqa" not in options:
            mask = options.get("attn_mask", {"dtype": "float32"})
            size = arguments["query"]["size"]
            strides = [arguments[name]["stride"][-1:] for name in arguments]
            fits = len(size) == 4 and len(mask.get("size", size)) in (2, 4) and strides == [[1]] * 3
            if not fits or mask["dtype"] == "bool" or mask.get("stride", [1])[-1:] == [2]:
                continue
            yield call("_scaled_dot_product_flash_attention_for_cpu", "cpu", **arguments, **options)
            grads = {"grad_out": T(size, arguments["query"]["dtype"], any_layout()), "out": T(size, arguments["query"]["dtype"])}
            sums = T(size[:3], arguments["query"]["dtype"], value=[9.0 + i % 3 for i in range(torch.Size(size[:3]).numel())])
            options.setdefault("is_causal", False)
            yield call("_scaled_dot_product_flash_attention_for_cpu_backward", "cpu", **grads, **arguments, logsumexp=sums, dropout_p=0.0, **options)
    # What does not fit.
    q, k = T([2, 2, 3, 4]), T([2, 2, 5, 4])
    three = [T(x["size"][1:]) for x in (q, k)]
    seen = T([3, 5], "bool")
    good = {"query": q, "key": k, "value": k}
    for wrong in [
        good | {"attn_mask": T([2, 5], "bool")},
        good | {"attn_mask": T([5], "bool")},
        good | {"attn_mask": T([3, 5], "int64")},
        good | {"attn_mask": T([3, 5], "float64")},
        good | {"attn_mask": seen, "is_causal": True},
        good | {"attn_mask": T([2, 3, 5], "bool")},
        good | {"attn_mask": T([3, 2, 3, 5], "bool")},
        good | {"key": T([2, 2, 5, 3])},
        good | {"key": T([2, 2, 5, 4], "float64")},
        good | {"key": T([2, 1, 5, 4]), "value": T([2, 1, 5, 4])},
        good | {"key": T([2, 1, 5, 4]), "value": T([2, 2, 5, 4]), "enable_gqa": True},
        good | {"key": T([2, 3, 5, 4]), "value": T([2, 3, 5, 4]), "enable_gqa": True},
        good | {"key": T([1, 2, 5, 4]), "value": T([1, 2, 5, 4])},
        good | {"key": T([3, 2, 5, 4]), "value": T([3, 2, 5, 4])},
        good | {"dropout_p": 1.5},
        good | {"dropout_p": -0.5},
        good | {"dropout_p": 1.0},
        {"query": three[0], "key": three[1], "value": three[1], "attn_mask": seen, "is_causal": True},
        {"query": three[0], "key": three[1], "value": T([2, 4, 4])},
        {"query": T([4]), "key": T([4]), "value": T([4])},
        {"query": T([3, 4]), "key": T([5, 4]), "value": T([5, 4]), "enable_gqa": True},
        {"query": T([2, 2, 0, 4]), "key": k, "value": k},
        {"query": q, "key": T([2, 2, 0, 4]), "value": T([2, 2, 0, 6])},
        {name: T([2, 2, 3, 4], "int64") for name in ["query", "key", "value"]},
    ]:
        yield call("scaled_dot_product_attention", "cpu", **wrong)
    for size, dim in itertools.product([[4], [2, 3], [2, 3, 4], [2, 0]], [0, -1]):
        value = [R.choice(["-inf", "-inf", 0.5, 2.0]) for _ in range(torch.Size(size).numel())]
        value = [float(number) for number in value]
        yield call("_safe_softmax", "cpu", self=T(size, R.choice(FLOATS), value=[json_number(v) for v in value]), dim=dim)




def one_hot():
    classes = R.choice([-1, 5, 2])
    yield call("one_hot", "cpu", self=V(R.choice([[0, 1, 4], [[0], [3]], 2])), num_classes=classes)


def nll_loss2d():
    n, c, h, w = R.choice([1, 2]), 3, 2, R.choice([1, 2])
    image, places = T([n, c, h, w], "float64", any_layout()), [n, h, w + R.choice([0, 0, 0, 1])]
    target = T(places, "int64", value=[R.randrange(c) for _ in range(torch.Size(places).numel())])
    reduction = R.choice([0, 1, 2])
    options = dict(target=target, weight=R.choice([None, T([c], "float64")]), reduction=reduction, ignore_index=-100)
    yield call("nll_loss2d_forward", "cpu", self=image, **options)
    grad = T(R.choice([places if reduction == 0 else [], [1, 2]]), "float64")
    yield call("nll_loss2d_backward", grad_output=grad, self=image, total_weight=T([], "float64"), **options)


ON_CPU = """mse_loss nll_loss2d_backward nll_loss_backward""".split()


@with_own_choices
def recurrent():
    """Exercise both ATen sequence overloads and all four cells."""
    for name, gates in [("rnn_relu", 1), ("rnn_tanh", 1), ("gru", 3), ("lstm", 4)]:
        def tensor(*dims):
            return T(dims, "float64")

        hidden = tensor(2, 3)
        hx = [hidden, tensor(2, 3)] if gates == 4 else hidden
        weights = [tensor(3 * gates, 4), tensor(3 * gates, 3)]
        biases = [tensor(3 * gates), tensor(3 * gates)]
        for bias in [False, True]:
            cell = dict(hx=hx, w_ih=weights[0], w_hh=weights[1],
                        b_ih=biases[0] if bias else None, b_hh=biases[1] if bias else None)
            yield call(name + "_cell", "cpu", input=tensor(2, 4), **cell)
            yield call(name + "_cell", "cpu", input=tensor(2, 5), **cell)
            h = tensor(1, 2, 3)
            seq = dict(hx=[h, tensor(1, 2, 3)] if gates == 4 else h,
                       params=weights + (biases if bias else []), has_biases=bias,
                       num_layers=1, dropout=0.0, train=True, bidirectional=False)
            yield call(name + ".input", "cpu", input=tensor(2, 3, 4), batch_first=True, **seq)
            yield call(name + ".data", "cpu", data=tensor(4, 4), batch_sizes=dict(V([2, 1, 1]), host=True), **seq)


@with_own_numbers(471)
def native_attention():
    for dtype in FLOATS:
        for heads in (1, 2):
            yield call("_transform_bias_rescale_qkv", "cpu", qkv=T([2, 3, 12], dtype),
                       qkv_bias=T([12], dtype), num_heads=heads)
        args = dict(query=T([2, 3, 4], dtype), key=T([2, 3, 4], dtype), value=T([2, 3, 4], dtype),
                    embed_dim=4, num_head=2, qkv_weight=T([12, 4], dtype), qkv_bias=T([12], dtype),
                    proj_weight=T([4, 4], dtype), proj_bias=T([4], dtype))
        for opts in ({}, {"need_weights": False}, {"average_attn_weights": False},
                     {"mask": T([3, 3], "bool", value=[0, 1, 1, 0, 0, 1, 0, 0, 0]), "mask_type": 0},
                     {"mask": T([2, 3], "bool", value=[0, 0, 1, 0, 1, 1]), "mask_type": 1}):
            yield call("_native_multi_head_attention", "cpu", **args, **opts)
        for wrong in (dict(num_head=3), dict(embed_dim=3), dict(key=T([2, 4, 4], dtype)),
                      dict(qkv_weight=T([11, 4], dtype))):
            yield call("_native_multi_head_attention", "cpu", **(args | wrong))


@with_own_numbers(472)
def native_encoder():
    for dtype in FLOATS:
        def data(*shape):
            return T(shape, dtype, value=[(i % 13 - 6) / 16 for i in range(torch.Size(shape).numel())])

        args = dict(src=data(2, 3, 4), embed_dim=4, num_heads=2, qkv_weight=data(12, 4),
                    qkv_bias=data(12), proj_weight=data(4, 4), proj_bias=data(4), eps=1e-5,
                    norm_weight_1=data(4), norm_bias_1=data(4), norm_weight_2=data(4), norm_bias_2=data(4),
                    ffn_weight_1=data(8, 4), ffn_bias_1=data(8), ffn_weight_2=data(4, 8), ffn_bias_2=data(4))
        for pre, gelu in itertools.product([True, False], repeat=2):
            yield call("_transformer_encoder_layer_fwd", "cpu", **args, norm_first=pre, use_gelu=gelu,
                       mask=T([2, 3], "bool", value=[0, 0, 1, 0, 1, 1]), mask_type=1)
        for variant in [dict(src=data(2, 0, 4)), dict(num_heads=3), dict(qkv_weight=data(10, 4))]:
            yield call("_transformer_encoder_layer_fwd", "cpu", **(args | variant), norm_first=False, use_gelu=True)


def norm_variants():
    for dtype in ("float32", "float64"):
        x = T([2, 3, 4], dtype)
        w = T([3], dtype)
        v = T([3], dtype, value=[1., 2., 3.])
        rms = dict(input=x, normalized_shape=[4], weight=T([4], dtype), eps=1e-5)
        yield call("rms_norm", "cpu", **rms)
        yield call("_fused_rms_norm", "cpu", **rms)
        opts = dict(input=x, weight=w, bias=T([3], dtype), momentum=0.125, eps=1e-5)
        stats = dict(running_mean=T([3], dtype), running_var=v)
        changes = {"changes": ["running_mean", "running_var"]}
        yield call("batch_norm_update_stats", "cpu", input=x, **stats, momentum=0.125) | changes
        outs = dict(out=T([2, 3, 4], dtype), save_mean=T([3], dtype), save_invstd=T([3], dtype))
        yield call("_native_batch_norm_legit.out", "cpu", **opts, **stats, training=True, **outs) | changes
        yield call("_native_batch_norm_legit.no_stats_out", "cpu", **opts, training=True, **outs)
        yield call("_batch_norm_with_update.out", "cpu", **opts, **stats, **outs,
                   reserve=T([0], "uint8")) | changes
        yield call("_native_batch_norm_legit.no_stats", "cpu", **opts, training=True)
        yield call("_native_batch_norm_legit_no_training", "cpu", **opts, **stats)
        yield call("_batch_norm_no_update", "cpu", **opts, **stats)
        yield call("_batch_norm_with_update", "cpu", **opts, **stats) | changes
        for training in (False, True):
            yield call("_native_batch_norm_legit", "cpu", **opts, **stats, training=training) | changes
            yield call("instance_norm", "cpu", **opts, **stats, use_input_stats=training, cudnn_enabled=False) | changes
            args = dict(input=x, weight=w, **stats, save_mean=w, eps=1e-5, output_mask=[True] * 3)
            yield call("batch_norm_backward", "cpu", **args, grad_out=x, update=training,
                       save_var=v, reserve=T([0], "uint8"))
            yield call("_batch_norm_impl_index_backward", "cpu", **args, impl_index=0, grad_output=x,
                       train=training, save_var_transform=v, reservedSpace=T([0], "uint8"))


@with_own_choices
def packed_sequences():
    sizes = dict(V([3, 2, 2, 1]), host=True)
    for first in [False, True]:
        for extra in [[], [2, 3]]:
            shape = ([3, 5] if first else [5, 3]) + extra
            data = T([8] + extra, "float64")
            yield call("_pack_padded_sequence", "cpu", input=T(shape, "float64", "permuted"),
                       lengths=dict(V([4, 3, 1]), host=True), batch_first=first)
            yield call("_pack_padded_sequence_backward", "cpu", grad=data, input_size=shape,
                       batch_sizes=sizes, batch_first=first)
            for total in (0, 5, 2):
                yield call("_pad_packed_sequence", "cpu", data=data, batch_sizes=sizes,
                           batch_first=first, padding_value=-0.75, total_length=total)
    for lengths in [V([2, 3]), V([1, 0]), V([2]), V([3, 2], "int32")]:
        yield call("_pack_padded_sequence", "cpu", input=T([3, 2]), lengths=dict(lengths, host=True),
                   batch_first=False)


@with_own_choices
def recurrent_backward():
    for bias in [False, True]:
        for name, width in [("gru", 9), ("lstm", 12)]:
            args = dict(input_gates=T([2, width], "float64"), hidden_gates=T([2, width], "float64"),
                        input_bias=T([width], "float64") if bias else None,
                        hidden_bias=T([width], "float64") if bias else None)
            grad = T([2, 3], "float64")
            if name == "gru":
                yield call("_thnn_differentiable_gru_cell_backward", "cpu", grad_hy=grad, hx=grad, **args)
            else:
                for hy, cy in [(grad, grad), (None, grad), (grad, None), (None, None)]:
                    yield call("_thnn_differentiable_lstm_cell_backward", "cpu",
                               grad_hy=hy, grad_cy=cy, cx=grad, cy=grad, **args)


def pad_sequences():
    for first in [False, True]:
        for side in ["left", "right"]:
            for tail in [[], [2, 3]]:
                seq = [T([n, *tail], "float64") for n in (1, 4, 0, 2)]
                yield call("pad_sequence", "cpu", sequences=seq, batch_first=first,
                           padding_value=-0.25, padding_side=side)
    yield call("pad_sequence", "cpu", sequences=[], batch_first=False, padding_value=0.0, padding_side="right")
    yield call("pad_sequence", "cpu", sequences=[T([2])], batch_first=False, padding_value=0.0, padding_side="other")
