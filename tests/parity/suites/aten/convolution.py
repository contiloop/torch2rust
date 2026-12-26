# SPDX-License-Identifier: BSD-3-Clause

import torch
from suites.aten_ops import FLOATS, R, T, an_image_layout, an_image_size, any_layout, call, one_or_each, out_for, run_call, with_own_choices


@with_own_choices
def convolutions():
    for _ in range(260):
        dims = R.choice([1, 2, 2])
        kind = R.choice(FLOATS)
        groups = R.choice([1, 1, 2, 3])
        per_group, out_per_group = R.choice([1, 1, 2, 3]), R.choice([1, 2, 3])
        weight = [groups * out_per_group, per_group] + [R.randrange(1, 4) for _ in range(dims)]
        size = [R.choice([1, 2, 3]), groups * per_group] + [R.randrange(3, 9) for _ in range(dims)]
        options = {
            "stride": one_or_each([1, 1, 2, 3], dims),
            "padding": one_or_each([0, 0, 1, 2], dims),
            "dilation": one_or_each([1, 1, 2], dims),
            "groups": groups,
        }
        mistake = R.random()
        if mistake < 0.03:
            size[1] += 1
        elif mistake < 0.05:
            options["stride"] = [0]
        elif mistake < 0.07:
            options["padding"] = [-1]
        elif mistake < 0.09:
            options["dilation"] = R.choice([[0], [-1], [1] * 4])
        elif mistake < 0.11:
            options["groups"] = R.choice([0, -1, 5])
        elif mistake < 0.14:
            weight[-1] = 0
        elif mistake < 0.18:
            size[R.choice([0, 1])] = 0
        elif mistake < 0.20:
            size[-1] = 0
        elif mistake < 0.23:
            size = R.choice([size[2:], [1] + size])
        layout = an_image_layout if dims == 2 else any_layout
        x, w = T(size, kind, layout()), T(weight, R.choice([kind] * 20 + ["float32"]), layout())
        bias = R.choice([None, T([weight[0]], kind), T([weight[0]], kind, "stepped")])
        if bias and R.random() < 0.04:
            bias = R.choice([T([weight[0] + 1], kind), T([weight[0], 1], kind), T([weight[0]], "float64")])
        name = f"conv{dims}d"
        without_batch = dict(x, size=x["size"][1:], stride=x["stride"][1:])
        given = R.choice([x, x, without_batch])
        yield call(name, "cpu", input=given, weight=w, bias=bias, **options)
        for padding in ["same", "valid", R.choice(["same", "full"])]:
            stride = R.choice([[1], [1], options["stride"]])
            settings = dict(options, padding=padding, stride=stride)
            yield call(f"{name}.padding", "cpu", input=given, weight=w, bias=bias, **settings)
        yield call("_convolution_mode", "cpu", input=x, weight=w, bias=bias, **dict(options, padding="same", stride=[1]))
        full = dict(options, transposed=False, output_padding=[0])
        yield call("convolution", "cpu", input=x, weight=w, bias=bias, **full)
        cudnn = dict(benchmark=False, deterministic=False, cudnn_enabled=True)
        yield call("_convolution", "cpu", input=x, weight=w, bias=bias, **full, **cudnn, allow_tf32=True)
        yield call("_convolution.deprecated", "cpu", input=x, weight=w, bias=bias, **full, **cudnn)
        try:
            shape = lambda spec: torch.zeros(spec["size"], dtype=torch.float32)
            grad = list(torch.convolution(shape(x), shape(w), None, **full).shape)
        except RuntimeError:
            grad = size
        any_grad = lambda size: T(size, kind, layout() if len(size) == dims + 2 else "contiguous")
        grad, wrong = any_grad(grad), any_grad([length + (R.random() < 0.01) for length in grad])
        mask = [R.random() < 0.8 for _ in range(3)]
        backward = dict(full, bias_sizes=[weight[0]], output_mask=mask)
        # The original does not look at the size for the gradient of the bias alone, or with groups.
        given = wrong if any(mask[:2]) and groups == 1 else grad
        yield call("convolution_backward", "cpu", grad_output=given, input=x, weight=w, **backward)
        ggs = {"ggI": R.choice([None, x, x]), "ggW": R.choice([None, w, w]), "ggb": R.choice([None, T([weight[0]], kind)])}
        yield call("_convolution_double_backward", "cpu", **ggs, gO=grad, weight=w, self=x, **full, output_mask=[True] * 3)


@with_own_choices
def poolings():
    for _ in range(200):
        size = an_image_size(R.random() < 0.8)
        kind = R.choice(FLOATS)
        kernel = one_or_each([1, 2, 2, 3], 2)
        largest = min(kernel) // 2
        stride = R.choice([[], [], one_or_each([1, 2, 3], 2)])
        padding = one_or_each([0, largest], 2)
        dilation = one_or_each([1, 1, 2], 2)
        mistake = R.random()
        if mistake < 0.03:
            kernel = R.choice([[0], [2, 2, 2], [9], []])
        elif mistake < 0.06:
            stride = R.choice([[0], [-1], [1, 1, 1]])
        elif mistake < 0.09:
            padding = R.choice([[-1], [5], [0, 0, 0]])
        elif mistake < 0.11:
            dilation = R.choice([[0], [-1], [1, 1, 1]])
        elif mistake < 0.17:
            size[R.randrange(len(size))] = 0
        elif mistake < 0.19:
            size = R.choice([size[1:], [1, *size], size[2:]])
        layout = an_image_layout() if len(size) == 4 else any_layout()
        x = T(size, kind, layout)
        ceil = R.random() < 0.4
        options = dict(kernel_size=kernel, stride=stride, padding=padding, ceil_mode=ceil)
        average = dict(options, count_include_pad=R.random() < 0.5, divisor_override=R.choice([None, None, 3, -2, 0]))
        largest = dict(options, dilation=dilation)
        yield call("max_pool2d", "cpu", self=x, **largest)
        for device in ["meta", "cpu"]:
            yield call("max_pool2d_with_indices", device, self=x, **largest)
            yield call("avg_pool2d", device, self=x, **average)
        # Every element is another one, so that there is only one largest.
        elements = R.sample(range(200), max(torch.Size(size).numel(), 1)) if torch.Size(size).numel() < 200 else None
        if elements:
            yield call("max_pool2d_with_indices", "cpu", self=T(size, kind, value=elements), **largest)
        # The gradients, for sizes and places that PyTorch has found.
        for name, settings in [("max_pool2d_with_indices", largest), ("avg_pool2d", average)]:
            result = run_call(call(name, "cpu", self=x, **settings)).get("results")
            shape = result[0]["size"] if result else size
            if R.random() < 0.05:
                shape = [*shape[:-1], shape[-1] + 1]
            grad = T(shape, kind if R.random() < 0.95 else "float32", an_image_layout() if len(shape) == 4 else any_layout())
            settings = dict(settings, grad_output=grad, self=x)
            if name == "avg_pool2d":
                for device in ["meta", "cpu"]:
                    yield call("avg_pool2d_backward", device, **settings)
            elif result:
                places = result[1]["values"]
                for device in ["meta", "cpu"]:
                    indices = T(result[1]["size"], "int64", value=places)
                    yield call("max_pool2d_with_indices_backward", device, **settings, indices=indices)
        target = R.choice([[1, 1], [2, 3], [3, 1], [7, 5], [1], [0, 2], [2, 2, 2], [-1, 2], size[-2:]])
        for name in ["adaptive_avg_pool2d", "_adaptive_avg_pool2d"]:
            if name[0] == "a" or min(target) >= 0:
                yield call(name, "cpu", self=x, output_size=target)
        if len(target) == 2 and min(target) >= 0:
            yield call("adaptive_avg_pool2d.out", "cpu", self=x, output_size=target, out=out_for(size, [kind, kind, "float32"]))
            grad = T([*size[:-2], *target], kind, any_layout())
            # Without elements in the input, the original writes outside its memory.
            if len(size) in (3, 4) and 0 not in size:
                yield call("_adaptive_avg_pool2d_backward", "cpu", grad_output=grad, self=x)
