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

    # Append these so that the seeded calls above retain their original inputs.
    for dims in (1, 2, 3):
        x = T([2, 4] + [4] * dims, "float64", "stepped")
        w = T([4, 3] + [2] * dims, "float64", "permuted")
        b = T([6], "float64", "stepped")
        options = dict(stride=[2], padding=[1], output_padding=[1], groups=2, dilation=[1])
        name = "conv_transpose1d" if dims == 1 else f"conv_transpose{dims}d.input"
        yield call(name, "cpu", input=x, weight=w, bias=b, **options)
        full = dict(options, transposed=True)
        shape = torch.convolution(torch.zeros(x["size"]), torch.zeros(w["size"]), None, **full).shape
        yield call("convolution_backward", "cpu", grad_output=T(shape, "float64", "stepped"),
                   input=x, weight=w, bias_sizes=[6], output_mask=[True] * 3, **full)
    w = T([6, 2, 2, 2, 2], "float64", "stepped")
    yield call("conv3d", "cpu", input=x, weight=w, bias=b, stride=[2, 1, 1],
               padding=[1, 0, 1], dilation=[1, 2, 1], groups=2)
    yield call("conv3d.padding", "cpu", input=x, weight=w, bias=None, stride=[1],
               padding="same", dilation=[1], groups=2)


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


@with_own_choices
def upsamplings():
    # 1D upsampling: nearest, nearest_exact, linear (+ vec, backward, empty batch, errors)
    for kind in ["float32", "float64", "float16", "bfloat16"]:
        x1 = T([2, 3, 5], kind)
        for osize in [[8], [3], [5]]:
            g1 = T([2, 3, osize[0]], kind)
            for op in ["upsample_nearest1d", "_upsample_nearest_exact1d"]:
                yield call(op, "cpu", self=x1, output_size=osize, scales=None)
                yield call(f"{op}.vec", "cpu", input=x1, output_size=osize, scale_factors=None)
                yield call(f"{op}_backward", "cpu", grad_output=g1, output_size=osize, input_size=[2, 3, 5], scales=None)
            for ac in [False, True]:
                yield call("upsample_linear1d", "cpu", self=x1, output_size=osize, align_corners=ac, scales=None)
                yield call("upsample_linear1d.vec", "cpu", input=x1, output_size=osize, align_corners=ac, scale_factors=None)
                yield call("upsample_linear1d_backward", "cpu", grad_output=g1, output_size=osize, input_size=[2, 3, 5], align_corners=ac, scales=None)
        yield call("upsample_nearest1d.vec", "cpu", input=x1, output_size=None, scale_factors=[1.5])
        yield call("upsample_linear1d.vec", "cpu", input=x1, output_size=None, align_corners=False, scale_factors=[1.5])
    # uint8 1D nearest
    u1 = T([1, 2, 5], "uint8")
    yield call("upsample_nearest1d", "cpu", self=u1, output_size=[9], scales=None)
    yield call("_upsample_nearest_exact1d", "cpu", self=u1, output_size=[9], scales=None)
    # Empty batch & errors
    e1 = T([0, 2, 4], "float32")
    yield call("upsample_nearest1d", "cpu", self=e1, output_size=[6], scales=None)
    yield call("upsample_linear1d", "cpu", self=e1, output_size=[6], align_corners=False, scales=None)
    yield call("upsample_nearest1d", "cpu", self=T([2, 3, 4], "float32"), output_size=[0], scales=None)
    yield call("upsample_linear1d.vec", "cpu", input=T([2, 3, 4], "float32"), output_size=[4], align_corners=False, scale_factors=[1.0])

    # 2D upsampling: nearest, nearest_exact, bilinear, bicubic, bilinear_aa, bicubic_aa, lanczos_aa
    for kind in ["float32", "float64", "float16", "bfloat16"]:
        for layout in ["contiguous", "channels_last"]:
            x2 = T([2, 3, 4, 5], kind, layout)
            for osize in [[7, 6], [2, 3], [4, 5]]:
                g2 = T([2, 3, osize[0], osize[1]], kind, layout)
                for op in ["upsample_nearest2d", "_upsample_nearest_exact2d"]:
                    yield call(op, "cpu", self=x2, output_size=osize, scales_h=None, scales_w=None)
                    yield call(f"{op}_backward", "cpu", grad_output=g2, output_size=osize, input_size=[2, 3, 4, 5], scales_h=None, scales_w=None)
                for ac in [False, True]:
                    for op in ["upsample_bilinear2d", "upsample_bicubic2d"]:
                        yield call(op, "cpu", self=x2, output_size=osize, align_corners=ac, scales_h=None, scales_w=None)
                        yield call(f"{op}_backward", "cpu", grad_output=g2, output_size=osize, input_size=[2, 3, 4, 5], align_corners=ac, scales_h=None, scales_w=None)
                if kind in ("float32", "float64"):
                    for op in ["_upsample_bilinear2d_aa", "_upsample_bicubic2d_aa", "_upsample_lanczos2d_aa"]:
                        for ac in ([False] if "lanczos" in op else [False, True]):
                            yield call(op, "cpu", self=x2, output_size=osize, align_corners=ac, scales_h=None, scales_w=None)
                            yield call(f"{op}_backward", "cpu", grad_output=g2, output_size=osize, input_size=[2, 3, 4, 5], align_corners=ac, scales_h=None, scales_w=None)
        yield call("upsample_bilinear2d.vec", "cpu", input=T([1, 2, 4, 5], kind), output_size=None, align_corners=False, scale_factors=[1.5, 0.7])
        yield call("upsample_bicubic2d.vec", "cpu", input=T([1, 2, 4, 5], kind), output_size=None, align_corners=True, scale_factors=[1.3, 1.7])
    # uint8 2D (nearest, nearest_exact, bilinear, bicubic, bilinear_aa, bicubic_aa, lanczos_aa)
    for layout in ["contiguous", "channels_last"]:
        u2 = T([2, 3, 5, 6], "uint8", layout)
        yield call("upsample_nearest2d", "cpu", self=u2, output_size=[8, 4], scales_h=None, scales_w=None)
        yield call("_upsample_nearest_exact2d", "cpu", self=u2, output_size=[8, 4], scales_h=None, scales_w=None)
        for op in ["upsample_bilinear2d", "upsample_bicubic2d", "_upsample_bilinear2d_aa", "_upsample_bicubic2d_aa", "_upsample_lanczos2d_aa"]:
            yield call(op, "cpu", self=u2, output_size=[8, 4], align_corners=False, scales_h=None, scales_w=None)
    # Empty batch 2D
    e2 = T([0, 3, 4, 5], "float32")
    yield call("upsample_bilinear2d", "cpu", self=e2, output_size=[6, 7], align_corners=False, scales_h=None, scales_w=None)
    yield call("_upsample_bilinear2d_aa", "cpu", self=e2, output_size=[6, 7], align_corners=False, scales_h=None, scales_w=None)

    # 3D upsampling: nearest3d, nearest_exact3d, trilinear3d
    for kind in ["float32", "float64", "float16", "bfloat16"]:
        x3 = T([1, 2, 3, 4, 5], kind)
        osize = [5, 3, 7]
        g3 = T([1, 2, 5, 3, 7], kind)
        for op in ["upsample_nearest3d", "_upsample_nearest_exact3d"]:
            yield call(op, "cpu", self=x3, output_size=osize, scales_d=None, scales_h=None, scales_w=None)
            yield call(f"{op}_backward", "cpu", grad_output=g3, output_size=osize, input_size=[1, 2, 3, 4, 5], scales_d=None, scales_h=None, scales_w=None)
        for ac in [False, True]:
            yield call("upsample_trilinear3d", "cpu", self=x3, output_size=osize, align_corners=ac, scales_d=None, scales_h=None, scales_w=None)
            yield call("upsample_trilinear3d_backward", "cpu", grad_output=g3, output_size=osize, input_size=[1, 2, 3, 4, 5], align_corners=ac, scales_d=None, scales_h=None, scales_w=None)
    u3 = T([1, 2, 3, 4, 5], "uint8")
    yield call("upsample_nearest3d", "cpu", self=u3, output_size=[5, 3, 6], scales_d=None, scales_h=None, scales_w=None)
    yield call("_upsample_nearest_exact3d", "cpu", self=u3, output_size=[5, 3, 6], scales_d=None, scales_h=None, scales_w=None)

    # adaptive_avg_pool1d and adaptive_avg_pool3d
    for kind in ["float32", "float64", "float16", "bfloat16"]:
        yield call("adaptive_avg_pool1d", "cpu", self=T([2, 3, 7], kind), output_size=[3])
        yield call("adaptive_avg_pool1d", "cpu", self=T([3, 7], kind), output_size=[1])
        x3 = T([2, 2, 4, 5, 6], kind)
        yield call("adaptive_avg_pool3d", "cpu", self=x3, output_size=[2, 3, 2])
        yield call("adaptive_avg_pool3d", "cpu", self=x3, output_size=[1, 1, 1])
        yield call("_adaptive_avg_pool3d", "cpu", self=x3, output_size=[2, 3, 2])
        yield call("_adaptive_avg_pool3d_backward", "cpu", grad_output=T([2, 2, 2, 3, 2], kind), self=x3)
        yield call("adaptive_avg_pool3d_backward.grad_input", "cpu", grad_output=T([2, 2, 2, 3, 2], kind), self=x3, grad_input=out_for([2, 2, 4, 5, 6], [kind]))

    # Exercise each vector overload through both output-size paths.
    for rank, names in [
        (2, ["upsample_nearest2d", "_upsample_nearest_exact2d", "_upsample_bilinear2d_aa",
             "_upsample_bicubic2d_aa", "_upsample_lanczos2d_aa"]),
        (3, ["upsample_nearest3d", "_upsample_nearest_exact3d", "upsample_trilinear3d"]),
    ]:
        x = T([1, 2, 4, 5, 6][:rank + 2])
        for name in names:
            options = {} if "nearest" in name else {"align_corners": False}
            for size, scales in [([7, 3, 9][:rank], None), (None, [1.75, 0.6, 1.5][:rank])]:
                yield call(name + ".vec", "cpu", input=x, output_size=size, scale_factors=scales, **options)

    # Keep the strided outputs independent of the random choices of earlier variants.
    yield call("_upsample_bilinear2d_aa.out", "cpu", self=T([2, 3, 4, 5], layout="channels_last"),
               output_size=[7, 6], align_corners=True, scales_h=None, scales_w=None,
               out=T([2, 3, 7, 6]) | {"stride": [126, 7, 1, 21]})
    for kind, size, stride in [
        ("float16", [2, 3, 2], [60, 30, 15, 5, 2]),
        ("bfloat16", [1, 1, 1], [5, 2, 1, 1, 1]),
    ]:
        yield call("adaptive_avg_pool3d.out", "cpu", self=T([2, 2, 4, 5, 6], kind), output_size=size,
                   out=T([2, 2, *size], kind) | {"stride": stride, "offset": 1})
    yield call("upsample_bicubic2d_backward.grad_input", "cpu", grad_output=T([2, 3, 7, 6]),
               output_size=[7, 6], input_size=[2, 3, 4, 5], align_corners=True,
               scales_h=None, scales_w=None, grad_input=T([2, 3, 4, 5]) | {"stride": [12, 4, 1, 24]})


@with_own_choices
def spatial_sampling():
    """Use actual PyTorch indices for each backward and its matching unpool.

    Non-overlapping windows give distinct unpool destinations. Each channel
    has unique maxima even after the reduced-precision conversions.
    """
    for rank in (2, 3):
        shape = [1, 2] + [4] * rank
        target = [2] * rank
        x = T(shape, value=list(range(torch.Size(shape).numel())))
        fixed = dict(kernel_size=[2] * rank, stride=[2] * rank, padding=[0] * rank, ceil_mode=False)
        maximum = dict(fixed, dilation=[1] * rank)
        samples = T([1, 2, rank], value=[0.25, 0.75] * rank)
        for op, opts in [
            (f"adaptive_max_pool{rank}d", dict(output_size=target)),
            (f"fractional_max_pool{rank}d", dict(kernel_size=[2] * rank, output_size=target, random_samples=samples)),
            (f"max_pool{rank}d_with_indices", maximum),
        ]:
            forward = call(op, "cpu", self=x, **opts)
            results = run_call(forward)["results"]
            yield forward
            index = T(results[1]["size"], "int64", value=results[1]["values"])
            grad = T(results[0]["size"])
            args = {} if op.startswith("adaptive") else {key: value for key, value in opts.items() if key != "random_samples"}
            yield call(op + "_backward", "cpu", grad_output=grad, self=x, indices=index, **args)
            if op == "adaptive_max_pool3d":
                # The 3D kernel writes contiguous storage even when the
                # preallocated view has gaps. Both layouts have room for
                # the entire dense result starting at their storage offset.
                out = T([1, 2, 2, 2, 2]) | {"stride": [40, 20, 10, 4, 1], "offset": 2}
                dest = T(shape) | {"stride": [4, 16, 1, 32, 4]}
                yield call(op + ".out", "cpu", self=x, output_size=target, out=out, indices=T([0], "int64"))
                yield call(op + "_backward.grad_input", "cpu", grad_output=grad, self=x,
                           indices=index, grad_input=dest)
            if op.endswith("_with_indices"):
                extra = dict(stride=fixed["stride"], padding=fixed["padding"]) if rank == 3 else {}
                yield call(f"max_unpool{rank}d", "cpu", self=grad, indices=index, output_size=shape[2:], **extra)

        if rank == 3:
            average = dict(fixed, count_include_pad=False, divisor_override=None)
            yield call("avg_pool3d", "cpu", self=x, **average)
            yield call("avg_pool3d_backward", "cpu", grad_output=T([1, 2, *target]), self=x, **average)

        size = [1, 2, *target]
        yield call("affine_grid_generator", "cpu", theta=T([1, rank, rank + 1]), size=size, align_corners=False)
        yield call("affine_grid_generator_backward", "cpu", grad=T([1, *target, rank]), size=size, align_corners=False)
        grid = T([1, *target, rank], value=[-0.375, 0.125, 0.625, -0.875] * (rank * 2 ** rank // 4))
        for op in [f"grid_sampler_{rank}d", "grid_sampler"] + (["_grid_sampler_2d_cpu_fallback"] if rank == 2 else []):
            args = dict(input=x, grid=grid, interpolation_mode=0, padding_mode=0, align_corners=False)
            yield call(op, "cpu", **args)
            if op != "grid_sampler":
                mask = {} if op.startswith("_") else {"output_mask": [True, True]}
                yield call(op + "_backward", "cpu", grad_output=T(size), **args, **mask)


@with_own_choices
def image_columns():
    for batch in ([], [0], [2]):
        for dtype in ("float32", "float64", "bool", "complex64"):
            opts = dict(kernel_size=[2, 3], padding=[1, 0], stride=[1, 2], dilation=[2, 1])
            image, columns = T(batch + [2, 4, 5], dtype), T(batch + [12, 8], dtype)
            for device in ("cpu", "meta"):
                yield call("im2col", device, self=image, **opts)
                yield call("col2im", device, self=columns, output_size=[4, 5], **opts)
                yield call("im2col.out", device, self=image, out=columns, **opts)
                yield call("col2im.out", device, self=columns, output_size=[4, 5], out=image, **opts)


@with_own_choices
def shuffles():
    for kind in ("float32", "float64", "float16", "bfloat16", "int64", "bool", "complex64"):
        for shape, layout in (([8, 2, 4], "contiguous"), ([2, 8, 2, 4], "channels_last"),
                              ([1, 2, 8, 2, 4], "permuted")):
            x = T(shape, kind, layout)
            yield call("pixel_shuffle", "cpu", self=x, upscale_factor=2)
            yield call("pixel_unshuffle", "cpu", self=x, downscale_factor=2)
            for op in ("channel_shuffle", "native_channel_shuffle"):
                yield call(op, "cpu", self=x, groups=2)
    for shape, factor in (([2], 1), ([2, 3, 4, 5], 2), ([2, 4, 3, 4], 2),
                          ([0, 4, 2, 2], 2), ([2, 4, 2, 2], 0), ([2, 4, 2, 2], 1)):
        x = T(shape)
        yield call("pixel_shuffle", "cpu", self=x, upscale_factor=factor)
        yield call("pixel_unshuffle", "cpu", self=x, downscale_factor=factor)
        yield call("channel_shuffle", "cpu", self=x, groups=factor)


@with_own_choices
def time_convolutions():
    for pad in (-1, 0, 1, 3):
        x, w, b = T([6, 2, 3], "float64"), T([3, 3, 4], "float64"), T([4], "float64")
        yield call("conv_tbc", "cpu", self=x, weight=w, bias=b, pad=pad)
        yield call("conv_tbc_backward", "cpu", self=T([4 + 2 * pad, 2, 4], "float64"),
                   input=x, weight=w, bias=b, pad=pad)
    for x, w, b in (([2, 3], [2, 3, 4], [4]), ([5, 2, 3], [3, 2, 4], [4]),
                    ([5, 2, 3], [3, 3, 4], [2]), ([5, 2, 3], [3, 3, 4], [1, 4])):
        yield call("conv_tbc", "cpu", self=T(x), weight=T(w), bias=T(b), pad=0)


@with_own_choices
def vendor_convolutions():
    """Identical descriptors for unsupported-device errors and real CUDA calls."""
    x = T([1, 2, 4, 4])
    weight = T([2, 2, 2, 2])
    opts = dict(self=x, weight=weight, padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1)
    flags = dict(benchmark=False, deterministic=True, allow_tf32=False)
    yield call("cudnn_convolution", "cpu", **opts, **flags)
    yield call("cudnn_convolution.out", "cpu", **opts, **flags, out=T([1, 2, 3, 3]))
    yield call("cudnn_convolution_transpose", "cpu", **opts, **flags, output_padding=[0, 0])
    yield call("cudnn_convolution_relu", "cpu", **opts, bias=T([2]))
    yield call("cudnn_convolution_add_relu", "cpu", **opts, z=T([1, 2, 3, 3]), alpha=0.5, bias=T([2]))
    grid = T([1, 3, 3, 2], value=[-0.375, 0.125, 0.625, -0.875, 0.25, 0.5] * 3)
    yield call("cudnn_grid_sampler", "cpu", self=x, grid=grid)
    yield call("cudnn_grid_sampler_backward", "cpu", self=x, grid=grid, grad_output=T([1, 2, 3, 3]))
    dims = dict(N=1, C=2, H=3, W=3)
    yield call("cudnn_affine_grid_generator", "cpu", theta=T([1, 2, 3]), **dims)
    yield call("cudnn_affine_grid_generator_backward", "cpu", grad=grid, **dims)


@with_own_choices
def native_convolutions():
    for d in (2, 3):
        kernel, stride, pad = [2] * d, [1] * d, [0] * d
        regular = ("_slow_conv2d_forward", "thnn_conv2d") if d == 2 else ("slow_conv3d_forward", "slow_conv3d")
        depth = "_conv_depthwise2d" if d == 2 else "conv_depthwise3d"
        for kind in ("float64", "float32", "float16", "bfloat16", "int64", "int32", "complex64"):
            args = dict(self=T([1, 2] + [4] * d, kind), weight=T([2, 2] + kernel, kind),
                        kernel_size=kernel, bias=T([2], kind), stride=stride, padding=pad)
            for name in regular:
                yield call(name, "cpu", **args)
            yield call(f"slow_conv_dilated{d}d", "cpu", **args, dilation=[2] * d)
            yield call(f"slow_conv_transpose{d}d", "cpu", **args, output_padding=pad, dilation=stride)
            if kind.startswith("float"):
                yield call(depth, "cpu", **(args | {"weight": T([2, 1] + kernel, kind)}), dilation=stride)
        args = dict(self=T([2, 2] + [4] * d), weight=T([3, 2] + kernel),
                    kernel_size=kernel, bias=None, stride=stride, padding=pad)
        yield call(regular[0] + ".output", "cpu", **args, output=T([0]))
        yield call(regular[1] + ".out", "cpu", **args, out=T([0]))
        yield call(regular[0], "cpu", **(args | {"stride": [0] * d}))
        yield call(f"slow_conv_transpose{d}d.out", "cpu", **(args | {"weight": T([2, 3] + kernel)}),
                   output_padding=pad, dilation=stride, out=T([0]))
        for layout in ("contiguous", "permuted"):
            unbatched = args | {"self": T([2] + [4] * d, "float32", layout),
                                "weight": T([2, 3] + kernel)}
            yield call(f"slow_conv_transpose{d}d", "cpu", **unbatched, output_padding=pad, dilation=stride)
        yield call(f"slow_conv_dilated{d}d", "cpu", **(args | {"self": T([2] + [4] * d)}), dilation=stride)
        yield call(regular[0], "cpu", **(args | {"self": T([0, 2] + [4] * d)}))
        if d == 2:
            yield call(depth + ".out", "cpu", **(args | {"weight": T([2, 1] + kernel)}), dilation=stride, out=T([0]))
            args.pop("bias")
            args["grad_output"] = T([2, 3, 3, 3])
            for mask in ([True, True, True], [False, True, False], [True, False, True]):
                yield call("_slow_conv2d_backward.output_mask", "cpu", **args, output_mask=mask)
            yield call("_slow_conv2d_backward.grad_input", "cpu", **args,
                       grad_input=T([0]), grad_weight=T([0]), grad_bias=T([0]))


@with_own_choices
def backend_convolutions():
    """Explicit backend entries, including both MPS backward schemas."""
    # The raw NNPACK operator expects the runtime to be initialized.
    torch.backends.nnpack.is_available()
    x = T([1, 2, 4, 4])
    weight = T([2, 2, 2, 2])
    bias = T([2])
    common = dict(weight=weight, padding=[0, 0], stride=[1, 1])
    spatial = dict(self=x, dilation=[1, 1], groups=1, **common)
    yield call("_nnpack_spatial_convolution", "cpu", input=x, bias=bias, **common)
    yield call("mkldnn_convolution", "cpu", bias=bias, **spatial)
    yield call("_mps_convolution", "cpu", bias=bias, **spatial)
    yield call("_mps_convolution_transpose", "cpu", output_padding=[0, 0], **spatial)
    yield call("mps_convolution_backward", "cpu", grad_output=T([1, 2, 3, 3]),
               output_mask=[True, True, True], **spatial)
    yield call("mps_convolution_transpose_backward", "cpu", grad_output=T([1, 2, 5, 5]),
               output_padding=[0, 0], output_mask=[True, True], **spatial)
