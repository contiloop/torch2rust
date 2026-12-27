# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import R, T, any_layout, call, out_for


def fft_core():
    # _fft_r2c, _fft_c2r, _fft_c2c across shapes, dtypes, norms, layouts, empty dims, and errors.
    real_shapes = [(1,), (4,), (5,), (8,), (2, 6), (3, 5, 7)]
    for shape in real_shapes:
        for dt in ["float32", "float64"]:
            x = T(shape, dt, any_layout())
            dims = [len(shape) - 1]
            for norm in [0, 1, 2]:
                for onesided in [True, False]:
                    yield call("_fft_r2c", self=x, dim=dims, normalization=norm, onesided=onesided)
            if len(shape) >= 2:
                yield call("_fft_r2c", self=x, dim=[0, 1], normalization=1, onesided=True)
                yield call("_fft_r2c", self=x, dim=[0, 1], normalization=1, onesided=False)
            out = out_for([], ["complex64" if dt == "float32" else "complex128"])
            yield call("_fft_r2c.out", self=x, dim=dims, normalization=0, onesided=True, out=out)

    complex_shapes = [(1,), (4,), (5,), (8,), (2, 6), (3, 5, 7)]
    for shape in complex_shapes:
        for dt in ["complex64", "complex128"]:
            x = T(shape, dt, any_layout())
            dims = [len(shape) - 1]
            for norm in [0, 1, 2]:
                for fwd in [True, False]:
                    yield call("_fft_c2c", self=x, dim=dims, normalization=norm, forward=fwd)
            yield call("_fft_c2c", self=x, dim=[], normalization=0, forward=True)
            if len(shape) >= 2:
                yield call("_fft_c2c", self=x, dim=[0, 1], normalization=2, forward=True)
                yield call("_fft_c2c", self=x, dim=[0, 1], normalization=2, forward=False)
            out = out_for([], [dt])
            yield call("_fft_c2c.out", self=x, dim=dims, normalization=1, forward=True, out=out)
            last_n = max(1, 2 * (shape[-1] - 1)) if shape[-1] > 1 else 1
            ns = [1] if shape[-1] == 1 else [last_n, last_n + 1]
            for n in ns:
                yield call("_fft_c2r", self=x, dim=dims, normalization=2, last_dim_size=n)
            out_r = out_for([], ["float32" if dt == "complex64" else "float64"])
            yield call("_fft_c2r.out", self=x, dim=dims, normalization=2, last_dim_size=last_n, out=out_r)

    # Error cases (invalid dtypes). Empty batch tensors and invalid normalization=3 are tested in
    # Rust because PyTorch's PocketFFT (macOS) and MKL (Linux) backends disagree on both.
    yield call("_fft_r2c", self=T((4,), "int64"), dim=[0], normalization=0, onesided=True)
    yield call("_fft_r2c", "cpu", self=T((4,), "float16"), dim=[0], normalization=0, onesided=True)
    yield call("_fft_c2c", self=T((4,), "float32"), dim=[0], normalization=0, forward=True)
    yield call("_fft_c2r", self=T((4,), "float32"), dim=[0], normalization=0, last_dim_size=6)
    _ = R


def fft_public():
    from suites.aten_ops import dtype

    for suffix in ("", "2", "n"):
        for name in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft"):
            op = "fft_" + name + suffix
            real_out = name in ("irfft", "hfft")
            dt = "float64" if name in ("rfft", "ihfft") else "complex128"
            for norm in (None, "forward", "backward", "ortho"):
                args = dict(self=T((3, 4, 5), dt, any_layout()), norm=norm)
                if suffix:
                    args.update(s=[7, 3], dim=[-1, 0])
                else:
                    args.update(n=7, dim=-2)
                yield call(op, "cpu", **args)
            for dt in ("int32", "float32", "complex64"):
                yield call(op, "cpu", self=T((4, 5), dt))
            out = out_for([], ["float64" if real_out else "complex128"])
            yield call(op + ".out", "cpu", self=T((4, 5), "float32"), out=out)
            yield call(op + ".out", "cpu", self=T((4, 5)), out=T((0,), "int64"))
            if suffix:
                yield call(op, "cpu", self=T((4, 5)), s=[-1, -1])
                yield call(op, "cpu", self=T((4, 5)), dim=[1, -1])
                yield call(op, "cpu", self=T((4, 5)), s=[3], dim=[0, 1])
            else:
                yield call(op, "cpu", self=T((4, 5)), n=-1)
            yield call(op, "cpu", self=T((4, 5)), norm="invalid")
    for op in ("fft_fftshift", "fft_ifftshift"):
        for dim in (None, [-1], [1, 0]):
            yield call(op, "cpu", self=T((3, 6), "complex64"), dim=dim)
    for op in ("fft_fftfreq", "fft_rfftfreq"):
        for n in (0, 1, 5, 8):
            yield call(op, "cpu", n=n, d=0.25, dtype=dtype("float64"))
            yield call(op + ".out", "cpu", n=n, d=0.5, out=T((0,), "float32"))
        yield call(op, "cpu", n=4, dtype=dtype("int64"))


def short_time():
    for n in (5, 8, 17):
        for dt in ("float64", "complex128"):
            for center in (True, False):
                yield call("stft.center", "cpu", self=T((2, 36), dt), n_fft=n, hop_length=2,
                           center=center, normalized=True, return_complex=True, window=T((n,), "float64"))
                yield call("istft", "cpu", self=T((2, n, 7), "complex128"), n_fft=n, hop_length=2,
                           center=center, normalized=True, return_complex=dt == "complex128")
        yield call("stft", "cpu", self=T((36,)), n_fft=n, return_complex=False)
    yield call("stft.center", "cpu", self=T((18,)), n_fft=6, return_complex=True, align_to_window=True)
    yield call("istft", "cpu", self=T((6, 3)), n_fft=6)
