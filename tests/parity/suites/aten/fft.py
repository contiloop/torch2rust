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
