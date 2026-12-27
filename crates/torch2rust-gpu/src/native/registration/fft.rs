// SPDX-License-Identifier: BSD-3-Clause

#[path = "../FastFourierTransform.rs"]
mod spectral;

kernel_family! { fft
    GpuKernels {
        _fft_r2c: |self_, dim, normalization, onesided| {
            torch2rust_aten::native::spectral_ops::_fft_r2c(
                self_,
                dim,
                normalization,
                onesided,
                spectral::fft_r2c_kernel,
            )
        },
        _fft_r2c_out: |self_, dim, normalization, onesided, out| {
            torch2rust_aten::native::spectral_ops::_fft_r2c_out(
                self_,
                dim,
                normalization,
                onesided,
                out,
                spectral::fft_r2c_kernel,
            )
        },
        _fft_c2r: |self_, dim, normalization, last_dim_size| {
            torch2rust_aten::native::spectral_ops::_fft_c2r(
                self_,
                dim,
                normalization,
                last_dim_size,
                spectral::fft_c2r_kernel,
            )
        },
        _fft_c2r_out: |self_, dim, normalization, last_dim_size, out| {
            torch2rust_aten::native::spectral_ops::_fft_c2r_out(
                self_,
                dim,
                normalization,
                last_dim_size,
                out,
                spectral::fft_c2r_kernel,
            )
        },
        _fft_c2c: |self_, dim, normalization, forward| {
            torch2rust_aten::native::spectral_ops::_fft_c2c(
                self_,
                dim,
                normalization,
                forward,
                spectral::fft_c2c_kernel,
            )
        },
        _fft_c2c_out: |self_, dim, normalization, forward, out| {
            torch2rust_aten::native::spectral_ops::_fft_c2c_out(
                self_,
                dim,
                normalization,
                forward,
                out,
                spectral::fft_c2c_kernel,
            )
        },
    }
}
