// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { fft
    CpuKernels {
        _fft_r2c: |self_, dim, normalization, onesided| {
            torch2rust_aten::native::spectral_ops::_fft_r2c(
                self_,
                dim,
                normalization,
                onesided,
                super::cpu::spectral_ops::fft_r2c_kernel,
            )
        },
        _fft_r2c_out: |self_, dim, normalization, onesided, out| {
            torch2rust_aten::native::spectral_ops::_fft_r2c_out(
                self_,
                dim,
                normalization,
                onesided,
                out,
                super::cpu::spectral_ops::fft_r2c_kernel,
            )
        },
        _fft_c2r: |self_, dim, normalization, last_dim_size| {
            torch2rust_aten::native::spectral_ops::_fft_c2r(
                self_,
                dim,
                normalization,
                last_dim_size,
                super::cpu::spectral_ops::fft_c2r_kernel,
            )
        },
        _fft_c2r_out: |self_, dim, normalization, last_dim_size, out| {
            torch2rust_aten::native::spectral_ops::_fft_c2r_out(
                self_,
                dim,
                normalization,
                last_dim_size,
                out,
                super::cpu::spectral_ops::fft_c2r_kernel,
            )
        },
        _fft_c2c: |self_, dim, normalization, forward| {
            torch2rust_aten::native::spectral_ops::_fft_c2c(
                self_,
                dim,
                normalization,
                forward,
                super::cpu::spectral_ops::fft_c2c_kernel,
            )
        },
        _fft_c2c_out: |self_, dim, normalization, forward, out| {
            torch2rust_aten::native::spectral_ops::_fft_c2c_out(
                self_,
                dim,
                normalization,
                forward,
                out,
                super::cpu::spectral_ops::fft_c2c_kernel,
            )
        },
    }
}
