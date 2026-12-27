// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { fft
    ShapeFunctions {
    }
    CompositeImplicitAutogradKernels {
    }
    CompositeExplicitAutogradKernels {
    }
    MetaKernels {
        _fft_r2c: |self_, dim, normalization, onesided| {
            spectral_ops::_fft_r2c(self_, dim, normalization, onesided, |_, _, _, _| Ok(()))
        },
        _fft_r2c_out: |self_, dim, normalization, onesided, out| {
            spectral_ops::_fft_r2c_out(self_, dim, normalization, onesided, out, |_, _, _, _| Ok(()))
        },
        _fft_c2r: |self_, dim, normalization, last_dim_size| {
            spectral_ops::_fft_c2r(self_, dim, normalization, last_dim_size, |_, _, _, _| Ok(()))
        },
        _fft_c2r_out: |self_, dim, normalization, last_dim_size, out| {
            spectral_ops::_fft_c2r_out(self_, dim, normalization, last_dim_size, out, |_, _, _, _| {
                Ok(())
            })
        },
        _fft_c2c: |self_, dim, normalization, forward| {
            spectral_ops::_fft_c2c(self_, dim, normalization, forward, |_, _, _, _| Ok(()))
        },
        _fft_c2c_out: |self_, dim, normalization, forward, out| {
            spectral_ops::_fft_c2c_out(self_, dim, normalization, forward, out, |_, _, _, _| Ok(()))
        },
    }
}
