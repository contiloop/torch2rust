// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { fft
    ShapeFunctions {
    }
    CompositeImplicitAutogradKernels {
        _stft: |x, n, hop, win, window, normalized, onesided, complex, align| spectral_ops::stft(x, n, hop, win, window, false, "constant", normalized, onesided, complex, align),
        stft: spectral_ops::stft,
        istft: spectral_ops::istft,
        fft_fft: |x, s, dim, norm| spectral_ops::line(spectral_ops::Transform::Fft, x, s, dim, norm, None),
        fft_fft_out: |x, s, dim, norm, out| spectral_ops::line(spectral_ops::Transform::Fft, x, s, dim, norm, Some(out)),
        fft_ifft: |x, s, dim, norm| spectral_ops::line(spectral_ops::Transform::Ifft, x, s, dim, norm, None),
        fft_ifft_out: |x, s, dim, norm, out| spectral_ops::line(spectral_ops::Transform::Ifft, x, s, dim, norm, Some(out)),
        fft_rfft: |x, s, dim, norm| spectral_ops::line(spectral_ops::Transform::Rfft, x, s, dim, norm, None),
        fft_rfft_out: |x, s, dim, norm, out| spectral_ops::line(spectral_ops::Transform::Rfft, x, s, dim, norm, Some(out)),
        fft_irfft: |x, s, dim, norm| spectral_ops::line(spectral_ops::Transform::Irfft, x, s, dim, norm, None),
        fft_irfft_out: |x, s, dim, norm, out| spectral_ops::line(spectral_ops::Transform::Irfft, x, s, dim, norm, Some(out)),
        fft_hfft: |x, s, dim, norm| spectral_ops::line(spectral_ops::Transform::Hfft, x, s, dim, norm, None),
        fft_hfft_out: |x, s, dim, norm, out| spectral_ops::line(spectral_ops::Transform::Hfft, x, s, dim, norm, Some(out)),
        fft_ihfft: |x, s, dim, norm| spectral_ops::line(spectral_ops::Transform::Ihfft, x, s, dim, norm, None),
        fft_ihfft_out: |x, s, dim, norm, out| spectral_ops::line(spectral_ops::Transform::Ihfft, x, s, dim, norm, Some(out)),
        fft_fft2: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Fft, x, s, Some(dim), norm, None, false),
        fft_fft2_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Fft, x, s, Some(dim), norm, Some(out), false),
        fft_ifft2: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Ifft, x, s, Some(dim), norm, None, false),
        fft_ifft2_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Ifft, x, s, Some(dim), norm, Some(out), false),
        fft_rfft2: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Rfft, x, s, Some(dim), norm, None, false),
        fft_rfft2_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Rfft, x, s, Some(dim), norm, Some(out), false),
        fft_irfft2: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Irfft, x, s, Some(dim), norm, None, false),
        fft_irfft2_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Irfft, x, s, Some(dim), norm, Some(out), false),
        fft_hfft2: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Hfft, x, s, Some(dim), norm, None, false),
        fft_hfft2_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Hfft, x, s, Some(dim), norm, Some(out), false),
        fft_ihfft2: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Ihfft, x, s, Some(dim), norm, None, false),
        fft_ihfft2_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Ihfft, x, s, Some(dim), norm, Some(out), false),
        fft_fftn: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Fft, x, s, dim, norm, None, false),
        fft_fftn_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Fft, x, s, dim, norm, Some(out), false),
        fft_ifftn: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Ifft, x, s, dim, norm, None, false),
        fft_ifftn_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Ifft, x, s, dim, norm, Some(out), false),
        fft_rfftn: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Rfft, x, s, dim, norm, None, false),
        fft_rfftn_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Rfft, x, s, dim, norm, Some(out), false),
        fft_irfftn: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Irfft, x, s, dim, norm, None, false),
        fft_irfftn_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Irfft, x, s, dim, norm, Some(out), false),
        fft_hfftn: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Hfft, x, s, dim, norm, None, false),
        fft_hfftn_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Hfft, x, s, dim, norm, Some(out), false),
        fft_ihfftn: |x, s, dim, norm| spectral_ops::transform(spectral_ops::Transform::Ihfft, x, s, dim, norm, None, false),
        fft_ihfftn_out: |x, s, dim, norm, out| spectral_ops::transform(spectral_ops::Transform::Ihfft, x, s, dim, norm, Some(out), false),
        fft_fftshift: |x, dim| spectral_ops::shift(x, dim, false),
        fft_ifftshift: |x, dim| spectral_ops::shift(x, dim, true),
    }
    CompositeExplicitAutogradKernels {
        fft_fftfreq: |n, d, dtype, layout, device, pin_memory| {
            let out = crate::ops::empty::call(&[n], dtype, layout, device, pin_memory, None)?;
            spectral_ops::frequency(n, d, false, &out)
        },
        fft_fftfreq_out: |n, d, out| spectral_ops::frequency(n, d, false, out),
        fft_rfftfreq: |n, d, dtype, layout, device, pin_memory| {
            let out = crate::ops::empty::call(&[n/2+1], dtype, layout, device, pin_memory, None)?;
            spectral_ops::frequency(n, d, true, &out)
        },
        fft_rfftfreq_out: |n, d, out| spectral_ops::frequency(n, d, true, out),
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
