// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
stft istft
_fft_r2c _fft_c2r _fft_c2c
fft_fft fft_ifft fft_rfft fft_irfft fft_hfft fft_ihfft
fft_fft2 fft_ifft2 fft_rfft2 fft_irfft2 fft_hfft2 fft_ihfft2
fft_fftn fft_ifftn fft_rfftn fft_irfftn fft_hfftn fft_ihfftn
fft_fftshift fft_ifftshift fft_fftfreq fft_rfftfreq
";
pub const INTERNAL_OPERATORS: &str = "";
pub const WITHOUT_GPU_KERNEL: &[&str] = &["_fft_r2c", "_fft_c2r", "_fft_c2c"];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (27, 51, 0);
