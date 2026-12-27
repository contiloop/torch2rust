// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
mkldnn_convolution _nnpack_spatial_convolution _mps_convolution _mps_convolution_transpose
cudnn_convolution cudnn_convolution_transpose cudnn_convolution_relu cudnn_convolution_add_relu
cudnn_grid_sampler cudnn_affine_grid_generator
affine_grid_generator affine_grid_generator_backward
grid_sampler grid_sampler_2d grid_sampler_3d
max_unpool2d max_unpool3d fractional_max_pool2d fractional_max_pool3d
col2im im2col
adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d
avg_pool3d max_pool3d max_pool2d_backward
avg_pool1d max_pool1d max_pool1d_with_indices
pixel_shuffle pixel_unshuffle conv_tbc
_slow_conv2d_forward _slow_conv2d_backward slow_conv3d slow_conv3d_forward thnn_conv2d
slow_conv_dilated2d slow_conv_dilated3d slow_conv_transpose2d slow_conv_transpose3d
_conv_depthwise2d conv_depthwise3d
conv3d conv_transpose1d conv_transpose2d conv_transpose3d
conv1d conv2d _convolution convolution_backward max_pool2d avg_pool2d adaptive_avg_pool2d
adaptive_avg_pool1d adaptive_avg_pool3d adaptive_avg_pool3d_backward
upsample_nearest1d _upsample_nearest_exact1d
upsample_nearest2d _upsample_nearest_exact2d
upsample_nearest3d _upsample_nearest_exact3d
upsample_linear1d
upsample_bilinear2d _upsample_bilinear2d_aa
upsample_bicubic2d _upsample_bicubic2d_aa
_upsample_lanczos2d_aa
upsample_trilinear3d
";
pub const INTERNAL_OPERATORS: &str = "
_grid_sampler_2d_cpu_fallback
max_pool3d_with_indices max_pool2d_with_indices _adaptive_avg_pool2d convolution _convolution_mode convolution_overrideable
convolution_backward_overrideable
conv_tbc_backward
_adaptive_avg_pool3d _adaptive_avg_pool3d_backward
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[
    "convolution_overrideable",
    "convolution_backward_overrideable",
    "_upsample_lanczos2d_aa.out",
    "_upsample_lanczos2d_aa_backward.grad_input",
];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (71, 122, 0);
