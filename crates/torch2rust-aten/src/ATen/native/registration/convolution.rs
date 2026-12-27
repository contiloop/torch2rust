// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { convolution
    ShapeFunctions {
        fractional_max_pool2d_output: fractional_max_pool::shape::<2>,
        fractional_max_pool2d_backward_grad_input: fractional_max_pool::backward_shape,
        fractional_max_pool3d_output: fractional_max_pool::shape3,
        avg_pool3d_out: average_pool3d::shape,
        avg_pool3d_backward_grad_input: average_pool3d::backward_shape,
        adaptive_max_pool2d_out: adaptive_max_pooling::shape::<2>,
        adaptive_max_pool2d_backward_grad_input: adaptive_max_pooling::backward_shape::<2>,
        adaptive_max_pool3d_out: adaptive_max_pooling::shape::<3>,
        adaptive_max_pool3d_backward_grad_input: adaptive_max_pooling::backward_shape::<3>,

        slow_conv_transpose2d_out: convolution::slow::transpose2d_shape,
        avg_pool2d_backward_grad_input: average_pool2d::avg_pool2d_backward_shape,
        avg_pool2d_out: average_pool2d::avg_pool2d_shape,
        max_pool2d_with_indices_backward_grad_input:
            dilated_max_pool2d::max_pool2d_with_indices_backward_shape,
        max_pool2d_with_indices_out: dilated_max_pool2d::max_pool2d_with_indices_shape,
        upsample_nearest1d_out: |outputs, self_, output_size, _scales| {
            up_sample::upsample_1d_shape(outputs, self_, output_size)
        },
        upsample_nearest1d_backward_grad_input: |outputs, grad_output, output_size, input_size, _scales| {
            up_sample::upsample_1d_backward_shape(outputs, grad_output, output_size, input_size)
        },
        _upsample_nearest_exact1d_out: |outputs, self_, output_size, _scales| {
            up_sample::upsample_1d_shape(outputs, self_, output_size)
        },
        _upsample_nearest_exact1d_backward_grad_input: |outputs, grad_output, output_size, input_size, _scales| {
            up_sample::upsample_1d_backward_shape(outputs, grad_output, output_size, input_size)
        },
        upsample_linear1d_out: |outputs, self_, output_size, _align_corners, _scales| {
            up_sample::upsample_1d_shape(outputs, self_, output_size)
        },
        upsample_linear1d_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _scales| {
            up_sample::upsample_1d_backward_shape(outputs, grad_output, output_size, input_size)
        },
        upsample_nearest2d_out: |outputs, self_, output_size, _sh, _sw| {
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        upsample_nearest2d_backward_grad_input: |outputs, grad_output, output_size, input_size, _sh, _sw| {
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, true)
        },
        _upsample_nearest_exact2d_out: |outputs, self_, output_size, _sh, _sw| {
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        _upsample_nearest_exact2d_backward_grad_input: |outputs, grad_output, output_size, input_size, _sh, _sw| {
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, true)
        },
        upsample_bilinear2d_out: |outputs, self_, output_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        upsample_bilinear2d_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, true)
        },
        _upsample_bilinear2d_aa_out: |outputs, self_, output_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        _upsample_bilinear2d_aa_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, true)
        },
        upsample_bicubic2d_out: |outputs, self_, output_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        upsample_bicubic2d_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, false)
        },
        _upsample_bicubic2d_aa_out: |outputs, self_, output_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        _upsample_bicubic2d_aa_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _sh, _sw| {
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, false)
        },
        _upsample_lanczos2d_aa_out: |outputs, self_, output_size, _align_corners, _sh, _sw| {
            up_sample::check_lanczos_dispatch(self_)?;
            up_sample::upsample_2d_shape(outputs, self_, output_size)
        },
        _upsample_lanczos2d_aa_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _sh, _sw| {
            up_sample::check_lanczos_dispatch(grad_output)?;
            up_sample::upsample_2d_backward_shape(outputs, grad_output, output_size, input_size, false)
        },
        upsample_nearest3d_out: |outputs, self_, output_size, _sd, _sh, _sw| {
            up_sample::upsample_3d_shape(outputs, self_, output_size)
        },
        upsample_nearest3d_backward_grad_input: |outputs, grad_output, output_size, input_size, _sd, _sh, _sw| {
            up_sample::upsample_3d_backward_shape(outputs, grad_output, output_size, input_size)
        },
        _upsample_nearest_exact3d_out: |outputs, self_, output_size, _sd, _sh, _sw| {
            up_sample::upsample_3d_shape(outputs, self_, output_size)
        },
        _upsample_nearest_exact3d_backward_grad_input: |outputs, grad_output, output_size, input_size, _sd, _sh, _sw| {
            up_sample::upsample_3d_backward_shape(outputs, grad_output, output_size, input_size)
        },
        upsample_trilinear3d_out: |outputs, self_, output_size, _align_corners, _sd, _sh, _sw| {
            up_sample::upsample_3d_shape(outputs, self_, output_size)
        },
        upsample_trilinear3d_backward_grad_input: |outputs, grad_output, output_size, input_size, _align_corners, _sd, _sh, _sw| {
            up_sample::upsample_3d_backward_shape(outputs, grad_output, output_size, input_size)
        },
    }
    CompositeImplicitAutogradKernels {
        grid_sampler: grid_sampler::sample,
        affine_grid_generator_backward: affine_grid_generator::backward,
        thnn_conv2d: crate::ops::_slow_conv2d_forward::call,
        thnn_conv2d_out: crate::ops::_slow_conv2d_forward_output::call,
        slow_conv3d: crate::ops::slow_conv3d_forward::call,
        slow_conv3d_out: crate::ops::slow_conv3d_forward_output::call,
        conv_tbc_backward: convolution_tbc::conv_tbc_backward,
        _convolution_deprecated: convolution::_convolution_deprecated,
        _convolution_double_backward: convolution::_convolution_double_backward,
        _convolution_mode: convolution::_convolution_mode,
        adaptive_max_pool1d: pooling::adaptive_max_pool1d,
        adaptive_avg_pool1d: pooling::adaptive_avg_pool1d,
        adaptive_avg_pool2d: adaptive_average_pooling::adaptive_avg_pool2d,
        adaptive_avg_pool3d: adaptive_average_pooling::adaptive_avg_pool3d,
        conv_transpose1d: convolution::conv_transpose1d,
        conv_transpose2d: convolution::conv_transpose2d,
        conv3d: convolution::conv3d,
        conv3d_padding: convolution::conv3d_padding,
        conv_transpose3d: convolution::conv_transpose3d,
        conv1d: convolution::conv1d,
        conv1d_padding: convolution::conv1d_padding,
        conv2d: convolution::conv2d,
        conv2d_padding: convolution::conv2d_padding,
        avg_pool1d: pooling::avg_pool1d,
        max_pool1d: pooling::max_pool1d,
        max_pool1d_with_indices: pooling::max_pool1d_with_indices,
        max_pool3d: dilated_max_pool3d::max_pool3d,
        max_pool2d: pooling::max_pool2d,
        upsample_nearest1d_vec: up_sample::upsample_nearest1d_vec,
        _upsample_nearest_exact1d_vec: up_sample::_upsample_nearest_exact1d_vec,
        upsample_linear1d_vec: up_sample::upsample_linear1d_vec,
        upsample_nearest2d_vec: up_sample::upsample_nearest2d_vec,
        _upsample_nearest_exact2d_vec: up_sample::_upsample_nearest_exact2d_vec,
        upsample_bilinear2d_vec: up_sample::upsample_bilinear2d_vec,
        _upsample_bilinear2d_aa_vec: up_sample::_upsample_bilinear2d_aa_vec,
        upsample_bicubic2d_vec: up_sample::upsample_bicubic2d_vec,
        _upsample_bicubic2d_aa_vec: up_sample::_upsample_bicubic2d_aa_vec,
        _upsample_lanczos2d_aa_vec: up_sample::_upsample_lanczos2d_aa_vec,
        upsample_nearest3d_vec: up_sample::upsample_nearest3d_vec,
        _upsample_nearest_exact3d_vec: up_sample::_upsample_nearest_exact3d_vec,
        upsample_trilinear3d_vec: up_sample::upsample_trilinear3d_vec,
    }
    CompositeExplicitAutogradKernels {
        mkldnn_convolution: backend_convolution::mkldnn_convolution,
        _nnpack_spatial_convolution: backend_convolution::nnpack_spatial_convolution,
        _grid_sampler_2d_cpu_fallback: grid_sampler::forward::<2>,
        _grid_sampler_2d_cpu_fallback_backward: grid_sampler::fallback_backward,
        affine_grid_generator: affine_grid_generator::forward,
        pixel_shuffle: pixel_shuffle::pixel_shuffle,
        pixel_unshuffle: pixel_shuffle::pixel_unshuffle,
        conv_tbc: convolution_tbc::conv_tbc,
        _convolution: convolution::_convolution,
        convolution: convolution::convolution,
        convolution_backward: convolution::convolution_backward,
    }
    MetaKernels {
        grid_sampler_2d: grid_sampler::forward::<2>,
        grid_sampler_2d_backward: grid_sampler::backward::<2>,
        grid_sampler_3d: grid_sampler::forward::<3>,
        grid_sampler_3d_backward: grid_sampler::backward::<3>,

        fractional_max_pool3d_backward: fractional_max_pool::backward3,
        fractional_max_pool3d_backward_grad_input: fractional_max_pool::backward3_out,

        max_unpool2d: |x,i,size| max_unpooling::unpool::<2>(x,i,size,&[],&[]),
        max_unpool2d_out: |x,i,size,out| max_unpooling::write(max_unpooling::unpool::<2>(x,i,size,&[],&[])?,out),
        max_unpool3d: max_unpooling::unpool::<3>,
        max_unpool3d_out: |x,i,size,s,p,out| max_unpooling::write(max_unpooling::unpool::<3>(x,i,size,s,p)?,out),

        col2im: crate::native::im2col::col2im,
        col2im_out: crate::native::im2col::col2im_out,
        im2col: crate::native::im2col::im2col,
        im2col_out: crate::native::im2col::im2col_out,
        max_pool3d_with_indices: dilated_max_pool3d::with_indices,
        max_pool3d_with_indices_out: dilated_max_pool3d::out,
        max_pool3d_with_indices_backward: dilated_max_pool3d::backward,
        max_pool3d_with_indices_backward_grad_input: dilated_max_pool3d::backward_out,

        _slow_conv2d_forward: convolution::slow::forward::<2>,
        _slow_conv2d_forward_output: convolution::slow::forward_out::<2>,
        _slow_conv2d_backward: convolution::slow::backward,
        _slow_conv2d_backward_grad_input: convolution::slow::backward_out,
        slow_conv_dilated2d: convolution::slow::dilated::<2>,
        slow_conv_dilated3d: convolution::slow::dilated::<3>,
        slow_conv_transpose3d: convolution::slow::transpose3d,
        slow_conv_transpose3d_out: convolution::slow::transpose3d_out,
        slow_conv3d_forward: convolution::slow::forward::<3>,
        slow_conv3d_forward_output: convolution::slow::forward_out::<3>,
        pixel_shuffle: pixel_shuffle::pixel_shuffle,
        pixel_unshuffle: pixel_shuffle::pixel_unshuffle,
        _adaptive_avg_pool2d: |self_, output_size| {
            adaptive_average_pooling::_adaptive_avg_pool2d(self_, output_size, |_, _, _| Ok(()))
        },
        _adaptive_avg_pool2d_backward: |grad_output, self_| {
            let kernel = |_: &_, _: &_, _: &_| Ok(());
            adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad_output, self_, kernel)
        },
        adaptive_avg_pool2d_out: |self_, output_size, out| {
            let kernel = |_: &_, _: &_, _: &_| Ok(());
            adaptive_average_pooling::adaptive_avg_pool2d_out(self_, output_size, out, kernel)
        },
        _adaptive_avg_pool3d: |self_, output_size| {
            adaptive_average_pooling::_adaptive_avg_pool3d(self_, output_size, |_, _, _| Ok(()))
        },
        _adaptive_avg_pool3d_backward: |grad_output, self_| {
            adaptive_average_pooling::_adaptive_avg_pool3d_backward(grad_output, self_, |_, _, _| Ok(()))
        },
        adaptive_avg_pool3d_out: |self_, output_size, out| {
            adaptive_average_pooling::adaptive_avg_pool3d_out(self_, output_size, out, |_, _, _| Ok(()))
        },
        adaptive_avg_pool3d_backward_grad_input: |grad_output, self_, grad_input| {
            adaptive_average_pooling::adaptive_avg_pool3d_backward_out(
                grad_output,
                self_,
                grad_input,
                |_, _, _| Ok(()),
            )
        },
        convolution_backward_overrideable:
            |grad_output,
             input,
             weight,
             stride,
             padding,
             dilation,
             transposed,
             output_padding,
             groups,
             output_mask| {
                convolution::convolution_backward_overrideable(
                    grad_output,
                    input,
                    weight,
                    stride,
                    padding,
                    dilation,
                    transposed,
                    output_padding,
                    groups,
                    output_mask,
                    |_, _, _, _, _| Ok(()),
                )
            },
        convolution_overrideable: |input,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   transposed,
                                   output_padding,
                                   groups| {
            convolution::convolution_overrideable(
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                transposed,
                output_padding,
                groups,
                |_, _, _, _, _| Ok(()),
            )
        },
    }
}
