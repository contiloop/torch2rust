// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::native::up_sample::{UpsampleMode, Upsampling};

kernel_family! { convolution
    CpuKernels {
        grid_sampler_2d: torch2rust_aten::native::grid_sampler::forward::<2>,
        grid_sampler_2d_backward: torch2rust_aten::native::grid_sampler::backward::<2>,
        grid_sampler_3d: torch2rust_aten::native::grid_sampler::forward::<3>,
        grid_sampler_3d_backward: torch2rust_aten::native::grid_sampler::backward::<3>,

        fractional_max_pool2d_output: torch2rust_aten::native::fractional_max_pool::out::<2>,
        fractional_max_pool2d_backward_grad_input: |g,x,_,_,i,out| {
            torch2rust_aten::native::adaptive_max_pooling::backward::<2>(g,x,i,out)
        },
        fractional_max_pool3d_output: |x,kt,kh,kw,ot,oh,ow,samples,_,_,_,_,_,y,i| {
            torch2rust_aten::native::fractional_max_pool::out::<3>(x,&[kt,kh,kw],&[ot,oh,ow],samples,y,i)
        },
        fractional_max_pool3d_backward: torch2rust_aten::native::fractional_max_pool::backward3,
        fractional_max_pool3d_backward_grad_input: torch2rust_aten::native::fractional_max_pool::backward3_out,

        max_unpool2d: |x,i,size| torch2rust_aten::native::max_unpooling::unpool::<2>(x,i,size,&[],&[]),
        max_unpool2d_out: |x,i,size,out| torch2rust_aten::native::max_unpooling::write(torch2rust_aten::native::max_unpooling::unpool::<2>(x,i,size,&[],&[])?,out),
        max_unpool3d: torch2rust_aten::native::max_unpooling::unpool::<3>,
        max_unpool3d_out: |x,i,size,s,p,out| torch2rust_aten::native::max_unpooling::write(torch2rust_aten::native::max_unpooling::unpool::<3>(x,i,size,s,p)?,out),

        col2im: torch2rust_aten::native::im2col::col2im,
        col2im_out: torch2rust_aten::native::im2col::col2im_out,
        im2col: torch2rust_aten::native::im2col::im2col,
        im2col_out: torch2rust_aten::native::im2col::im2col_out,
        _slow_conv2d_forward: torch2rust_aten::native::convolution::slow::forward::<2>,
        _slow_conv2d_forward_output: torch2rust_aten::native::convolution::slow::forward_out::<2>,
        _slow_conv2d_backward: torch2rust_aten::native::convolution::slow::backward,
        _slow_conv2d_backward_grad_input: torch2rust_aten::native::convolution::slow::backward_out,
        slow_conv_dilated2d: torch2rust_aten::native::convolution::slow::dilated::<2>,
        slow_conv_dilated3d: torch2rust_aten::native::convolution::slow::dilated::<3>,
        slow_conv_transpose3d: torch2rust_aten::native::convolution::slow::transpose3d,
        slow_conv_transpose3d_out: torch2rust_aten::native::convolution::slow::transpose3d_out,
        slow_conv3d_forward: torch2rust_aten::native::convolution::slow::forward::<3>,
        slow_conv3d_forward_output: torch2rust_aten::native::convolution::slow::forward_out::<3>,
        slow_conv_transpose2d_out: torch2rust_aten::native::convolution::slow::transpose2d_out,
        pixel_shuffle: torch2rust_aten::native::pixel_shuffle::pixel_shuffle,
        pixel_unshuffle: torch2rust_aten::native::pixel_shuffle::pixel_unshuffle,
        // Images.
        convolution_overrideable: |input,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   t,
                                   out_pad,
                                   g| {
            let kernel = images::convolution;
            convolution::convolution_overrideable(
                input, weight, bias, stride, padding, dilation, t, out_pad, g, kernel,
            )
        },
        convolution_backward_overrideable: |grad,
                                            x,
                                            weight,
                                            stride,
                                            pad,
                                            dilation,
                                            t,
                                            out_pad,
                                            g,
                                            mask| {
            let kernel = images::convolution_backward;
            convolution::convolution_backward_overrideable(
                grad, x, weight, stride, pad, dilation, t, out_pad, g, mask, kernel,
            )
        },
        max_pool2d_with_indices_out: |x, size, stride, padding, dilation, _, out, indices| {
            let kernel = images::max_pool;
            dilated_max_pool2d::max_pool2d_with_indices_out(
                x, size, stride, padding, dilation, out, indices, kernel,
            )
        },
        max_pool2d_with_indices_backward_grad_input: |grad, _, _, _, _, _, _, indices, out| {
            let kernel = images::max_pool_backward;
            dilated_max_pool2d::max_pool2d_with_indices_backward_out(grad, indices, out, kernel)
        },
        adaptive_max_pool2d_out: torch2rust_aten::native::adaptive_max_pooling::out::<2>,
        adaptive_max_pool2d_backward_grad_input: torch2rust_aten::native::adaptive_max_pooling::backward::<2>,
        adaptive_max_pool3d_out: torch2rust_aten::native::adaptive_max_pooling::out::<3>,
        adaptive_max_pool3d_backward_grad_input: torch2rust_aten::native::adaptive_max_pooling::backward::<3>,
        max_pool3d_with_indices: torch2rust_aten::native::dilated_max_pool3d::with_indices,
        max_pool3d_with_indices_out: torch2rust_aten::native::dilated_max_pool3d::out,
        max_pool3d_with_indices_backward: torch2rust_aten::native::dilated_max_pool3d::backward,
        max_pool3d_with_indices_backward_grad_input: torch2rust_aten::native::dilated_max_pool3d::backward_out,
        avg_pool3d_out: |src,k,s,p,_,include,divisor,out| {
            torch2rust_aten::native::average_pool3d::run(src,k,s,p,include,divisor,out,images::average_pool)
        },
        avg_pool3d_backward_grad_input: |src, _input,k,s,p,_,include,divisor,out| {
            torch2rust_aten::native::average_pool3d::run(src,k,s,p,include,divisor,out,images::average_pool_backward)
        },
        avg_pool2d_out: |x, kh, kw, dh, dw, padh, padw, _, count_include_pad, divisor, out| {
            let (size, stride, padding) = ([kh, kw], [dh, dw], [padh, padw]);
            let kernel = images::average_pool;
            average_pool2d::avg_pool2d_out(
                x,
                size,
                stride,
                padding,
                count_include_pad,
                divisor,
                out,
                kernel,
            )
        },
        avg_pool2d_backward_grad_input: |grad,
                                         x,
                                         size,
                                         stride,
                                         padding,
                                         _,
                                         include,
                                         divisor,
                                         out| {
            let kernel = images::average_pool_backward;
            average_pool2d::avg_pool2d_backward_out(
                grad, x, size, stride, padding, include, divisor, out, kernel,
            )
        },
        adaptive_avg_pool2d_out: |x, size, out| {
            adaptive_average_pooling::adaptive_avg_pool2d_out(x, size, out, images::average_pool)
        },
        _adaptive_avg_pool2d: |x, size| {
            adaptive_average_pooling::_adaptive_avg_pool2d(x, size, images::average_pool)
        },
        _adaptive_avg_pool2d_backward: |grad, x| {
            let kernel = images::average_pool_backward;
            adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad, x, kernel)
        },
        adaptive_avg_pool3d_out: |x, size, out| {
            adaptive_average_pooling::adaptive_avg_pool3d_out(x, size, out, images::average_pool)
        },
        _adaptive_avg_pool3d: |x, size| {
            adaptive_average_pooling::_adaptive_avg_pool3d(x, size, images::average_pool)
        },
        adaptive_avg_pool3d_backward_grad_input: |grad, x, out| {
            adaptive_average_pooling::adaptive_avg_pool3d_backward_out(grad, x, out, images::average_pool_backward)
        },
        _adaptive_avg_pool3d_backward: |grad, x| {
            adaptive_average_pooling::_adaptive_avg_pool3d_backward(grad, x, images::average_pool_backward)
        },
        upsample_nearest1d_out: |x, _, s, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[s]);
            images::upsample(&own, "upsample_nearest1d", x, out)
        },
        upsample_nearest1d_backward_grad_input: |grad, _, _, s, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[s]);
            images::upsample_backward(&own, "upsample_nearest1d_backward", grad, out)
        },
        _upsample_nearest_exact1d_out: |x, _, s, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[s]);
            images::upsample(&own, "_upsample_nearest_exact1d", x, out)
        },
        _upsample_nearest_exact1d_backward_grad_input: |grad, _, _, s, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[s]);
            images::upsample_backward(&own, "_upsample_nearest_exact1d_backward", grad, out)
        },
        upsample_linear1d_out: |x, _, ac, s, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[s]);
            images::upsample(&own, "upsample_linear1d", x, out)
        },
        upsample_linear1d_backward_grad_input: |grad, _, _, ac, s, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[s]);
            images::upsample_backward(&own, "upsample_linear1d_backward", grad, out)
        },
        upsample_nearest2d_out: |x, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[h, w]);
            images::upsample(&own, "upsample_nearest2d", x, out)
        },
        upsample_nearest2d_backward_grad_input: |grad, _, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[h, w]);
            images::upsample_backward(&own, "upsample_nearest2d_backward", grad, out)
        },
        _upsample_nearest_exact2d_out: |x, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[h, w]);
            images::upsample(&own, "_upsample_nearest_exact2d", x, out)
        },
        _upsample_nearest_exact2d_backward_grad_input: |grad, _, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[h, w]);
            images::upsample_backward(&own, "_upsample_nearest_exact2d_backward", grad, out)
        },
        upsample_bilinear2d_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[h, w]);
            images::upsample(&own, "upsample_bilinear2d", x, out)
        },
        upsample_bilinear2d_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[h, w]);
            images::upsample_backward(&own, "upsample_bilinear2d_backward", grad, out)
        },
        upsample_bicubic2d_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Cubic, ac, &[h, w]);
            images::upsample(&own, "upsample_bicubic2d", x, out)
        },
        upsample_bicubic2d_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Cubic, ac, &[h, w]);
            torch2rust_aten::native::up_sample::bicubic_backward_out(grad, out, |out| {
                images::upsample_backward(&own, "upsample_bicubic2d_backward", grad, out)
            })
        },
        _upsample_bilinear2d_aa_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LinearAA, ac, &[h, w]);
            torch2rust_aten::native::up_sample::bilinear_aa_out(x, out, |out| {
                images::upsample(&own, "_upsample_bilinear2d_aa", x, out)
            })
        },
        _upsample_bilinear2d_aa_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LinearAA, ac, &[h, w]);
            images::upsample_backward(&own, "_upsample_bilinear2d_aa_backward", grad, out)
        },
        _upsample_bicubic2d_aa_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::CubicAA, ac, &[h, w]);
            images::upsample(&own, "_upsample_bicubic2d_aa", x, out)
        },
        _upsample_bicubic2d_aa_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::CubicAA, ac, &[h, w]);
            images::upsample_backward(&own, "_upsample_bicubic2d_aa_backward", grad, out)
        },
        _upsample_lanczos2d_aa_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LanczosAA, ac, &[h, w]);
            images::upsample(&own, "_upsample_lanczos2d_aa", x, out)
        },
        _upsample_lanczos2d_aa_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LanczosAA, ac, &[h, w]);
            images::upsample_backward(&own, "_upsample_lanczos2d_aa_backward", grad, out)
        },
        upsample_nearest3d_out: |x, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[d, h, w]);
            images::upsample(&own, "upsample_nearest3d", x, out)
        },
        upsample_nearest3d_backward_grad_input: |grad, _, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[d, h, w]);
            images::upsample_backward(&own, "upsample_nearest3d_backward", grad, out)
        },
        _upsample_nearest_exact3d_out: |x, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[d, h, w]);
            images::upsample(&own, "_upsample_nearest_exact3d", x, out)
        },
        _upsample_nearest_exact3d_backward_grad_input: |grad, _, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[d, h, w]);
            images::upsample_backward(&own, "_upsample_nearest_exact3d_backward", grad, out)
        },
        upsample_trilinear3d_out: |x, _, ac, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[d, h, w]);
            images::upsample(&own, "upsample_trilinear3d", x, out)
        },
        upsample_trilinear3d_backward_grad_input: |grad, _, _, ac, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[d, h, w]);
            images::upsample_backward(&own, "upsample_trilinear3d_backward", grad, out)
        },
    }
}
