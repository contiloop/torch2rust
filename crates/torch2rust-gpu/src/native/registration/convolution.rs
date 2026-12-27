// SPDX-License-Identifier: BSD-3-Clause

#[path = "../Convolution.rs"]
mod convolution_kernels;
#[path = "../Pooling.rs"]
mod pooling_kernels;
#[path = "../UpSample.rs"]
mod upsample_kernels;

use aten::up_sample::{UpsampleMode, Upsampling};

kernel_family! { convolution
    GpuKernels {
        _mps_convolution: |x,w,b,p,s,d,groups| {
            aten::backend_convolution::mps_forward(x,w,b,p,None,s,d,groups)
        },
        _mps_convolution_transpose: |x,w,p,op,s,d,groups| {
            aten::backend_convolution::mps_forward(x,w,None,p,Some(op),s,d,groups)
        },
        mps_convolution_backward: |x,g,w,p,s,d,groups,mask| {
            // Convolution.mm returns an undefined third output, even with a bias.
            let (dx,dw,_) = torch2rust_aten::ops::convolution_backward::call(
                g,x,w,None,s,p,d,false,&[0],groups,[mask[0],mask[1],false],
            )?;
            Ok((dx,dw,None))
        },
        mps_convolution_transpose_backward: |x,g,w,p,op,s,d,groups,mask| {
            let (dx,dw,_) = torch2rust_aten::ops::convolution_backward::call(
                g,x,w,None,s,p,d,true,op,groups,[mask[0],mask[1],false],
            )?;
            Ok((dx,dw))
        },
        cudnn_affine_grid_generator: aten::cudnn::affine::<false>,
        cudnn_affine_grid_generator_backward: aten::cudnn::affine::<true>,
        cudnn_grid_sampler: aten::cudnn::sample,
        cudnn_grid_sampler_backward: aten::cudnn::sample_backward,
        cudnn_convolution: |x,w,p,s,d,groups,_,_,_| {
            aten::cudnn::convolution(x,w,p,s,d,groups,None,None,"cudnn_convolution")
        },
        cudnn_convolution_out: |x,w,p,s,d,groups,_,_,_,out| {
            aten::cudnn::convolution_out(x,w,p,s,d,groups,out)
        },
        cudnn_convolution_transpose: |x,w,p,op,s,d,groups,_,_,_| {
            aten::cudnn::convolution(x,w,p,s,d,groups,Some(op),None,"cudnn_convolution_transpose")
        },
        cudnn_convolution_relu: |x,w,b,s,p,d,groups| {
            let y=aten::cudnn::convolution(x,w,p,s,d,groups,None,b,"cudnn_convolution_relu")?;
            torch2rust_aten::ops::relu::call(&y)
        },
        cudnn_convolution_add_relu: aten::cudnn::add_relu,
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

        col2im: aten::im2col::col2im,
        col2im_out: aten::im2col::col2im_out,
        im2col: aten::im2col::im2col,
        im2col_out: aten::im2col::im2col_out,
        _slow_conv2d_forward: torch2rust_aten::native::convolution::slow::forward::<2>,
        _slow_conv2d_forward_output: torch2rust_aten::native::convolution::slow::forward_out::<2>,
        _slow_conv2d_backward: torch2rust_aten::native::convolution::slow::backward,
        _slow_conv2d_backward_grad_input: torch2rust_aten::native::convolution::slow::backward_out,
        slow_conv_dilated2d: torch2rust_aten::native::convolution::slow::dilated::<2>,
        slow_conv_dilated3d: torch2rust_aten::native::convolution::slow::dilated::<3>,
        slow_conv_transpose3d: torch2rust_aten::native::convolution::slow::transpose3d,
        slow_conv_transpose3d_out: torch2rust_aten::native::convolution::slow::transpose3d_out,
        _conv_depthwise2d: torch2rust_aten::native::convolution::slow::depthwise::<2>,
        _conv_depthwise2d_out: torch2rust_aten::native::convolution::slow::depthwise_out,
        conv_depthwise3d: torch2rust_aten::native::convolution::slow::depthwise::<3>,
        slow_conv_transpose2d_out: torch2rust_aten::native::convolution::slow::transpose2d_out,
        convolution_backward: aten::convolution::convolution_backward,
        convolution_overrideable: |x,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   t,
                                   out_pad,
                                   groups| {
            let kernel = convolution_kernels::convolution_kernel;
            aten::convolution::convolution_overrideable(
                x, weight, bias, stride, padding, dilation, t, out_pad, groups, kernel,
            )
        },
        convolution_backward_overrideable: |grad, x, w, stride, pad, dil, t, out_pad, g, mask| {
            let kernel = convolution_kernels::convolution_backward_kernel;
            aten::convolution::convolution_backward_overrideable(
                grad, x, w, stride, pad, dil, t, out_pad, g, mask, kernel,
            )
        },
        max_pool2d_with_indices_out: |x, size, stride, padding, dilation, _, out, indices| {
            let kernel = pooling_kernels::max_pool2d_kernel;
            aten::dilated_max_pool2d::max_pool2d_with_indices_out(
                x, size, stride, padding, dilation, out, indices, kernel,
            )
        },
        max_pool2d_with_indices_backward_grad_input:
            |grad, _, size, stride, padding, dilation, _, indices, out| {
                let params = Pool2dParams::new("max_pool2d", size, stride, padding, dilation)?;
                aten::dilated_max_pool2d::max_pool2d_with_indices_backward_out(
                    grad,
                    indices,
                    out,
                    |grad, indices, out| {
                        pooling_kernels::max_pool2d_backward_kernel(&params, grad, indices, out)
                    },
                )
            },
        adaptive_max_pool2d_out: torch2rust_aten::native::adaptive_max_pooling::out::<2>,
        adaptive_max_pool2d_backward_grad_input: torch2rust_aten::native::adaptive_max_pooling::backward::<2>,
        adaptive_max_pool3d_out: torch2rust_aten::native::adaptive_max_pooling::out::<3>,
        adaptive_max_pool3d_backward_grad_input: torch2rust_aten::native::adaptive_max_pooling::backward3_out,
        max_pool3d_with_indices: torch2rust_aten::native::dilated_max_pool3d::with_indices,
        max_pool3d_with_indices_out: torch2rust_aten::native::dilated_max_pool3d::out,
        max_pool3d_with_indices_backward: torch2rust_aten::native::dilated_max_pool3d::backward,
        max_pool3d_with_indices_backward_grad_input: torch2rust_aten::native::dilated_max_pool3d::backward_out,
        max_pool2d_backward: aten::pooling::max_pool2d_backward,
        avg_pool3d_out: |src,k,s,p,ceil,include,divisor,out| {
            torch2rust_aten::native::average_pool3d::run(src,k,s,p,include,divisor,out,|avg,x,y|pooling_kernels::average_volume(avg,x,y,ceil,false))
        },
        avg_pool3d_backward_grad_input: |src, _input,k,s,p,ceil,include,divisor,out| {
            torch2rust_aten::native::average_pool3d::run(src,k,s,p,include,divisor,out,|avg,x,y|pooling_kernels::average_volume(avg,x,y,ceil,true))
        },
        avg_pool2d_out: |x, kh, kw, dh, dw, padh, padw, _, include, divisor, out| {
            let (size, stride, padding) = ([kh, kw], [dh, dw], [padh, padw]);
            let kernel = pooling_kernels::avg_pool2d_kernel;
            aten::average_pool2d::avg_pool2d_out(
                x, size, stride, padding, include, divisor, out, kernel,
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
            let kernel = pooling_kernels::avg_pool2d_backward_kernel;
            aten::average_pool2d::avg_pool2d_backward_out(
                grad, x, size, stride, padding, include, divisor, out, kernel,
            )
        },
        adaptive_avg_pool2d_out: |x, size, out| {
            let kernel = pooling_kernels::avg_pool2d_kernel;
            aten::adaptive_average_pooling::adaptive_avg_pool2d_out(x, size, out, kernel)
        },
        _adaptive_avg_pool2d: |x, size| {
            let kernel = pooling_kernels::avg_pool2d_kernel;
            aten::adaptive_average_pooling::_adaptive_avg_pool2d(x, size, kernel)
        },
        _adaptive_avg_pool2d_backward: |grad, x| {
            let kernel = pooling_kernels::avg_pool2d_backward_kernel;
            aten::adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad, x, kernel)
        },
        adaptive_avg_pool3d_out: |x, size, out| {
            aten::adaptive_average_pooling::adaptive_avg_pool3d_out(x, size, out, upsample_kernels::average_kernel)
        },
        _adaptive_avg_pool3d: |x, size| {
            aten::adaptive_average_pooling::_adaptive_avg_pool3d(x, size, upsample_kernels::average_kernel)
        },
        adaptive_avg_pool3d_backward_grad_input: |grad, x, out| {
            aten::adaptive_average_pooling::adaptive_avg_pool3d_backward_out(grad, x, out, upsample_kernels::average_backward_kernel)
        },
        _adaptive_avg_pool3d_backward: |grad, x| {
            aten::adaptive_average_pooling::_adaptive_avg_pool3d_backward(grad, x, upsample_kernels::average_backward_kernel)
        },
        upsample_nearest1d_out: |x, _, s, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[s]);
            upsample_kernels::upsample_kernel(&own, "upsample_nearest1d", x, out)
        },
        upsample_nearest1d_backward_grad_input: |grad, _, _, s, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[s]);
            upsample_kernels::upsample_backward_kernel(&own, "upsample_nearest1d_backward", grad, out)
        },
        _upsample_nearest_exact1d_out: |x, _, s, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[s]);
            upsample_kernels::upsample_kernel(&own, "_upsample_nearest_exact1d", x, out)
        },
        _upsample_nearest_exact1d_backward_grad_input: |grad, _, _, s, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[s]);
            upsample_kernels::upsample_backward_kernel(&own, "_upsample_nearest_exact1d_backward", grad, out)
        },
        upsample_linear1d_out: |x, _, ac, s, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[s]);
            upsample_kernels::upsample_kernel(&own, "upsample_linear1d", x, out)
        },
        upsample_linear1d_backward_grad_input: |grad, _, _, ac, s, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[s]);
            upsample_kernels::upsample_backward_kernel(&own, "upsample_linear1d_backward", grad, out)
        },
        upsample_nearest2d_out: |x, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[h, w]);
            upsample_kernels::upsample_kernel(&own, "upsample_nearest2d", x, out)
        },
        upsample_nearest2d_backward_grad_input: |grad, _, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "upsample_nearest2d_backward", grad, out)
        },
        _upsample_nearest_exact2d_out: |x, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[h, w]);
            upsample_kernels::upsample_kernel(&own, "_upsample_nearest_exact2d", x, out)
        },
        _upsample_nearest_exact2d_backward_grad_input: |grad, _, _, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "_upsample_nearest_exact2d_backward", grad, out)
        },
        upsample_bilinear2d_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[h, w]);
            upsample_kernels::upsample_kernel(&own, "upsample_bilinear2d", x, out)
        },
        upsample_bilinear2d_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "upsample_bilinear2d_backward", grad, out)
        },
        upsample_bicubic2d_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Cubic, ac, &[h, w]);
            upsample_kernels::upsample_kernel(&own, "upsample_bicubic2d", x, out)
        },
        upsample_bicubic2d_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Cubic, ac, &[h, w]);
            aten::up_sample::bicubic_backward_out(grad, out, |out| {
                upsample_kernels::upsample_backward_kernel(&own, "upsample_bicubic2d_backward", grad, out)
            })
        },
        _upsample_bilinear2d_aa_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LinearAA, ac, &[h, w]);
            aten::up_sample::bilinear_aa_out(x, out, |out| {
                upsample_kernels::upsample_kernel(&own, "_upsample_bilinear2d_aa", x, out)
            })
        },
        _upsample_bilinear2d_aa_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LinearAA, ac, &[h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "_upsample_bilinear2d_aa_backward", grad, out)
        },
        _upsample_bicubic2d_aa_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::CubicAA, ac, &[h, w]);
            upsample_kernels::upsample_kernel(&own, "_upsample_bicubic2d_aa", x, out)
        },
        _upsample_bicubic2d_aa_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::CubicAA, ac, &[h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "_upsample_bicubic2d_aa_backward", grad, out)
        },
        _upsample_lanczos2d_aa_out: |x, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LanczosAA, ac, &[h, w]);
            upsample_kernels::upsample_kernel(&own, "_upsample_lanczos2d_aa", x, out)
        },
        _upsample_lanczos2d_aa_backward_grad_input: |grad, _, _, ac, h, w, out| {
            let own = Upsampling::new(UpsampleMode::LanczosAA, ac, &[h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "_upsample_lanczos2d_aa_backward", grad, out)
        },
        upsample_nearest3d_out: |x, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[d, h, w]);
            upsample_kernels::upsample_kernel(&own, "upsample_nearest3d", x, out)
        },
        upsample_nearest3d_backward_grad_input: |grad, _, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Nearest, false, &[d, h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "upsample_nearest3d_backward", grad, out)
        },
        _upsample_nearest_exact3d_out: |x, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[d, h, w]);
            upsample_kernels::upsample_kernel(&own, "_upsample_nearest_exact3d", x, out)
        },
        _upsample_nearest_exact3d_backward_grad_input: |grad, _, _, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::NearestExact, false, &[d, h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "_upsample_nearest_exact3d_backward", grad, out)
        },
        upsample_trilinear3d_out: |x, _, ac, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[d, h, w]);
            upsample_kernels::upsample_kernel(&own, "upsample_trilinear3d", x, out)
        },
        upsample_trilinear3d_backward_grad_input: |grad, _, _, ac, d, h, w, out| {
            let own = Upsampling::new(UpsampleMode::Linear, ac, &[d, h, w]);
            upsample_kernels::upsample_backward_kernel(&own, "upsample_trilinear3d_backward", grad, out)
        },
    }
}
