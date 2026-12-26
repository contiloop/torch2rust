// SPDX-License-Identifier: BSD-3-Clause

#[path = "../Convolution.rs"]
mod convolution_kernels;
#[path = "../Pooling.rs"]
mod pooling_kernels;

kernel_family! { convolution
    GpuKernels {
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
    }
}
