// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { convolution
    CpuKernels {
        // Images.
        convolution_overrideable: |x,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   t,
                                   out_pad,
                                   groups| {
            let kernel = convolution_kernel;
            convolution::convolution_overrideable(
                x, weight, bias, stride, padding, dilation, t, out_pad, groups, kernel,
            )
        },
        convolution_backward_overrideable: |grad, x, w, stride, pad, dil, t, out_pad, g, mask| {
            let kernel = convolution_backward_kernel;
            convolution::convolution_backward_overrideable(
                grad, x, w, stride, pad, dil, t, out_pad, g, mask, kernel,
            )
        },
        max_pool2d_with_indices_out: |x, size, stride, padding, dilation, _, out, indices| {
            let kernel = max_pool2d_kernel_impl;
            dilated_max_pool2d::max_pool2d_with_indices_out(
                x, size, stride, padding, dilation, out, indices, kernel,
            )
        },
        max_pool2d_with_indices_backward_grad_input: |grad, _, _, _, _, _, _, indices, out| {
            let kernel = max_pool2d_backward_kernel_impl;
            dilated_max_pool2d::max_pool2d_with_indices_backward_out(grad, indices, out, kernel)
        },
        avg_pool2d_out: |x, kh, kw, dh, dw, padh, padw, _, include, divisor, out| {
            let (size, stride, padding) = ([kh, kw], [dh, dw], [padh, padw]);
            let kernel = avg_pool2d_kernel_impl;
            average_pool2d::avg_pool2d_out(x, size, stride, padding, include, divisor, out, kernel)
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
            let kernel = avg_pool2d_backward_kernel_impl;
            average_pool2d::avg_pool2d_backward_out(
                grad, x, size, stride, padding, include, divisor, out, kernel,
            )
        },
        adaptive_avg_pool2d_out: |x, size, out| {
            adaptive_average_pooling::adaptive_avg_pool2d_out(x, size, out, avg_pool2d_kernel_impl)
        },
        _adaptive_avg_pool2d: |x, size| {
            adaptive_average_pooling::_adaptive_avg_pool2d(x, size, avg_pool2d_kernel_impl)
        },
        _adaptive_avg_pool2d_backward: |grad, x| {
            let kernel = avg_pool2d_backward_kernel_impl;
            adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad, x, kernel)
        },
    }
}
