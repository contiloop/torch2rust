// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { convolution
    CpuKernels {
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
    }
}
