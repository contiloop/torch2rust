// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { convolution
    ShapeFunctions {
        avg_pool2d_backward_grad_input: average_pool2d::avg_pool2d_backward_shape,
        avg_pool2d_out: average_pool2d::avg_pool2d_shape,
        max_pool2d_with_indices_backward_grad_input:
            dilated_max_pool2d::max_pool2d_with_indices_backward_shape,
        max_pool2d_with_indices_out: dilated_max_pool2d::max_pool2d_with_indices_shape,
    }
    CompositeImplicitAutogradKernels {
        _convolution_deprecated: convolution::_convolution_deprecated,
        _convolution_double_backward: convolution::_convolution_double_backward,
        _convolution_mode: convolution::_convolution_mode,
        adaptive_avg_pool2d: adaptive_average_pooling::adaptive_avg_pool2d,
        conv1d: convolution::conv1d,
        conv1d_padding: convolution::conv1d_padding,
        conv2d: convolution::conv2d,
        conv2d_padding: convolution::conv2d_padding,
        max_pool2d: pooling::max_pool2d,
    }
    CompositeExplicitAutogradKernels {
        _convolution: convolution::_convolution,
        convolution: convolution::convolution,
        convolution_backward: convolution::convolution_backward,
    }
    MetaKernels {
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
