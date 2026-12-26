// SPDX-License-Identifier: BSD-3-Clause

/// The output of `max_pool2d`, or a pair with the places of the largest elements.
fn max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size = |i: usize, default: Size<2>| Optional::read(r, i, default).map(Size::each);
    let kernel_size =
        Size::<2>::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
    let stride = size(2, kernel_size)?;
    let (padding, dilation) = (size(3, Size::All(0))?, size(4, Size::All(1))?);
    let ceil_mode = Optional::read(r, 5, false)?;
    let kernel_size = kernel_size.each();
    if Optional::read(r, 6, false)? {
        let opts = MaxPool2dWithIndicesOpts {
            stride: stride.into(),
            padding: padding.into(),
            dilation: dilation.into(),
            ceil_mode,
        };
        return r.call(|| functional::try_max_pool2d_with_indices_opts(&input, kernel_size, opts));
    }
    let opts = MaxPool2dOpts {
        stride: stride.into(),
        padding: padding.into(),
        dilation: dilation.into(),
        ceil_mode,
    };
    r.call(|| functional::try_max_pool2d_opts(&input, kernel_size, opts))
}

fn adaptive_avg_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size = OutputSize::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
    r.call(|| functional::try_adaptive_avg_pool2d(&input, size))
}

fn convolution_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"max_pool2d",
            [
                "max_pool2d(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool2d,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
        binding!(
            Torch,
            c"adaptive_avg_pool2d",
            ["adaptive_avg_pool2d(Tensor input, PyObject* output_size)"],
            adaptive_avg_pool2d,
            "The means of as many windows as the output shall have elements."
        ),
    ]
}
