// SPDX-License-Identifier: BSD-3-Clause

macro_rules! max_pool_binding {
    ($name:ident,$n:literal,$indices:literal,$opts:ident,$pair_opts:ident,$single:ident,$pair:ident) => {
        /// The output of `max_pool2d`, or a pair with the places of the largest elements.
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let input = r.tensor(0)?;
            let size = |i: usize, default: Size<$n>| Optional::read(r, i, default).map(Size::each);
            let kernel_size =
                Size::<$n>::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
            let stride = size(2, kernel_size)?;
            let (padding, dilation) = (size(3, Size::All(0))?, size(4, Size::All(1))?);
            let ceil_mode = Optional::read(r, 5, false)?;
            let kernel_size = kernel_size.each();
            if $indices || Optional::read(r, 6, false)? {
                let opts = functional::$pair_opts {
                    stride: stride.into(),
                    padding: padding.into(),
                    dilation: dilation.into(),
                    ceil_mode,
                };
                return r.call(|| functional::$pair(&input, kernel_size, opts));
            }
            let opts = functional::$opts {
                stride: stride.into(),
                padding: padding.into(),
                dilation: dilation.into(),
                ceil_mode,
            };
            r.call(|| functional::$single(&input, kernel_size, opts))
        }
    };
}
max_pool_binding!(
    max_pool3d,
    3,
    false,
    MaxPool3dOpts,
    MaxPool3dWithIndicesOpts,
    try_max_pool3d_opts,
    try_max_pool3d_with_indices_opts
);
max_pool_binding!(
    max_pool3d_with_indices,
    3,
    true,
    MaxPool3dOpts,
    MaxPool3dWithIndicesOpts,
    try_max_pool3d_opts,
    try_max_pool3d_with_indices_opts
);
max_pool_binding!(
    max_pool1d,
    1,
    false,
    MaxPool1dOpts,
    MaxPool1dWithIndicesOpts,
    try_max_pool1d_opts,
    try_max_pool1d_with_indices_opts
);
max_pool_binding!(
    max_pool1d_with_indices,
    1,
    true,
    MaxPool1dOpts,
    MaxPool1dWithIndicesOpts,
    try_max_pool1d_opts,
    try_max_pool1d_with_indices_opts
);
max_pool_binding!(
    max_pool2d,
    2,
    false,
    MaxPool2dOpts,
    MaxPool2dWithIndicesOpts,
    try_max_pool2d_opts,
    try_max_pool2d_with_indices_opts
);
max_pool_binding!(
    max_pool2d_with_indices,
    2,
    true,
    MaxPool2dOpts,
    MaxPool2dWithIndicesOpts,
    try_max_pool2d_opts,
    try_max_pool2d_with_indices_opts
);
fn adaptive_avg_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size = OutputSize::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
    r.call(|| functional::try_adaptive_avg_pool2d(&input, size))
}

fn adaptive_avg_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size = Size::<1>::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
    r.call(|| functional::try_adaptive_avg_pool1d(&input, size.each()[0]))
}

fn adaptive_avg_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let obj = r.required(1)?;
    let size: [Option<i64>; 3] = if let Ok(t) = obj.cast::<pyo3::types::PyTuple>() {
        if t.len() == 3 {
            let mut arr = [None; 3];
            for (i, item) in t.iter().enumerate() {
                arr[i] = Option::<i64>::from_object(&item).map_err(|e| r.explain(1, e))?;
            }
            arr
        } else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "adaptive_avg_pool3d: output_size must be 3",
            ));
        }
    } else if let Ok(l) = obj.cast::<pyo3::types::PyList>() {
        if l.len() == 3 {
            let mut arr = [None; 3];
            for (i, item) in l.iter().enumerate() {
                arr[i] = Option::<i64>::from_object(&item).map_err(|e| r.explain(1, e))?;
            }
            arr
        } else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "adaptive_avg_pool3d: output_size must be 3",
            ));
        }
    } else {
        let v = Option::<i64>::from_object(&obj).map_err(|e| r.explain(1, e))?;
        [v, v, v]
    };
    r.call(|| functional::try_adaptive_avg_pool3d(&input, size))
}

fn interpolate<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size: Option<functional::InterpolateSize> = Optional::read(r, 1, None)?;
    let scale_factor: Option<functional::ScaleFactor> = Optional::read(r, 2, None)?;
    let mode: functional::InterpolateMode =
        Optional::read(r, 3, functional::InterpolateMode::Nearest)?;
    let align_corners: Option<bool> = Optional::read(r, 4, None)?;
    let recompute_scale_factor: Option<bool> = Optional::read(r, 5, None)?;
    let antialias: bool = Optional::read(r, 6, false)?;
    let opts = functional::InterpolateOpts {
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        antialias,
    };
    r.call(|| functional::try_interpolate(&input, opts))
}

fn upsample<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size: Option<functional::InterpolateSize> = Optional::read(r, 1, None)?;
    let scale_factor: Option<functional::ScaleFactor> = Optional::read(r, 2, None)?;
    let mode: functional::InterpolateMode =
        Optional::read(r, 3, functional::InterpolateMode::Nearest)?;
    let align_corners: Option<bool> = Optional::read(r, 4, None)?;
    r.call(|| functional::try_upsample(&input, size, scale_factor, mode, align_corners))
}

fn upsample_nearest<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size: Option<functional::InterpolateSize> = Optional::read(r, 1, None)?;
    let scale_factor: Option<functional::ScaleFactor> = Optional::read(r, 2, None)?;
    r.call(|| functional::try_upsample_nearest(&input, size, scale_factor))
}

fn upsample_bilinear<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size: Option<functional::InterpolateSize> = Optional::read(r, 1, None)?;
    let scale_factor: Option<functional::ScaleFactor> = Optional::read(r, 2, None)?;
    r.call(|| functional::try_upsample_bilinear(&input, size, scale_factor))
}

fn adaptive_max_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let size = OutputSize::<1>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    if Optional::read(r, 2, false)? {
        return r.call(|| functional::try_adaptive_max_pool1d_with_indices(&x, size));
    }
    r.call(|| functional::try_adaptive_max_pool1d(&x, size))
}

fn adaptive_max_pool1d_with_indices<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let size = OutputSize::<1>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    r.call(|| functional::try_adaptive_max_pool1d_with_indices(&x, size))
}

fn adaptive_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let size = OutputSize::<2>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    if Optional::read(r, 2, false)? {
        return r.call(|| functional::try_adaptive_max_pool2d_with_indices(&x, size));
    }
    r.call(|| functional::try_adaptive_max_pool2d(&x, size))
}

fn adaptive_max_pool2d_with_indices<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let size = OutputSize::<2>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    r.call(|| functional::try_adaptive_max_pool2d_with_indices(&x, size))
}

fn adaptive_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let size = OutputSize::<3>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    if Optional::read(r, 2, false)? {
        return r.call(|| functional::try_adaptive_max_pool3d_with_indices(&x, size));
    }
    r.call(|| functional::try_adaptive_max_pool3d(&x, size))
}

fn adaptive_max_pool3d_with_indices<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let size = OutputSize::<3>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    r.call(|| functional::try_adaptive_max_pool3d_with_indices(&x, size))
}

fn max_unpool<'py, const N: usize>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (x, i) = (r.tensor(0)?, r.tensor(1)?);
    let k = Size::<N>::from_object(&r.required(2)?).map_err(|e| r.explain(2, e))?;
    let s = Optional::read(r, 3, k)?;
    let p = Optional::read(r, 4, Size::<N>::All(0))?;
    let size: Option<Vec<i64>> = Optional::read(r, 5, None)?;
    r.call(|| functional::try_max_unpool(&x, &i, k.each(), s.each(), p.each(), size.as_deref()))
}

fn fractional_pool<'py, const N: usize, const PAIR: bool>(
    r: &PythonArgs<'_, 'py>,
) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let k = Size::<N>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    let size = Optional::read(r, 2, None)?;
    let ratio: Option<functional::ScaleFactor> = Optional::read(r, 3, None)?;
    if N == 2 && size.is_none() && matches!(ratio, Some(functional::ScaleFactor::Single(_))) {
        return Err(pyo3::exceptions::PyTypeError::new_err("object of type 'float' has no len()"));
    }
    let pair = Optional::read(r, 4, false)?;
    let samples = r.optional_tensor(5)?;
    let run =
        || functional::try_fractional_max_pool(&x, k, size, ratio.as_ref(), samples.as_deref());
    if PAIR || pair { r.call(run) } else { r.call(|| run().map(|p| p.0)) }
}

fn grid_align(r: &PythonArgs, index: usize) -> PyResult<bool> {
    if let Some(align) = Optional::read(r, index, None)? {
        return Ok(align);
    }
    warn(
        r.py(),
        "Default grid_sample and affine_grid behavior has changed to align_corners=False since 1.3.0. Please specify align_corners=True if the old behavior is desired. See the documentation of grid_sample for details.",
    )?;
    Ok(false)
}

fn affine_grid<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let theta = r.tensor(0)?;
    let size = Vec::<i64>::from_object(&r.required(1)?).map_err(|e| r.explain(1, e))?;
    let align = grid_align(r, 2)?;
    if align && matches!(size.len(), 4 | 5) && size[2..].iter().min() == Some(&1) {
        warn(
            r.py(),
            "Since version 1.3.0, affine_grid behavior has changed for unit-size grids when align_corners=True. This is not an intended use case of affine_grid. See the documentation of affine_grid for details.",
        )?;
    }
    r.call(|| functional::try_affine_grid(&theta, &size, align))
}

fn grid_sample<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let grid = r.tensor(1)?;
    let mode = Optional::read(r, 2, "bilinear".to_owned())?;
    let padding = Optional::read(r, 3, "zeros".to_owned())?;
    let align = grid_align(r, 4)?;
    r.call(|| functional::try_grid_sample(&input, &grid, &mode, &padding, align))
}


fn fold<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let output = Size::<2>::from_object(&r.required(1)?)?;
    let kernel = Size::<2>::from_object(&r.required(2)?)?;
    let opts = Options::read(r, 3)?;
    r.call(|| functional::try_fold_opts(&input, output, kernel, opts))
}

fn unfold<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let kernel = Size::<2>::from_object(&r.required(1)?)?;
    let opts = Options::read(r, 2)?;
    r.call(|| functional::try_unfold_opts(&input, kernel, opts))
}

fn lp_pool<'py, const N: usize>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.tensor(0)?;
    let p = r.get::<torch2rust_c10::Scalar>(1)?;
    let kernel = Size::<N>::from_object(&r.required(2)?).map_err(|e| r.explain(2, e))?;
    let stride = Optional::read(r, 3, None)?;
    let ceil_mode = Optional::read(r, 4, false)?;
    lp_result(r, p.equal(0i64), || functional::try_lp_pool(&x, p, kernel, stride, ceil_mode))
}

pub(super) fn lp_result<'py>(
    r: &PythonArgs<'_, 'py>,
    zero_power: bool,
    run: impl FnOnce() -> torch2rust::Result<torch2rust::Tensor> + Send,
) -> PyResult<Object<'py>> {
    let result = r.call(run);
    if zero_power
        && result
            .as_ref()
            .is_err_and(|e| e.is_instance_of::<pyo3::exceptions::PyValueError>(r.py()))
    {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
    }
    result
}

fn convolution_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"lp_pool1d",
            [
                "lp_pool1d(Tensor input, Scalar norm_type, PyObject* kernel_size, PyObject* stride=None, PyObject* ceil_mode=False)"
            ],
            lp_pool::<1>,
            "Apply power-average pooling."
        ),
        binding!(
            Torch,
            c"lp_pool2d",
            [
                "lp_pool2d(Tensor input, Scalar norm_type, PyObject* kernel_size, PyObject* stride=None, PyObject* ceil_mode=False)"
            ],
            lp_pool::<2>,
            "Apply power-average pooling."
        ),
        binding!(
            Torch,
            c"lp_pool3d",
            [
                "lp_pool3d(Tensor input, Scalar norm_type, PyObject* kernel_size, PyObject* stride=None, PyObject* ceil_mode=False)"
            ],
            lp_pool::<3>,
            "Apply power-average pooling."
        ),
        binding!(
            Torch,
            c"grid_sample",
            [
                "grid_sample(Tensor input, Tensor grid, PyObject* mode='bilinear', PyObject* padding_mode='zeros', PyObject* align_corners=None)"
            ],
            grid_sample,
            "Sample an image or volume at normalized coordinates."
        ),
        binding!(
            Torch,
            c"affine_grid",
            ["affine_grid(Tensor theta, PyObject* size, PyObject* align_corners=None)"],
            affine_grid,
            "Generate a grid of transformed coordinates."
        ),
        binding!(
            Torch,
            c"fractional_max_pool3d_with_indices",
            [
                "fractional_max_pool3d_with_indices(Tensor input, PyObject* kernel_size, PyObject* output_size=None, PyObject* output_ratio=None, PyObject* return_indices=False, Tensor? _random_samples=None)"
            ],
            fractional_pool::<3, true>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"fractional_max_pool3d",
            [
                "fractional_max_pool3d(Tensor input, PyObject* kernel_size, PyObject* output_size=None, PyObject* output_ratio=None, PyObject* return_indices=False, Tensor? _random_samples=None)"
            ],
            fractional_pool::<3, false>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"fractional_max_pool2d_with_indices",
            [
                "fractional_max_pool2d_with_indices(Tensor input, PyObject* kernel_size, PyObject* output_size=None, PyObject* output_ratio=None, PyObject* return_indices=False, Tensor? _random_samples=None)"
            ],
            fractional_pool::<2, true>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"fractional_max_pool2d",
            [
                "fractional_max_pool2d(Tensor input, PyObject* kernel_size, PyObject* output_size=None, PyObject* output_ratio=None, PyObject* return_indices=False, Tensor? _random_samples=None)"
            ],
            fractional_pool::<2, false>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"max_unpool3d",
            [
                "max_unpool3d(Tensor input, Tensor indices, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, PyObject* output_size=None)"
            ],
            max_unpool::<3>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"max_unpool2d",
            [
                "max_unpool2d(Tensor input, Tensor indices, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, PyObject* output_size=None)"
            ],
            max_unpool::<2>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"max_unpool1d",
            [
                "max_unpool1d(Tensor input, Tensor indices, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, PyObject* output_size=None)"
            ],
            max_unpool::<1>,
            "Indexed pooling."
        ),
        binding!(
            Torch,
            c"fold",
            || signature_with::<FoldOpts>(
                "fold(Tensor input, PyObject* output_size, PyObject* kernel_size"
            ),
            fold,
            "Sums overlapping image blocks."
        ),
        binding!(
            Torch,
            c"unfold",
            || signature_with::<UnfoldOpts>("unfold(Tensor input, PyObject* kernel_size"),
            unfold,
            "Extracts sliding image blocks."
        ),
        binding!(
            Torch,
            c"adaptive_max_pool3d_with_indices",
            [
                "adaptive_max_pool3d_with_indices(Tensor input, PyObject* output_size, PyObject* return_indices=False)"
            ],
            adaptive_max_pool3d_with_indices,
            "Adaptive maximum pooling."
        ),
        binding!(
            Torch,
            c"adaptive_max_pool3d",
            [
                "adaptive_max_pool3d(Tensor input, PyObject* output_size, PyObject* return_indices=False)"
            ],
            adaptive_max_pool3d,
            "Adaptive maximum pooling."
        ),
        binding!(
            Torch,
            c"adaptive_max_pool2d_with_indices",
            [
                "adaptive_max_pool2d_with_indices(Tensor input, PyObject* output_size, PyObject* return_indices=False)"
            ],
            adaptive_max_pool2d_with_indices,
            "Adaptive maximum pooling."
        ),
        binding!(
            Torch,
            c"adaptive_max_pool2d",
            [
                "adaptive_max_pool2d(Tensor input, PyObject* output_size, PyObject* return_indices=False)"
            ],
            adaptive_max_pool2d,
            "Adaptive maximum pooling."
        ),
        binding!(
            Torch,
            c"adaptive_max_pool1d_with_indices",
            [
                "adaptive_max_pool1d_with_indices(Tensor input, PyObject* output_size, PyObject* return_indices=False)"
            ],
            adaptive_max_pool1d_with_indices,
            "Adaptive maximum pooling."
        ),
        binding!(
            Torch,
            c"adaptive_max_pool1d",
            [
                "adaptive_max_pool1d(Tensor input, PyObject* output_size, PyObject* return_indices=False)"
            ],
            adaptive_max_pool1d,
            "Adaptive maximum pooling."
        ),
        binding!(
            Torch,
            c"max_pool3d",
            [
                "max_pool3d(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool3d,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
        binding!(
            Torch,
            c"max_pool3d_with_indices",
            [
                "max_pool3d_with_indices(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool3d_with_indices,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
        binding!(
            Torch,
            c"max_pool1d",
            [
                "max_pool1d(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool1d,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
        binding!(
            Torch,
            c"max_pool1d_with_indices",
            [
                "max_pool1d_with_indices(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool1d_with_indices,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
        binding!(
            Torch,
            c"max_pool2d_with_indices",
            [
                "max_pool2d_with_indices(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool2d_with_indices,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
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
            c"adaptive_avg_pool1d",
            ["adaptive_avg_pool1d(Tensor input, PyObject* output_size)"],
            adaptive_avg_pool1d,
            "Applies a 1D adaptive average pooling over an input signal."
        ),
        binding!(
            Torch,
            c"adaptive_avg_pool2d",
            ["adaptive_avg_pool2d(Tensor input, PyObject* output_size)"],
            adaptive_avg_pool2d,
            "The means of as many windows as the output shall have elements."
        ),
        binding!(
            Torch,
            c"adaptive_avg_pool3d",
            ["adaptive_avg_pool3d(Tensor input, PyObject* output_size)"],
            adaptive_avg_pool3d,
            "Applies a 3D adaptive average pooling over an input signal."
        ),
        binding!(
            Torch,
            c"interpolate",
            ["interpolate(Tensor input, PyObject* size=None, PyObject* scale_factor=None, \
                 PyObject* mode='nearest', PyObject* align_corners=None, \
                 PyObject* recompute_scale_factor=None, PyObject* antialias=False)"],
            interpolate,
            "Down/up samples the input to either the given size or the given scale_factor."
        ),
        binding!(
            Torch,
            c"upsample",
            ["upsample(Tensor input, PyObject* size=None, PyObject* scale_factor=None, \
                 PyObject* mode='nearest', PyObject* align_corners=None)"],
            upsample,
            "Deprecated alias for interpolate."
        ),
        binding!(
            Torch,
            c"upsample_nearest",
            ["upsample_nearest(Tensor input, PyObject* size=None, PyObject* scale_factor=None)"],
            upsample_nearest,
            "Deprecated alias for interpolate(mode='nearest')."
        ),
        binding!(
            Torch,
            c"upsample_bilinear",
            ["upsample_bilinear(Tensor input, PyObject* size=None, PyObject* scale_factor=None)"],
            upsample_bilinear,
            "Deprecated alias for interpolate(mode='bilinear', align_corners=True)."
        ),
    ]
}
