// SPDX-License-Identifier: BSD-3-Clause
//! Python arguments for the convolution gradient helpers.

use super::settings::Setting;
use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, wrap};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use torch2rust::nn::{Size, grad};

fn size<const N: usize>(value: Option<&Bound<'_, PyAny>>, default: Size<N>) -> PyResult<Size<N>> {
    value.map_or(Ok(default), Size::from_object)
}

macro_rules! functions {
    ($($name:ident, $rust:ident, $n:literal, $a:ident, $b:ident, $sizes:ident, $other:ident, $sig:literal;)*) => {
        $(
            #[pyfunction]
            #[pyo3(signature = ($a, $b, grad_output, stride=None, padding=None, dilation=None, groups=1), text_signature=$sig)]
            fn $name<'py>($a: &Bound<'py, PyAny>, $b: &Bound<'py, PyAny>, grad_output: &Bound<'py, PyAny>,
                stride: Option<&Bound<'py, PyAny>>, padding: Option<&Bound<'py, PyAny>>, dilation: Option<&Bound<'py, PyAny>>, groups: i64) -> PyResult<Object<'py>> {
                let py = grad_output.py();
                let sizes: Vec<i64> = $sizes.extract()?;
                let $sizes = sizes.as_slice();
                let $other = as_tensor($other).ok_or_else(|| PyTypeError::new_err("expected a tensor"))?;
                let grad = as_tensor(grad_output).ok_or_else(|| PyTypeError::new_err("expected grad_output to be a tensor"))?;
                let default = grad::ConvGradOpts::<$n>::default();
                let opts = grad::ConvGradOpts {
                    stride: size(stride, default.stride)?,
                    padding: size(padding, default.padding)?,
                    dilation: size(dilation, default.dilation)?,
                    groups,
                };
                let result = without_gil(py, || grad::$rust($a, $b, grad, opts))?;
                wrap(py, result)
            }
        )*
        pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
            let functions = crate::add_module(module, "_nn_grad")?;
            $(functions.add_function(wrap_pyfunction!($name, &functions)?)?;)*
            Ok(())
        }
    };
}

functions! {
    conv1d_input, try_conv1d_input_opts, 1, input_size, weight, input_size, weight, "(input_size, weight, grad_output, stride=1, padding=0, dilation=1, groups=1)";
    conv1d_weight, try_conv1d_weight_opts, 1, input, weight_size, weight_size, input, "(input, weight_size, grad_output, stride=1, padding=0, dilation=1, groups=1)";
    conv2d_input, try_conv2d_input_opts, 2, input_size, weight, input_size, weight, "(input_size, weight, grad_output, stride=1, padding=0, dilation=1, groups=1)";
    conv2d_weight, try_conv2d_weight_opts, 2, input, weight_size, weight_size, input, "(input, weight_size, grad_output, stride=1, padding=0, dilation=1, groups=1)";
    conv3d_input, try_conv3d_input_opts, 3, input_size, weight, input_size, weight, "(input_size, weight, grad_output, stride=1, padding=0, dilation=1, groups=1)";
    conv3d_weight, try_conv3d_weight_opts, 3, input, weight_size, weight_size, input, "(input, weight_size, grad_output, stride=1, padding=0, dilation=1, groups=1)";
}
