// SPDX-License-Identifier: BSD-3-Clause

//! Adaptive softmax uses the live Python children, including user overrides and hooks.
use crate::binding::{Object, binding};
use crate::class::NewClass;
use crate::exceptions::{OrRaise, without_gil};
use crate::nn::module::{MODULE, init_state};
use crate::nn::settings::{Optional, default_of, read_factory};
use crate::python_variable::{as_tensor, wrap};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyTypeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use torch2rust::nn::AdaptiveLogSoftmaxWithLossOpts;
use torch2rust::nn::functional::adaptive::Projections;
use torch2rust::nn::modules::adaptive::{INVALID_CUTOFFS, dimensions};
use torch2rust::{Result, Tensor};

const FILE: &str = "torch2rust.nn.modules.adaptive";

fn signature() -> String {
    let opts = AdaptiveLogSoftmaxWithLossOpts::default();
    format!(
        "__init__(int64_t in_features, int64_t n_classes, PyObject* cutoffs, PyObject* div_value={}, PyObject* head_bias={}, Device? device=None, ScalarType? dtype=None)",
        default_of(opts.div_value),
        default_of(opts.head_bias)
    )
}

fn construct<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    init_state(slf)?;
    let (features, classes) = (r.get::<i64>(0)?, r.get::<i64>(1)?);
    let mut cutoffs = Vec::new();
    for entry in r.required(2)?.try_iter()? {
        let entry = entry?;
        if let Ok(c) = entry.extract::<i64>() {
            cutoffs.push(c)
        } else if entry.extract::<f64>()?.fract() != 0. {
            return Err(PyValueError::new_err(INVALID_CUTOFFS));
        } else {
            return Err(PyTypeError::new_err("expected integer sizes"));
        }
    }
    let opts = AdaptiveLogSoftmaxWithLossOpts::default();
    let div = Optional::read(r, 3, opts.div_value)?;
    let bias = Optional::read(r, 4, opts.head_bias)?;
    read_factory(r, 5)?;
    if div == 0. {
        return Err(PyZeroDivisionError::new_err("float floor division by zero"));
    }
    let (head_size, sizes) = dimensions(features, classes, &cutoffs, div).or_raise()?;
    slf.setattr("in_features", features)?;
    slf.setattr("n_classes", classes)?;
    slf.setattr("shortlist_size", cutoffs[0])?;
    slf.setattr("n_clusters", cutoffs.len())?;
    slf.setattr("head_size", head_size)?;
    cutoffs.push(classes);
    slf.setattr("cutoffs", cutoffs)?;
    slf.setattr("div_value", div)?;
    slf.setattr("head_bias", bias)?;
    let modules = py.import("torch2rust._C._modules")?;
    let factory = PyDict::new(py);
    for (i, key) in [(5, "device"), (6, "dtype")] {
        if let Some(value) = r.object(i) {
            factory.set_item(key, value)?;
        }
    }
    let linear = modules.getattr("Linear")?;
    let make = |m: i64, n: i64, b: bool| linear.call((m, n, b), Some(&factory));
    slf.setattr("head", make(features, head_size, bias)?)?;
    let tail = modules.getattr("ModuleList")?.call0()?;
    slf.setattr("tail", &tail)?;
    for (hidden, out) in sizes {
        let pair = modules
            .getattr("Sequential")?
            .call1((make(features, hidden, false)?, make(hidden, out, false)?))?;
        tail.call_method1("append", (pair,))?;
    }
    Ok(py.None().into_bound(py))
}

struct Children<'a, 'py>(&'a Object<'py>);
fn project(layer: Object<'_>, x: &Tensor) -> PyResult<Tensor> {
    let result = layer.call1((wrap(layer.py(), x.shallow_clone())?,))?;
    as_tensor(&result)
        .map(Tensor::shallow_clone)
        .ok_or_else(|| PyTypeError::new_err("expected a Tensor"))
}
impl Projections for Children<'_, '_> {
    type Error = PyErr;
    fn run<T: Send>(&self, f: impl FnOnce() -> Result<T> + Send) -> PyResult<T> {
        without_gil(self.0.py(), f)
    }
    fn head(&self, x: &Tensor) -> PyResult<Tensor> {
        project(self.0.getattr("head")?, x)
    }
    fn tail(&self, i: usize, x: &Tensor) -> PyResult<Tensor> {
        project(self.0.getattr("tail")?.get_item(i)?, x)
    }
}

fn forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let cutoffs = slf.getattr("cutoffs")?.extract::<Vec<i64>>()?;
    let (input, target) = (r.tensor(0)?, r.tensor(1)?);
    let out = Children(slf).classify(&input, &target, &cutoffs)?;
    py.import(FILE)?.getattr("_ASMoutput")?.call1((wrap(py, out.output)?, wrap(py, out.loss)?))
}

fn scores<'py>(r: &PythonArgs<'_, 'py>, predict: bool) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let children = Children(slf);
    let x = r.tensor(0)?;
    let short = slf.getattr("shortlist_size")?.extract()?;
    let count = slf.getattr("n_clusters")?.extract()?;
    let result = if predict {
        children.predictions(&x, short, count)?
    } else {
        children.full(&x, &children.head(&x)?, short, count)?
    };
    wrap(r.py(), result)
}

fn log_prob<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    scores(r, false)
}
fn predict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    scores(r, true)
}

fn reset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    slf.getattr("head")?.call_method0("reset_parameters")?;
    for projection in slf.getattr("tail")?.try_iter()? {
        for layer in projection?.try_iter()? {
            layer?.call_method0("reset_parameters")?;
        }
    }
    Ok(r.py().None().into_bound(r.py()))
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let name = "AdaptiveLogSoftmaxWithLoss";
    let methods = vec![
        binding!(Class, c"__init__", signature, construct, ""),
        binding!(Class, c"forward", ["forward(Tensor input_, Tensor target_)"], forward),
        binding!(Class, c"log_prob", ["log_prob(Tensor input)"], log_prob),
        binding!(Class, c"predict", ["predict(Tensor input)"], predict),
        binding!(Class, c"reset_parameters", ["reset_parameters()"], reset),
    ];
    let class = NewClass {
        name,
        module: FILE,
        doc: "Adaptive softmax for a frequency-ordered vocabulary.",
        base: Some(MODULE.get(py)),
        methods,
    };
    module.add(name, class.make(py)?)
}
