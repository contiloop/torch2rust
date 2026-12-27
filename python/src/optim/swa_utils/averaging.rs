// SPDX-License-Identifier: BSD-3-Clause

use super::none;
use crate::binding::{Binding, Object, binding};
use crate::class::NewClass;
use crate::exceptions::without_gil;
use crate::nn::module::{MODULE, forward_call, init_state};
use crate::python_variable::{as_tensor, wrap};
use crate::utils::python_arg_parser::{CallArguments, PythonArgs};
use pyo3::exceptions::{PyAssertionError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use torch2rust::Tensor;
use torch2rust_autograd::no_grad;
use torch2rust_optim::swa_utils::{self as swa, Count};

const FILE: &str = "torch2rust.optim.swa_utils";

fn factory<'py>(r: &PythonArgs<'_, 'py>, f: &'static Binding) -> PyResult<Object<'py>> {
    let py = r.py();
    let decay: f64 = r.get(0)?;
    without_gil(py, || swa::try_get_ema_avg_fn(decay).map(drop))?;
    py.import("functools")?.getattr("partial")?.call1((f.function(py, FILE)?, decay))
}

fn ema<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let decay = r.get(0)?;
    let a = r.tensor(1)?;
    let b = r.tensor(2)?;
    wrap(r.py(), without_gil(r.py(), || swa::get_ema_avg_fn(decay)(&a, &b, Count::Integer(0)))?)
}

fn ema_multi<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let decay = r.get(0)?;
    let a: Vec<Tensor> = r.get(1)?;
    let b: Vec<Tensor> = r.get(2)?;
    without_gil(r.py(), || swa::get_ema_multi_avg_fn(decay)(&a, &b, Count::Integer(0)))?;
    none(r.py())
}

fn count<'a>(obj: &'a Bound<'_, PyAny>) -> PyResult<Count<'a>> {
    if let Some(t) = as_tensor(obj) {
        Ok(Count::Tensor(t))
    } else {
        Ok(Count::Integer(obj.extract()?))
    }
}

fn single<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let a = r.tensor(0)?;
    let b = r.tensor(1)?;
    let obj = r.required(2)?;
    let n = count(&obj)?;
    wrap(r.py(), without_gil(r.py(), || swa::get_swa_avg_fn()(&a, &b, n))?)
}

fn multi<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let a: Vec<Tensor> = r.get(0)?;
    let b: Vec<Tensor> = r.get(1)?;
    let obj = r.required(2)?;
    let n = count(&obj)?;
    if matches!(n, Count::Integer(-1)) {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    without_gil(r.py(), || swa::get_swa_multi_avg_fn()(&a, &b, n))?;
    none(r.py())
}

fn get_ema_avg_fn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    factory(
        r,
        binding!(
            Torch,
            c"ema_update",
            [
                "ema_update(double decay, Tensor ema_param, Tensor current_param, PyObject* num_averaged)"
            ],
            ema
        ),
    )
}
fn get_ema_multi_avg_fn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    factory(
        r,
        binding!(
            Torch,
            c"ema_update",
            [
                "ema_update(double decay, TensorList ema_param_list, TensorList current_param_list, PyObject* _)"
            ],
            ema_multi
        ),
    )
}
fn get_swa_avg_fn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    binding!(
        Torch,
        c"swa_update",
        ["swa_update(Tensor averaged_param, Tensor current_param, PyObject* num_averaged)"],
        single
    )
    .function(r.py(), FILE)
}
fn get_swa_multi_avg_fn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    binding!(Torch,c"swa_update",["swa_update(TensorList averaged_param_list, TensorList current_param_list, PyObject* num_averaged)"],multi).function(r.py(),FILE)
}

fn move_to<'py>(value: Object<'py>, device: Option<&Object<'py>>) -> PyResult<Object<'py>> {
    match device {
        Some(d) => value.call_method1("to", (d,)),
        None => Ok(value),
    }
}

fn model_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    init_state(slf)?;
    if !r.is_none(2) && !r.is_none(3) {
        return Err(PyAssertionError::new_err(
            "Only one of avg_fn and multi_avg_fn should be provided",
        ));
    }
    let device = r.object(1).map(|d| d.to_owned());
    let model = py.import("copy")?.call_method1("deepcopy", (r.required(0)?,))?;
    slf.setattr("module", move_to(model, device.as_ref())?)?;
    let zero = py.import("torch2rust")?.call_method1("tensor", (0i64,))?;
    slf.call_method1("register_buffer", ("n_averaged", move_to(zero, device.as_ref())?))?;
    for (i, name) in [(2, "avg_fn"), (3, "multi_avg_fn")] {
        slf.setattr(name, r.object(i).map(|obj| obj.to_owned()))?;
    }
    slf.setattr("use_buffers", r.get::<bool>(4)?)?;
    none(py)
}

fn forward<'py>(slf: &Object<'py>, call: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    forward_call(&slf.getattr("module")?, call)
}

fn entries<'py>(model: &Object<'py>, name: &str) -> PyResult<Vec<Object<'py>>> {
    model.call_method0(name)?.try_iter()?.collect()
}

fn pair<'py>(a: Object<'py>, b: Object<'py>) -> PyResult<(Object<'py>, Object<'py>)> {
    let b = b.call_method0("detach")?.call_method1("to", (a.getattr("device")?,))?;
    Ok((a.call_method0("detach")?, b))
}

struct Group<'py> {
    device: Object<'py>,
    dtype: Object<'py>,
    dst: Bound<'py, PyList>,
    src: Bound<'py, PyList>,
}

fn update_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let module = slf.getattr("module")?;
    let model = r.required(0)?;
    let buffers = slf.getattr("use_buffers")?.is_truthy()?;
    let count = slf.getattr("n_averaged")?;
    let n = count.call_method0("item")?.extract::<i64>()?;
    let avg = slf.getattr("avg_fn")?;
    let multi = slf.getattr("multi_avg_fn")?;
    let mut dst = entries(if buffers { &module } else { slf }, "parameters")?;
    let mut src = entries(&model, "parameters")?;
    if buffers {
        dst.extend(entries(&module, "buffers")?);
        src.extend(entries(&model, "buffers")?);
    }
    let mut groups: Vec<Group<'py>> = Vec::new();
    for (a, b) in dst.into_iter().zip(src) {
        let (a, b) = pair(a, b)?;
        if n == 0 {
            a.call_method1("copy_", (b,))?;
            continue;
        }
        if n < 0 {
            continue;
        }
        let device = a.getattr("device")?;
        if !avg.is_none() && multi.is_none() {
            let value =
                avg.call1((a.call_method0("detach")?, b, count.call_method1("to", (&device,))?))?;
            a.call_method1("copy_", (value,))?;
            continue;
        }
        let dtype = a.getattr("dtype")?;
        let mut index = groups.len();
        for (i, g) in groups.iter().enumerate() {
            if g.device.eq(&device)? && g.dtype.eq(&dtype)? {
                index = i;
                break;
            }
        }
        if index == groups.len() {
            groups.push(Group { device, dtype, dst: PyList::empty(py), src: PyList::empty(py) });
        }
        groups[index].dst.append(a)?;
        groups[index].src.append(b)?;
    }
    for g in groups.into_iter().rev() {
        let num = count.call_method1("to", (&g.device,))?;
        if !multi.is_none() {
            multi.call1((g.dst, g.src, num))?;
        } else if g.device.getattr("type")?.eq("cuda")? {
            get_swa_multi_avg_fn(r)?.call1((g.dst, g.src, num))?;
        } else {
            let f = get_swa_avg_fn(r)?;
            for (a, b) in g.dst.iter().zip(g.src.iter()) {
                a.call_method1("copy_", (f.call1((&a, b, &num))?,))?;
            }
        }
    }
    if !buffers {
        let a = entries(&module, "buffers")?;
        let b = entries(&model, "buffers")?;
        let mismatch = a.len() != b.len();
        for (a, b) in a.into_iter().zip(b) {
            let (a, b) = pair(a, b)?;
            a.call_method1("copy_", (b,))?;
        }
        if mismatch {
            return Err(PyValueError::new_err("zip() arguments have different lengths"));
        }
    }
    count.call_method1("add_", (1,))?;
    none(py)
}

fn update_bn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let _guard = no_grad();
    let model = r.required(1)?;
    let device = r.object(2).map(|d| d.to_owned());
    let base = py.import("torch2rust.nn.modules.batchnorm")?.getattr("_BatchNorm")?;
    let mut momenta = Vec::new();
    for layer in entries(&model, "modules")? {
        if layer.is_instance(&base)? {
            layer.call_method0("reset_running_stats")?;
            momenta.push((layer.clone(), layer.getattr("momentum")?));
        }
    }
    if momenta.is_empty() {
        return none(py);
    }
    let training = model.getattr("training")?;
    model.call_method0("train")?;
    for (layer, _) in &momenta {
        layer.setattr("momentum", py.None())?;
    }
    for batch in r.required(0)?.try_iter()? {
        let batch = batch?;
        let input = if batch.is_instance_of::<PyTuple>() || batch.is_instance_of::<PyList>() {
            batch.get_item(0)?
        } else {
            batch
        };
        model.call1((move_to(input, device.as_ref())?,))?;
    }
    for (layer, momentum) in momenta {
        layer.setattr("momentum", momentum)?;
    }
    model.call_method1("train", (training,))?;
    none(py)
}

pub(super) fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let class = NewClass {
        name: "AveragedModel",
        module: FILE,
        doc: "Maintain a running average of model parameters.",
        base: Some(MODULE.get(py)),
        methods: vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* model, PyObject* device=None, PyObject* avg_fn=None, PyObject* multi_avg_fn=None, bool use_buffers=False)"
                ],
                model_init
            ),
            binding!(Class,c"forward",["forward(PyObject* *args, PyObject* **kwargs)"],any forward),
            binding!(
                Class,
                c"update_parameters",
                ["update_parameters(PyObject* model)"],
                update_parameters
            ),
        ],
    };
    module.add("AveragedModel", class.make(py)?)?;
    for f in [
        binding!(
            Torch,
            c"update_bn",
            ["update_bn(PyObject* loader, PyObject* model, PyObject* device=None)"],
            update_bn
        ),
        binding!(Torch, c"get_ema_avg_fn", ["get_ema_avg_fn(double decay=0.999)"], get_ema_avg_fn),
        binding!(
            Torch,
            c"get_ema_multi_avg_fn",
            ["get_ema_multi_avg_fn(double decay=0.999)"],
            get_ema_multi_avg_fn
        ),
        binding!(Torch, c"get_swa_avg_fn", ["get_swa_avg_fn()"], get_swa_avg_fn),
        binding!(Torch, c"get_swa_multi_avg_fn", ["get_swa_multi_avg_fn()"], get_swa_multi_avg_fn),
    ] {
        module.add(f.name(), f.function(py, FILE)?)?;
    }
    Ok(())
}
