// SPDX-License-Identifier: BSD-3-Clause

//! `torch.utils.data` for Python.
//!
//! [`dataloader`] has the loader, [`worker`] what its processes do, and [`batch`] how a batch comes from
//! there. The orders of the samplers, the rules of the options and the seeds are those of
//! `torch2rust_data`.
//!
//! The crate `torch2rust_data` is a port of the same files, so `port/map.csv` lists them there, with what only this
//! package has.

mod batch;
mod channel;
mod collate;
mod dataloader;
mod dataset;
mod fetch;
mod sampler;
mod shared_memory;
pub(crate) use shared_memory::share_storage;
mod worker;

use crate::binding::{Binding, Object, binding};
use crate::class::NewClass;
use crate::utils::disable_torch_function::class_method;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::prelude::*;
use pyo3::types::PyType;
use worker::in_worker;

/// Makes a class and adds it to the module.
fn add_class<'py>(
    module: &Bound<'py, PyModule>,
    name: &str,
    file: &str,
    doc: &str,
    base: Option<&Bound<'py, PyType>>,
    methods: Vec<&'static Binding>,
) -> PyResult<Bound<'py, PyType>> {
    let class = NewClass { name, module: file, doc, base, methods }.make(module.py())?;
    module.add(name, &class)?;
    Ok(class)
}

/// `Dataset[Tensor]` is the class itself. The type in the brackets is only for people and their tools.
fn class_getitem(class: &Bound<'_, PyType>) -> PyResult<()> {
    fn same<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
        r.required(0)
    }
    let function: &'static Binding = binding!(
        Torch,
        c"__class_getitem__",
        ["__class_getitem__(PyObject* cls, PyObject* item)"],
        same
    );
    let py = class.py();
    let function = function.function(py, "torch2rust.utils.data")?;
    class.setattr("__class_getitem__", class_method(py, function)?)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let data = crate::add_module(module, "_data")?;
    dataset::init(&data)?;
    sampler::init(&data)?;
    collate::init(&data)?;
    batch::init(&data)?;
    worker::init(&data)?;
    dataloader::init(&data)
}
