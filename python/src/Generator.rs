// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/Generator.h
//   ported  torch/csrc/Generator.cpp

//! `torch.Generator`.

use crate::device::{PyDevice, unpack_device, wrap_device};
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, wrap};
use crate::utils::python_arg_parser::type_name;
use crate::utils::python_numbers::{check_long, unpack_index};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use torch2rust::{DeviceType, Generator, GeneratorOpts};

/// Where random numbers come from. Python and Rust share the same generator.
#[pyclass(name = "Generator", module = "torch2rust", subclass, frozen, weakref)]
pub struct PyGenerator(pub Generator);

/// A seed; a negative one counts from the largest number.
pub fn unpack_seed(seed: &Bound<'_, PyAny>) -> PyResult<u64> {
    if !check_long(seed)? {
        return Err(PyRuntimeError::new_err(format!(
            "manual_seed expected a long, but got {}",
            type_name(seed)
        )));
    }
    seed.extract::<u64>().or_else(|_| Ok(unpack_index(seed)? as u64))
}

#[pymethods]
impl PyGenerator {
    #[new]
    #[pyo3(signature = (device=None))]
    fn new(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<PyGenerator> {
        let device = device.map(unpack_device).transpose()?.unwrap_or(DeviceType::CPU.into());
        without_gil(py, || Generator::try_new_opts(GeneratorOpts { device })).map(PyGenerator)
    }

    #[getter]
    fn device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDevice>> {
        wrap_device(py, self.0.device())
    }

    fn get_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        wrap(py, without_gil(py, || self.0.try_get_state())?)
    }

    #[pyo3(signature = (new_state, /))]
    fn set_state<'py>(
        slf: Bound<'py, PyGenerator>,
        new_state: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyGenerator>> {
        let Some(state) = as_tensor(new_state) else {
            return Err(PyTypeError::new_err(format!(
                "expected a torch.ByteTensor, but got {}",
                type_name(new_state)
            )));
        };
        let generator = &slf.get().0;
        without_gil(slf.py(), || generator.try_set_state(state))?;
        Ok(slf)
    }

    fn clone_state(&self, py: Python<'_>) -> PyResult<PyGenerator> {
        without_gil(py, || Ok(self.0.clone_state())).map(PyGenerator)
    }

    #[pyo3(signature = (seed, /))]
    fn manual_seed<'py>(
        slf: Bound<'py, PyGenerator>,
        seed: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyGenerator>> {
        let seed = unpack_seed(seed)?;
        let generator = &slf.get().0;
        without_gil(slf.py(), || {
            generator.lock().set_current_seed(seed);
            Ok(())
        })?;
        Ok(slf)
    }

    fn seed(&self, py: Python<'_>) -> PyResult<u64> {
        without_gil(py, || Ok(self.0.seed()))
    }

    fn initial_seed(&self, py: Python<'_>) -> PyResult<u64> {
        without_gil(py, || Ok(self.0.initial_seed()))
    }

    fn set_offset<'py>(
        slf: Bound<'py, PyGenerator>,
        offset: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyGenerator>> {
        let offset = unpack_seed(offset)?;
        let generator = &slf.get().0;
        without_gil(slf.py(), || generator.lock().set_offset(offset))?;
        Ok(slf)
    }

    fn get_offset(&self, py: Python<'_>) -> PyResult<u64> {
        without_gil(py, || self.0.lock().get_offset())
    }

    fn graphsafe_get_state(&self, py: Python<'_>) -> PyResult<PyGenerator> {
        without_gil(py, || self.0.lock().graphsafe_get_state().map(Generator::from))
            .map(PyGenerator)
    }

    #[pyo3(signature = (new_state, /))]
    fn graphsafe_set_state<'py>(
        slf: Bound<'py, PyGenerator>,
        new_state: &Bound<'py, PyGenerator>,
    ) -> PyResult<Bound<'py, PyGenerator>> {
        let (generator, state) = (&slf.get().0, &new_state.get().0);
        without_gil(slf.py(), || generator.lock().graphsafe_set_state(state.shared()))?;
        Ok(slf)
    }

    fn __reduce__<'py>(slf: &Bound<'py, PyGenerator>) -> PyResult<Bound<'py, PyTuple>> {
        let (py, this) = (slf.py(), slf.get());
        let device = this.device(py)?;
        let offset = if this.0.device().is_cpu() { None } else { Some(this.get_offset(py)?) };
        let state = (this.initial_seed(py)?, offset, this.get_state(py)?);
        (slf.get_type(), (device,), state).into_pyobject(py)
    }

    fn __setstate__(slf: Bound<'_, PyGenerator>, state: &Bound<'_, PyTuple>) -> PyResult<()> {
        let slf = Self::manual_seed(slf, &state.get_item(0)?)?;
        let offset = state.get_item(1)?;
        let slf = if offset.is_none() { slf } else { Self::set_offset(slf, &offset)? };
        Self::set_state(slf, &state.get_item(2)?).map(drop)
    }
}

/// The one object of the default generator of the CPU, `torch.default_generator`.
pub fn default_generator(py: Python<'_>) -> PyResult<&Bound<'_, PyGenerator>> {
    use pyo3::sync::PyOnceLock;
    static DEFAULT: PyOnceLock<Py<PyGenerator>> = PyOnceLock::new();
    let make = || Py::new(py, PyGenerator(torch2rust::default_generator()));
    Ok(DEFAULT.get_or_try_init(py, make)?.bind(py))
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGenerator>()?;
    module.add("default_generator", default_generator(module.py())?)
}
