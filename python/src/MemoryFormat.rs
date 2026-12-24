// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/MemoryFormat.h
//   ported  torch/csrc/MemoryFormat.cpp
//   merged  torch/csrc/utils/tensor_memoryformats.h
//   merged  torch/csrc/utils/tensor_memoryformats.cpp

//! `torch.memory_format`.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use torch2rust::MemoryFormat;

/// In which order the elements of an image lie. There is one object for each.
#[pyclass(name = "memory_format", module = "torch2rust", frozen)]
pub struct PyMemoryFormat(pub MemoryFormat);

const FORMATS: [(MemoryFormat, &str); 4] = [
    (MemoryFormat::Preserve, "preserve_format"),
    (MemoryFormat::Contiguous, "contiguous_format"),
    (MemoryFormat::ChannelsLast, "channels_last"),
    (MemoryFormat::ChannelsLast3d, "channels_last_3d"),
];

fn name(format: MemoryFormat) -> &'static str {
    FORMATS.iter().find(|(known, _)| *known == format).map_or("", |(_, name)| name)
}

pub fn wrap_memory_format(
    py: Python<'_>,
    format: MemoryFormat,
) -> PyResult<Bound<'_, PyMemoryFormat>> {
    static OBJECTS: PyOnceLock<Vec<Py<PyMemoryFormat>>> = PyOnceLock::new();
    let make = |(format, _): &(MemoryFormat, &str)| Py::new(py, PyMemoryFormat(*format));
    let objects =
        OBJECTS.get_or_try_init(py, || FORMATS.iter().map(make).collect::<PyResult<_>>())?;
    let place = FORMATS.iter().position(|(known, _)| *known == format).unwrap_or_default();
    Ok(objects[place].bind(py).clone())
}

#[pymethods]
impl PyMemoryFormat {
    fn __repr__(&self) -> String {
        format!("torch.{}", name(self.0))
    }

    /// The name of the object in the module, for `pickle` and `copy`.
    fn __reduce__(&self) -> &'static str {
        name(self.0)
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMemoryFormat>()?;
    for (format, name) in FORMATS {
        module.add(name, wrap_memory_format(module.py(), format)?)?;
    }
    Ok(())
}
