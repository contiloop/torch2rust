// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/Layout.h
//   ported  torch/csrc/Layout.cpp
//   merged  torch/csrc/utils/tensor_layouts.h
//   merged  torch/csrc/utils/tensor_layouts.cpp

//! `torch.layout`.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use torch2rust::Layout;

/// How a tensor lies in memory. There is one object for each.
#[pyclass(name = "layout", module = "torch2rust", frozen)]
pub struct PyLayout(pub Layout);

const LAYOUTS: [(Layout, &str); 8] = [
    (Layout::Strided, "strided"),
    (Layout::Sparse, "sparse_coo"),
    (Layout::SparseCsr, "sparse_csr"),
    (Layout::SparseCsc, "sparse_csc"),
    (Layout::SparseBsr, "sparse_bsr"),
    (Layout::SparseBsc, "sparse_bsc"),
    (Layout::Mkldnn, "_mkldnn"),
    (Layout::Jagged, "jagged"),
];

fn name(layout: Layout) -> &'static str {
    LAYOUTS.iter().find(|(known, _)| *known == layout).map_or("", |(_, name)| name)
}

fn objects(py: Python<'_>) -> PyResult<&'static [Py<PyLayout>]> {
    static OBJECTS: PyOnceLock<Vec<Py<PyLayout>>> = PyOnceLock::new();
    let make = |(layout, _): &(Layout, &str)| Py::new(py, PyLayout(*layout));
    let objects =
        OBJECTS.get_or_try_init(py, || LAYOUTS.iter().map(make).collect::<PyResult<_>>())?;
    Ok(objects)
}

/// The object for a layout (`getTHPLayout`).
pub fn wrap_layout(py: Python<'_>, layout: Layout) -> PyResult<Bound<'_, PyLayout>> {
    let place = LAYOUTS.iter().position(|(known, _)| *known == layout).unwrap_or_default();
    Ok(objects(py)?[place].bind(py).clone())
}

#[pymethods]
impl PyLayout {
    fn __repr__(&self) -> String {
        format!("torch.{}", name(self.0))
    }

    /// The name of the object in the module, for `pickle` and `copy`.
    fn __reduce__(&self) -> &'static str {
        name(self.0)
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLayout>()?;
    for (layout, name) in LAYOUTS {
        module.add(name, wrap_layout(module.py(), layout)?)?;
    }
    Ok(())
}
