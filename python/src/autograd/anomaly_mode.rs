// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/autograd/anomaly_mode.py

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use torch2rust_autograd::anomaly_mode as mode;
use torch2rust_c10::AutogradState;

#[pyfunction]
fn is_anomaly_enabled() -> bool {
    mode::is_anomaly_enabled()
}
#[pyfunction]
fn is_anomaly_check_nan_enabled() -> bool {
    mode::is_anomaly_check_nan_enabled()
}
#[pyfunction(signature=(mode,check_nan=true))]
fn set_anomaly_enabled(mode: bool, check_nan: bool) {
    mode::set_anomaly_enabled(mode, check_nan)
}
#[pyclass(frozen, name = "detect_anomaly", module = "torch2rust.autograd.anomaly_mode")]
struct Detect(bool, bool, bool);
#[pymethods]
impl Detect {
    #[new]
    #[pyo3(signature=(check_nan=true))]
    fn new(py: Python<'_>, check_nan: bool) -> PyResult<Self> {
        crate::exceptions::warn(
            py,
            "Anomaly Detection has been enabled. This mode will increase the runtime and should only be enabled for debugging.",
        )?;
        Ok(Self(is_anomaly_enabled(), is_anomaly_check_nan_enabled(), check_nan))
    }
    fn __enter__(&self) {
        set_anomaly_enabled(true, self.2)
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) {
        set_anomaly_enabled(self.0, self.1)
    }
}
#[pyclass(frozen, name = "set_detect_anomaly", module = "torch2rust.autograd.anomaly_mode")]
struct Set(bool, bool);
#[pymethods]
impl Set {
    #[new]
    #[pyo3(signature=(mode,check_nan=true))]
    fn new(mode: bool, check_nan: bool) -> Self {
        let old = Self(is_anomaly_enabled(), is_anomaly_check_nan_enabled());
        set_anomaly_enabled(mode, check_nan);
        old
    }
    fn __enter__(&self) {}
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) {
        set_anomaly_enabled(self.0, self.1)
    }
}

#[pyfunction]
fn is_multithreading_enabled() -> bool {
    AutogradState::get_tls_state().multithreading_enabled
}
fn enable(mode: bool) {
    AutogradState::set_tls_state(AutogradState {
        multithreading_enabled: mode,
        ..AutogradState::get_tls_state()
    });
}
#[pyclass(frozen, name = "set_multithreading_enabled", module = "torch2rust.autograd.grad_mode")]
struct Threads(bool, bool);
#[pymethods]
impl Threads {
    #[new]
    fn new(mode: bool) -> Self {
        let old = is_multithreading_enabled();
        enable(mode);
        Self(old, mode)
    }
    fn __enter__(&self) {
        enable(self.1)
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) {
        enable(self.0)
    }
    fn clone(&self) -> Self {
        Self::new(self.1)
    }
}
pub fn init(m: &Bound<'_, PyModule>, a: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_anomaly_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(is_anomaly_check_nan_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(set_anomaly_enabled, m)?)?;
    a.add_function(wrap_pyfunction!(is_multithreading_enabled, a)?)?;
    a.add_class::<Detect>()?;
    a.add_class::<Set>()?;
    a.add_class::<Threads>()
}
