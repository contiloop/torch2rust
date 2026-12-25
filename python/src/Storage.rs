// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/Storage.h (missing: every method but the size, the address and the device, typed storages)
//   partial torch/csrc/Storage.cpp (missing: every method but the size, the address and the device, typed storages)

//! `torch.UntypedStorage`: the memory of a tensor, which views share.

use crate::device::{PyDevice, wrap_device};
use crate::exceptions::without_gil;
use pyo3::prelude::*;
use torch2rust_c10::{Access, Storage, get_cpu_allocator, lock_storages};

#[pyclass(name = "UntypedStorage", module = "torch2rust", frozen)]
pub struct PyUntypedStorage(pub Storage);

/// The address of the first byte, or 0 without memory and for that of a GPU.
pub fn address(py: Python<'_>, storage: &Storage) -> PyResult<usize> {
    without_gil(py, || {
        let guard = lock_storages([(storage, Access::Read)])?;
        Ok(guard.data_ptr(storage)?.get().expose_provenance())
    })
}

#[pymethods]
impl PyUntypedStorage {
    fn nbytes(&self) -> usize {
        self.0.nbytes()
    }

    fn size(&self) -> usize {
        self.0.nbytes()
    }

    fn __len__(&self) -> usize {
        self.0.nbytes()
    }

    fn data_ptr(&self, py: Python<'_>) -> PyResult<usize> {
        address(py, &self.0)
    }

    #[getter]
    fn _cdata(&self) -> usize {
        std::sync::Arc::as_ptr(self.0.as_arc()) as usize
    }

    #[getter]
    fn device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDevice>> {
        wrap_device(py, self.0.device())
    }

    #[getter]
    fn is_cuda(&self) -> bool {
        self.0.device().is_cuda()
    }

    fn resizable(&self) -> bool {
        self.0.resizable()
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::serialization::reduce_storage(py, &self.0)
    }

    /// Two objects for the same memory are equal.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<PyUntypedStorage>().is_ok_and(|other| self.0.is_alias_of(&other.get().0))
    }

    fn __hash__(&self) -> usize {
        self._cdata()
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyUntypedStorage>()
}

/// A copy of all bytes of a storage on the CPU.
pub fn to_bytes(py: Python<'_>, storage: &Storage) -> PyResult<Vec<u8>> {
    without_gil(py, || {
        let guard = lock_storages([(storage, Access::Read)])?;
        let data = guard.data_ptr(storage)?;
        if data.nbytes() == 0 || data.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: the memory has this many bytes, all of them initialized, and the guard keeps others from
        // writing to it.
        Ok(unsafe { std::slice::from_raw_parts(data.get(), storage.nbytes()) }.to_vec())
    })
}

/// A new storage on the CPU with these bytes.
pub fn from_bytes(py: Python<'_>, bytes: &[u8]) -> PyResult<Storage> {
    without_gil(py, || {
        let storage = Storage::allocate(bytes.len(), get_cpu_allocator(), true)?;
        if !bytes.is_empty() {
            let guard = lock_storages([(&storage, Access::Write)])?;
            // SAFETY: the storage was just made with the length of the bytes, and nobody else has it.
            unsafe {
                let target = guard.write_ptr(&storage)?;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), target, bytes.len());
            }
        }
        Ok(storage)
    })
}
