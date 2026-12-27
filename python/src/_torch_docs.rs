// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_torch_docs.py (missing: operator docstrings and other argument groups)
//   partial torch/fft/__init__.py (missing: operator docstrings)

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

#[pyfunction]
fn parse_kwargs<'py>(desc: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = desc.py();
    let result = PyDict::new(py);
    let sections = py.import("re")?.call_method1("split", (r"\n\s{4}(?!\s)", desc))?;
    for section in sections.try_iter()? {
        let text = section?.call_method0("strip")?;
        if text.is_truthy()? {
            let key = text.call_method1("split", (" ", 1))?.get_item(0)?;
            result.set_item(key, text)?;
        }
    }
    Ok(result)
}

#[pyfunction(signature = (*dicts))]
fn merge_dicts<'py>(dicts: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(dicts.py());
    for dict in dicts.iter() {
        for key in dict.try_iter()? {
            let key = key?;
            result.set_item(&key, dict.get_item(&key)?)?;
        }
    }
    Ok(result)
}

pub(super) fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_kwargs, m)?)?;
    m.add_function(wrap_pyfunction!(merge_dicts, m)?)?;
    let parse = |s: &str| parse_kwargs(PyString::new(m.py(), s).as_any());
    let common = parse(COMMON)?;
    let factory = common.copy()?;
    factory.update(parse(FACTORY)?.as_mapping())?;
    factory.set_item("sparse_factory_device_note", SPARSE_NOTE)?;
    let window = parse(WINDOW)?;
    window.update(factory.as_mapping())?;
    window.set_item("normalization", NORMALIZATION)?;
    m.add("common_args", common)?;
    m.add("factory_common_args", factory)?;
    m.add("window_common_args", window)
}

const COMMON: &str = r"
    input (Tensor): the input tensor.
    generator (:class:`torch.Generator`, optional): a pseudorandom number generator for sampling
    out (Tensor, optional): the output tensor.
    memory_format (:class:`torch.memory_format`, optional): the desired memory format of
        returned tensor. Default: ``torch.preserve_format``.
";

const FACTORY: &str = r"
    dtype (:class:`torch.dtype`, optional): the desired data type of returned tensor.
        Default: if ``None``, uses a global default (see :func:`torch.set_default_dtype`).
    layout (:class:`torch.layout`, optional): the desired layout of returned Tensor.
        Default: ``torch.strided``.
    device (:class:`torch.device`, optional): the desired device of returned tensor.
        Default: if ``None``, uses the current device for the default tensor type
        (see :func:`torch.set_default_device`). :attr:`device` will be the CPU
        for CPU tensor types and the current CUDA device for CUDA tensor types.
    requires_grad (bool, optional): If autograd should record operations on the
        returned tensor. Default: ``False``.
    pin_memory (bool, optional): If set, returned tensor would be allocated in
        the pinned memory. Works only for CPU tensors. Default: ``False``.
    memory_format (:class:`torch.memory_format`, optional): the desired memory format of
        returned Tensor. Default: ``torch.contiguous_format``.
    check_invariants (bool, optional): If sparse tensor invariants are checked.
        Default: as returned by :func:`torch.sparse.check_sparse_tensor_invariants.is_enabled`,
        initially False.
";

const SPARSE_NOTE: &str = r".. note::

   If the ``device`` argument is not specified the device of the given
   :attr:`values` and indices tensor(s) must match. If, however, the
   argument is specified the input Tensors will be converted to the
   given device and in turn determine the device of the constructed
   sparse tensor.";

const WINDOW: &str = r"
    M (int): the length of the window.
        In other words, the number of points of the returned window.
    sym (bool, optional): If `False`, returns a periodic window suitable for use in spectral analysis.
        If `True`, returns a symmetric window suitable for use in filter design. Default: `True`.
";

const NORMALIZATION: &str = r"The window is normalized to 1 (maximum value is 1). However, the 1 doesn't appear if :attr:`M` is even and :attr:`sym` is `True`.";
