// SPDX-License-Identifier: BSD-3-Clause
//! Factory options and public type helpers used by torch.nn.

use pyo3::exceptions::{PyAssertionError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PySet};

#[pyfunction]
fn factory_kwargs<'py>(kwargs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = kwargs.py();
    if kwargs.is_none() {
        return Ok(PyDict::new(py));
    }
    let allowed = PySet::new(py, ["device", "dtype", "memory_format", "factory_kwargs"])?;
    let extra = kwargs.call_method0("keys")?.call_method1("__sub__", (allowed,))?;
    if extra.is_truthy()? {
        return Err(PyTypeError::new_err(format!("unexpected kwargs {extra}")));
    }
    let nested = kwargs.call_method1("get", ("factory_kwargs", PyDict::new(py)))?;
    let result = py.get_type::<PyDict>().call1((nested,))?.cast_into::<PyDict>()?;
    for key in ["device", "dtype", "memory_format"] {
        if kwargs.contains(key)? {
            if result.contains(key)? {
                return Err(PyTypeError::new_err(format!(
                    "{key} specified twice, in **kwargs and in factory_kwargs"
                )));
            }
            result.set_item(key, kwargs.get_item(key)?)?;
        }
    }
    Ok(result)
}

#[pyfunction]
fn assert_int_or_pair(
    arg: &Bound<'_, PyAny>,
    arg_name: &str,
    message: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if !arg.is_instance_of::<PyInt>() && arg.len()? != 2 {
        return Err(PyAssertionError::new_err(
            message.call_method1("format", (arg_name,))?.to_string(),
        ));
    }
    Ok(())
}

#[pyclass(name = "BroadcastingListCls", module = "torch2rust._jit_internal", frozen)]
struct BroadcastingList;

#[pymethods]
impl BroadcastingList {
    fn __getitem__(&self, types: &Bound<'_, PyAny>) -> Py<PyAny> {
        types.py().None()
    }
}

macro_rules! public_enum {
    ($ty:ident, $name:literal, [$($member:literal),+]) => {
        #[pyclass(name=$name, module="torch2rust.nn.functional", frozen, eq)]
        #[derive(PartialEq)]
        struct $ty {
            #[pyo3(get)]
            value: i32,
        }

        impl $ty {
            const NAMES: &'static [&'static str] = &[$($member),+];

            fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
                let class = module.py().get_type::<Self>();
                let members = PyDict::new(module.py());
                for (i, name) in Self::NAMES.iter().copied().enumerate() {
                    let value = Bound::new(module.py(), Self { value: i as i32 })?;
                    class.setattr(name, &value)?;
                    members.set_item(name, value)?;
                }
                class.setattr("__members__", members)?;
                module.add(stringify!($ty), class)
            }
        }

        #[pymethods]
        impl $ty {
            #[new]
            fn new(value: i32) -> Self { Self { value } }
            #[getter]
            fn name(&self) -> &'static str {
                Self::NAMES.get(self.value as usize).copied().unwrap_or("???")
            }
            fn __int__(&self) -> i32 { self.value }
            fn __index__(&self) -> i32 { self.value }
            fn __hash__(&self) -> isize { self.value as isize }
            fn __str__(&self) -> String { format!("{}.{}", $name, self.name()) }
            fn __repr__(&self) -> String { format!("<{}: {}>", self.__str__(), self.value) }
        }
    };
}

public_enum!(
    ScalingType,
    "_ScalingType",
    [
        "TensorWise",
        "RowWise",
        "BlockWise1x16",
        "BlockWise1x32",
        "BlockWise1x128",
        "BlockWise128x128"
    ]
);
public_enum!(SwizzleType, "_SwizzleType", ["NO_SWIZZLE", "SWIZZLE_32_4_4"]);

pub fn init(module: &Bound<'_, PyModule>, functions: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(factory_kwargs, module)?)?;
    functions.add_function(wrap_pyfunction!(assert_int_or_pair, functions)?)?;
    let annotation = Bound::new(module.py(), BroadcastingList)?;
    for name in ["BroadcastingList1", "BroadcastingList2", "BroadcastingList3"] {
        functions.add(name, &annotation)?;
    }
    ScalingType::register(functions)?;
    SwizzleType::register(functions)
}
