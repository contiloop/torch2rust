// SPDX-License-Identifier: BSD-3-Clause

//! Settings of layers on their way between Python and Rust.
//!
//! The structures of `torch2rust_nn` define the settings, their names and their defaults. Three things here
//! read them, so that nothing is written a second time:
//!
//! - [`options!`] makes the optional arguments of a function from a structure such as `LinearOpts`, with
//!   its defaults in the signature.
//! - [`fields!`] puts the fields of a layer into the attributes of an object, and makes the layer again
//!   from the attributes, which a program can have changed meanwhile.
//! - [`Setting`] is how one value looks in Python.

use crate::binding::Object;
use crate::exceptions::OrRaise;
use crate::python_variable::{as_tensor, is_tensor, parameter_class, wrap, wrap_with_class};
use crate::utils::python_arg_parser::{PythonArgs, type_name};
use crate::utils::python_numbers::{
    check_double, check_index, check_long, unpack_double, unpack_index,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};
use torch2rust::nn::functional::{InterpolateMode, InterpolateSize, ScaleFactor};
use torch2rust::nn::{
    Buffer, OutputSize, Padding, PaddingMode, Parameter, Reduction, Size, Training,
};
use torch2rust::{Device, ScalarType, Tensor};

/// A value of a type that Python has too.
pub trait Setting: Sized {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Self>;

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>>;

    /// The value in a signature.
    fn literal(self, py: Python<'_>) -> PyResult<String> {
        Ok(self.to_object(py)?.repr()?.to_string())
    }
}

fn wrong_type(wanted: &str, object: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!("expected {wanted}, but got {}", type_name(object)))
}

impl Setting for bool {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<bool> {
        object.is_truthy()
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.into_bound_py_any(py)
    }
}

impl Setting for InterpolateMode {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        let s: String =
            object.cast::<PyString>().map_err(|_| wrong_type("str", object))?.extract()?;
        Ok(Self::parse(&s).unwrap_or(Self::Unknown(s)))
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.as_str().into_bound_py_any(py)
    }
}

impl Setting for InterpolateSize {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(tuple) = object.cast::<PyTuple>() {
            let mut v = Vec::with_capacity(tuple.len());
            for item in tuple.iter() {
                v.push(i64::from_object(&item)?);
            }
            return Ok(Self::Multiple(v));
        }
        if let Ok(list) = object.cast::<pyo3::types::PyList>() {
            let mut v = Vec::with_capacity(list.len());
            for item in list.iter() {
                v.push(i64::from_object(&item)?);
            }
            return Ok(Self::Multiple(v));
        }
        Ok(Self::Single(i64::from_object(object)?))
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        match self {
            Self::Single(v) => v.into_bound_py_any(py),
            Self::Multiple(vs) => Ok(PyTuple::new(py, vs)?.into_any()),
        }
    }
}

impl Setting for ScaleFactor {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(tuple) = object.cast::<PyTuple>() {
            let mut v = Vec::with_capacity(tuple.len());
            for item in tuple.iter() {
                v.push(f64::from_object(&item)?);
            }
            return Ok(Self::Multiple(v));
        }
        if let Ok(list) = object.cast::<pyo3::types::PyList>() {
            let mut v = Vec::with_capacity(list.len());
            for item in list.iter() {
                v.push(f64::from_object(&item)?);
            }
            return Ok(Self::Multiple(v));
        }
        Ok(Self::Single(f64::from_object(object)?))
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        match self {
            Self::Single(v) => v.into_bound_py_any(py),
            Self::Multiple(vs) => Ok(PyTuple::new(py, vs)?.into_any()),
        }
    }
}

impl Setting for i64 {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<i64> {
        if check_long(object)? || check_index(object)? {
            return unpack_index(object);
        }
        Err(wrong_type("an int", object))
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.into_bound_py_any(py)
    }
}

impl Setting for f64 {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<f64> {
        if check_double(object)? || is_tensor(object) {
            return if is_tensor(object) {
                object.call_method0("item")?.extract()
            } else {
                unpack_double(object)
            };
        }
        Err(wrong_type("a float", object))
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.into_bound_py_any(py)
    }
}

impl Setting for String {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<String> {
        object.extract()
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.into_bound_py_any(py)
    }
}

impl<T: Setting> Setting for Option<T> {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Option<T>> {
        if object.is_none() { Ok(None) } else { T::from_object(object).map(Some) }
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.map_or_else(|| Ok(py.None().into_bound(py)), |value| value.to_object(py))
    }

    fn literal(self, py: Python<'_>) -> PyResult<String> {
        self.map_or_else(|| Ok("None".to_owned()), |value| value.literal(py))
    }
}

/// The numbers of a tuple, a list or another object that is no number itself.
fn integers(object: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let items = object.try_iter().map_err(|_| wrong_type("an int or a tuple of ints", object))?;
    items.map(|item| i64::from_object(&item?)).collect()
}

fn each<const N: usize, T: std::fmt::Debug>(values: Vec<T>) -> PyResult<[T; N]> {
    let count = values.len();
    values.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "expected a number or a tuple of {N}, but got {count} values"
        ))
    })
}

fn is_number(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(check_long(object)? || (!is_tensor(object) && check_index(object)?))
}

fn tuple<'py, T: IntoPyObject<'py>>(
    py: Python<'py>,
    values: impl IntoIterator<Item = T, IntoIter: ExactSizeIterator>,
) -> PyResult<Object<'py>> {
    Ok(PyTuple::new(py, values)?.into_any())
}

impl Setting for Vec<i64> {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        if is_number(object)? { Ok(vec![i64::from_object(object)?]) } else { integers(object) }
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        tuple(py, self)
    }
}

impl<const N: usize> Setting for [i64; N] {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<[i64; N]> {
        if is_number(object)? {
            Ok([i64::from_object(object)?; N])
        } else {
            each(integers(object)?)
        }
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        tuple(py, self)
    }
}

/// Keeps whether one number stands for all, because `repr` shows it.
impl<const N: usize> Setting for Size<N> {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Size<N>> {
        if is_number(object)? {
            i64::from_object(object).map(Size::All)
        } else {
            integers(object).and_then(each).map(Size::Each)
        }
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        match self {
            Size::All(size) => size.to_object(py),
            Size::Each(sizes) => sizes.to_object(py),
        }
    }
}

impl<const N: usize> Setting for OutputSize<N> {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<OutputSize<N>> {
        if is_number(object)? {
            return i64::from_object(object).map(OutputSize::All);
        }
        if object.is_none() {
            return Ok(OutputSize::Each([None; N]));
        }
        let items = object.try_iter()?.map(|item| Option::from_object(&item?));
        each(items.collect::<PyResult<_>>()?).map(OutputSize::Each)
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        match self {
            OutputSize::All(size) => size.to_object(py),
            OutputSize::Each(sizes) => tuple(py, sizes),
        }
    }
}

impl<const N: usize> Setting for Padding<N> {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Padding<N>> {
        let Ok(name) = object.cast::<PyString>() else {
            return Setting::from_object(object).map(Padding::Each);
        };
        match name.to_cow()?.as_ref() {
            "same" => Ok(Padding::Same),
            "valid" => Ok(Padding::Valid),
            other => Err(PyValueError::new_err(format!(
                "Invalid padding string '{other}', should be one of {{'valid', 'same'}}"
            ))),
        }
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        match self {
            Padding::Each(padding) => padding.to_object(py),
            Padding::Same => "same".into_bound_py_any(py),
            Padding::Valid => "valid".into_bound_py_any(py),
        }
    }

    fn literal(self, py: Python<'_>) -> PyResult<String> {
        match self {
            // The arguments of a signature are separated by commas.
            Padding::Each(padding) if padding == [padding[0]; N] => padding[0].literal(py),
            other => Ok(other.to_object(py)?.repr()?.to_string()),
        }
    }
}

impl Setting for PaddingMode {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<PaddingMode> {
        object.extract::<String>()?.parse().or_raise()
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.name().into_bound_py_any(py)
    }
}

impl Setting for Reduction {
    fn from_object(object: &Bound<'_, PyAny>) -> PyResult<Reduction> {
        let name = object.extract::<String>()?;
        crate::exceptions::without_gil(object.py(), || name.parse())
    }

    fn to_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.name().into_bound_py_any(py)
    }
}

/// The type of an optional argument.
pub trait Optional: Sized {
    /// The name of the type for the parser.
    const TYPE: &'static str;

    /// `name=default`, with the type before it.
    fn describe(self, py: Python<'_>, name: &str) -> PyResult<String>;

    /// The argument with this number, or the default if it is missing.
    fn read(r: &PythonArgs, i: usize, default: Self) -> PyResult<Self>;
}

/// `PyObject*` leaves the check of the type to [`Setting::from_object`], and keeps `None` and a missing
/// argument apart.
impl<T: Setting> Optional for T {
    const TYPE: &'static str = "PyObject*";

    fn describe(self, py: Python<'_>, name: &str) -> PyResult<String> {
        Ok(format!("{} {name}={}", Self::TYPE, self.literal(py)?))
    }

    fn read(r: &PythonArgs, i: usize, default: T) -> PyResult<T> {
        r.object(i).map_or(Ok(default), |object| {
            T::from_object(&object).map_err(|error| r.explain(i, error))
        })
    }
}

/// The optional arguments that a structure defines.
pub trait Options: Default {
    /// The arguments for a signature, in the order of Python.
    fn describe(py: Python<'_>) -> PyResult<Vec<String>>;

    /// Reads them, where `first` is the number of the first one.
    fn read(r: &PythonArgs, first: usize) -> PyResult<Self>;
}

/// The end of a signature: the arguments that a structure defines, and the parenthesis.
pub fn signature_with<T: Options>(start: &str) -> String {
    let options = Python::attach(|py| T::describe(py)).expect("the defaults have a representation");
    let comma = if start.ends_with('(') || options.is_empty() { "" } else { ", " };
    format!("{start}{comma}{})", options.join(", "))
}

/// The default of an option for a signature that is written by hand.
pub fn default_of<T: Setting>(value: T) -> String {
    Python::attach(|py| value.literal(py)).expect("the default has a representation")
}

/// The device and the type of the parameters that a layer makes.
pub fn read_factory(
    r: &PythonArgs,
    first: usize,
) -> PyResult<(Option<Device>, Option<ScalarType>)> {
    Ok((r.get(first)?, r.get(first + 1)?))
}

/// Implements [`Options`]. The fields come in the order of the arguments in Python. `+ device, dtype` at the
/// end adds these two, which most layers have.
macro_rules! options {
    ($($ty:ty { $($field:ident),* $(,)? } $(+ $device:ident, $dtype:ident)?)*) => { $(
        impl $crate::nn::settings::Options for $ty {
            fn describe(py: ::pyo3::Python<'_>) -> ::pyo3::PyResult<Vec<String>> {
                let defaults = <$ty>::default();
                Ok(vec![
                    $($crate::nn::settings::Optional::describe(
                        defaults.$field, py, stringify!($field)
                    )?,)*
                    $(
                        concat!("Device? ", stringify!($device), "=None").to_owned(),
                        concat!("ScalarType? ", stringify!($dtype), "=None").to_owned(),
                    )?
                ])
            }

            fn read(
                r: &$crate::utils::python_arg_parser::PythonArgs,
                first: usize,
            ) -> ::pyo3::PyResult<$ty> {
                let mut options = <$ty>::default();
                let mut place = first;
                $(
                    options.$field =
                        $crate::nn::settings::Optional::read(r, place, options.$field)?;
                    place += 1;
                )*
                $((options.$device, options.$dtype) = $crate::nn::settings::read_factory(r, place)?;)?
                let _ = place;
                Ok(options)
            }
        }
    )* };
}
pub(crate) use options;

/// A field of a layer as an attribute of its object.
pub trait Attribute: Sized {
    fn store(self, module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<()>;

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Self>;
}

impl<T: Setting> Attribute for T {
    fn store(self, module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<()> {
        module.setattr(name, self.to_object(module.py())?)
    }

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<T> {
        T::from_object(&module.getattr(name)?)
    }
}

fn load_tensor(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Option<Tensor>> {
    let object = module.getattr(name)?;
    if let Some(tensor) = as_tensor(&object) {
        return Ok(Some(tensor.shallow_clone()));
    }
    if object.is_none() { Ok(None) } else { Err(wrong_type("a Tensor", &object)) }
}

impl Attribute for Parameter {
    fn store(self, module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<()> {
        module.setattr(name, wrap_with_class(self.into(), &parameter_class(module.py()))?)
    }

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Parameter> {
        let missing = || PyTypeError::new_err(format!("the {name} of the module is None"));
        load_tensor(module, name)?.map(Parameter::from_tensor).ok_or_else(missing)
    }
}

/// A parameter that is not there is noted as `None`.
impl Attribute for Option<Parameter> {
    fn store(self, module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<()> {
        match self {
            Some(parameter) => parameter.store(module, name),
            None => module.call_method1("register_parameter", (name, module.py().None())).map(drop),
        }
    }

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Self> {
        Ok(load_tensor(module, name)?.map(Parameter::from_tensor))
    }
}

impl Attribute for Option<Buffer> {
    fn store(self, module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<()> {
        let py = module.py();
        let tensor = self.map(|buffer| wrap(py, buffer.get())).transpose()?;
        module.call_method1("register_buffer", (name, tensor)).map(drop)
    }

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Self> {
        Ok(load_tensor(module, name)?.map(Buffer::new))
    }
}

/// `Module.__init__` has set it, and `train` changes it.
impl Attribute for Training {
    fn store(self, _: &Bound<'_, PyAny>, _: &Bound<'_, PyString>) -> PyResult<()> {
        Ok(())
    }

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Training> {
        Ok(Training::new(module.getattr(name)?.is_truthy()?))
    }
}

/// A layer of `torch2rust_nn` whose fields are attributes of an object.
pub trait Fields: Sized + Send + Sync {
    /// Assigns the fields, in the order of the original, which is that of the parameters.
    fn store(self, module: &Bound<'_, PyAny>) -> PyResult<()>;

    /// The layer with the attributes of now. Its tensors are those of the object.
    fn load(module: &Bound<'_, PyAny>) -> PyResult<Self>;
}

/// Implements [`Fields`] for layers, whose fields are named in the order in which Python assigns them.
macro_rules! fields {
    ($($ty:ident { $($field:ident),* $(,)? })*) => { $(
        impl $crate::nn::settings::Fields for ::torch2rust::nn::$ty {
            fn store(
                self,
                module: &::pyo3::Bound<'_, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<()> {
                let ::torch2rust::nn::$ty { $($field),* } = self;
                $($crate::nn::settings::Attribute::store(
                    $field, module, ::pyo3::intern!(module.py(), stringify!($field))
                )?;)*
                Ok(())
            }

            fn load(module: &::pyo3::Bound<'_, ::pyo3::PyAny>) -> ::pyo3::PyResult<Self> {
                Ok(::torch2rust::nn::$ty {
                    $($field: $crate::nn::settings::Attribute::load(
                        module, ::pyo3::intern!(module.py(), stringify!($field))
                    )?),*
                })
            }
        }
    )* };
}
pub(crate) use fields;
