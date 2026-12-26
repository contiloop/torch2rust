// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/utils/python_arg_parser.h (missing: tracing, symbolic numbers, storages, streams, quantization schemes, dispatch keys)
//   partial torch/csrc/utils/python_arg_parser.cpp (missing: tracing, symbolic numbers, storages, streams, quantization schemes, dispatch keys, __torch_dispatch__, modes)

//! Finds out which form of a function a call means, and turns the arguments into values of Rust.
//!
//! A [`PythonArgParser`] knows the signatures of one function, as texts such as
//! `add(Tensor input, Tensor other, *, Scalar alpha=1, Tensor out=None)`. The generator makes them from
//! `native_functions.yaml`; functions that are written by hand state theirs. The signatures are tried in
//! their order, and the first that fits decides.
//!
//! Python gives the arguments as an array, first those without a name. The caller of a function keeps
//! them alive until it returns, so everything here borrows them.

use crate::device::unpack_device;
use crate::dtype::unpack_dtype;
use crate::exceptions::{OrRaise, warn, without_gil};
use crate::generator::PyGenerator;
use crate::layout::PyLayout;
use crate::memory_format::PyMemoryFormat;
use crate::python_variable::{as_tensor, is_exact_tensor, tensor_of};
use crate::utils::disable_torch_function::has_torch_function;
use crate::utils::invalid_arguments::format_invalid_args;
use crate::utils::python_numbers::*;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyList, PyString, PyTuple};
use smallvec::SmallVec;
use std::ops::Deref;
use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust::{Device, Generator, Layout, MemoryFormat, Scalar, ScalarType, Tensor};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_c10::DimVector;

/// The number of parameters that a signature can have.
const MAX_ARGS: usize = 25;

pub type RawObject = *mut ffi::PyObject;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterType {
    Tensor,
    Scalar,
    Int64,
    SymInt,
    Double,
    Complex,
    TensorList,
    IntList,
    FloatList,
    Generator,
    Bool,
    PyObject,
    ScalarType,
    Layout,
    MemoryFormat,
    Device,
    String,
    Dimname,
    DimnameList,
    ScalarList,
}

impl ParameterType {
    fn parse(name: &str) -> Option<ParameterType> {
        Some(match name {
            "Tensor" => ParameterType::Tensor,
            "Scalar" => ParameterType::Scalar,
            "int64_t" | "DeviceIndex" => ParameterType::Int64,
            "SymInt" => ParameterType::SymInt,
            "double" => ParameterType::Double,
            "complex" => ParameterType::Complex,
            "TensorList" | "c10::List<::std::optional<Tensor>>" => ParameterType::TensorList,
            "IntArrayRef" | "SymIntArrayRef" => ParameterType::IntList,
            "ArrayRef<double>" => ParameterType::FloatList,
            "Generator" => ParameterType::Generator,
            "bool" => ParameterType::Bool,
            "PyObject*" => ParameterType::PyObject,
            "ScalarType" => ParameterType::ScalarType,
            "Layout" => ParameterType::Layout,
            "MemoryFormat" => ParameterType::MemoryFormat,
            "Device" => ParameterType::Device,
            "std::string" | "c10::string_view" => ParameterType::String,
            "Dimname" => ParameterType::Dimname,
            "DimnameList" => ParameterType::DimnameList,
            "ScalarList" => ParameterType::ScalarList,
            _ => return None,
        })
    }

    /// The name in messages.
    pub fn type_name(self) -> &'static str {
        match self {
            ParameterType::Tensor => "Tensor",
            ParameterType::Scalar => "Number",
            ParameterType::Int64 | ParameterType::SymInt => "int",
            ParameterType::Double => "float",
            ParameterType::Complex => "complex",
            ParameterType::TensorList => "tuple of Tensors",
            ParameterType::IntList => "tuple of ints",
            ParameterType::FloatList => "tuple of floats",
            ParameterType::Generator => "torch.Generator",
            ParameterType::Bool => "bool",
            ParameterType::PyObject => "object",
            ParameterType::ScalarType => "torch.dtype",
            ParameterType::Layout => "torch.layout",
            ParameterType::MemoryFormat => "torch.memory_format",
            ParameterType::Device => "torch.device",
            ParameterType::String => "str",
            ParameterType::Dimname => "name",
            ParameterType::DimnameList => "tuple of names",
            ParameterType::ScalarList => "tuple of Scalars",
        }
    }
}

/// The names of NumPy for some arguments. A name that a signature has itself comes first.
fn numpy_compatibility_arg_names(name: &str) -> &'static [&'static str] {
    match name {
        "dim" => &["axis"],
        "keepdim" => &["keepdims"],
        "input" => &["x", "a", "x1"],
        "other" => &["x2"],
        _ => &[],
    }
}

/// The functions that take a number where they want a tensor.
fn should_allow_numbers_as_tensors(name: &str) -> bool {
    let name = name.strip_suffix("_out").or(name.strip_suffix('_')).unwrap_or(name);
    matches!(
        name,
        "add"
            | "div"
            | "divide"
            | "mul"
            | "multiply"
            | "sub"
            | "subtract"
            | "true_divide"
            | "copy"
            | "floor_divide"
    ) || matches!(name, "to" | "_to_copy" | "_conj")
}

/// What an argument is when it is missing.
#[derive(Debug, Clone, Default)]
enum DefaultValue {
    /// Also `None`.
    #[default]
    Nothing,
    Bool(bool),
    Int(i64),
    Double(f64),
    Scalar(Scalar),
    IntList(DimVector),
    String(String),
}

/// Reads the digits at the start, like `atol`. A default such as `at::Reduction::Mean` is 0 for the
/// parser of the original, so `torch._C._nn.mse_loss(x, y)` does not reduce.
fn atol(text: &str) -> i64 {
    let end = text
        .char_indices()
        .find(|&(i, c)| !(c.is_ascii_digit() || (i == 0 && c == '-')))
        .map_or(text.len(), |(i, _)| i);
    text[..end].parse().unwrap_or(0)
}

struct FunctionParameter {
    type_: ParameterType,
    optional: bool,
    allow_none: bool,
    keyword_only: bool,
    allow_numbers_as_tensors: bool,
    /// The length of a list for which one number can stand, or 0.
    size: usize,
    name: &'static str,
    /// The name and those of NumPy, as Python has them.
    python_names: SmallVec<[Py<PyString>; 2]>,
    default: DefaultValue,
    default_value: &'static str,
}

impl FunctionParameter {
    /// Reads `IntArrayRef[2] stride=1`. The signatures are constants, so a mistake is a panic.
    fn new(py: Python<'_>, text: &'static str, keyword_only: bool) -> FunctionParameter {
        let (type_, name) = text.split_once(' ').unwrap_or_else(|| panic!("missing type: {text}"));
        let (type_, allow_none) = match type_.strip_suffix('?') {
            Some(type_) => (type_, true),
            None => (type_, false),
        };
        let (type_, size) = match type_.strip_suffix(']').and_then(|t| t.split_once('[')) {
            Some((type_, size)) => (type_, size.parse().unwrap_or(0)),
            None => (type_, 0),
        };
        let type_ = ParameterType::parse(type_).unwrap_or_else(|| panic!("invalid type: {text}"));
        let (name, default) = match name.split_once('=') {
            Some((name, default)) => (name, Some(default)),
            None => (name, None),
        };
        let names = std::iter::once(&name).chain(numpy_compatibility_arg_names(name));
        FunctionParameter {
            type_,
            optional: default.is_some(),
            allow_none: allow_none || default == Some("None"),
            keyword_only,
            allow_numbers_as_tensors: false,
            size,
            name,
            python_names: names.map(|name| PyString::intern(py, name).unbind()).collect(),
            default: default
                .map_or(DefaultValue::Nothing, |text| Self::parse_default(type_, size, text)),
            default_value: default.unwrap_or_default(),
        }
    }

    /// `set_default_str`.
    fn parse_default(type_: ParameterType, size: usize, text: &str) -> DefaultValue {
        if text == "None" {
            return match type_ {
                ParameterType::Bool => DefaultValue::Bool(false),
                _ => DefaultValue::Nothing,
            };
        }
        match type_ {
            ParameterType::Int64 | ParameterType::SymInt => DefaultValue::Int(atol(text)),
            ParameterType::Bool => DefaultValue::Bool(matches!(text, "True" | "true")),
            ParameterType::Double => DefaultValue::Double(text.parse().unwrap_or(0.0)),
            // Whether a number is an integer decides about the type of the result.
            ParameterType::Scalar => DefaultValue::Scalar(match text.parse::<i64>() {
                Ok(value) => Scalar::Long(value),
                Err(_) => Scalar::Double(text.parse().unwrap_or(0.0)),
            }),
            ParameterType::IntList => {
                let list = text.strip_prefix('{').and_then(|text| text.strip_suffix('}'));
                DefaultValue::IntList(match list {
                    Some(items) => items.split(',').map(|item| atol(item.trim())).collect(),
                    None => std::iter::repeat_n(atol(text), size).collect(),
                })
            }
            ParameterType::String => {
                DefaultValue::String(text.trim_matches(['"', '\'']).to_owned())
            }
            _ => DefaultValue::Nothing,
        }
    }

    /// Whether the parameter takes the object. Notes the first element that a list must not have.
    fn check(
        &self,
        object: &Bound<'_, PyAny>,
        argnum: usize,
        overloaded: &mut Overloaded,
        failed_idx: &mut Option<usize>,
    ) -> PyResult<bool> {
        if self.check_type(object, argnum, overloaded, failed_idx)? {
            return Ok(true);
        }
        // Another object that brings its own versions of the functions.
        if as_tensor(object).is_none() && has_torch_function(object)? {
            overloaded.append(object)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn check_type(
        &self,
        object: &Bound<'_, PyAny>,
        argnum: usize,
        overloaded: &mut Overloaded,
        failed_idx: &mut Option<usize>,
    ) -> PyResult<bool> {
        let is_number_tensor =
            || as_tensor(object).is_some_and(|tensor| !tensor.requires_grad() && tensor.dim() == 0);
        Ok(match self.type_ {
            ParameterType::Tensor => {
                overloaded.is_tensor(object)?
                    || (self.allow_numbers_as_tensors && check_scalar(object)?)
            }
            ParameterType::Scalar => check_scalar(object)? || is_number_tensor(),
            ParameterType::Complex => {
                is_complex(object) || check_double(object)? || is_number_tensor()
            }
            ParameterType::Double => check_double(object)? || is_number_tensor(),
            ParameterType::Int64 => {
                check_long(object)?
                    || (is_number_tensor()
                        && as_tensor(object).is_some_and(|t| t.dtype().is_integral_type(false)))
            }
            ParameterType::SymInt => is_int(object)?,
            ParameterType::TensorList => {
                let Some(items) = items(object) else { return Ok(false) };
                for (i, item) in items.iter().enumerate() {
                    if !overloaded.is_tensor(item)? {
                        // The original raises here instead of trying the next signature.
                        return Err(PyTypeError::new_err(format!(
                            "expected Tensor as element {i} in argument {argnum}, but got {}",
                            type_name(item)
                        )));
                    }
                }
                true
            }
            ParameterType::IntList => is_int_list(object, self.size, overloaded, failed_idx)?,
            ParameterType::FloatList => {
                let Some(items) = items(object) else { return Ok(false) };
                match items.first() {
                    Some(first) => check_double(first)? || is_complex(first),
                    None => true,
                }
            }
            ParameterType::ScalarList => {
                let Some(items) = items(object) else { return Ok(false) };
                for item in &items {
                    if !check_scalar(item)? {
                        return Ok(false);
                    }
                }
                true
            }
            ParameterType::Generator => object.is_instance_of::<PyGenerator>(),
            ParameterType::Bool => is_bool(object),
            ParameterType::PyObject => true,
            ParameterType::ScalarType => unpack_dtype(object).is_some(),
            ParameterType::Layout => object.is_instance_of::<PyLayout>(),
            ParameterType::MemoryFormat => object.is_instance_of::<PyMemoryFormat>(),
            ParameterType::Device => {
                object.is_instance_of::<crate::device::PyDevice>()
                    || object.is_instance_of::<PyString>()
                    || check_long(object)?
            }
            ParameterType::String => object.is_instance_of::<PyString>(),
            ParameterType::Dimname => check_dimname(object),
            ParameterType::DimnameList => match items(object) {
                Some(items) => items.first().is_some_and(check_dimname),
                None => self.size == 1 && check_dimname(object),
            },
        })
    }
}

/// The items of a tuple or a list, which are the only sequences that PyTorch takes.
fn items<'py>(object: &Bound<'py, PyAny>) -> Option<Vec<Bound<'py, PyAny>>> {
    if let Ok(tuple) = object.cast::<PyTuple>() {
        Some(tuple.iter().collect())
    } else {
        object.cast::<PyList>().ok().map(|list| list.iter().collect())
    }
}

/// The name of a dimension, or `None` for one without a name.
fn check_dimname(object: &Bound<'_, PyAny>) -> bool {
    object.is_none() || object.is_instance_of::<PyString>()
}

/// `is_int_or_symint`: an integer, or something that can be an index.
fn is_int(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    if check_long(object)? {
        return Ok(true);
    }
    if let Some(tensor) = as_tensor(object)
        && tensor.numel() == 1
        && tensor.dtype().is_integral_type(true)
    {
        return Ok(true);
    }
    check_index(object)
}

/// `is_int_or_symint_list`. Only the first item decides, as in the original. The others cause an error
/// when they are read.
fn is_int_list(
    object: &Bound<'_, PyAny>,
    size: usize,
    overloaded: &mut Overloaded,
    failed_idx: &mut Option<usize>,
) -> PyResult<bool> {
    let first = if let Ok(tuple) = object.cast::<PyTuple>() {
        if tuple.is_empty() { None } else { Some(tuple.get_item(0)?) }
    } else if let Ok(list) = object.cast::<PyList>() {
        if list.is_empty() { None } else { Some(list.get_item(0)?) }
    } else {
        return Ok(size > 0 && is_int(object)?);
    };
    let Some(first) = first else { return Ok(true) };
    if is_int(&first)? {
        return Ok(true);
    }
    if !is_exact_tensor(&first) && has_torch_function(&first)? {
        overloaded.append(&first)?;
        return Ok(true);
    }
    *failed_idx = Some(0);
    Ok(false)
}

pub fn type_name(object: &Bound<'_, PyAny>) -> String {
    let class = object.get_type();
    let name = class.name().map(|name| name.to_string()).unwrap_or_default();
    // `tp_name` has the module for classes that a library defines, but not for those of a program.
    match class.module() {
        Ok(module) if module == "numpy" => format!("numpy.{name}"),
        _ => name,
    }
}

/// The arguments whose class has its own versions of the functions (`__torch_function__`), one for each
/// class and those of subclasses first.
#[derive(Default)]
pub struct Overloaded(SmallVec<[Py<PyAny>; 1]>);

impl Overloaded {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Py<PyAny>> {
        self.0.iter()
    }

    /// `is_tensor_and_append_overloaded`.
    #[inline]
    fn is_tensor(&mut self, object: &Bound<'_, PyAny>) -> PyResult<bool> {
        if is_exact_tensor(object) {
            return Ok(true);
        }
        if has_torch_function(object)? {
            self.append(object)?;
            return Ok(true);
        }
        Ok(as_tensor(object).is_some())
    }

    pub fn append(&mut self, object: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = object.py();
        let class = object.get_type();
        if self.0.iter().any(|known| known.bind(py).get_type().is(&class)) {
            return Ok(());
        }
        let mut place = self.0.len();
        for (i, known) in self.0.iter().enumerate() {
            if class.is_subclass(&known.bind(py).get_type())? {
                place = i;
                break;
            }
        }
        self.0.insert(place, object.clone().unbind());
        Ok(())
    }
}

struct FunctionSignature {
    name: &'static str,
    params: Vec<FunctionParameter>,
    min_args: usize,
    max_pos_args: usize,
    /// The number of the signature in the list of the function.
    index: usize,
    hidden: bool,
    deprecated: bool,
}

/// The arguments of a call as Python passes them: first those without a name, then those whose names
/// are in `names`.
#[derive(Clone, Copy)]
pub struct CallArguments<'a, 'py> {
    py: Python<'py>,
    positional: &'a [RawObject],
    keywords: &'a [RawObject],
    names: Option<&'a Bound<'py, PyTuple>>,
}

impl<'a, 'py> CallArguments<'a, 'py> {
    /// # Safety
    ///
    /// The pointers are those of objects that live as long as `'a`.
    pub unsafe fn new(
        py: Python<'py>,
        positional: &'a [RawObject],
        keywords: &'a [RawObject],
        names: Option<&'a Bound<'py, PyTuple>>,
    ) -> CallArguments<'a, 'py> {
        CallArguments { py, positional, keywords, names }
    }

    pub fn py(&self) -> Python<'py> {
        self.py
    }

    pub fn len(&self) -> usize {
        self.positional.len() + self.keywords.len()
    }

    fn object(&self, pointer: RawObject) -> Borrowed<'a, 'py, PyAny> {
        // SAFETY: `new` got pointers to objects that live long enough.
        unsafe { Borrowed::from_ptr(self.py, pointer) }
    }

    pub fn positional(&self) -> impl Iterator<Item = Borrowed<'a, 'py, PyAny>> {
        let this = *self;
        self.positional.iter().map(move |pointer| this.object(*pointer))
    }

    /// The names and values of the others.
    pub fn keywords(&self) -> impl Iterator<Item = (Bound<'py, PyAny>, Borrowed<'a, 'py, PyAny>)> {
        let this = *self;
        let names = self.names.into_iter().flat_map(|names| names.iter());
        names.zip(self.keywords).map(move |(name, pointer)| (name, this.object(*pointer)))
    }

    /// The value for one of the names of a parameter.
    fn find(&self, wanted: &[Py<PyString>]) -> PyResult<RawObject> {
        let Some(names) = self.names else { return Ok(null_mut()) };
        for wanted in wanted {
            // Names in the text of a program are the same objects as those here.
            for (i, name) in names.iter_borrowed().enumerate() {
                if name.as_ptr() == wanted.as_ptr() {
                    return Ok(self.keywords[i]);
                }
            }
            for (i, name) in names.iter_borrowed().enumerate() {
                if name.eq(wanted)? {
                    return Ok(self.keywords[i]);
                }
            }
        }
        Ok(null_mut())
    }
}

/// The arguments in the order of the parameters. A null pointer is a missing one, or `None`.
struct ParsedArgs {
    args: [RawObject; MAX_ARGS],
    /// Whether the first parameter takes all arguments, as in `x.view(2, 3)`.
    varargs: bool,
}

impl FunctionSignature {
    fn new(py: Python<'_>, text: &'static str, index: usize) -> FunctionSignature {
        let (text, flag) = text.split_once('|').unwrap_or((text, ""));
        let (name, params) = text.split_once('(').expect("a signature has a parenthesis");
        let params = params.strip_suffix(')').expect("a signature ends with a parenthesis");
        let mut keyword_only = false;
        let mut parsed = Vec::new();
        for param in params.split(", ").filter(|param| !param.is_empty()) {
            if param == "*" {
                keyword_only = true;
                continue;
            }
            let mut param = FunctionParameter::new(py, param, keyword_only);
            param.allow_numbers_as_tensors = should_allow_numbers_as_tensors(name);
            parsed.push(param);
        }
        assert!(parsed.len() <= MAX_ARGS, "{name} has too many parameters");
        FunctionSignature {
            name,
            min_args: parsed.iter().filter(|param| !param.optional).count(),
            max_pos_args: parsed.iter().filter(|param| !param.keyword_only).count(),
            params: parsed,
            index,
            hidden: !flag.is_empty(),
            deprecated: flag == "deprecated",
        }
    }

    /// The parameters with the names of the types that users know.
    fn describe(&self) -> String {
        let mut parts = Vec::new();
        let mut keyword_already = false;
        for param in &self.params {
            if param.keyword_only && !keyword_already {
                parts.push("*".to_owned());
                keyword_already = true;
            }
            let default =
                if param.optional { format!(" = {}", param.default_value) } else { String::new() };
            parts.push(format!("{} {}{default}", param.type_.type_name(), param.name));
        }
        format!("({})", parts.join(", "))
    }

    /// `x.view(2, 3)`: whether the first parameter can take all positional arguments.
    fn allows_varargs(&self, call: &CallArguments, overloaded: &mut Overloaded) -> PyResult<bool> {
        let [param, ..] = &self.params[..] else { return Ok(false) };
        if self.max_pos_args != 1 || param.type_ != ParameterType::IntList {
            return Ok(false);
        }
        let Some(first) = call.positional().next() else { return Ok(true) };
        if is_int(&first)? {
            return Ok(true);
        }
        if !is_exact_tensor(&first) && has_torch_function(&first)? {
            overloaded.append(&first)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Fills `dst` and returns `true` if the arguments fit. With `raise_exception`, an argument that
    /// does not fit is an error that says why.
    fn parse(
        &self,
        call: &CallArguments,
        dst: &mut ParsedArgs,
        overloaded: &mut Overloaded,
        raise_exception: bool,
    ) -> PyResult<bool> {
        let nargs = call.positional.len();
        let mut remaining_kwargs = call.keywords.len();
        let mut arg_pos = 0;
        let allow_varargs = self.allows_varargs(call, overloaded)?;
        dst.varargs = false;
        if nargs > self.max_pos_args && !allow_varargs {
            return if raise_exception { Err(self.extra_args(nargs)) } else { Ok(false) };
        }
        for (i, param) in self.params.iter().enumerate() {
            let mut is_kwd = false;
            let pointer = if arg_pos < nargs {
                if param.keyword_only {
                    return if raise_exception { Err(self.extra_args(nargs)) } else { Ok(false) };
                }
                call.positional[arg_pos]
            } else if remaining_kwargs > 0 {
                is_kwd = true;
                call.find(&param.python_names)?
            } else {
                is_kwd = true;
                null_mut()
            };
            if pointer.is_null() {
                if !param.optional {
                    return if raise_exception { Err(self.missing_args(i)) } else { Ok(false) };
                }
                dst.args[i] = null_mut();
                continue;
            }
            let object = call.object(pointer);
            let mut failed_idx = None;
            if param.allow_none && object.is_none() {
                dst.args[i] = null_mut();
            } else if param.check(&object, i, overloaded, &mut failed_idx)? {
                dst.args[i] = pointer;
            } else if allow_varargs && arg_pos == 0 && !is_kwd {
                dst.args[i] = pointer;
                dst.varargs = true;
                arg_pos = nargs;
                continue;
            } else if raise_exception {
                return Err(self.wrong_type(
                    param,
                    &object,
                    (!is_kwd).then_some(arg_pos),
                    failed_idx,
                ));
            } else {
                return Ok(false);
            }
            if is_kwd {
                remaining_kwargs -= 1;
            } else {
                arg_pos += 1;
            }
        }
        if remaining_kwargs > 0 {
            return if raise_exception { Err(self.extra_kwargs(call, nargs)) } else { Ok(false) };
        }
        Ok(true)
    }

    #[cold]
    fn wrong_type(
        &self,
        param: &FunctionParameter,
        object: &Bound<'_, PyAny>,
        position: Option<usize>,
        failed_idx: Option<usize>,
    ) -> PyErr {
        let (function, name, wanted) = (self.name, param.name, param.type_.type_name());
        let position = position.map(|i| format!(" (position {})", i + 1)).unwrap_or_default();
        let head = format!("{function}(): argument '{name}'{position} must be {wanted}");
        let item = failed_idx.filter(|_| !position.is_empty()).map(|i| {
            let item = object.get_item(i).unwrap_or_else(|_| object.clone());
            format!("but found element of type {} at pos {i}", type_name(&item))
        });
        PyTypeError::new_err(match item {
            Some(item) => format!("{head}, {item}"),
            None => format!("{head}, not {}", type_name(object)),
        })
    }

    #[cold]
    fn extra_args(&self, nargs: usize) -> PyErr {
        let (name, min, max) = (self.name, self.min_args, self.max_pos_args);
        PyTypeError::new_err(if min != max {
            format!(
                "{name}() takes from {min} to {max} positional arguments but {nargs} were given"
            )
        } else {
            let (s, was) =
                (if max == 1 { "" } else { "s" }, if nargs == 1 { "was" } else { "were" });
            format!("{name}() takes {max} positional argument{s} but {nargs} {was} given")
        })
    }

    #[cold]
    fn missing_args(&self, first: usize) -> PyErr {
        let missing: Vec<String> = self.params[first..]
            .iter()
            .filter(|param| !param.optional)
            .map(|param| format!("\"{}\"", param.name))
            .collect();
        // The original has the plural for one argument.
        let s = if missing.len() == 1 { "s" } else { "" };
        PyTypeError::new_err(format!(
            "{}() missing {} required positional argument{s}: {}",
            self.name,
            missing.len(),
            missing.join(", ")
        ))
    }

    #[cold]
    fn extra_kwargs(&self, call: &CallArguments, nargs: usize) -> PyErr {
        for (key, _) in call.keywords() {
            let Ok(key) = key.extract::<String>() else {
                return PyTypeError::new_err("keywords must be strings");
            };
            match self.params.iter().position(|param| param.name == key) {
                None => {
                    return PyTypeError::new_err(format!(
                        "{}() got an unexpected keyword argument '{key}'",
                        self.name
                    ));
                }
                Some(i) if i < nargs => {
                    return PyTypeError::new_err(format!(
                        "{}() got multiple values for argument '{key}'",
                        self.name
                    ));
                }
                Some(_) => {}
            }
        }
        PyTypeError::new_err("invalid keyword arguments")
    }
}

pub struct PythonArgParser {
    /// Those that PyTorch no longer recommends come last.
    signatures: Vec<FunctionSignature>,
    has_warned: AtomicBool,
}

impl PythonArgParser {
    pub fn new(py: Python<'_>, texts: &[&'static str]) -> PythonArgParser {
        let mut signatures: Vec<FunctionSignature> =
            texts.iter().enumerate().map(|(i, text)| FunctionSignature::new(py, text, i)).collect();
        signatures.sort_by_key(|signature| signature.deprecated);
        PythonArgParser { signatures, has_warned: AtomicBool::new(false) }
    }

    /// The texts of the signatures for users.
    fn descriptions(&self) -> Vec<String> {
        let visible = self.signatures.iter().filter(|signature| !signature.hidden);
        visible.map(FunctionSignature::describe).collect()
    }

    pub fn parse<'a, 'py>(
        &'a self,
        self_: Option<&'a Bound<'py, PyAny>>,
        call: CallArguments<'a, 'py>,
    ) -> PyResult<PythonArgs<'a, 'py>> {
        let mut parsed = ParsedArgs { args: [null_mut(); MAX_ARGS], varargs: false };
        let is_only = self.signatures.len() == 1;
        for signature in &self.signatures {
            let mut overloaded = Overloaded::default();
            if let Some(self_) = self_
                && !is_exact_tensor(self_)
                && has_torch_function(self_)?
            {
                overloaded.append(self_)?;
            }
            if signature.parse(&call, &mut parsed, &mut overloaded, is_only)? {
                if signature.deprecated {
                    self.warn_deprecated(call.py, signature)?;
                }
                return Ok(PythonArgs { call, self_, signature, parsed, overloaded });
            }
        }
        Err(self.explain(&call))
    }

    #[cold]
    fn warn_deprecated(&self, py: Python<'_>, signature: &FunctionSignature) -> PyResult<()> {
        if self.has_warned.swap(true, Ordering::Relaxed) {
            return Ok(());
        }
        let name = signature.name;
        let mut message =
            format!("This overload of {name} is deprecated:\n\t{name}{}", signature.describe());
        let others = self.descriptions();
        if !others.is_empty() {
            message += "\nConsider using one of the following signatures instead:";
            for other in others {
                message += &format!("\n\t{name}{other}");
            }
        }
        warn(py, &message)
    }

    /// `print_error`: why no signature fits.
    #[cold]
    fn explain(&self, call: &CallArguments) -> PyErr {
        let fits = |signature: &&FunctionSignature| {
            (signature.min_args..=signature.params.len()).contains(&call.len()) && !signature.hidden
        };
        let plausible: Vec<&FunctionSignature> = self.signatures.iter().filter(fits).collect();
        if let [signature] = plausible[..] {
            let mut parsed = ParsedArgs { args: [null_mut(); MAX_ARGS], varargs: false };
            let result = signature.parse(call, &mut parsed, &mut Overloaded::default(), true);
            if let Err(error) = result {
                return error;
            }
        }
        let name = format!("{}()", self.signatures[0].name);
        PyTypeError::new_err(format_invalid_args(call, &name, &self.descriptions()))
    }
}

/// The signatures of a function.
pub enum Texts {
    Constant(&'static [&'static str]),
    /// One signature whose defaults are defined elsewhere.
    Made(fn() -> String),
}

/// A [`PythonArgParser`] that is made when a function is called for the first time.
pub struct LazyParser {
    texts: Texts,
    made: OnceLock<[&'static str; 1]>,
    parser: PyOnceLock<PythonArgParser>,
}

impl LazyParser {
    pub const fn new(texts: &'static [&'static str]) -> LazyParser {
        LazyParser::from_texts(Texts::Constant(texts))
    }

    pub const fn from_texts(texts: Texts) -> LazyParser {
        LazyParser { texts, made: OnceLock::new(), parser: PyOnceLock::new() }
    }

    fn texts(&self) -> &[&'static str] {
        match self.texts {
            Texts::Constant(texts) => texts,
            // The function lives as long as the program, and so does its signature.
            Texts::Made(make) => self.made.get_or_init(|| [make().leak()]),
        }
    }

    /// The signature as `inspect` reads it: `forward($self, input, *, scale=None)`.
    pub fn text_signature(&self) -> String {
        let text = self.texts()[0];
        let (name, params) = text.split_once('(').unwrap_or((text, ")"));
        let params = params.strip_suffix(')').unwrap_or(params).split(", ").map(|param| {
            // Without the type.
            let param = param.split_once(' ').map_or(param, |(_, param)| param);
            param.replace(['{', '}'], "")
        });
        let params = std::iter::once("$self".to_owned()).chain(params);
        let params: Vec<String> = params.filter(|param| !param.is_empty()).collect();
        format!("{name}({})", params.join(", "))
    }

    /// The signatures for people, a line for each. Those whose dimensions have names are not among them,
    /// because calling one is an error.
    pub fn documentation(&self) -> String {
        let is_supported = |text: &&&str| !text.contains("Dimname");
        let texts = self.texts().iter().filter(is_supported);
        let lines = texts.map(|text| match text.split_once('|') {
            Some((text, _)) => format!("{text} (deprecated)"),
            None => (*text).to_owned(),
        });
        lines.collect::<Vec<_>>().join("\n")
    }

    #[inline]
    pub fn get(&self, py: Python<'_>) -> &PythonArgParser {
        self.parser.get_or_init(py, || PythonArgParser::new(py, self.texts()))
    }
}

/// A tensor that belongs to an argument, or one that was made from a number.
pub enum TensorArg<'a> {
    Borrowed(&'a Tensor),
    Owned(Tensor),
}

impl Deref for TensorArg<'_> {
    type Target = Tensor;

    #[inline]
    fn deref(&self) -> &Tensor {
        match self {
            TensorArg::Borrowed(tensor) => tensor,
            TensorArg::Owned(tensor) => tensor,
        }
    }
}

/// The arguments of a call after the parser has found the signature.
pub struct PythonArgs<'a, 'py> {
    call: CallArguments<'a, 'py>,
    pub self_: Option<&'a Bound<'py, PyAny>>,
    signature: &'a FunctionSignature,
    parsed: ParsedArgs,
    pub overloaded: Overloaded,
}

impl<'a, 'py> PythonArgs<'a, 'py> {
    #[inline]
    pub fn py(&self) -> Python<'py> {
        self.call.py
    }

    /// The number of the signature among those of the function.
    #[inline]
    pub fn idx(&self) -> usize {
        self.signature.index
    }

    /// The tensor whose method was called.
    #[inline]
    pub fn self_tensor(&self) -> &'a Tensor {
        tensor_of(self.self_object())
    }

    #[inline]
    pub fn self_object(&self) -> &'a Bound<'py, PyAny> {
        self.self_.expect("only methods ask for their object")
    }

    #[inline]
    pub fn is_none(&self, i: usize) -> bool {
        self.parsed.args[i].is_null()
    }

    /// The argument as Python gave it.
    #[inline]
    pub fn object(&self, i: usize) -> Option<Borrowed<'a, 'py, PyAny>> {
        (!self.is_none(i)).then(|| self.call.object(self.parsed.args[i]))
    }

    /// Adds the names of the function and the argument to an error about its type or value.
    #[cold]
    pub fn explain(&self, i: usize, error: PyErr) -> PyErr {
        let (py, name) = (self.py(), self.signature.name);
        let message = format!("{name}(): argument '{}': {}", self.param(i).name, error.value(py));
        if error.is_instance_of::<PyTypeError>(py) {
            PyTypeError::new_err(message)
        } else if error.is_instance_of::<PyValueError>(py) {
            PyValueError::new_err(message)
        } else {
            error
        }
    }

    /// Whether an argument of any type is true, as Python decides it.
    pub fn truth(&self, i: usize) -> PyResult<bool> {
        let default = || Ok(self.param(i).default_value == "True");
        self.object(i).map_or_else(default, |object| object.is_truthy())
    }

    /// An argument of any type that has to be a text.
    pub fn text(&self, i: usize) -> PyResult<String> {
        let default = || Ok(self.param(i).default_value.trim_matches('\'').to_owned());
        self.object(i).map_or_else(default, |object| object.extract())
    }

    /// The object of an argument that is not optional.
    pub fn required(&self, i: usize) -> PyResult<Bound<'py, PyAny>> {
        let name = self.param(i).name;
        self.object(i).map(|object| object.to_owned()).ok_or_else(|| {
            PyTypeError::new_err(format!(
                "{}(): argument '{name}' must not be None",
                self.signature.name
            ))
        })
    }

    fn param(&self, i: usize) -> &'a FunctionParameter {
        &self.signature.params[i]
    }

    pub fn tensor(&self, i: usize) -> PyResult<TensorArg<'a>> {
        let missing =
            || PyTypeError::new_err(format!("expected Tensor as argument {i}, but got NoneType"));
        self.optional_tensor(i)?.ok_or_else(missing)
    }

    #[inline]
    pub fn optional_tensor(&self, i: usize) -> PyResult<Option<TensorArg<'a>>> {
        let Some(object) = self.object(i) else { return Ok(None) };
        if let Some(tensor) = borrowed_tensor(object) {
            return Ok(Some(TensorArg::Borrowed(tensor)));
        }
        let number = wrapped_scalar_tensor(unpack_scalar(&object)?).or_raise()?;
        Ok(Some(TensorArg::Owned(number)))
    }

    /// The tensors of a list whose length the signature states.
    pub fn tensorlist_n<const N: usize>(&self, i: usize) -> PyResult<[Tensor; N]> {
        let tensors: Vec<Tensor> = self.get(i)?;
        let count = tensors.len();
        tensors.try_into().map_err(|_| {
            PyTypeError::new_err(format!("expected tuple of {N} elements but got {count}"))
        })
    }

    /// The argument in the type that an operator wants, or its default.
    #[inline]
    pub fn get<T: FromArgument>(&self, i: usize) -> PyResult<T> {
        T::from_argument(self, i)
    }

    /// The integers of a list, or one integer that stands for several.
    fn intlist(&self, i: usize) -> PyResult<DimVector> {
        let param = self.param(i);
        let Some(object) = self.object(i) else {
            return Ok(match &param.default {
                DefaultValue::IntList(list) => list.clone(),
                _ => DimVector::new(),
            });
        };
        if self.parsed.varargs {
            return self
                .call
                .positional()
                .enumerate()
                .map(|(k, o)| self.list_item(i, k, &o))
                .collect();
        }
        if let Ok(tuple) = object.cast::<PyTuple>() {
            return tuple
                .iter_borrowed()
                .enumerate()
                .map(|(k, o)| self.list_item(i, k, &o))
                .collect();
        }
        if let Ok(list) = object.cast::<PyList>() {
            return list.iter().enumerate().map(|(k, o)| self.list_item(i, k, &o)).collect();
        }
        let value = match as_tensor(&object) {
            Some(tensor) => item_as_int(self.py(), tensor)?,
            None => unpack_index(&object)?,
        };
        Ok(std::iter::repeat_n(value, param.size).collect())
    }

    fn list_item(&self, i: usize, place: usize, object: &Bound<'py, PyAny>) -> PyResult<i64> {
        let value = match as_tensor(object) {
            Some(tensor) if tensor.numel() == 1 && tensor.dtype().is_integral_type(true) => {
                return item_as_int(self.py(), tensor);
            }
            Some(_) => None,
            None => match unpack_index(object) {
                Ok(value) => return Ok(value),
                Err(error) => Some(error),
            },
        };
        let param = self.param(i);
        let reason = match value {
            Some(error) => error.value(object.py()).to_string(),
            None => {
                let wanted = param.type_.type_name();
                format!("type must be {wanted},but got {}", type_name(object))
            }
        };
        Err(PyTypeError::new_err(format!(
            "{}(): argument '{}' failed to unpack the object at pos {} with error \"{reason}\"",
            self.signature.name,
            param.name,
            place + 1
        )))
    }

    /// `check_out_type_matches`: `out` decides about the type of the result, so the other arguments must
    /// not say something else.
    pub fn check_out_type_matches(
        &self,
        out: usize,
        dtype: usize,
        layout: usize,
        device: usize,
    ) -> PyResult<()> {
        let out = self.tensor(out)?;
        let error = |what: &str, given: String, own: String| {
            PyRuntimeError::new_err(format!(
                "{what} {given} does not match {what} of out parameter ({own})"
            ))
        };
        if let Some(dtype) = self.get::<Option<ScalarType>>(dtype)?
            && dtype != out.dtype()
        {
            let names = [dtype, out.dtype()].map(ScalarType::name);
            return Err(error("dtype", names[0].to_owned(), names[1].to_owned()));
        }
        if let Some(layout) = self.get::<Option<Layout>>(layout)?
            && layout != out.layout()
        {
            return Err(error("layout", layout.to_string(), out.layout().to_string()));
        }
        if let Some(device) = self.get::<Option<Device>>(device)?
            && device.device_type() != out.device().device_type()
        {
            let names = [device, out.device()].map(|device| device.device_type().to_string());
            return Err(error("device type", names[0].clone(), names[1].clone()));
        }
        Ok(())
    }
}

/// The tensor of an argument, for as long as the argument lives.
#[inline]
fn borrowed_tensor<'a>(object: Borrowed<'a, '_, PyAny>) -> Option<&'a Tensor> {
    as_tensor(&object).map(|tensor| {
        // SAFETY: the tensor is a part of the object, which never replaces it. The object lives for `'a`,
        // because the caller of the function holds it.
        unsafe { &*std::ptr::from_ref(tensor) }
    })
}

fn item_as_int(py: Python<'_>, tensor: &Tensor) -> PyResult<i64> {
    without_gil(py, || tensor.try_item()?.to::<i64>())
}

/// A type that an argument can have in Rust.
pub trait FromArgument: Sized {
    fn omitted(_args: &PythonArgs) -> Option<Self> {
        None
    }
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Self>;
}

impl FromArgument for i64 {
    #[inline]
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<i64> {
        match args.object(i) {
            Some(object) => match as_tensor(&object) {
                Some(tensor) => item_as_int(args.py(), tensor),
                None => unpack_index(&object),
            },
            None => match &args.param(i).default {
                DefaultValue::Int(value) => Ok(*value),
                _ => Ok(0),
            },
        }
    }
}

impl FromArgument for f64 {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<f64> {
        match args.object(i) {
            Some(object) => unpack_double(&object),
            None => match &args.param(i).default {
                DefaultValue::Double(value) => Ok(*value),
                _ => Ok(0.0),
            },
        }
    }
}

impl FromArgument for bool {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<bool> {
        match args.object(i) {
            Some(object) => object.extract(),
            None => Ok(matches!(args.param(i).default, DefaultValue::Bool(true))),
        }
    }
}

impl FromArgument for Scalar {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Scalar> {
        match args.object(i) {
            Some(object) => unpack_scalar(&object),
            None => match &args.param(i).default {
                DefaultValue::Scalar(value) => Ok(*value),
                _ => Ok(Scalar::Long(0)),
            },
        }
    }
}

impl FromArgument for String {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<String> {
        match args.object(i) {
            Some(object) => object.extract(),
            None => match &args.param(i).default {
                DefaultValue::String(value) => Ok(value.clone()),
                _ => Ok(String::new()),
            },
        }
    }
}

impl FromArgument for DimVector {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<DimVector> {
        args.intlist(i)
    }
}

impl FromArgument for Vec<Tensor> {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Vec<Tensor>> {
        let Some(object) = args.object(i) else { return Ok(Vec::new()) };
        let items = items(&object).unwrap_or_default();
        items.iter().map(|item| Ok(tensor_of(item).shallow_clone())).collect()
    }
}

impl FromArgument for Vec<Option<Tensor>> {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Vec<Option<Tensor>>> {
        Ok(Vec::<Tensor>::from_argument(args, i)?.into_iter().map(Some).collect())
    }
}

impl FromArgument for Vec<Scalar> {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Vec<Scalar>> {
        let Some(object) = args.object(i) else { return Ok(Vec::new()) };
        items(&object).unwrap_or_default().iter().map(unpack_scalar).collect()
    }
}

impl FromArgument for Vec<f64> {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Vec<f64>> {
        let Some(object) = args.object(i) else { return Ok(Vec::new()) };
        let unpack = |(k, item): (usize, &Bound<'_, PyAny>)| {
            unpack_double(item).map_err(|_| {
                let param = args.param(i);
                PyTypeError::new_err(format!(
                    "{}(): argument '{}' must be {}, but found element of type {} at pos {}",
                    args.signature.name,
                    param.name,
                    param.type_.type_name(),
                    type_name(item),
                    k + 1
                ))
            })
        };
        items(&object).unwrap_or_default().iter().enumerate().map(unpack).collect()
    }
}

impl FromArgument for ScalarType {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<ScalarType> {
        let given = args.object(i).and_then(|object| unpack_dtype(&object));
        Ok(given.unwrap_or_else(torch2rust::get_default_dtype))
    }
}

impl FromArgument for Layout {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Layout> {
        let Some(object) = args.object(i) else { return Ok(Layout::Strided) };
        Ok(object.cast::<PyLayout>()?.get().0)
    }
}

impl FromArgument for MemoryFormat {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<MemoryFormat> {
        let Some(object) = args.object(i) else { return Ok(MemoryFormat::Contiguous) };
        Ok(object.cast::<PyMemoryFormat>()?.get().0)
    }
}

impl FromArgument for Device {
    fn omitted(args: &PythonArgs) -> Option<Self> {
        crate::settings::factory_device(args.signature.name)
    }
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Device> {
        match args.object(i) {
            Some(object) => unpack_device(&object),
            None => Ok(Self::omitted(args).unwrap_or(torch2rust::DeviceType::CPU.into())),
        }
    }
}

impl FromArgument for Generator {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Generator> {
        let object = args.object(i).ok_or_else(|| PyValueError::new_err("expected a generator"))?;
        Ok(object.cast::<PyGenerator>()?.get().0.clone())
    }
}

/// An argument that may be missing. If it has a default other than `None`, that is the value.
impl<T: FromArgument> FromArgument for Option<T> {
    fn from_argument(args: &PythonArgs, i: usize) -> PyResult<Option<T>> {
        if args.is_none(i) && matches!(args.param(i).default_value, "" | "None") {
            return Ok(T::omitted(args));
        }
        T::from_argument(args, i).map(Some)
    }
}
