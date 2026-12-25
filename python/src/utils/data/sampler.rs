// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/utils/data/sampler.py

//! The samplers. The order of the numbers comes from `torch2rust_data`; the classes note what a program
//! can look at and change, such as `data_source`.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::{OrRaise, without_gil};
use crate::generator::PyGenerator;
use crate::python_variable::tensor_of;
use crate::utils::data::{add_class, class_getitem};
use crate::utils::python_arg_parser::PythonArgs;
use crate::utils::python_numbers::{check_long, is_bool, unpack_index};
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3::{IntoPyObjectExt, intern};
use std::sync::{Mutex, PoisonError};
use torch2rust::Generator;
use torch2rust::utils::data::{
    BatchSampler, RandomSampler, RandomSamplerOpts, Sampler, SamplerIter, SequentialSampler,
    SubsetRandomSampler, WeightedRandomSampler, WeightedRandomSamplerOpts,
};

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

/// The numbers of a sampler of Rust, one after the other.
#[pyclass(frozen)]
pub struct Indices(Mutex<SamplerIter>);

impl Indices {
    fn new(sampler: &impl Sampler) -> Indices {
        Indices(Mutex::new(sampler.iter()))
    }

    /// The next numbers, which are fewer at the end.
    pub fn take(&self, py: Python<'_>, count: usize) -> PyResult<Vec<usize>> {
        without_gil(py, || {
            let mut indices = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            indices.by_ref().take(count).collect()
        })
    }
}

#[pymethods]
impl Indices {
    fn __iter__(slf: Bound<'_, Indices>) -> Bound<'_, Indices> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        Ok(self.take(py, 1)?.first().copied())
    }
}

/// Numbers that stand for the items of a sequence.
#[pyclass(frozen)]
struct Selected {
    indices: Py<Indices>,
    items: Py<PyAny>,
}

#[pymethods]
impl Selected {
    fn __iter__(slf: Bound<'_, Selected>) -> Bound<'_, Selected> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        let next = self.indices.get().take(py, 1)?;
        next.first().map(|index| self.items.bind(py).get_item(index)).transpose()
    }
}

/// The batches of `BatchSampler`, whose items can be anything.
#[pyclass(frozen)]
struct Batches {
    items: Py<PyAny>,
    batch_size: usize,
    drop_last: bool,
}

#[pymethods]
impl Batches {
    fn __iter__(slf: Bound<'_, Batches>) -> Bound<'_, Batches> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        let items = self.items.bind(py);
        let batch = match items.cast::<Indices>() {
            Ok(indices) => PyList::new(py, indices.get().take(py, self.batch_size)?)?,
            Err(_) => {
                let batch = PyList::empty(py);
                for item in items.try_iter()?.take(self.batch_size) {
                    batch.append(item?)?;
                }
                batch
            }
        };
        let is_last = batch.is_empty() || (self.drop_last && batch.len() < self.batch_size);
        Ok((!is_last).then_some(batch))
    }
}

fn indices<'py>(py: Python<'py>, sampler: &impl Sampler) -> PyResult<Object<'py>> {
    Ok(Bound::new(py, Indices::new(sampler))?.into_any())
}

/// The generator that a sampler has as an attribute.
fn generator_of(slf: &Bound<'_, PyAny>) -> PyResult<Option<Generator>> {
    read_generator(&slf.getattr(intern!(slf.py(), "generator"))?)
}

pub fn read_generator(generator: &Bound<'_, PyAny>) -> PyResult<Option<Generator>> {
    if generator.is_none() {
        return Ok(None);
    }
    match generator.cast::<PyGenerator>() {
        Ok(generator) => Ok(Some(generator.get().0.clone())),
        Err(_) => Err(PyTypeError::new_err(format!(
            "expected a torch.Generator, but got {}",
            generator.get_type().name()?
        ))),
    }
}

/// Assigns the arguments of a constructor to attributes with their names.
fn store(r: &PythonArgs, names: &[&str]) -> PyResult<()> {
    for (i, name) in names.iter().enumerate() {
        r.self_object().setattr(*name, r.object(i).map(|value| value.to_owned()))?;
    }
    Ok(())
}

/// A positive integer that is no `bool`.
fn positive(value: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    let number = if check_long(value)? && !is_bool(value) { unpack_index(value)? } else { 0 };
    usize::try_from(number).ok().filter(|number| *number > 0).ok_or_else(|| {
        PyValueError::new_err(format!(
            "{name} should be a positive integer value, but got {name}={value}"
        ))
    })
}

fn no_iterator<'py>(_: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err(()))
}

// SequentialSampler

fn init_sequential<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    store(r, &["data_source"])?;
    none(r.py())
}

/// How many items `data_source` has now.
fn num_items(slf: &Bound<'_, PyAny>) -> PyResult<usize> {
    slf.getattr(intern!(slf.py(), "data_source"))?.len()
}

fn iterate_sequential<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    indices(r.py(), &SequentialSampler::new(num_items(r.self_object())?))
}

fn len_sequential<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    num_items(r.self_object())?.into_bound_py_any(r.py())
}

// RandomSampler

fn init_random<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    store(r, &["data_source", "replacement", "_num_samples", "generator"])?;
    if let Some(replacement) = r.object(1).filter(|replacement| !is_bool(replacement)) {
        return Err(PyTypeError::new_err(format!(
            "replacement should be a boolean value, but got replacement={}",
            replacement.str()?
        )));
    }
    slf.setattr("replacement", r.truth(1)?)?;
    positive(&slf.getattr("num_samples")?, "num_samples")?;
    none(r.py())
}

/// `RandomSampler.num_samples`, which follows the length of `data_source`.
#[pyfunction]
fn num_samples<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let given = slf.getattr("_num_samples")?;
    if given.is_none() { num_items(slf)?.into_bound_py_any(slf.py()) } else { Ok(given) }
}

fn iterate_random<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opts = RandomSamplerOpts {
        replacement: slf.getattr("replacement")?.is_truthy()?,
        num_samples: Some(positive(&slf.getattr("num_samples")?, "num_samples")?),
        generator: generator_of(slf)?,
    };
    indices(r.py(), &RandomSampler::try_new(num_items(slf)?, opts).or_raise()?)
}

fn len_samples<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr("num_samples")
}

// SubsetRandomSampler

fn init_subset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    store(r, &["indices", "generator"])?;
    none(r.py())
}

fn iterate_subset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let items = slf.getattr("indices")?;
    let places: Vec<usize> = (0..items.len()?).collect();
    let sampler = SubsetRandomSampler::new(places, generator_of(slf)?);
    let selected = Selected {
        indices: Bound::new(py, Indices::new(&sampler))?.unbind(),
        items: items.unbind(),
    };
    Ok(Bound::new(py, selected)?.into_any())
}

fn len_subset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr("indices")?.len()?.into_bound_py_any(r.py())
}

// WeightedRandomSampler

fn init_weighted<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let num_samples = r.required(1)?;
    positive(&num_samples, "num_samples")?;
    if let Some(replacement) = r.object(2).filter(|replacement| !is_bool(replacement)) {
        return Err(PyValueError::new_err(format!(
            "replacement should be a boolean value, but got replacement={}",
            replacement.str()?
        )));
    }
    let torch = py.import("torch2rust._C")?;
    let options = pyo3::types::PyDict::new(py);
    options.set_item("dtype", torch.getattr("float64")?)?;
    let functions = torch.getattr("_VariableFunctions")?;
    let weights = functions.call_method("as_tensor", (r.required(0)?,), Some(&options))?;
    if tensor_of(&weights).dim() != 1 {
        return Err(PyValueError::new_err(format!(
            "weights should be a 1d sequence but given weights have shape {}",
            weights.getattr("shape")?.call_method0("__repr__")?
        )));
    }
    slf.setattr("weights", weights)?;
    slf.setattr("num_samples", num_samples)?;
    slf.setattr("replacement", r.object(2).is_none() || r.truth(2)?)?;
    slf.setattr("generator", r.object(3).map(|generator| generator.to_owned()))?;
    none(py)
}

fn iterate_weighted<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let weights = slf.getattr("weights")?;
    let weights = tensor_of(&weights);
    let weights: Vec<f64> = without_gil(r.py(), || weights.try_to_vec())?;
    let opts = WeightedRandomSamplerOpts {
        replacement: slf.getattr("replacement")?.is_truthy()?,
        generator: generator_of(slf)?,
    };
    let num_samples = positive(&slf.getattr("num_samples")?, "num_samples")?;
    indices(r.py(), &WeightedRandomSampler::try_new(weights, num_samples, opts).or_raise()?)
}

// BatchSampler

fn init_batch<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    positive(&r.required(1)?, "batch_size")?;
    if let Some(drop_last) = r.object(2).filter(|drop_last| !is_bool(drop_last)) {
        return Err(PyValueError::new_err(format!(
            "drop_last should be a boolean value, but got drop_last={}",
            drop_last.str()?
        )));
    }
    store(r, &["sampler", "batch_size", "drop_last"])?;
    none(r.py())
}

fn iterate_batch<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let batches = Batches {
        items: slf.getattr("sampler")?.try_iter()?.into_any().unbind(),
        batch_size: positive(&slf.getattr("batch_size")?, "batch_size")?,
        drop_last: slf.getattr("drop_last")?.is_truthy()?,
    };
    Ok(Bound::new(r.py(), batches)?.into_any())
}

/// A sampler about which only the number of its items is known.
struct Length(usize);

impl Sampler for Length {
    fn iter(&self) -> SamplerIter {
        SequentialSampler::new(self.0).iter()
    }

    fn len(&self) -> Option<usize> {
        Some(self.0)
    }
}

fn len_batch<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let items = Length(slf.getattr("sampler")?.len()?);
    let batch_size = positive(&slf.getattr("batch_size")?, "batch_size")?;
    let drop_last = slf.getattr("drop_last")?.is_truthy()?;
    let batches = BatchSampler::try_new(std::sync::Arc::new(items), batch_size, drop_last);
    batches.or_raise()?.len().into_bound_py_any(r.py())
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let file = "torch2rust.utils.data.sampler";
    let methods: Vec<&'static Binding> =
        vec![binding!(Class, c"__iter__", ["__iter__()"], no_iterator)];
    let doc = "The base class of all samplers. `__iter__` gives the numbers of the items in the order of an \
               epoch.\n";
    let base = add_class(module, "Sampler", file, doc, None, methods)?;
    class_getitem(&base)?;
    let base = Some(&base);
    let methods = vec![
        binding!(Class, c"__init__", ["__init__(PyObject* data_source)"], init_sequential),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_sequential),
        binding!(Class, c"__len__", ["__len__()"], len_sequential),
    ];
    add_class(module, "SequentialSampler", file, "The items in their order.\n", base, methods)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            [
                "__init__(PyObject* data_source, PyObject* replacement=False, PyObject* num_samples=None, \
              PyObject* generator=None)"
            ],
            init_random
        ),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_random),
        binding!(Class, c"__len__", ["__len__()"], len_samples),
    ];
    let doc = "The items in a random order, which is another one in every epoch. With `replacement`, an item \
               can come several times.\n";
    let random = add_class(module, "RandomSampler", file, doc, base, methods)?;
    let property = py.import("builtins")?.getattr("property")?;
    random.setattr("num_samples", property.call1((wrap_pyfunction!(num_samples, module)?,))?)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            ["__init__(PyObject* indices, PyObject* generator=None)"],
            init_subset
        ),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_subset),
        binding!(Class, c"__len__", ["__len__()"], len_subset),
    ];
    let doc = "The items with the given numbers in a random order.\n";
    add_class(module, "SubsetRandomSampler", file, doc, base, methods)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            [
                "__init__(PyObject* weights, PyObject* num_samples, PyObject* replacement=True, PyObject* \
              generator=None)"
            ],
            init_weighted
        ),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_weighted),
        binding!(Class, c"__len__", ["__len__()"], len_samples),
    ];
    let doc =
        "Items that are drawn with the probabilities `weights`, which need not have the sum 1.\n";
    add_class(module, "WeightedRandomSampler", file, doc, base, methods)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            ["__init__(PyObject* sampler, PyObject* batch_size, PyObject* drop_last)"],
            init_batch
        ),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_batch),
        binding!(Class, c"__len__", ["__len__()"], len_batch),
    ];
    let doc = "Lists of `batch_size` numbers from another sampler. `drop_last` leaves out the last list if it \
               is shorter.\n";
    add_class(module, "BatchSampler", file, doc, base, methods)?;
    Ok(())
}
