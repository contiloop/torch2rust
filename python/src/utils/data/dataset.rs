// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/utils/data/dataset.py

//! The datasets.

use crate::binding::{Binding, Object, binding};
use crate::class::KnownClass;
use crate::exceptions::{warn, without_gil};
use crate::missing::NotInTorch2rust;
use crate::python_variable::as_tensor;
use crate::utils::data::sampler::read_generator;
use crate::utils::data::{add_class, class_getitem};
use crate::utils::python_arg_parser::{CallArguments, PythonArgs};
use crate::utils::python_numbers::{check_long, is_bool};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyAssertionError, PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use torch2rust::utils::data::{Dataset, RandomSplitOpts, SplitLengths, try_random_split_opts};

pub static ITERABLE_DATASET: KnownClass = KnownClass::new();
pub static TENSOR_DATASET: KnownClass = KnownClass::new();
pub static SUBSET: KnownClass = KnownClass::new();

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

fn no_item<'py>(_: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err("Subclasses of Dataset should implement __getitem__."))
}

/// `dataset + other` is a `ConcatDataset`.
fn concatenate<'py>(_: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Err(NotInTorch2rust::error("torch.utils.data.ConcatDataset"))
}

// TensorDataset

fn init_tensors<'py>(
    slf: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    if let Some((name, _)) = call.keywords().next() {
        let message = format!("__init__() got an unexpected keyword argument '{name}'");
        return Err(PyTypeError::new_err(message));
    }
    let tensors: Vec<_> = call.positional().collect();
    // The length is that of the first one.
    let sizes = tensors.iter().map(|tensor| tensor.call_method1("size", (0,))?.extract::<i64>());
    let sizes: Vec<i64> = sizes.collect::<PyResult<_>>()?;
    if sizes.iter().any(|size| *size != sizes[0]) {
        return Err(PyAssertionError::new_err("Size mismatch between tensors"));
    }
    slf.setattr("tensors", PyTuple::new(py, tensors)?)?;
    none(py)
}

fn tensors_of<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Vec<Object<'py>>> {
    slf.getattr("tensors")?.try_iter()?.collect()
}

fn get_tensors<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let index = r.required(0)?;
    let items = tensors_of(r.self_object())?.into_iter().map(|tensor| tensor.get_item(&index));
    Ok(PyTuple::new(r.py(), items.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

fn len_tensors<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr("tensors")?.get_item(0)?.call_method1("size", (0,))
}

/// A whole batch of a `TensorDataset`, or of parts of one, which is the same as that of the items but takes
/// one operator for each tensor. `None` if the dataset is another one.
pub fn tensor_batch<'py>(
    dataset: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
) -> PyResult<Option<Object<'py>>> {
    let py = dataset.py();
    let class = dataset.get_type();
    let Ok(mut indices) = indices.extract::<Vec<i64>>() else { return Ok(None) };
    if class.is(SUBSET.get(py)) {
        let own = dataset.getattr("indices")?;
        let own = indices.iter().map(|index| own.get_item(index)).collect::<PyResult<Vec<_>>>()?;
        return tensor_batch(&dataset.getattr("dataset")?, PyList::new(py, own)?.as_any());
    }
    if !class.is(TENSOR_DATASET.get(py)) || indices.is_empty() {
        return Ok(None);
    }
    let objects = tensors_of(dataset)?;
    let tensors: Option<Vec<_>> = objects.iter().map(as_tensor).collect();
    let Some(tensors) = tensors.filter(|t| t.iter().all(|t| t.dim() > 0)) else { return Ok(None) };
    let len = tensors.first().map_or(0, |tensor| tensor.sizes()[0]);
    for index in &mut indices {
        if *index < 0 {
            *index += len;
        }
        // The error is that of the item.
        if !(0..len).contains(index) {
            return Ok(None);
        }
    }
    let batch = without_gil(py, || {
        let index = torch2rust::Tensor::try_from_slice(&indices, [indices.len() as i64])?;
        let select = |tensor: &&torch2rust::Tensor| {
            tensor.try_index_select(0, &index.try_to(tensor.device())?)
        };
        tensors.iter().map(select).collect::<torch2rust::Result<Vec<_>>>()
    })?;
    let batch = batch.into_iter().map(|tensor| crate::python_variable::wrap(py, tensor));
    Ok(Some(PyList::new(py, batch.collect::<PyResult<Vec<_>>>()?)?.into_any()))
}

// Subset

fn init_subset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    slf.setattr("dataset", r.required(0)?)?;
    slf.setattr("indices", r.required(1)?)?;
    let is_own = |name: &str| -> PyResult<bool> {
        Ok(slf.get_type().getattr(name)?.is(&SUBSET.get(py).getattr(name)?))
    };
    if !is_own("__getitem__")? && is_own("__getitems__")? {
        return Err(PyNotImplementedError::new_err(format!(
            "{} overrides __getitem__ but not __getitems__. When subclassing Subset and overriding \
             __getitem__, you must also override __getitems__ to ensure DataLoader works correctly with \
             your custom logic. A simple implementation:\n\ndef __getitems__(self, indices):\n    return \
             [self.__getitem__(idx) for idx in indices]",
            slf.get_type().name()?
        )));
    }
    none(py)
}

/// The numbers in the other dataset.
fn translate<'py>(
    slf: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
) -> PyResult<Vec<Object<'py>>> {
    let own = slf.getattr("indices")?;
    indices.try_iter()?.map(|index| own.get_item(index?)).collect()
}

fn get_subset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, index) = (r.self_object(), r.required(0)?);
    let dataset = slf.getattr("dataset")?;
    if index.is_instance_of::<PyList>() {
        return dataset.get_item(translate(slf, &index)?);
    }
    dataset.get_item(slf.getattr("indices")?.get_item(index)?)
}

fn get_subset_items<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let indices = PyList::new(r.py(), translate(slf, &r.required(0)?)?)?;
    get_items(&slf.getattr("dataset")?, indices.as_any())
}

/// The items with these numbers, by the way that a dataset has for several at once, or one by one.
pub fn get_items<'py>(
    dataset: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
) -> PyResult<Object<'py>> {
    if let Some(all) = dataset.getattr_opt("__getitems__")?.filter(|all| all.is_callable()) {
        return all.call1((indices,));
    }
    let items = indices.try_iter()?.map(|index| dataset.get_item(index?));
    Ok(PyList::new(dataset.py(), items.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

fn len_subset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr("indices")?.len()?.into_bound_py_any(r.py())
}

/// A dataset about which only the number of its items is known.
struct Length(usize);

impl Dataset for Length {
    type Item = usize;

    fn len(&self) -> usize {
        self.0
    }

    fn get(&self, index: usize) -> torch2rust::Result<usize> {
        Ok(index)
    }
}

/// `random_split`
fn random_split<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, dataset) = (r.py(), r.required(0)?);
    let lengths = r.required(1)?.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let mut are_counts = true;
    for length in &lengths {
        are_counts &= check_long(length)? && !is_bool(length);
    }
    let lengths = if are_counts {
        let counts = lengths.iter().map(|length| length.extract::<usize>());
        SplitLengths::Counts(
            counts
                .collect::<PyResult<_>>()
                .map_err(|_| PyValueError::new_err("the lengths must not be negative"))?,
        )
    } else {
        SplitLengths::Fractions(lengths.iter().map(|l| l.extract()).collect::<PyResult<_>>()?)
    };
    let generator = r.object(2).map(|generator| read_generator(&generator)).transpose()?.flatten();
    let length = Length(dataset.len()?);
    let is_fraction = matches!(lengths, SplitLengths::Fractions(_));
    let parts = without_gil(py, || {
        try_random_split_opts(length, lengths, RandomSplitOpts { generator: generator.as_ref() })
    })?;
    let mut subsets = Vec::new();
    for (i, part) in parts.into_iter().enumerate() {
        if is_fraction && part.indices.is_empty() {
            let message = format!(
                "Length of split at index {i} is 0. This might result in an empty dataset."
            );
            warn(py, &message)?;
        }
        subsets.push(SUBSET.get(py).call1((&dataset, part.indices))?);
    }
    Ok(PyList::new(py, subsets)?.into_any())
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let file = "torch2rust.utils.data.dataset";
    let methods: Vec<&'static Binding> = vec![
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* index)"], no_item),
        binding!(Class, c"__add__", ["__add__(PyObject* other)"], concatenate),
    ];
    let doc = "The base class of datasets that give an item for each number.\n\nA subclass has \
               `__getitem__`, and mostly `__len__`. With `__getitems__`, it can fetch a whole batch at once.\n";
    let base = add_class(module, "Dataset", file, doc, None, methods)?;
    class_getitem(&base)?;
    let doc = "The base class of datasets that give their items one after the other, by `__iter__`.\n\nWith \
               workers, each has a copy of the dataset. `get_worker_info()` tells it which part is its own; \
               otherwise every item comes from every worker.\n";
    let iterable = add_class(module, "IterableDataset", file, doc, Some(&base), Vec::new())?;
    ITERABLE_DATASET.set(&iterable);
    let methods = vec![
        binding!(Class, c"__init__", ["__init__(PyObject* *tensors)"], any init_tensors),
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* index)"], get_tensors),
        binding!(Class, c"__len__", ["__len__()"], len_tensors),
    ];
    let doc = "The rows of tensors that have the same number of them.\n";
    TENSOR_DATASET.set(&add_class(module, "TensorDataset", file, doc, Some(&base), methods)?);
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            ["__init__(PyObject* dataset, PyObject* indices)"],
            init_subset
        ),
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* idx)"], get_subset),
        binding!(Class, c"__getitems__", ["__getitems__(PyObject* indices)"], get_subset_items),
        binding!(Class, c"__len__", ["__len__()"], len_subset),
    ];
    let doc = "The items of another dataset with the given numbers.\n";
    SUBSET.set(&add_class(module, "Subset", file, doc, Some(&base), methods)?);
    let split: &'static Binding = binding!(
        Torch,
        c"random_split",
        ["random_split(PyObject* dataset, PyObject* lengths, PyObject* generator=None)"],
        random_split,
        "Divides a dataset into parts with the given lengths, or with fractions whose sum is 1."
    );
    module.add("random_split", split.function(py, file)?)
}
