// SPDX-License-Identifier: BSD-3-Clause

//! `torch.utils.data.DataLoader`.
//!
//! # Workers
//!
//! With `num_workers`, processes make the batches. `multiprocessing` starts them, in the way that Python or
//! `multiprocessing_context` says: a copy of the process (`fork`) or a new program (`spawn`,
//! `forkserver`). Everything else goes through one socket for each worker ([`channel`](super::channel)):
//! the numbers of the items to the worker, and the batch or an exception back. The elements of large
//! tensors are not in the socket but in shared memory, which the loader uses without a copy.
//!
//! The original has queues, their locks and threads, an event, and a handler for signals. A socket needs
//! none of these. It is closed when the process at the other end is gone, whatever ended it, so neither
//! side waits forever.
//!
//! - Batch `i` comes from worker `i % num_workers`, and batches are returned in their order.
//! - An exception of a worker is raised in the main process, at the place of its batch.
//! - A worker ends when its iterator is exhausted or deleted. Workers are daemons, so Python ends them
//!   too when the program ends.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::{OrRaise, warn, without_gil};
use crate::missing::NotInTorch2rust;
use crate::nn::module::dict_of;
use crate::nn::settings::default_of;
use crate::utils::data::batch::{pack, unpack};
use crate::utils::data::channel::{Channel, Interest, Kind, Message, wait};
use crate::utils::data::dataset::ITERABLE_DATASET;
use crate::utils::data::fetch::{Fetcher, Recipe};
use crate::utils::data::sampler::read_generator;
use crate::utils::data::worker::{STATUS_CHECK_INTERVAL, raise_again};
use crate::utils::data::{add_class, class_getitem};
use crate::utils::python_arg_parser::PythonArgs;
use crate::utils::python_numbers::{check_long, unpack_index};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{
    PyAttributeError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};
use std::collections::HashMap;
use std::io::ErrorKind;
use std::os::fd::RawFd;
use std::time::{Duration, Instant};
use torch2rust::utils::data::DataLoaderOpts;
use torch2rust_data::dataloader::{PREFETCH_FACTOR, check_sampling};
use torch2rust_data::draw_seed;

/// The attribute that forbids changes, with the name that Python gives it in the original.
const INITIALIZED: &str = "_DataLoader__initialized";
const CONTEXT: &str = "_DataLoader__multiprocessing_context";

/// What a program must not change after `__init__`.
const FIXED: [&str; 6] =
    ["batch_size", "batch_sampler", "sampler", "drop_last", "dataset", "persistent_workers"];

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

fn flag(object: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    object.getattr(name)?.is_truthy()
}

fn data<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    py.import("torch2rust._C._data")?.getattr(name)
}

/// Endless `None`, which take the place of numbers for an `IterableDataset`.
#[pyclass(frozen, module = "torch2rust.utils.data.dataloader")]
struct _InfiniteConstantSampler;

#[pymethods]
impl _InfiniteConstantSampler {
    #[new]
    fn new() -> _InfiniteConstantSampler {
        _InfiniteConstantSampler
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Object<'py>> {
        py.import("itertools")?.call_method1("repeat", (py.None(),))
    }
}

fn signature() -> String {
    let opts = DataLoaderOpts::default();
    format!(
        "__init__(PyObject* dataset, PyObject* batch_size={}, PyObject* shuffle=None, PyObject* \
         sampler=None, PyObject* batch_sampler=None, int64_t num_workers={}, PyObject* collate_fn=None, \
         PyObject* pin_memory=False, PyObject* drop_last={}, PyObject* timeout=0, PyObject* \
         worker_init_fn=None, PyObject* multiprocessing_context=None, PyObject* generator=None, *, \
         PyObject* prefetch_factor=None, PyObject* persistent_workers=False, PyObject* \
         pin_memory_device='', PyObject* in_order=True)",
        default_of(opts.batch_size.map(|size| size as i64)),
        opts.num_workers,
        default_of(opts.drop_last)
    )
}

/// An argument that a program gave, without `None`.
fn given<'py>(r: &PythonArgs<'_, 'py>, i: usize) -> Option<Object<'py>> {
    r.object(i).filter(|value| !value.is_none()).map(|value| value.to_owned())
}

/// `DataLoader.__init__`.
fn construct<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, dataset) = (r.py(), r.self_object(), r.required(0)?);
    let num_workers: i64 = r.get(5)?;
    let timeout = given(r, 9).map_or_else(|| 0.into_bound_py_any(py), Ok)?;
    if num_workers < 0 {
        return Err(PyValueError::new_err(
            "num_workers option should be non-negative; use num_workers=0 to disable multiprocessing.",
        ));
    }
    if timeout.lt(0)? {
        return Err(PyValueError::new_err("timeout option should be non-negative"));
    }
    let mut prefetch_factor = given(r, 13);
    match &prefetch_factor {
        Some(_) if num_workers == 0 => {
            return Err(PyValueError::new_err(
                "prefetch_factor option could only be specified in multiprocessing.let num_workers > 0 to \
                 enable multiprocessing, otherwise set prefetch_factor to None.",
            ));
        }
        Some(factor) if factor.lt(0)? => {
            return Err(PyValueError::new_err("prefetch_factor option should be non-negative"));
        }
        None if num_workers > 0 => prefetch_factor = Some(PREFETCH_FACTOR.into_bound_py_any(py)?),
        _ => {}
    }
    let persistent_workers = r.truth(14)?;
    if persistent_workers && num_workers == 0 {
        return Err(PyValueError::new_err("persistent_workers option needs num_workers > 0"));
    }
    let (sampler, mut batch_sampler) = (given(r, 3), given(r, 4));
    let shuffle = given(r, 2);
    let is_iterable = ITERABLE_DATASET.has(&dataset);
    if is_iterable {
        let shuffle = shuffle.as_ref().filter(|s| s.is_truthy().unwrap_or(true));
        for (name, value) in [
            ("shuffle", shuffle),
            ("sampler", sampler.as_ref()),
            ("batch_sampler", batch_sampler.as_ref()),
        ] {
            if let Some(value) = value {
                return Err(PyValueError::new_err(format!(
                    "DataLoader with IterableDataset: expected unspecified {name} option, but got \
                     {name}={value}"
                )));
            }
        }
    }
    let shuffle = shuffle.map_or(Ok(false), |shuffle| shuffle.is_truthy())?;
    let drop_last = r.truth(8)?;
    // `None` turns the batches off, and a missing argument is the default.
    let mut batch_size = match r.object(1) {
        Some(size) => size.to_owned(),
        None => DataLoaderOpts::default().batch_size.into_bound_py_any(py)?,
    };
    let number = |size: &Bound<'py, PyAny>| -> PyResult<Option<usize>> {
        if size.is_none() {
            return Ok(None);
        }
        // `BatchSampler` refuses everything else.
        let size = if check_long(size)? { unpack_index(size)? } else { 0 };
        Ok(Some(usize::try_from(size).unwrap_or(0)))
    };
    let has = (sampler.is_some(), batch_sampler.is_some());
    check_sampling(number(&batch_size)?, shuffle, has, drop_last).or_raise()?;

    for (name, value) in [
        ("dataset", Some(dataset.clone())),
        ("num_workers", Some(num_workers.into_bound_py_any(py)?)),
        ("prefetch_factor", prefetch_factor),
        ("pin_memory", Some(r.truth(7)?.into_bound_py_any(py)?)),
        ("pin_memory_device", Some(r.text(15)?.into_bound_py_any(py)?)),
        ("timeout", Some(timeout)),
        ("worker_init_fn", given(r, 10)),
        ("multiprocessing_context", given(r, 11)),
        ("in_order", Some((r.is_none(16) || r.truth(16)?).into_bound_py_any(py)?)),
        ("_dataset_kind", Some(i32::from(is_iterable).into_bound_py_any(py)?)),
    ] {
        slf.setattr(name, value)?;
    }
    let generator = given(r, 12);
    let sampler = match sampler {
        Some(sampler) => sampler,
        None if is_iterable => Bound::new(py, _InfiniteConstantSampler)?.into_any(),
        None if shuffle => {
            let options = PyDict::new(py);
            options.set_item("generator", &generator)?;
            data(py, "RandomSampler")?.call((&dataset,), Some(&options))?
        }
        None => data(py, "SequentialSampler")?.call1((&dataset,))?,
    };
    if batch_sampler.is_some() {
        batch_size = none(py)?;
    } else if !batch_size.is_none() {
        let args = (&sampler, &batch_size, drop_last);
        batch_sampler = Some(data(py, "BatchSampler")?.call1(args)?);
    }
    let collate = if batch_sampler.is_some() { "default_collate" } else { "default_convert" };
    let collate_fn = given(r, 6).map_or_else(|| data(py, collate), Ok)?;
    slf.setattr("batch_size", batch_size)?;
    slf.setattr("drop_last", drop_last)?;
    slf.setattr("sampler", sampler)?;
    slf.setattr("batch_sampler", batch_sampler)?;
    slf.setattr("generator", generator)?;
    slf.setattr("collate_fn", collate_fn)?;
    slf.setattr("persistent_workers", persistent_workers)?;
    slf.setattr(INITIALIZED, true)?;
    slf.setattr("_IterableDataset_len_called", py.None())?;
    slf.setattr("_iterator", py.None())?;
    slf.call_method0("check_worker_number_rationality")
}

/// `DataLoader.__setattr__`.
fn set_attribute<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, name) = (r.py(), r.self_object(), r.required(0)?.cast_into::<PyString>()?);
    let is_initialized =
        dict_of(slf)?.get_item(INITIALIZED)?.is_some_and(|i| i.is_truthy().unwrap_or(false));
    if is_initialized && FIXED.contains(&&*name.to_cow()?) {
        return Err(PyValueError::new_err(format!(
            "{name} attribute should not be set after {} is initialized",
            slf.get_type().name()?
        )));
    }
    let object = py.import("builtins")?.getattr("object")?;
    object.call_method1("__setattr__", (slf, name, r.object(1).map(|value| value.to_owned())))
}

#[pyfunction]
fn get_context<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    slf.getattr(CONTEXT)
}

/// `DataLoader.multiprocessing_context = value`: the name of a way to start processes, or a context.
#[pyfunction]
fn set_context<'py>(slf: &Bound<'py, PyAny>, value: Bound<'py, PyAny>) -> PyResult<()> {
    let py = slf.py();
    if value.is_none() {
        return slf.setattr(CONTEXT, value);
    }
    let num_workers: i64 = slf.getattr("num_workers")?.extract()?;
    if num_workers == 0 {
        return Err(PyValueError::new_err(
            "multiprocessing_context can only be used with multi-process loading (num_workers > 0), but got \
             num_workers=0",
        ));
    }
    let multiprocessing = py.import("multiprocessing")?;
    let mut context = value.clone();
    if value.is_instance_of::<PyString>() {
        let valid = multiprocessing.call_method0("get_all_start_methods")?;
        if !valid.contains(&value)? {
            return Err(PyValueError::new_err(format!(
                "multiprocessing_context option should specify a valid start method in {}, but got \
                 multiprocessing_context={}",
                valid.repr()?,
                value.repr()?
            )));
        }
        context = multiprocessing.call_method1("get_context", (value,))?;
    }
    if !context.is_instance(&py.import("multiprocessing.context")?.getattr("BaseContext")?)? {
        return Err(PyTypeError::new_err(format!(
            "multiprocessing_context option should be a valid context object or a string specifying the \
             start method, but got multiprocessing_context={context}"
        )));
    }
    slf.setattr(CONTEXT, context)
}

/// Whether an index is a list of numbers.
#[pyfunction]
fn auto_collation(slf: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(!slf.getattr("batch_sampler")?.is_none())
}

#[pyfunction]
fn index_sampler<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    slf.getattr(if flag(slf, "_auto_collation")? { "batch_sampler" } else { "sampler" })
}

/// `check_worker_number_rationality`: warns about more workers than the machine has cores.
fn check_workers<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let num_workers: usize = r.self_object().getattr("num_workers")?.extract()?;
    let cores = std::thread::available_parallelism().map_or(0, usize::from);
    if num_workers > cores.max(1) {
        warn(
            r.py(),
            &format!(
                "This DataLoader will create {num_workers} worker processes in total. Our suggested max \
                 number of worker in current system is {cores}, which is smaller than what this DataLoader \
                 is going to create. Please be aware that excessive worker creation might get DataLoader \
                 running slow or even freeze, lower the worker number to avoid potential slowness/freeze if \
                 necessary."
            ),
        )?;
    }
    none(r.py())
}

fn get_iterator<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    if slf.getattr("num_workers")?.eq(0)? {
        Ok(Bound::new(py, _SingleProcessDataLoaderIter::new(slf)?)?.into_any())
    } else {
        Ok(Bound::new(py, _MultiProcessingDataLoaderIter::new(slf)?)?.into_any())
    }
}

/// `DataLoader.__iter__`.
fn iterate<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    if !flag(slf, "persistent_workers")? {
        return slf.call_method0("_get_iterator");
    }
    let iterator = slf.getattr("_iterator")?;
    if iterator.is_none() {
        let iterator = slf.call_method0("_get_iterator")?;
        slf.setattr("_iterator", &iterator)?;
        return Ok(iterator);
    }
    iterator.call_method1("_reset", (slf,))?;
    Ok(iterator)
}

/// `DataLoader.__len__`: the number of batches.
fn length<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    if slf.getattr("_dataset_kind")?.eq(0)? {
        return slf.getattr("_index_sampler")?.len()?.into_bound_py_any(r.py());
    }
    let len = slf.getattr("dataset")?.len()?;
    slf.setattr("_IterableDataset_len_called", len)?;
    let batch_size = slf.getattr("batch_size")?;
    if batch_size.is_none() {
        return len.into_bound_py_any(r.py());
    }
    let items = pyo3::types::PyRange::new(r.py(), 0, len as isize)?;
    let args = (items, batch_size, slf.getattr("drop_last")?);
    data(r.py(), "BatchSampler")?.call1(args)?.len()?.into_bound_py_any(r.py())
}

/// What both iterators have.
struct Base {
    sampler: Py<PyAny>,
    indices: Py<PyAny>,
    base_seed: u64,
    num_yielded: usize,
    /// The length of an `IterableDataset`, if the program has asked for it.
    expected_len: Option<usize>,
    dataset: Py<PyAny>,
}

impl Base {
    fn new(loader: &Bound<'_, PyAny>) -> PyResult<Base> {
        let py = loader.py();
        if flag(loader, "pin_memory")? {
            if torch2rust::cuda::is_available() {
                return Err(NotInTorch2rust::error("pinned memory for the device cuda"));
            }
            let message = if torch2rust::backends::mps::is_available() {
                "'pin_memory' argument is set as true but not supported on MPS now, device pinned memory \
                 won't be used."
            } else {
                "'pin_memory' argument is set as true but no accelerator is found, then device pinned memory \
                 won't be used."
            };
            warn(py, message)?;
        }
        let sampler = loader.getattr("_index_sampler")?;
        let indices = sampler.try_iter()?.into_any().unbind();
        let generator = read_generator(&loader.getattr("generator")?)?;
        let base_seed = without_gil(py, || draw_seed(generator.as_ref()))?;
        Ok(Base {
            sampler: sampler.unbind(),
            indices,
            base_seed,
            num_yielded: 0,
            expected_len: loader.getattr("_IterableDataset_len_called")?.extract()?,
            dataset: loader.getattr("dataset")?.unbind(),
        })
    }

    fn reset(&mut self, loader: &Bound<'_, PyAny>) -> PyResult<()> {
        self.indices = self.sampler.bind(loader.py()).try_iter()?.into_any().unbind();
        self.num_yielded = 0;
        self.expected_len = loader.getattr("_IterableDataset_len_called")?.extract()?;
        Ok(())
    }

    fn next_index<'py>(&self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        self.indices.bind(py).try_iter()?.next().transpose()
    }

    fn len(&self, py: Python<'_>) -> PyResult<usize> {
        self.sampler.bind(py).len()
    }

    /// Counts a batch, and warns if there are more than the dataset has said.
    fn note_yielded(&mut self, py: Python<'_>, num_workers: usize) -> PyResult<()> {
        self.num_yielded += 1;
        let Some(expected) = self.expected_len.filter(|expected| self.num_yielded > *expected)
        else {
            return Ok(());
        };
        let mut message = format!(
            "Length of IterableDataset {} was reported to be {expected}(when accessing len(dataloader)), but \
             {} samples have been fetched. ",
            self.dataset.bind(py),
            self.num_yielded
        );
        if num_workers > 0 {
            message += "For multiprocessing data-loading, this could be caused by not properly configuring \
                        the IterableDataset replica at each worker. Please see \
                        https://pytorch.org/docs/stable/data.html#torch.utils.data.IterableDataset for \
                        examples.";
        }
        warn(py, &message)
    }
}

fn recipe<'py>(loader: &Bound<'py, PyAny>) -> PyResult<Recipe<'py>> {
    Ok(Recipe {
        dataset: loader.getattr("dataset")?,
        is_iterable: !loader.getattr("_dataset_kind")?.eq(0)?,
        auto_collation: flag(loader, "_auto_collation")?,
        collate_fn: loader.getattr("collate_fn")?,
        drop_last: flag(loader, "drop_last")?,
    })
}

fn no_pickle(class: &str) -> PyErr {
    PyNotImplementedError::new_err(format!("{class} cannot be pickled"))
}

/// Makes the batches in this process.
#[pyclass(module = "torch2rust.utils.data.dataloader", weakref)]
struct _SingleProcessDataLoaderIter {
    base: Base,
    fetcher: Fetcher,
}

impl _SingleProcessDataLoaderIter {
    fn new(loader: &Bound<'_, PyAny>) -> PyResult<Self> {
        let base = Base::new(loader)?;
        if !loader.getattr("timeout")?.eq(0)? {
            return Err(pyo3::exceptions::PyAssertionError::new_err(
                "_SingleProcessDataLoaderIter requires timeout == 0",
            ));
        }
        Ok(_SingleProcessDataLoaderIter { base, fetcher: Fetcher::new(&recipe(loader)?)? })
    }
}

#[pymethods]
impl _SingleProcessDataLoaderIter {
    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        let Some(index) = self.base.next_index(py)? else { return Ok(None) };
        let batch = self.fetcher.fetch(&index)?;
        if batch.is_some() {
            self.base.note_yielded(py, 0)?;
        }
        Ok(batch)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.base.len(py)
    }

    fn __getstate__(&self) -> PyResult<()> {
        Err(no_pickle("_SingleProcessDataLoaderIter"))
    }
}

struct Worker {
    process: Py<PyAny>,
    /// Python owns the socket of the channel.
    connection: Py<PyAny>,
    channel: Channel,
    /// A file that is ready when the process is gone.
    sentinel: RawFd,
    /// Whether it has more items.
    is_active: bool,
    is_gone: bool,
    num_tasks: usize,
}

impl Worker {
    /// Whether it has ended although it had more to do.
    fn has_failed(&self) -> bool {
        self.is_active && (self.is_gone || self.channel.has_ended())
    }
}

/// A batch that a worker makes, or has made already.
struct Task {
    worker: usize,
    answer: Option<Message>,
}

/// Lets processes make the batches.
#[pyclass(module = "torch2rust.utils.data.dataloader", weakref)]
struct _MultiProcessingDataLoaderIter {
    base: Base,
    workers: Vec<Worker>,
    is_iterable: bool,
    prefetch_factor: usize,
    timeout: Option<Duration>,
    in_order: bool,
    is_persistent: bool,
    /// The tasks whose batches have not been returned, by their numbers. These count on over all epochs,
    /// so that late answers to an earlier one can be told apart.
    tasks: HashMap<u64, Task>,
    first_of_epoch: u64,
    next_to_send: u64,
    next_to_return: u64,
    /// Tasks without an answer.
    num_outstanding: usize,
    next_worker: usize,
    /// Why there are no more batches, if a worker has failed.
    failure: Option<String>,
    /// The process that has started the workers. Copies of it must leave them alone.
    owner: u32,
}

impl _MultiProcessingDataLoaderIter {
    fn new(loader: &Bound<'_, PyAny>) -> PyResult<Self> {
        let recipe = recipe(loader)?;
        let base = Base::new(loader)?;
        let timeout: f64 = loader.getattr("timeout")?.extract()?;
        let prefetch_factor: usize = loader.getattr("prefetch_factor")?.extract()?;
        if prefetch_factor == 0 {
            return Err(pyo3::exceptions::PyAssertionError::new_err(
                "prefetch_factor must be greater than 0 for MultiProcessingDataLoaderIter",
            ));
        }
        let mut iterator = _MultiProcessingDataLoaderIter {
            base,
            workers: Vec::new(),
            is_iterable: recipe.is_iterable,
            prefetch_factor,
            timeout: (timeout > 0.0).then(|| Duration::from_secs_f64(timeout)),
            in_order: flag(loader, "in_order")?,
            is_persistent: flag(loader, "persistent_workers")?,
            tasks: HashMap::new(),
            first_of_epoch: 0,
            next_to_send: 0,
            next_to_return: 0,
            num_outstanding: 0,
            next_worker: 0,
            failure: None,
            owner: std::process::id(),
        };
        // If this fails, dropping the iterator ends the workers that run already.
        iterator.start(loader, &recipe)?;
        iterator.prefetch(loader.py())?;
        Ok(iterator)
    }

    fn start(&mut self, loader: &Bound<'_, PyAny>, recipe: &Recipe) -> PyResult<()> {
        let py = loader.py();
        let mut context = loader.getattr("multiprocessing_context")?;
        if context.is_none() {
            context = py.import("multiprocessing")?.call_method0("get_context")?;
        }
        let is_copy = context.call_method0("get_start_method")?.eq("fork")?;
        let num_workers: usize = loader.getattr("num_workers")?.extract()?;
        let init_fn = loader.getattr("worker_init_fn")?;
        for id in 0..num_workers {
            let (own, other): (Object<'_>, Object<'_>) =
                context.call_method1("Pipe", (true,))?.extract()?;
            // The copy closes the ends that belong to this process.
            let mut inherited = Vec::new();
            if is_copy {
                inherited
                    .extend(self.workers.iter().map(|worker| worker.connection.bind(py).clone()));
                inherited.push(own.clone());
            }
            let args = PyTuple::new(
                py,
                [
                    other.clone(),
                    PyTuple::new(py, inherited)?.into_any(),
                    recipe.dataset.clone(),
                    recipe.is_iterable.into_bound_py_any(py)?,
                    recipe.auto_collation.into_bound_py_any(py)?,
                    recipe.collate_fn.clone(),
                    recipe.drop_last.into_bound_py_any(py)?,
                    self.base.base_seed.into_bound_py_any(py)?,
                    init_fn.clone(),
                    id.into_bound_py_any(py)?,
                    num_workers.into_bound_py_any(py)?,
                ],
            )?;
            let options = PyDict::new(py);
            options.set_item("target", data(py, "_worker_loop")?)?;
            options.set_item("args", args)?;
            options.set_item("daemon", true)?;
            let process = context.call_method("Process", (), Some(&options))?;
            if let Err(error) = process.call_method0("start") {
                let is_pickle_error = error.is_instance_of::<PyTypeError>(py)
                    || error.is_instance_of::<PyAttributeError>(py)
                    || error.is_instance(py, &py.import("pickle")?.getattr("PicklingError")?);
                if is_pickle_error {
                    let message = "Got pickle error when attempting to start a worker Process. This might \
                                   be because the worker Process arguments are not picklable. Python 3.14+ \
                                   changed the multiprocessing start method in non-Mac POSIX platforms to \
                                   'forkserver', which requires the worker Process arguments to be \
                                   picklable. You can also try \
                                   multiprocessing.set_start_method('fork').";
                    warn(py, message)?;
                }
                return Err(error);
            }
            // The worker has it now. The socket ends when nobody has the other end any more.
            other.call_method0("close")?;
            self.workers.push(Worker {
                sentinel: process.getattr("sentinel")?.extract()?,
                channel: Channel::new(own.call_method0("fileno")?.extract()?, false)?,
                process: process.unbind(),
                connection: own.unbind(),
                is_active: true,
                is_gone: false,
                num_tasks: 0,
            });
        }
        Ok(())
    }

    fn prefetch(&mut self, py: Python<'_>) -> PyResult<()> {
        for _ in 0..self.prefetch_factor * self.workers.len() {
            self.try_put_index(py)?;
        }
        Ok(())
    }

    /// Orders the next batch from the worker whose turn it is.
    fn try_put_index(&mut self, py: Python<'_>) -> PyResult<()> {
        let Some(index) = self.base.next_index(py)? else { return Ok(()) };
        let count = self.workers.len();
        let num_active = self.workers.iter().filter(|worker| worker.is_active).count();
        let most = (self.prefetch_factor * count).checked_div(num_active).unwrap_or(0);
        let mut turns = (0..count).map(|i| (self.next_worker + i) % count);
        let is_free =
            |worker: &Worker| worker.is_active && (self.in_order || worker.num_tasks < most);
        let Some(id) = turns.find(|id| is_free(&self.workers[*id])) else { return Ok(()) };
        self.next_worker = id + 1;
        let (bytes, files) = pack(&index)?;
        let worker = &mut self.workers[id];
        worker.channel.push(Message { kind: Kind::Order, number: self.next_to_send, bytes, files });
        // If the worker is gone, waiting for its answer says so.
        let _ = worker.channel.flush();
        worker.num_tasks += 1;
        self.tasks.insert(self.next_to_send, Task { worker: id, answer: None });
        self.num_outstanding += 1;
        self.next_to_send += 1;
        Ok(())
    }

    /// Waits for an answer of any worker.
    fn receive(&mut self, py: Python<'_>) -> PyResult<(usize, Message)> {
        let deadline = self.timeout.map(|timeout| Instant::now() + timeout);
        loop {
            for (id, worker) in self.workers.iter_mut().enumerate() {
                while let Some(message) = worker.channel.pop().map_err(too_many_files)? {
                    if message.number >= self.first_of_epoch {
                        return Ok((id, message));
                    }
                }
            }
            // All that they have sent has been looked at above.
            if self.workers.iter().any(Worker::has_failed) {
                return Err(self.fail(py));
            }
            let mut patience = STATUS_CHECK_INTERVAL;
            if let Some(deadline) = deadline {
                patience = patience.min(deadline.saturating_duration_since(Instant::now()));
                if patience.is_zero() {
                    let seconds = self.timeout.unwrap_or_default().as_secs_f64();
                    let message = format!("DataLoader timed out after {seconds} seconds");
                    return Err(PyRuntimeError::new_err(message));
                }
            }
            let mut interests = Vec::new();
            for worker in self.workers.iter().filter(|worker| !worker.channel.has_ended()) {
                let (file, writes) = (worker.channel.socket(), worker.channel.is_sending());
                interests.push(Interest { file, reads: true, writes });
                interests.push(Interest { file: worker.sentinel, reads: true, writes: false });
            }
            // A timeout below a millisecond would not wait at all.
            let patience = patience.max(Duration::from_millis(1));
            let ready = match py.detach(|| wait(&interests, patience)) {
                Ok(ready) => ready,
                Err(error) if error.kind() == ErrorKind::Interrupted => {
                    py.check_signals()?;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            let open = self.workers.iter_mut().filter(|worker| !worker.channel.has_ended());
            for (worker, ready) in open.zip(ready.as_chunks::<2>().0) {
                let [socket_is_ready, is_gone] = *ready;
                if socket_is_ready {
                    let _ = worker.channel.flush();
                }
                // What a worker has sent before its end is still there.
                while (socket_is_ready || is_gone) && worker.channel.fill()? {}
                worker.is_gone |= is_gone;
            }
        }
    }

    /// The error for workers that have ended without being asked to.
    fn fail(&mut self, py: Python<'_>) -> PyErr {
        let mut pids = Vec::new();
        let mut reasons = String::new();
        for worker in self.workers.iter().filter(|worker| worker.has_failed()) {
            let process = worker.process.bind(py);
            // The end of the socket can come before that of the process.
            let _ = process.call_method1("join", (1,));
            pids.push(process.getattr("pid").map(|pid| pid.to_string()).unwrap_or_default());
            let code: Option<i32> =
                process.getattr("exitcode").and_then(|code| code.extract()).ok().flatten();
            if let Some(code) = code.filter(|code| *code < 0) {
                reasons += &format!(". It was killed by signal {}", signal_name(py, -code));
            }
        }
        let pids = pids.join(", ");
        let message = format!("DataLoader worker (pid(s) {pids}) exited unexpectedly{reasons}");
        self.shut_down(py);
        self.failure = Some(message.clone());
        PyRuntimeError::new_err(message)
    }

    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        if let Some(failure) = &self.failure {
            return Err(PyRuntimeError::new_err(failure.clone()));
        }
        loop {
            // The next task in the order that will still have an answer.
            while self.next_to_return < self.next_to_send {
                let is_open = self.tasks.get(&self.next_to_return).is_some_and(|task| {
                    task.answer.is_some() || self.workers[task.worker].is_active
                });
                if is_open {
                    break;
                }
                self.tasks.remove(&self.next_to_return);
                self.next_to_return += 1;
            }
            if self.next_to_return == self.next_to_send {
                if !self.is_persistent {
                    self.shut_down(py);
                }
                return Ok(None);
            }
            let has_answer = self.tasks[&self.next_to_return].answer.is_some();
            if has_answer && let Some(task) = self.tasks.remove(&self.next_to_return) {
                self.next_to_return += 1;
                let answer = task.answer.expect("it was just there");
                return self.open(py, task.worker, answer).map(Some);
            }
            let (id, answer) = self.receive(py)?;
            self.num_outstanding -= 1;
            if answer.kind == Kind::End {
                self.workers[id].is_active = false;
                if !self.is_persistent {
                    self.workers[id].channel.shut_down();
                }
                self.try_put_index(py)?;
                continue;
            }
            if answer.number != self.next_to_return && self.in_order {
                if let Some(task) = self.tasks.get_mut(&answer.number) {
                    task.answer = Some(answer);
                }
                continue;
            }
            self.tasks.remove(&answer.number);
            return self.open(py, id, answer).map(Some);
        }
    }

    /// The batch in an answer, or its exception. Orders another one before.
    fn open<'py>(
        &mut self,
        py: Python<'py>,
        worker: usize,
        answer: Message,
    ) -> PyResult<Object<'py>> {
        self.workers[worker].num_tasks = self.workers[worker].num_tasks.saturating_sub(1);
        self.try_put_index(py)?;
        let content = unpack(py, &answer.bytes, answer.files)?;
        if answer.kind == Kind::Failure {
            return Err(raise_again(py, &content, worker));
        }
        Ok(content)
    }

    /// Ends the workers. One that makes a batch may finish it, unless that takes too long.
    fn shut_down(&mut self, py: Python<'_>) {
        if self.workers.is_empty() || self.owner != std::process::id() {
            return;
        }
        self.tasks.clear();
        self.num_outstanding = 0;
        self.next_to_return = self.next_to_send;
        let mut workers = std::mem::take(&mut self.workers);
        for worker in &mut workers {
            worker.channel.shut_down();
            let _ = worker.connection.bind(py).call_method0("close");
        }
        let start = Instant::now();
        for worker in &workers {
            let process = worker.process.bind(py);
            let left = STATUS_CHECK_INTERVAL.saturating_sub(start.elapsed());
            // Nothing here can fail for a process that this one has started. While Python ends, nothing
            // works any more, and it has ended the workers itself.
            let _ = process.call_method1("join", (left.as_secs_f64(),));
            if process.call_method0("is_alive").and_then(|alive| alive.is_truthy()).unwrap_or(false)
            {
                let _ = process.call_method0("terminate");
                let _ = process.call_method1("join", (1,));
                let _ = process.call_method0("kill");
                let _ = process.call_method0("join");
            }
            let _ = process.call_method0("close");
        }
    }
}

fn too_many_files(error: std::io::Error) -> PyErr {
    if error.raw_os_error() == Some(libc::EMFILE) {
        return PyRuntimeError::new_err(
            "Too many open files. Communication with the workers is no longer possible. Please increase the \
             limit using `ulimit -n` in the shell",
        );
    }
    error.into()
}

fn signal_name(py: Python<'_>, signal: i32) -> String {
    let name = || -> PyResult<String> {
        py.import("signal")?.getattr("Signals")?.call1((signal,))?.getattr("name")?.extract()
    };
    name().unwrap_or_else(|_| signal.to_string())
}

#[pymethods]
impl _MultiProcessingDataLoaderIter {
    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        let batch = self.next_batch(py)?;
        if batch.is_some() {
            self.base.note_yielded(py, self.workers.len().max(1))?;
        }
        Ok(batch)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.base.len(py)
    }

    /// Begins another epoch with the same workers (`persistent_workers`).
    fn _reset(&mut self, py: Python<'_>, loader: &Bound<'_, PyAny>) -> PyResult<()> {
        self.base.reset(loader)?;
        self.tasks.clear();
        self.first_of_epoch = self.next_to_send;
        self.next_to_return = self.next_to_send;
        self.num_outstanding = 0;
        self.next_worker = 0;
        for worker in &mut self.workers {
            worker.is_active = true;
            worker.num_tasks = 0;
            if self.is_iterable {
                let (bytes, files) = Default::default();
                worker.channel.push(Message { kind: Kind::Restart, number: 0, bytes, files });
                let _ = worker.channel.flush();
            }
        }
        self.prefetch(py)
    }

    fn _shutdown_workers(&mut self, py: Python<'_>) {
        self.shut_down(py);
    }

    /// The processes, for programs that look at them.
    #[getter]
    fn _workers<'py>(&self, py: Python<'py>) -> Vec<Object<'py>> {
        self.workers.iter().map(|worker| worker.process.bind(py).clone()).collect()
    }

    fn __getstate__(&self) -> PyResult<()> {
        Err(no_pickle("_MultiProcessingDataLoaderIter"))
    }
}

impl Drop for _MultiProcessingDataLoaderIter {
    fn drop(&mut self) {
        // An exception can be on its way while the iterator goes, and calls of Python would change it.
        Python::try_attach(|py| {
            let error = PyErr::take(py);
            self.shut_down(py);
            if let Some(error) = error {
                error.restore(py);
            }
        });
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<_InfiniteConstantSampler>()?;
    module.add_class::<_SingleProcessDataLoaderIter>()?;
    module.add_class::<_MultiProcessingDataLoaderIter>()?;
    let methods: Vec<&'static Binding> = vec![
        binding!(Class, c"__init__", signature, construct, ""),
        binding!(
            Class,
            c"__setattr__",
            ["__setattr__(PyObject* attr, PyObject* val)"],
            set_attribute
        ),
        binding!(Class, c"__iter__", ["__iter__()"], iterate),
        binding!(Class, c"__len__", ["__len__()"], length),
        binding!(Class, c"_get_iterator", ["_get_iterator()"], get_iterator),
        binding!(
            Class,
            c"check_worker_number_rationality",
            ["check_worker_number_rationality()"],
            check_workers
        ),
    ];
    let doc = "Batches of the items of a dataset.\n\n`shuffle` takes them in another random order in every \
               epoch. With `num_workers`, processes make the batches while the program computes. A worker \
               has a copy of the dataset, and `worker_init_fn(worker_id)` can prepare it. The batches are the \
               same, and in the same order, whatever the number of workers is.\n\nWhere Python starts workers \
               as new programs, which is its default on macOS and from version 3.14 on also on Linux, the \
               dataset must work with `pickle`, and the main program belongs under `if __name__ == \
               \"__main__\":`.\n";
    let class =
        add_class(module, "DataLoader", "torch2rust.utils.data.dataloader", doc, None, methods)?;
    class_getitem(&class)?;
    class.setattr(INITIALIZED, false)?;
    class.setattr("_iterator", py.None())?;
    let property = py.import("builtins")?.getattr("property")?;
    let context = (wrap_pyfunction!(get_context, module)?, wrap_pyfunction!(set_context, module)?);
    class.setattr("multiprocessing_context", property.call1(context)?)?;
    let auto_collation = property.call1((wrap_pyfunction!(auto_collation, module)?,))?;
    class.setattr("_auto_collation", auto_collation)?;
    let index_sampler = property.call1((wrap_pyfunction!(index_sampler, module)?,))?;
    class.setattr("_index_sampler", index_sampler)
}
