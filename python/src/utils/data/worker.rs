// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/utils/data/_utils/worker.py
//   replaced torch/utils/data/_utils/signal_handling.py
//   merged  torch/csrc/DataLoader.h
//   merged  torch/csrc/DataLoader.cpp

//! What a worker process does.
//!
//! It reads orders from its socket and answers each with a batch or an exception. It ends when the loader
//! closes the socket, and also when the process of the loader is gone. So no signal has to reach it.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::without_gil;
use crate::utils::data::batch::{pack, unpack};
use crate::utils::data::channel::{Channel, Interest, Kind, Message, wait};
use crate::utils::data::fetch::{Fetcher, Recipe};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyException, PyKeyboardInterrupt, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyString, PyType};
use std::io::ErrorKind;
use std::time::Duration;
use torch2rust_data::worker::numpy_seed;

/// How often a side that waits looks whether the other one is still there.
pub const STATUS_CHECK_INTERVAL: Duration = Duration::from_secs(5);

/// `torch.utils.data._utils.worker.WorkerInfo`
#[pyclass(module = "torch2rust.utils.data._utils.worker", frozen, get_all)]
struct WorkerInfo {
    id: usize,
    num_workers: usize,
    seed: u64,
    dataset: Py<PyAny>,
    rng: Option<Py<PyAny>>,
    worker_method: Option<&'static str>,
}

#[pymethods]
impl WorkerInfo {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let WorkerInfo { id, num_workers, seed, .. } = self;
        let dataset = self.dataset.bind(py).repr()?;
        Ok(format!(
            "WorkerInfo(id={id}, num_workers={num_workers}, seed={seed}, dataset={dataset}, rng=None, \
             worker_method='multiprocessing')"
        ))
    }
}

/// Set once in a worker, which never becomes anything else.
static WORKER_INFO: PyOnceLock<Py<WorkerInfo>> = PyOnceLock::new();

pub fn in_worker() -> bool {
    Python::attach(|py| WORKER_INFO.get(py).is_some())
}

fn get_worker_info<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    WORKER_INFO.get(r.py()).into_bound_py_any(r.py())
}

/// An exception with its trace, for the main process (`ExceptionWrapper`).
fn describe_exception<'py>(py: Python<'py>, error: &PyErr) -> PyResult<Object<'py>> {
    let args = (error.get_type(py), error.value(py), error.traceback(py));
    let lines = py.import("traceback")?.call_method1("format_exception", args)?;
    let text = PyString::new(py, "").call_method1("join", (lines,))?;
    (error.get_type(py), text).into_bound_py_any(py)
}

/// Raises what [`describe_exception`] has noted (`ExceptionWrapper.reraise`).
pub fn raise_again(py: Python<'_>, failure: &Bound<'_, PyAny>, worker_id: usize) -> PyErr {
    let make = || -> PyResult<PyErr> {
        let (class, text): (Bound<'_, PyType>, String) = failure.extract()?;
        let name = class.name()?;
        let message =
            format!("Caught {name} in DataLoader worker process {worker_id}.\nOriginal {text}");
        // `KeyError` prints the `repr` of its message, in which the lines of the trace run together.
        let own = if class.is(py.get_type::<pyo3::exceptions::PyKeyError>()) {
            let message = Bound::new(py, KeyErrorMessage(message.clone()))?;
            class.call1((message,))
        } else if class.getattr_opt("message")?.is_some_and(|m| m.is_truthy().unwrap_or(false)) {
            let options = pyo3::types::PyDict::new(py);
            options.set_item("message", &message)?;
            class.call((), Some(&options))
        } else {
            class.call1((&message,))
        };
        // Some exceptions need other arguments than a message.
        Ok(own.map_or_else(|_| PyRuntimeError::new_err(message), PyErr::from_value))
    };
    make().unwrap_or_else(|error| error)
}

/// A text whose `repr` is the text itself.
#[pyclass(frozen)]
struct KeyErrorMessage(String);

#[pymethods]
impl KeyErrorMessage {
    fn __repr__(&self) -> &str {
        &self.0
    }

    fn __str__(&self) -> &str {
        &self.0
    }
}

/// Seeds the generators of a worker. Each worker has other numbers, and the same ones for the same seed of
/// the loader.
fn seed_everything(py: Python<'_>, base_seed: u64, worker_id: usize) -> PyResult<()> {
    let seed = base_seed.wrapping_add(worker_id as u64);
    py.import("random")?.call_method1("seed", (seed,))?;
    without_gil(py, || {
        torch2rust::try_set_num_threads(1)?;
        torch2rust::try_manual_seed(seed)
    })?;
    if let Ok(numpy) = py.import("numpy") {
        let seed = numpy_seed(base_seed, worker_id as u64).to_vec();
        numpy.getattr("random")?.call_method1("seed", (seed,))?;
    }
    Ok(())
}

/// The process that the worker belongs to. When it is gone, the system gives the worker another parent.
struct Watchdog(u32);

impl Watchdog {
    fn new() -> Watchdog {
        Watchdog(std::os::unix::process::parent_id())
    }

    fn is_parent_alive(&self) -> bool {
        std::os::unix::process::parent_id() == self.0
    }
}

/// Waits until the socket is ready. `false` means that the loader is gone.
fn wait_for(py: Python<'_>, channel: &Channel, watchdog: &Watchdog) -> PyResult<bool> {
    let interest = Interest {
        file: channel.socket(),
        reads: !channel.is_sending(),
        writes: channel.is_sending(),
    };
    loop {
        match py.detach(|| wait(&[interest], STATUS_CHECK_INTERVAL)) {
            Ok(ready) if ready.is_empty() => {
                if !watchdog.is_parent_alive() {
                    return Ok(false);
                }
            }
            Ok(_) => return Ok(true),
            Err(error) if error.kind() == ErrorKind::Interrupted => py.check_signals()?,
            Err(error) => return Err(error.into()),
        }
    }
}

/// The next message, or `None` when the loader has closed the socket or is gone.
fn next_message(
    py: Python<'_>,
    channel: &mut Channel,
    watchdog: &Watchdog,
) -> PyResult<Option<Message>> {
    loop {
        if let Some(message) = channel.pop()? {
            return Ok(Some(message));
        }
        if channel.has_ended() || !wait_for(py, channel, watchdog)? {
            return Ok(None);
        }
        channel.fill()?;
    }
}

/// Sends a message. `false` means that the loader does not want it any more.
fn answer(
    py: Python<'_>,
    channel: &mut Channel,
    watchdog: &Watchdog,
    message: Message,
) -> PyResult<bool> {
    channel.push(message);
    loop {
        match channel.flush() {
            Ok(true) => return Ok(true),
            Ok(false) => {
                if !wait_for(py, channel, watchdog)? {
                    return Ok(false);
                }
            }
            Err(_) if channel.has_ended() => return Ok(false),
            Err(error) if error.kind() == ErrorKind::Interrupted => py.check_signals()?,
            Err(error) => return Err(error.into()),
        }
    }
}

/// An error that a program can catch. Others, such as `KeyboardInterrupt`, end the worker.
fn is_ordinary(error: &PyErr, py: Python<'_>) -> bool {
    error.is_instance_of::<PyException>(py)
}

/// The arguments of the process, which the loader gives in this order.
fn worker_loop<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let result = run(r);
    match result {
        // The main process gets the same signal, and says so.
        Err(error) if error.is_instance_of::<PyKeyboardInterrupt>(py) => {}
        other => other?,
    }
    Ok(py.None().into_bound(py))
}

fn run(r: &PythonArgs) -> PyResult<()> {
    let py = r.py();
    let watchdog = Watchdog::new();
    // A copy of the process has the ends of the loader too. As long as they are open, the sockets stay.
    for connection in r.required(1)?.try_iter()? {
        connection?.call_method0("close")?;
    }
    let connection = r.required(0)?;
    let recipe = Recipe {
        dataset: r.required(2)?,
        is_iterable: r.truth(3)?,
        auto_collation: r.truth(4)?,
        collate_fn: r.required(5)?,
        drop_last: r.truth(6)?,
    };
    let base_seed: u64 = r.required(7)?.extract()?;
    let init_fn = r.required(8)?;
    let (worker_id, num_workers): (usize, usize) =
        (r.required(9)?.extract()?, r.required(10)?.extract()?);
    let mut channel = Channel::new(connection.call_method0("fileno")?.extract()?, false)?;
    seed_everything(py, base_seed, worker_id)?;
    let info = WorkerInfo {
        id: worker_id,
        num_workers,
        seed: base_seed.wrapping_add(worker_id as u64),
        dataset: recipe.dataset.clone().unbind(),
        rng: None,
        worker_method: Some("multiprocessing"),
    };
    let _ = WORKER_INFO.set(py, Py::new(py, info)?);
    let begin = || {
        if !init_fn.is_none() {
            init_fn.call1((worker_id,))?;
        }
        Fetcher::new(&recipe)
    };
    let mut fetcher = begin();
    while let Some(order) = next_message(py, &mut channel, &watchdog)? {
        if order.kind == Kind::Restart {
            fetcher = Fetcher::new(&recipe);
            continue;
        }
        let batch = match &mut fetcher {
            Ok(fetcher) => unpack(py, &order.bytes, order.files)
                .and_then(|index| fetcher.fetch(&index))
                .and_then(|batch| batch.map(|batch| pack(&batch)).transpose()),
            Err(error) => Err(error.clone_ref(py)),
        };
        let (kind, (bytes, files)) = match batch {
            Ok(Some(packed)) => (Kind::Batch, packed),
            Ok(None) => (Kind::End, Default::default()),
            Err(error) if is_ordinary(&error, py) => {
                let failure = describe_exception(py, &error)?;
                // The class can be one that the main process does not find.
                let packed = pack(&failure).or_else(|_| {
                    let class = py.get_type::<PyRuntimeError>();
                    pack(&(class, failure.get_item(1)?).into_bound_py_any(py)?)
                });
                (Kind::Failure, packed?)
            }
            Err(error) => return Err(error),
        };
        let message = Message { kind, number: order.number, bytes, files };
        if !answer(py, &mut channel, &watchdog, message)? {
            break;
        }
    }
    Ok(())
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<WorkerInfo>()?;
    let info: &'static Binding = binding!(
        Torch,
        c"get_worker_info",
        ["get_worker_info()"],
        get_worker_info,
        "In a worker of a `DataLoader`, an object with `id`, `num_workers`, `seed` and `dataset`. `None` in \
         the main process."
    );
    let main: &'static Binding = binding!(
        Torch,
        c"_worker_loop",
        [
            "_worker_loop(PyObject* connection, PyObject* inherited, PyObject* dataset, PyObject* is_iterable, \
          PyObject* auto_collation, PyObject* collate_fn, PyObject* drop_last, PyObject* base_seed, \
          PyObject* init_fn, PyObject* worker_id, PyObject* num_workers)"
        ],
        worker_loop
    );
    for binding in [info, main] {
        let function = binding.function(py, "torch2rust.utils.data._utils.worker")?;
        module.add(binding.name(), function)?;
    }
    Ok(())
}
