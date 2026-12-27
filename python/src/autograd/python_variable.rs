// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/python_variable.h (missing: names, volatile, symbolic sizes, storages of subclasses)
//   partial torch/csrc/autograd/python_variable.cpp (missing: names, volatile, wrapper subclasses, view functions, DTensor, __torch_dispatch__)
//   replaced torch/csrc/utils/pyobject_preservation.h
//   replaced torch/csrc/utils/pyobject_preservation.cpp

//! The Python object of a tensor.
//!
//! # One tensor, one object
//!
//! An object has a handle to its tensor, and the tensor notes the address of its object in its
//! [`torch2rust_c10::PyObjectSlot`]. [`wrap`] returns that object as long as it exists, so whatever way a
//! tensor takes through Rust, `x.grad is x.grad` and `isinstance(p, Parameter)` hold.
//!
//! The tensor does not own its object. When the last reference in Python goes while Rust still has the
//! tensor, [`dealloc`] leaves the class of the object, its attributes and its hooks in the slot, unless
//! it is a plain `Tensor` without any. The next [`wrap`] makes an object from them. So attributes that a
//! user has set on `x.grad` stay, although nothing in Python has held the object meanwhile. Two things can
//! show that it is another object: a weak reference to the first one is dead, and `id` may differ.
//!
//! The original gives the tensor a reference to its object instead, which changes with the number of
//! handles from one to two and back. For that, it takes the lock of the interpreter wherever C++ copies a
//! handle.
//!
//! # Circles
//!
//! The garbage collector of Python can free a tensor whose attributes or hooks refer to the tensor.
//! [`traverse`] shows it the attributes and hooks when the object is the only owner of the tensor. When
//! Rust has the tensor too, for example in the graph of another one, they are in use.
//!
//! # Locks
//!
//! The lock of the interpreter protects the slot and the fields of the object.

use crate::autograd::python_hook::PythonHooks;
use crate::binding::{FAILED, Object, guarded};
use crate::utils::python_arg_parser::RawObject;
use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use std::ffi::{c_int, c_void};
use std::mem::offset_of;
use std::ptr::{NonNull, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, Ordering};
use torch2rust::Tensor;
use torch2rust_c10::py_object_slot::KeptState;

/// The memory of an object. Python makes it with zeros, and [`allocate`] fills it before anybody sees it.
#[repr(C)]
struct TensorObject {
    ob_base: ffi::PyObject,
    /// Never changes while the object lives, so that a function can borrow the tensor of an argument.
    tensor: Option<Tensor>,
    hooks: Option<Arc<PythonHooks>>,
    /// The attributes, made by Python when the first one is set.
    dict: RawObject,
    weakrefs: RawObject,
}

/// What stays of an object in the slot of the tensor.
struct KeptObject {
    class: Py<PyType>,
    dict: Option<Py<PyDict>>,
    hooks: Option<Arc<PythonHooks>>,
}

/// `TensorBase`, which has everything, `Tensor`, and `Parameter`. The module never lets them go.
static TENSOR_BASE: AtomicPtr<ffi::PyTypeObject> = AtomicPtr::new(null_mut());
static TENSOR: AtomicPtr<ffi::PyTypeObject> = AtomicPtr::new(null_mut());
static PARAMETER: AtomicPtr<ffi::PyTypeObject> = AtomicPtr::new(null_mut());

fn class_of<'py>(
    py: Python<'py>,
    class: &AtomicPtr<ffi::PyTypeObject>,
) -> Borrowed<'py, 'py, PyType> {
    let class = class.load(Ordering::Relaxed);
    // SAFETY: `init` has stored the pointers before anything else in the module runs, with a reference
    // that is never given back.
    unsafe { Borrowed::from_ptr(py, class.cast()).cast_unchecked() }
}

pub fn tensor_base_class(py: Python<'_>) -> Borrowed<'_, '_, PyType> {
    class_of(py, &TENSOR_BASE)
}

pub fn tensor_class(py: Python<'_>) -> Borrowed<'_, '_, PyType> {
    class_of(py, &TENSOR)
}

pub fn parameter_class(py: Python<'_>) -> Borrowed<'_, '_, PyType> {
    class_of(py, &PARAMETER)
}

/// Whether the object is a `Tensor` or a `Parameter`, and not of another subclass, which could have its
/// own version of the functions (`THPVariable_CheckExact`).
#[inline]
pub fn is_exact_tensor(object: &Bound<'_, PyAny>) -> bool {
    let class = object.get_type_ptr();
    class == TENSOR.load(Ordering::Relaxed) || class == PARAMETER.load(Ordering::Relaxed)
}

/// Whether the object is a tensor of any class (`THPVariable_Check`).
#[inline]
pub fn is_tensor(object: &Bound<'_, PyAny>) -> bool {
    // SAFETY: both pointers are those of living objects.
    is_exact_tensor(object)
        || unsafe {
            ffi::PyObject_TypeCheck(object.as_ptr(), TENSOR_BASE.load(Ordering::Relaxed)) != 0
        }
}

/// The tensor of an object, if it is one.
#[inline]
pub fn as_tensor<'a>(object: &'a Bound<'_, PyAny>) -> Option<&'a Tensor> {
    is_tensor(object).then(|| tensor_of(object))
}

/// The tensor of an object that is known to be one.
#[inline]
pub fn tensor_of<'a>(object: &'a Bound<'_, PyAny>) -> &'a Tensor {
    assert!(is_tensor(object), "the object is no tensor");
    // SAFETY: an object of the class has this layout. `allocate` has set the tensor before anybody got
    // the object, and only `dealloc` takes it away.
    let tensor = unsafe { &(*object.as_ptr().cast::<TensorObject>()).tensor };
    tensor.as_ref().expect("the object of a tensor has one")
}

/// The hooks that Python has registered for the tensor.
pub fn existing_hooks(object: &Bound<'_, PyAny>) -> Option<Arc<PythonHooks>> {
    assert!(is_tensor(object), "the object is no tensor");
    // SAFETY: as for `tensor_of`. The lock of the interpreter protects the field.
    unsafe { (*object.as_ptr().cast::<TensorObject>()).hooks.clone() }
}

pub fn set_hooks(object: &Bound<'_, PyAny>, hooks: Option<Arc<PythonHooks>>) {
    assert!(is_tensor(object), "the object is no tensor");
    // SAFETY: as for `existing_hooks`, and nobody has a reference to the field.
    let old =
        unsafe { std::mem::replace(&mut (*object.as_ptr().cast::<TensorObject>()).hooks, hooks) };
    drop(old);
}

/// The object of a tensor (`THPVariable_Wrap`).
#[inline]
pub fn wrap(py: Python<'_>, tensor: Tensor) -> PyResult<Object<'_>> {
    match existing_object(py, &tensor) {
        Some(object) => Ok(object),
        None => wrap_new(py, tensor, None),
    }
}

/// Require the native tensor layout. Python subclass hooks cannot establish this invariant.
pub(super) fn check_tensor_class(class: &Bound<'_, PyType>) -> PyResult<()> {
    if crate::class::is_subclass(class, &tensor_base_class(class.py())) {
        return Ok(());
    }
    Err(PyTypeError::new_err(
        "Creating a Tensor subclass from a class that does not inherit from Tensor is not possible. \
         Make sure your class inherits from Tensor.",
    ))
}

/// Makes a tensor that Python does not know yet an object of a class.
pub fn wrap_with_class<'py>(tensor: Tensor, class: &Bound<'py, PyType>) -> PyResult<Object<'py>> {
    let py = class.py();
    if existing_object(py, &tensor).is_some() {
        return Err(PyTypeError::new_err(
            "Creating a new Tensor subclass but the raw Tensor object is already associated to a \
             python object",
        ));
    }
    wrap_new(py, tensor, Some(class))
}

#[inline]
fn existing_object<'py>(py: Python<'py>, tensor: &Tensor) -> Option<Object<'py>> {
    let object = tensor.as_impl().pyobj_slot().load_pyobj()?.cast::<ffi::PyObject>().as_ptr();
    // SAFETY: `dealloc` removes the address from the slot before the object goes, and both need the lock
    // of the interpreter. An object without references is about to go; another one takes its place.
    unsafe { (ffi::Py_REFCNT(object) > 0).then(|| Bound::from_borrowed_ptr(py, object)) }
}

fn wrap_new<'py>(
    py: Python<'py>,
    tensor: Tensor,
    class: Option<&Bound<'py, PyType>>,
) -> PyResult<Object<'py>> {
    // Check a caller-supplied class under the GIL before taking any saved state. The
    // caller may have released the GIL since it first checked the argument.
    if let Some(class) = class {
        check_tensor_class(class)?;
    }
    let slot = tensor.as_impl().pyobj_slot();
    let kept = slot.take_kept();
    let kept_object = kept.as_ref().and_then(|kept| kept.downcast_ref::<KeptObject>());
    let class = match (class, kept_object) {
        (Some(class), _) => class.as_type_ptr(),
        (None, Some(kept)) => {
            let class = kept.class.bind(py);
            check_tensor_class(class)?;
            class.as_type_ptr()
        }
        (None, None) => TENSOR.load(Ordering::Relaxed),
    };
    // SAFETY: the class is that of tensors or a subclass, so the object has at least the size of a
    // `TensorObject`, filled with zeros.
    let object = unsafe { ffi::PyType_GenericAlloc(class, 0) };
    // Making an object can start the garbage collector, which can run any code of Python.
    if let Some(other) = existing_object(py, &tensor) {
        // SAFETY: an object full of zeros is one without a tensor, which `dealloc` can free.
        unsafe { ffi::Py_XDECREF(object) };
        return Ok(other);
    }
    // SAFETY: the pointer is null or the only reference to the new object.
    let object = unsafe { Bound::from_owned_ptr_or_err(py, object)? };
    let address = NonNull::new(object.as_ptr().cast::<c_void>()).expect("it is an object");
    slot.store_pyobj(address);
    let (mut dict, mut hooks) = (null_mut(), None);
    if let Some(kept) = kept.and_then(|kept| kept.downcast::<KeptObject>().ok()) {
        dict = kept.dict.map_or(null_mut(), Py::into_ptr);
        hooks = kept.hooks;
    }
    // SAFETY: nobody else has the object yet. The fields are zero, so there is nothing to drop in them.
    unsafe {
        let fields = object.as_ptr().cast::<TensorObject>();
        (&raw mut (*fields).tensor).write(Some(tensor));
        (&raw mut (*fields).hooks).write(hooks);
        (&raw mut (*fields).dict).write(dict);
    }
    Ok(object)
}

/// What has to stay when the object goes and the tensor does not.
unsafe fn state_to_keep(py: Python<'_>, object: *mut TensorObject) -> Option<KeptState> {
    // SAFETY: `dealloc` calls this with an object that is still complete.
    unsafe {
        let class = ffi::Py_TYPE(object.cast());
        let dict = Bound::from_borrowed_ptr_or_opt(py, (*object).dict);
        let dict = dict.and_then(|dict| dict.cast_into::<PyDict>().ok());
        let dict = dict.filter(|dict| !dict.is_empty()).map(Bound::unbind);
        let hooks = (*object).hooks.clone();
        let is_plain = class == TENSOR.load(Ordering::Relaxed);
        if is_plain && dict.is_none() && hooks.is_none() {
            return None;
        }
        let class = Bound::from_borrowed_ptr(py, class.cast()).cast_into_unchecked().unbind();
        Some(Box::new(KeptObject { class, dict, hooks }))
    }
}

/// Whether nobody but the object has the tensor.
fn is_only_owner(tensor: &Tensor) -> bool {
    Arc::strong_count(tensor.as_impl()) == 1
}

/// Whether objects of Python can go with the tensor: the array whose memory it uses.
fn may_own_objects(tensor: &Tensor) -> bool {
    tensor.as_impl().with_meta(|meta| meta.storage().is_ok_and(|storage| storage.is_external()))
}

/// Whether letting the tensor go can take long: it is large, or it is the last owner of a graph.
fn is_slow_to_drop(tensor: &Tensor) -> bool {
    const LARGE: i64 = 1 << 18;
    tensor.numel() > LARGE || !tensor.is_cpu() || tensor.as_impl().autograd_meta().is_some()
}

unsafe extern "C" fn dealloc(slf: RawObject) {
    let object = slf.cast::<TensorObject>();
    // SAFETY: Python calls this once, with its lock, for an object without references. Everything that
    // can run code of Python comes after the object has left the slot of the tensor.
    unsafe {
        let py = Python::assume_attached();
        let class = ffi::Py_TYPE(slf);
        ffi::PyObject_GC_UnTrack(slf.cast());
        let tensor = (*object).tensor.take();
        if let (Some(tensor), Some(address)) = (&tensor, NonNull::new(slf.cast::<c_void>())) {
            let state = if is_only_owner(tensor) { None } else { state_to_keep(py, object) };
            tensor.as_impl().pyobj_slot().clear(address, state);
        }
        if !(*object).weakrefs.is_null() {
            ffi::PyObject_ClearWeakRefs(slf);
        }
        drop((*object).hooks.take());
        ffi::Py_CLEAR(&raw mut (*object).dict);
        if let Some(tensor) = tensor {
            if !is_only_owner(&tensor) {
                drop(tensor);
            } else if is_slow_to_drop(&tensor) {
                crate::exceptions::detached(py, || drop(tensor));
            } else if may_own_objects(&tensor) {
                drop(tensor);
                // PyO3 collects objects that go where it does not know about the lock. This lets them go
                // now instead of at the next operator.
                Python::attach(|_| ());
            } else {
                drop(tensor);
            }
        }
        let free = ffi::PyType_GetSlot(class, ffi::Py_tp_free);
        let free = std::mem::transmute::<*mut c_void, ffi::freefunc>(free);
        free(slf.cast());
        ffi::Py_DECREF(class.cast());
    }
}

unsafe extern "C" fn traverse(slf: RawObject, visit: ffi::visitproc, arg: *mut c_void) -> c_int {
    let object = slf.cast::<TensorObject>();
    // SAFETY: the garbage collector calls this with the lock of the interpreter. Nothing here changes a
    // count of references or runs code of Python.
    unsafe {
        let class = ffi::Py_TYPE(slf).cast::<ffi::PyObject>();
        let mut objects = [class, null_mut(), null_mut(), null_mut(), null_mut()];
        // Keep the Rust owner alive while visiting both references.
        let function = (*object)
            .tensor
            .as_ref()
            .filter(|t| is_only_owner(t))
            .and_then(torch2rust_autograd::custom_function::exclusive_function);
        if let Some(owner) = function.as_deref()
            && let Some(f) = (owner as &dyn std::any::Any)
                .downcast_ref::<super::python_function::PythonFunction>()
        {
            objects[3] = f.context_ptr();
            objects[4] = f.class.as_ptr();
        }
        // Otherwise Rust can give the tensor to Python again, with its attributes.
        if (*object).tensor.as_ref().is_none_or(is_only_owner) {
            objects[1] = (*object).dict;
            objects[2] = visible_hooks(&*object);
        }
        for object in objects.into_iter().filter(|object| !object.is_null()) {
            let result = visit(object, arg);
            if result != 0 {
                return result;
            }
        }
    }
    0
}

/// The dictionary of hooks, if only this object can reach it: neither a graph that goes on from the
/// tensor nor another object has the hooks.
fn visible_hooks(object: &TensorObject) -> RawObject {
    let (Some(tensor), Some(hooks)) = (&object.tensor, &object.hooks) else { return null_mut() };
    if torch2rust_autograd::owns_history(tensor) { hooks.as_ptr() } else { null_mut() }
}

unsafe extern "C" fn clear(slf: RawObject) -> c_int {
    let object = slf.cast::<TensorObject>();
    // SAFETY: the garbage collector calls this with the lock of the interpreter, for an object that
    // `traverse` has described. `Py_CLEAR` empties the field before it runs any code.
    unsafe {
        guarded(FAILED, |py| {
            if (*object).tensor.as_ref().is_none_or(is_only_owner) {
                let is_visible = !visible_hooks(&*object).is_null();
                ffi::Py_CLEAR(&raw mut (*object).dict);
                if let Some(hooks) = (*object).hooks.clone().filter(|_| is_visible) {
                    hooks.clear(py)?;
                }
            }
            Ok(0)
        })
    }
}

/// The parts of the class that decide about the life of the objects. The others are added to them.
fn life_slots() -> Vec<ffi::PyType_Slot> {
    let slot = |slot, pfunc| ffi::PyType_Slot { slot, pfunc };
    vec![
        slot(ffi::Py_tp_dealloc, dealloc as *mut c_void),
        slot(ffi::Py_tp_traverse, traverse as *mut c_void),
        slot(ffi::Py_tp_clear, clear as *mut c_void),
    ]
}

/// Makes the class `TensorBase`.
fn make_tensor_base(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    let member = |name: &'static std::ffi::CStr, offset: usize| ffi::PyMemberDef {
        name: name.as_ptr(),
        type_code: ffi::Py_T_PYSSIZET,
        offset: offset as ffi::Py_ssize_t,
        flags: ffi::Py_READONLY,
        doc: std::ptr::null(),
    };
    // SAFETY: a definition full of zeros marks the end of the list.
    let end: ffi::PyMemberDef = unsafe { std::mem::zeroed() };
    let members = vec![
        member(c"__dictoffset__", offset_of!(TensorObject, dict)),
        member(c"__weaklistoffset__", offset_of!(TensorObject, weakrefs)),
        end,
    ];
    let properties = crate::autograd::properties::definitions();
    let mut slots = life_slots();
    slots.extend(crate::autograd::slots::slots());
    let slot = |slot, pfunc| ffi::PyType_Slot { slot, pfunc };
    // Python reads the lists as long as the class lives, which is forever.
    slots.push(slot(ffi::Py_tp_members, Box::leak(members.into_boxed_slice()).as_mut_ptr().cast()));
    slots.push(slot(
        ffi::Py_tp_getset,
        Box::leak(properties.into_boxed_slice()).as_mut_ptr().cast(),
    ));
    slots.push(slot(0, null_mut()));
    let flags = ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_BASETYPE | ffi::Py_TPFLAGS_HAVE_GC;
    let mut spec = ffi::PyType_Spec {
        name: c"torch2rust._C.TensorBase".as_ptr(),
        basicsize: size_of::<TensorObject>() as c_int,
        itemsize: 0,
        flags: flags as std::ffi::c_uint,
        slots: slots.as_mut_ptr(),
    };
    // SAFETY: the description and everything it points to is complete. The result is a new reference or an
    // error.
    unsafe {
        let class = ffi::PyType_FromSpecWithBases(&raw mut spec, null_mut());
        Ok(Bound::from_owned_ptr_or_err(py, class)?.cast_into_unchecked())
    }
}

/// Keeps a class for as long as the program runs.
pub fn remember(class: Bound<'_, PyType>, place: Class) {
    let place = match place {
        Class::TensorBase => &TENSOR_BASE,
        Class::Tensor => &TENSOR,
        Class::Parameter => &PARAMETER,
    };
    place.store(class.into_ptr().cast(), Ordering::Relaxed);
}

pub enum Class {
    TensorBase,
    Tensor,
    Parameter,
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let class = make_tensor_base(module.py())?;
    module.add("TensorBase", &class)?;
    remember(class, Class::TensorBase);
    Ok(())
}
