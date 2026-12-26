// SPDX-License-Identifier: BSD-3-Clause

//! What `+`, `x[0]`, `len(x)`, `bool(x)` and `print(x)` call.
//!
//! Python makes the methods such as `__add__` and `__radd__` from the slots of a class. An arithmetic
//! operator calls the binding of the operator in PyTorch that stands behind it, so the same parser checks
//! the arguments.

use crate::autograd::python_variable_indexing::{getitem, setitem};
use crate::autograd::python_variable_methods as methods;
use crate::binding::{Binding, FAILED, Object, Place, guarded, not_implemented_for_type_error};
use crate::exceptions::without_gil;
use crate::generated;
use crate::missing::NotInTorch2rust;
use crate::python_variable::{is_tensor, tensor_of};
use crate::utils::python_arg_parser::RawObject;
use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyType;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;
use torch2rust::ScalarType;

/// Finds the binding of an operator, once for each place that asks.
macro_rules! bound {
    ($place:ident, $name:literal) => {{
        static BINDING: OnceLock<&'static Binding> = OnceLock::new();
        *BINDING.get_or_init(|| find(Place::$place, $name))
    }};
}

fn find(place: Place, name: &str) -> &'static Binding {
    let found = generated::bindings().iter().find(|b| b.place == place && b.name() == name);
    found.unwrap_or_else(|| panic!("no operator has the name {name}"))
}

type Pair<'a, 'py> = (&'a Bound<'py, PyAny>, &'a Bound<'py, PyAny>);

/// `x.f(y)`.
fn method<'py>(binding: &Binding, (x, y): Pair<'_, 'py>) -> PyResult<Object<'py>> {
    binding.call_with(x.py(), Some(x), &[y])
}

/// `torch.f(x, y)`.
fn function<'py>(binding: &Binding, (x, y): Pair<'_, 'py>) -> PyResult<Object<'py>> {
    binding.call_with(x.py(), None, &[x, y])
}

/// `x / y` for a number `x` (`__rdiv__` of `_tensor.py`).
fn reciprocal_times<'py>((x, y): Pair<'_, 'py>) -> PyResult<Object<'py>> {
    let reciprocal = alone(bound!(Tensor, "reciprocal"), y)?;
    method(bound!(Tensor, "mul"), (&reciprocal, x))
}

/// Both sides are of type bool, so that the operators for bits and those for logic do the same.
fn are_bool((x, y): Pair) -> bool {
    let is_bool = |object: &Bound<'_, PyAny>| match is_tensor(object) {
        true => tensor_of(object).dtype() == ScalarType::Bool,
        false => crate::utils::python_numbers::is_bool(object),
    };
    is_bool(x) && is_bool(y)
}

/// An operator for bits. Only the tables of truth are there; integers are missing.
fn bitwise<'py>(binding: &Binding, (x, y): Pair<'_, 'py>, name: &str) -> PyResult<Object<'py>> {
    if !are_bool((x, y)) {
        return Err(NotInTorch2rust::error(&format!("torch.{name} for integers")));
    }
    let py = x.py();
    if is_tensor(y) {
        return method(binding, (x, y));
    }
    let y = without_gil(py, {
        let (like, value) = (tensor_of(x), y.extract::<bool>()?);
        move || torch2rust::try_full_like(like, value)
    })?;
    method(binding, (x, &crate::python_variable::wrap(py, y)?))
}

fn missing<'py>(name: &str) -> PyResult<Object<'py>> {
    Err(NotInTorch2rust::error(&format!("torch.{name}")))
}

/// Runs an operator with two sides. An error about the type of an argument means that the other side can
/// try.
///
/// # Safety
///
/// Python calls the function of the slot, so the pointers are those of objects.
unsafe fn binary(
    left: RawObject,
    right: RawObject,
    run: impl for<'a, 'py> FnOnce(Pair<'a, 'py>, bool) -> PyResult<Object<'py>>,
) -> RawObject {
    // SAFETY: the caller guarantees it.
    unsafe {
        guarded(null_mut(), |py| {
            let (left, right) = (Borrowed::from_ptr(py, left), Borrowed::from_ptr(py, right));
            // Python also calls this when only the right side is a tensor.
            let result = run((&left, &right), is_tensor(&left));
            not_implemented_for_type_error(py, result).map(Bound::into_ptr)
        })
    }
}

/// Defines the function of a slot. `$forward` runs when the left side is a tensor, `$reflected` when only
/// the right side is one; it gets the sides in the order of the program.
macro_rules! binary_slot {
    ($name:ident, $forward:expr, $reflected:expr) => {
        unsafe extern "C" fn $name(left: RawObject, right: RawObject) -> RawObject {
            // SAFETY: Python calls this as the slot of a number.
            unsafe {
                binary(
                    left,
                    right,
                    |pair, is_forward| {
                        if is_forward { $forward(pair) } else { $reflected(pair) }
                    },
                )
            }
        }
    };
}

binary_slot!(add, |pair| method(bound!(Tensor, "add"), pair), |(x, y)| method(
    bound!(Tensor, "add"),
    (y, x)
));
binary_slot!(subtract, |pair| method(bound!(Tensor, "sub"), pair), |(x, y)| function(
    bound!(Torch, "rsub"),
    (y, x)
));
binary_slot!(multiply, |pair| method(bound!(Tensor, "mul"), pair), |(x, y)| method(
    bound!(Tensor, "mul"),
    (y, x)
));
binary_slot!(true_divide, |pair| method(bound!(Tensor, "div"), pair), reciprocal_times);
binary_slot!(matrix_multiply, |pair| method(bound!(Tensor, "matmul"), pair), |pair| function(
    bound!(Torch, "matmul"),
    pair
));
binary_slot!(and, |pair| bitwise(bound!(Tensor, "logical_and"), pair, "bitwise_and"), |(x, y)| {
    bitwise(bound!(Tensor, "logical_and"), (y, x), "bitwise_and")
});
binary_slot!(or, |pair| bitwise(bound!(Tensor, "logical_or"), pair, "bitwise_or"), |(x, y)| {
    bitwise(bound!(Tensor, "logical_or"), (y, x), "bitwise_or")
});
binary_slot!(xor, |pair| bitwise(bound!(Tensor, "ne"), pair, "bitwise_xor"), |(x, y)| bitwise(
    bound!(Tensor, "ne"),
    (y, x),
    "bitwise_xor"
));
binary_slot!(floor_divide, |pair| method(bound!(Tensor, "floor_divide"), pair), |pair| function(
    bound!(Torch, "floor_divide"),
    pair
));
binary_slot!(inplace_floor_divide, |pair| method(bound!(Tensor, "floor_divide_"), pair), |_| {
    missing("floor_divide_")
});
binary_slot!(remainder, |pair| method(bound!(Tensor, "remainder"), pair), |pair| function(
    bound!(Torch, "remainder"),
    pair
));
binary_slot!(inplace_remainder, |pair| method(bound!(Tensor, "remainder_"), pair), |_| missing(
    "remainder_"
));
binary_slot!(lshift, |_| missing("bitwise_left_shift"), |_| missing("bitwise_left_shift"));
binary_slot!(rshift, |_| missing("bitwise_right_shift"), |_| missing("bitwise_right_shift"));
binary_slot!(inplace_add, |pair| method(bound!(Tensor, "add_"), pair), |_| missing("add_"));
binary_slot!(inplace_subtract, |pair| method(bound!(Tensor, "sub_"), pair), |_| missing("sub_"));
binary_slot!(inplace_multiply, |pair| method(bound!(Tensor, "mul_"), pair), |_| missing("mul_"));
binary_slot!(inplace_divide, |pair| method(bound!(Tensor, "div_"), pair), |_| missing("div_"));
binary_slot!(
    inplace_and,
    |pair| bitwise(bound!(Tensor, "logical_and_"), pair, "bitwise_and_"),
    |_| missing("bitwise_and_")
);
binary_slot!(
    inplace_or,
    |pair| bitwise(bound!(Tensor, "logical_or_"), pair, "bitwise_or_"),
    |_| missing("bitwise_or_")
);
binary_slot!(
    inplace_xor,
    |pair| bitwise(bound!(Tensor, "ne_"), pair, "bitwise_xor_"),
    |_| missing("bitwise_xor_")
);

unsafe extern "C" fn power(left: RawObject, right: RawObject, _modulus: RawObject) -> RawObject {
    // SAFETY: Python calls this as the slot of a number.
    unsafe {
        binary(left, right, |pair, is_forward| {
            if is_forward {
                method(bound!(Tensor, "pow"), pair)
            } else {
                function(bound!(Torch, "pow"), pair)
            }
        })
    }
}

unsafe extern "C" fn inplace_power(
    left: RawObject,
    right: RawObject,
    _modulus: RawObject,
) -> RawObject {
    // SAFETY: Python calls this as the slot of a number.
    unsafe { binary(left, right, |pair, _| method(bound!(Tensor, "pow_"), pair)) }
}

/// Runs something with a tensor alone.
///
/// # Safety
///
/// Python calls the function of the slot, so the pointer is that of a tensor.
unsafe fn unary<T>(
    slf: RawObject,
    failure: T,
    run: impl for<'a, 'py> FnOnce(&'a Bound<'py, PyAny>) -> PyResult<T>,
) -> T {
    // SAFETY: the caller guarantees it.
    unsafe { guarded(failure, |py| run(&Borrowed::from_ptr(py, slf))) }
}

macro_rules! unary_slot {
    ($name:ident, $run:expr) => {
        unsafe extern "C" fn $name(slf: RawObject) -> RawObject {
            // SAFETY: Python calls this as the slot of a tensor.
            unsafe { unary(slf, null_mut(), |object| $run(object).map(Bound::into_ptr)) }
        }
    };
}

fn alone<'py>(binding: &Binding, object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    binding.call_with(object.py(), Some(object), &[])
}

unary_slot!(negative, |object| alone(bound!(Tensor, "neg"), object));
unary_slot!(absolute, |object| alone(bound!(Tensor, "abs"), object));
unary_slot!(positive, |object| methods::positive(object));
unary_slot!(invert, |object| {
    let dtype = tensor_of(object).dtype();
    match dtype {
        ScalarType::Bool => alone(bound!(Tensor, "logical_not"), object),
        dtype if dtype.is_integral_type(true) => missing("bitwise_not for integers"),
        _ => Err(PyTypeError::new_err(
            "~ (operator.invert) is only implemented on integer and Boolean-type tensors",
        )),
    }
});
unary_slot!(int, |object| methods::integral_scalar(object));
unary_slot!(float, |object| methods::float_scalar(object));
unary_slot!(index, |object| methods::index_scalar(object));
unary_slot!(repr, |object| methods::repr(object));
unary_slot!(iter, |object| methods::iter(object));

unsafe extern "C" fn bool(slf: RawObject) -> c_int {
    // SAFETY: Python calls this as the slot of a tensor.
    unsafe { unary(slf, FAILED, |object| methods::bool_scalar(object).map(c_int::from)) }
}

unsafe extern "C" fn length(slf: RawObject) -> ffi::Py_ssize_t {
    // SAFETY: Python calls this as the slot of a tensor.
    unsafe { unary(slf, -1, methods::length) }
}

/// Tensors are compared element by element, so as a key in a dictionary each is only equal to itself.
unsafe extern "C" fn hash(slf: RawObject) -> ffi::Py_hash_t {
    // The lowest bits of an address are always zero.
    let hash = slf.addr().rotate_right(4) as ffi::Py_hash_t;
    if hash == -1 { -2 } else { hash }
}

unsafe extern "C" fn richcompare(left: RawObject, right: RawObject, op: c_int) -> RawObject {
    // SAFETY: Python calls this as the slot of a tensor.
    unsafe {
        binary(left, right, |pair, _| {
            let binding = match op {
                ffi::Py_LT => bound!(Tensor, "lt"),
                ffi::Py_LE => bound!(Tensor, "le"),
                ffi::Py_EQ => bound!(Tensor, "eq"),
                ffi::Py_NE => bound!(Tensor, "ne"),
                ffi::Py_GT => bound!(Tensor, "gt"),
                _ => bound!(Tensor, "ge"),
            };
            method(binding, pair)
        })
    }
}

unsafe extern "C" fn subscript(slf: RawObject, index: RawObject) -> RawObject {
    // SAFETY: Python calls this as the slot of a tensor.
    unsafe {
        guarded(null_mut(), |py| {
            let (object, index) = (Borrowed::from_ptr(py, slf), Borrowed::from_ptr(py, index));
            getitem(&object, &index).map(Bound::into_ptr)
        })
    }
}

unsafe extern "C" fn ass_subscript(slf: RawObject, index: RawObject, value: RawObject) -> c_int {
    // SAFETY: Python calls this as the slot of a tensor. The value is null for `del x[0]`.
    unsafe {
        guarded(FAILED, |py| {
            let (object, index) = (Borrowed::from_ptr(py, slf), Borrowed::from_ptr(py, index));
            let Some(value) = Bound::from_borrowed_ptr_or_opt(py, value) else {
                return Err(PyTypeError::new_err("Tensor does not support deleting items"));
            };
            setitem(&object, &index, &value).map(|()| 0)
        })
    }
}

unsafe extern "C" fn contains(slf: RawObject, element: RawObject) -> c_int {
    // SAFETY: Python calls this as the slot of a tensor.
    unsafe {
        guarded(FAILED, |py| {
            let (object, element) = (Borrowed::from_ptr(py, slf), Borrowed::from_ptr(py, element));
            methods::contains(&object, &element).map(c_int::from)
        })
    }
}

/// Adds `__iadd__` as a method. As a slot, Python would also take it for the one that appends to a
/// sequence, whose result it does not check for `NotImplemented`.
pub fn add_iadd(class: &Bound<'_, PyType>) -> PyResult<()> {
    let definition = Box::into_raw(Box::new(ffi::PyMethodDef {
        ml_name: c"__iadd__".as_ptr(),
        ml_meth: ffi::PyMethodDefPointer { PyCFunction: inplace_add },
        ml_flags: ffi::METH_O,
        ml_doc: std::ptr::null(),
    }));
    // SAFETY: the class is valid, and the definition lives forever. The result is a new reference or an
    // error.
    let method = unsafe {
        let method = ffi::PyDescr_NewMethod(class.as_type_ptr(), definition);
        Bound::from_owned_ptr_or_err(class.py(), method)?
    };
    class.setattr("__iadd__", method)
}

pub fn slots() -> Vec<ffi::PyType_Slot> {
    let slot = |slot, pfunc| ffi::PyType_Slot { slot, pfunc };
    vec![
        slot(ffi::Py_nb_add, add as *mut c_void),
        slot(ffi::Py_nb_subtract, subtract as *mut c_void),
        slot(ffi::Py_nb_multiply, multiply as *mut c_void),
        slot(ffi::Py_nb_true_divide, true_divide as *mut c_void),
        slot(ffi::Py_nb_matrix_multiply, matrix_multiply as *mut c_void),
        slot(ffi::Py_nb_power, power as *mut c_void),
        slot(ffi::Py_nb_and, and as *mut c_void),
        slot(ffi::Py_nb_or, or as *mut c_void),
        slot(ffi::Py_nb_xor, xor as *mut c_void),
        slot(ffi::Py_nb_inplace_floor_divide, inplace_floor_divide as *mut c_void),
        slot(ffi::Py_nb_floor_divide, floor_divide as *mut c_void),
        slot(ffi::Py_nb_inplace_remainder, inplace_remainder as *mut c_void),
        slot(ffi::Py_nb_remainder, remainder as *mut c_void),
        slot(ffi::Py_nb_lshift, lshift as *mut c_void),
        slot(ffi::Py_nb_rshift, rshift as *mut c_void),
        slot(ffi::Py_nb_inplace_subtract, inplace_subtract as *mut c_void),
        slot(ffi::Py_nb_inplace_multiply, inplace_multiply as *mut c_void),
        slot(ffi::Py_nb_inplace_true_divide, inplace_divide as *mut c_void),
        slot(ffi::Py_nb_inplace_power, inplace_power as *mut c_void),
        slot(ffi::Py_nb_inplace_and, inplace_and as *mut c_void),
        slot(ffi::Py_nb_inplace_or, inplace_or as *mut c_void),
        slot(ffi::Py_nb_inplace_xor, inplace_xor as *mut c_void),
        slot(ffi::Py_nb_negative, negative as *mut c_void),
        slot(ffi::Py_nb_positive, positive as *mut c_void),
        slot(ffi::Py_nb_absolute, absolute as *mut c_void),
        slot(ffi::Py_nb_invert, invert as *mut c_void),
        slot(ffi::Py_nb_int, int as *mut c_void),
        slot(ffi::Py_nb_float, float as *mut c_void),
        slot(ffi::Py_nb_index, index as *mut c_void),
        slot(ffi::Py_nb_bool, bool as *mut c_void),
        slot(ffi::Py_mp_length, length as *mut c_void),
        slot(ffi::Py_mp_subscript, subscript as *mut c_void),
        slot(ffi::Py_mp_ass_subscript, ass_subscript as *mut c_void),
        slot(ffi::Py_sq_contains, contains as *mut c_void),
        slot(ffi::Py_tp_hash, hash as *mut c_void),
        slot(ffi::Py_tp_richcompare, richcompare as *mut c_void),
        slot(ffi::Py_tp_repr, repr as *mut c_void),
        slot(ffi::Py_tp_iter, iter as *mut c_void),
        slot(ffi::Py_tp_new, crate::utils::tensor_new::new as *mut c_void),
    ]
}
