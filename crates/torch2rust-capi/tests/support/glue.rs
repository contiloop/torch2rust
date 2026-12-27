// SPDX-License-Identifier: BSD-3-Clause

//! Calls the operators from C. `calls.c`, which `torch2rust-codegen` writes, has a function for each that calls
//! it with the declaration of the header, and `calls.rs` knows which argument belongs where.

use crate::support::{Folder, WARNINGS, include, run};
use std::ffi::{CStr, CString, c_void};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::OnceLock;
use torch2rust_aten::{Generator, Tensor};
use torch2rust_c::error::t2r_last_error;
use torch2rust_c::give::Give;
use torch2rust_c::operators::*;
use torch2rust_c::tensor::{t2r_tensor, t2r_tensor_free, t2r_tensor_list_free};
use torch2rust_c::types::{t2r_bool, t2r_device, t2r_scalar};
use torch2rust_c10::{
    Device, DimVector, Error, ErrorKind, Layout, MemoryFormat, Result, Scalar, ScalarType,
};
use torch2rust_parity::boxed::{Arguments, IValue};

include!(concat!(env!("OUT_DIR"), "/calls.rs"));

/// `argument` in `calls.c`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Argument {
    pub pointer: *mut c_void,
    pub length: usize,
    integer: i64,
    number: f64,
    scalar: t2r_scalar,
}

const NOTHING: Argument = Argument {
    pointer: null_mut(),
    length: 0,
    integer: 0,
    number: 0.0,
    scalar: t2r_scalar { dtype: 0, as_int: 0, as_float: 0.0 },
};

/// What a wrong argument leads to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Value,
    /// A pointer that can be NULL.
    Optional,
    /// A pointer that cannot.
    Required,
    /// A pointer to a list with items, whose length follows.
    List,
    Length,
    Output,
}

/// `caller` in the generated C test library.
#[repr(C)]
#[derive(Clone, Copy)]
struct Caller {
    invoke: unsafe extern "C" fn(*const (), *const Argument) -> i32,
    slots: usize,
}

/// Compiles `calls.c` and returns the function for an operator.
fn caller(place: usize) -> Caller {
    static CALLERS: OnceLock<&'static [Caller]> = OnceLock::new();
    CALLERS.get_or_init(|| {
        let folder = Folder::new("calls");
        let library = folder.path("calls.so");
        let mut command = Command::new("cc");
        command.args(["-std=c11", "-shared", "-fPIC"]).args(WARNINGS).arg(include());
        // `__typeof__` and the conversion of a pointer to the type of its function.
        command.args(["-Wno-pedantic", "-o"]).arg(&library);
        run(command.arg(concat!(env!("OUT_DIR"), "/calls.c")));
        let path = CString::new(library.to_str().unwrap()).unwrap();
        // SAFETY: the generated library exports one repr(C) Caller per operator, in
        // OPERATORS order. It has no initialization code and is never closed.
        unsafe {
            let library = libc::dlopen(path.as_ptr(), libc::RTLD_NOW);
            assert!(!library.is_null(), "cannot load {path:?}");
            let callers = libc::dlsym(library, c"callers".as_ptr());
            assert!(!callers.is_null());
            std::slice::from_raw_parts(callers.cast(), OPERATORS.len())
        }
    })[place]
}

#[test]
#[should_panic(expected = "argument slots for neg")]
fn mismatched_argument_counts_stop_before_calling_c() {
    let place = OPERATORS.iter().position(|(name, _)| *name == "neg").unwrap();
    let call = Call::new(place, t2r_neg as *const ());
    // Supply an extra slot so even a broken guard cannot cause an out-of-bounds read.
    call.make(&[NOTHING; 3]);
}

pub enum Output {
    Tensor,
    List,
    Int,
    Bool,
    Scalar,
}

/// A call that is put together argument by argument.
pub struct Call {
    place: usize,
    address: *const (),
    arguments: Vec<Argument>,
    kinds: Vec<Kind>,
    /// What the pointers point to.
    kept: Vec<Box<dyn std::any::Any>>,
    handles: Vec<*mut t2r_tensor>,
    results: Vec<Output>,
}

/// How each type of an argument gets into the list.
pub trait Pass {
    fn pass(self, call: &mut Call);
}

impl Call {
    pub fn new(place: usize, address: *const ()) -> Call {
        let (arguments, kinds, kept, handles) = Default::default();
        Call { place, address, arguments, kinds, kept, handles, results: Vec::new() }
    }

    pub fn add(&mut self, value: impl Pass) {
        value.pass(self);
    }

    fn push(&mut self, kind: Kind, argument: Argument) {
        self.arguments.push(argument);
        self.kinds.push(kind);
    }

    fn integer(&mut self, integer: i64) {
        self.push(Kind::Value, Argument { integer, ..NOTHING });
    }

    fn keep<T: 'static>(&mut self, value: T) -> *mut c_void {
        let mut value = Box::new(value);
        let pointer = (&raw mut *value).cast();
        self.kept.push(value);
        pointer
    }

    /// NULL for `None`.
    fn optional<T: 'static>(&mut self, value: Option<T>) {
        let pointer = value.map_or(null_mut(), |value| self.keep(value));
        self.push(Kind::Optional, Argument { pointer, ..NOTHING });
    }

    fn list<T: Clone + 'static>(&mut self, items: &[T]) {
        self.owned_list(items.to_vec());
    }

    fn owned_list<T: 'static>(&mut self, mut items: Vec<T>) {
        let (pointer, length) = (items.as_mut_ptr().cast(), items.len());
        self.kept.push(Box::new(items));
        self.push(
            if length > 0 { Kind::List } else { Kind::Optional },
            Argument { pointer, ..NOTHING },
        );
        self.push(Kind::Length, Argument { length, ..NOTHING });
    }

    fn handle(&mut self, tensor: &Tensor) -> *mut t2r_tensor {
        let handle = tensor.shallow_clone().give().unwrap();
        self.handles.push(handle);
        handle
    }

    fn output(&mut self) {
        // The function has to write over it even if it fails.
        let pointer = self.keep([usize::MAX / 3; 3]);
        self.push(Kind::Output, Argument { pointer, ..NOTHING });
    }

    pub fn returns(&mut self, result: Output) {
        self.output();
        if matches!(result, Output::List) {
            self.output();
        }
        self.results.push(result);
    }

    fn outputs(&self) -> Vec<*mut c_void> {
        let arguments = self.arguments.iter().zip(&self.kinds);
        arguments.filter(|(_, kind)| **kind == Kind::Output).map(|(a, _)| a.pointer).collect()
    }

    /// Makes the call and returns its status.
    fn make(&self, arguments: &[Argument]) -> i32 {
        let wrapper = caller(self.place);
        assert_eq!(
            arguments.len(),
            wrapper.slots,
            "argument slots for {}",
            OPERATORS[self.place].0
        );
        // SAFETY: the slice has one entry for each slot read by this wrapper.
        // The generated call supplies the types and keeps the pointees alive in
        // `self`. Invalid-argument tests only replace pointers and lengths.
        unsafe { (wrapper.invoke)(self.address, arguments.as_ptr()) }
    }

    /// Fails unless the status is that of an error and every result is NULL or 0.
    fn check_failure(&self, status: i32, except: Option<*mut c_void>, what: &str) -> Error {
        // SAFETY: the text stays until the next call on this thread.
        let message = unsafe { CStr::from_ptr(t2r_last_error()) }.to_str().unwrap();
        let name = OPERATORS[self.place].0;
        let kind = ErrorKind::from_code(status);
        let kind = kind.unwrap_or_else(|| panic!("{name} succeeded, but {what}"));
        assert_ne!(kind, ErrorKind::Internal, "{name}: {message}");
        assert!(!message.is_empty(), "{name}: {what}");
        for output in self.outputs().into_iter().filter(|output| Some(*output) != except) {
            // SAFETY: every output has room for three numbers. The smallest result has four bytes.
            let value = unsafe { output.cast::<u32>().read() };
            // The type of a number that does not exist is that of an integer.
            let is_empty = value == 0 || value == ScalarType::Long as u32;
            assert!(is_empty, "{name}: a result is {value:x} although {what}");
        }
        Error::new(kind, message)
    }

    /// Makes the call with NULL for one pointer after the other, and with a length of -1.
    fn check_mistakes(&self) {
        for (i, kind) in self.kinds.iter().enumerate() {
            let mut arguments = self.arguments.clone();
            let expected = match kind {
                Kind::Required | Kind::List | Kind::Output => ErrorKind::Type,
                Kind::Length => ErrorKind::Value,
                Kind::Value | Kind::Optional => continue,
            };
            let except = (*kind == Kind::Output).then_some(arguments[i].pointer);
            match kind {
                Kind::Length => {
                    arguments[i].length = usize::MAX;
                    // A pointer that is not NULL and that nobody may follow.
                    arguments[i - 1].pointer = std::ptr::dangling_mut::<u64>().cast();
                }
                _ => arguments[i].pointer = null_mut(),
            }
            let status = self.make(&arguments);
            let what = format!("argument {i} is wrong ({kind:?})");
            let error = self.check_failure(status, except, &what);
            assert_eq!(error.kind(), expected, "{}: {what}: {error}", OPERATORS[self.place].0);
        }
    }

    /// `changed` are the arguments that the operator returns.
    pub fn finish(self, changed: &[&Tensor]) -> Result<Vec<IValue>> {
        if is_first(self.place) {
            self.check_mistakes();
        }
        let status = self.make(&self.arguments);
        if status != 0 {
            return Err(self.check_failure(status, None, "the call was wrong"));
        }
        if self.results.is_empty() {
            return Ok(changed.iter().map(|t| IValue::Tensor(t.shallow_clone())).collect());
        }
        let mut outputs = self.outputs().into_iter();
        let mut values = Vec::new();
        for result in &self.results {
            let output = outputs.next().unwrap();
            // SAFETY: on success the binding initializes each output in schema order.
            // Each tensor handle belongs either to this call or to its containing list.
            unsafe {
                match result {
                    Output::Tensor => {
                        let handle = output.cast::<*mut t2r_tensor>().read();
                        values.push(tensor_value(handle));
                        t2r_tensor_free(handle);
                    }
                    Output::List => {
                        let list = output.cast::<*mut *mut t2r_tensor>().read();
                        let len = outputs.next().unwrap().cast::<usize>().read();
                        append_list(&mut values, list, len);
                    }
                    Output::Int => {
                        values.push(IValue::Scalar(Scalar::Long(output.cast::<i64>().read())))
                    }
                    Output::Bool => values
                        .push(IValue::Scalar(Scalar::Bool(output.cast::<t2r_bool>().read() != 0))),
                    Output::Scalar => {
                        let scalar = output.cast::<t2r_scalar>().read();
                        values.push(IValue::Scalar(match ScalarType::ALL[scalar.dtype as usize] {
                            ScalarType::Bool => Scalar::Bool(scalar.as_int != 0),
                            ScalarType::Long => Scalar::Long(scalar.as_int),
                            _ => Scalar::Double(scalar.as_float),
                        }));
                    }
                }
            }
        }
        assert!(outputs.next().is_none());
        Ok(values)
    }
}

/// The handle is NULL or a live tensor borrowed from the result.
unsafe fn tensor_value(handle: *mut t2r_tensor) -> IValue {
    // SAFETY: the caller keeps the handle alive until we have our own reference.
    unsafe { handle.as_ref() }.map_or(IValue::None, |t| IValue::Tensor(t.get().shallow_clone()))
}

/// Takes ownership of a C tensor list of the given length. An empty list may be NULL.
unsafe fn append_list(values: &mut Vec<IValue>, list: *mut *mut t2r_tensor, len: usize) {
    if len != 0 {
        assert!(!list.is_null());
        // SAFETY: the caller transfers the list and its handles. Exercise taking the first
        // handle out by clearing its slot before freeing it. The list owns the others.
        unsafe {
            let items = std::slice::from_raw_parts_mut(list, len);
            values.extend(items.iter().map(|&item| tensor_value(item)));
            t2r_tensor_free(std::mem::replace(&mut items[0], null_mut()));
        }
    }
    // SAFETY: the list is no longer borrowed and may be NULL.
    unsafe { t2r_tensor_list_free(list) };
}

#[test]
fn empty_lists_use_two_slots_and_append_nothing() {
    let mut call = Call::new(0, std::ptr::null());
    call.returns(Output::Tensor);
    call.returns(Output::List);
    assert_eq!(call.outputs().len(), 3);
    let mut values = vec![IValue::None];
    // SAFETY: both lists are empty and ownership is transferred once.
    unsafe {
        append_list(&mut values, null_mut(), 0);
        append_list(&mut values, torch2rust_c::give::list::new(&[]), 0);
    }
    assert!(matches!(values.as_slice(), [IValue::None]));
}

#[test]
fn scalar_lists_keep_their_own_data_and_lengths() {
    let mut call = Call::new(0, std::ptr::null());
    let first = [Scalar::Long(-7), Scalar::Double(0.5)];
    let second = [Scalar::Bool(true)];
    call.add(&first.to_vec());
    call.add(&second.to_vec());
    call.add(&Vec::<Scalar>::new());
    call.returns(Output::List);
    call.returns(Output::List);
    assert_eq!(call.arguments.len(), 10);
    for (i, expected) in [&first[..], &second[..], &[]].into_iter().enumerate() {
        let items = call.kept[i].downcast_ref::<Vec<t2r_scalar>>().unwrap();
        assert_eq!(call.arguments[2 * i].pointer.cast_const(), items.as_ptr().cast());
        assert_eq!(call.arguments[2 * i + 1].length, expected.len());
        assert_eq!(*items, expected.iter().copied().map(scalar).collect::<Vec<_>>());
    }
    let outputs = call.outputs();
    assert_eq!(outputs.len(), 4);
    for (i, output) in outputs.iter().enumerate() {
        assert!(!outputs[..i].contains(output));
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        for handle in self.handles.drain(..) {
            // SAFETY: `handle` made it, and nobody has freed it.
            unsafe { t2r_tensor_free(handle) };
        }
    }
}

/// Whether this is the first call of an operator.
fn is_first(place: usize) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: [AtomicBool; OPERATORS.len()] =
        [const { AtomicBool::new(false) }; OPERATORS.len()];
    !SEEN[place].swap(true, Ordering::Relaxed)
}

fn device(device: Device) -> t2r_device {
    device.give().unwrap()
}

fn scalar(scalar: Scalar) -> t2r_scalar {
    scalar.give().unwrap()
}

impl Pass for &Tensor {
    fn pass(self, call: &mut Call) {
        let pointer = call.handle(self).cast();
        call.push(Kind::Required, Argument { pointer, ..NOTHING });
    }
}

impl Pass for Option<&Tensor> {
    fn pass(self, call: &mut Call) {
        let pointer = self.map_or(null_mut(), |tensor| call.handle(tensor)).cast();
        call.push(Kind::Optional, Argument { pointer, ..NOTHING });
    }
}

impl Pass for &[Tensor] {
    fn pass(self, call: &mut Call) {
        let handles: Vec<_> = self.iter().map(|tensor| call.handle(tensor)).collect();
        call.list(&handles);
    }
}

impl Pass for &[Option<Tensor>] {
    fn pass(self, call: &mut Call) {
        let handle = |t: &Option<Tensor>| t.as_ref().map_or(null_mut(), |t| call.handle(t));
        let handles: Vec<_> = self.iter().map(handle).collect();
        call.list(&handles);
    }
}

impl Pass for &Vec<Tensor> {
    fn pass(self, call: &mut Call) {
        call.add(&self[..]);
    }
}

impl Pass for &Vec<Option<Tensor>> {
    fn pass(self, call: &mut Call) {
        call.add(&self[..]);
    }
}

impl Pass for &[i64] {
    fn pass(self, call: &mut Call) {
        call.list(self);
    }
}

impl Pass for &DimVector {
    fn pass(self, call: &mut Call) {
        call.list(self);
    }
}

impl Pass for Option<&[i64]> {
    fn pass(self, call: &mut Call) {
        call.optional_list(self);
    }
}

impl Pass for Option<&[f64]> {
    fn pass(self, call: &mut Call) {
        call.optional_list(self);
    }
}

impl Call {
    fn optional_list<T: Clone + 'static>(&mut self, items: Option<&[T]>) {
        match items {
            // The pointer to an empty list differs from none.
            Some([]) => {
                let pointer = std::ptr::dangling_mut::<T>().cast();
                self.push(Kind::Optional, Argument { pointer, ..NOTHING });
                self.push(Kind::Length, NOTHING);
            }
            Some(items) => self.list(items),
            None => {
                self.push(Kind::Optional, NOTHING);
                self.push(Kind::Length, NOTHING);
            }
        }
    }
}

impl Pass for &Vec<Scalar> {
    fn pass(self, call: &mut Call) {
        call.owned_list(self.iter().copied().map(scalar).collect());
    }
}

impl Pass for i64 {
    fn pass(self, call: &mut Call) {
        call.integer(self);
    }
}

impl Pass for f64 {
    fn pass(self, call: &mut Call) {
        call.push(Kind::Value, Argument { number: self, ..NOTHING });
    }
}

impl Pass for bool {
    fn pass(self, call: &mut Call) {
        // Every number but 0 is true.
        call.integer(if self { 256 } else { 0 });
    }
}

impl Pass for Scalar {
    fn pass(self, call: &mut Call) {
        call.push(Kind::Value, Argument { scalar: scalar(self), ..NOTHING });
    }
}

impl Pass for ScalarType {
    fn pass(self, call: &mut Call) {
        call.integer(self as i64);
    }
}

impl Pass for MemoryFormat {
    fn pass(self, call: &mut Call) {
        call.integer(self as i64);
    }
}

impl Pass for Option<i64> {
    fn pass(self, call: &mut Call) {
        call.optional(self);
    }
}

impl Pass for Option<f64> {
    fn pass(self, call: &mut Call) {
        call.optional(self);
    }
}

impl Pass for Option<bool> {
    fn pass(self, call: &mut Call) {
        call.optional(self.map(t2r_bool::from));
    }
}

impl Pass for Option<Scalar> {
    fn pass(self, call: &mut Call) {
        call.optional(self.map(scalar));
    }
}

impl Pass for Option<ScalarType> {
    fn pass(self, call: &mut Call) {
        call.optional(self.map(|dtype| dtype as i32));
    }
}

impl Pass for Option<Layout> {
    fn pass(self, call: &mut Call) {
        call.optional(self.map(|layout| layout as i32));
    }
}

impl Pass for Option<MemoryFormat> {
    fn pass(self, call: &mut Call) {
        call.optional(self.map(|format| format as i32));
    }
}

impl Pass for Device {
    fn pass(self, call: &mut Call) {
        call.optional(Some(device(self)));
    }
}

impl Pass for Option<Device> {
    fn pass(self, call: &mut Call) {
        call.optional(self.map(device));
    }
}

impl Pass for Option<&Generator> {
    fn pass(self, call: &mut Call) {
        let handle =
            self.map(|generator| torch2rust_c::random::t2r_generator::new(generator.clone()));
        call.optional(handle);
    }
}

impl Pass for &str {
    fn pass(self, call: &mut Call) {
        let text = CString::new(self).unwrap();
        // The text stays where it is when its owner moves.
        let pointer = text.as_ptr().cast_mut().cast();
        call.kept.push(Box::new(text));
        call.push(Kind::Required, Argument { pointer, ..NOTHING });
    }
}

impl Pass for Option<&str> {
    fn pass(self, call: &mut Call) {
        match self {
            Some(text) => {
                call.add(text);
                *call.kinds.last_mut().unwrap() = Kind::Optional;
            }
            None => call.push(Kind::Optional, NOTHING),
        }
    }
}

impl<const N: usize> Pass for [bool; N] {
    fn pass(self, call: &mut Call) {
        let pointer = call.keep(self.map(t2r_bool::from));
        call.push(Kind::Required, Argument { pointer, ..NOTHING });
    }
}

impl Pass for &String {
    fn pass(self, call: &mut Call) {
        call.add(self.as_str());
    }
}

impl Pass for &Vec<String> {
    fn pass(self, call: &mut Call) {
        let texts: Vec<CString> = self.iter().map(|t| CString::new(t.as_str()).unwrap()).collect();
        let pointers: Vec<_> = texts.iter().map(|text| text.as_ptr()).collect();
        call.kept.push(Box::new(texts));
        call.list(&pointers);
    }
}

impl Pass for Option<&[String]> {
    fn pass(self, call: &mut Call) {
        call.add(&self.unwrap_or_default().to_vec());
    }
}

/// Any value, for a call whose result does not depend on it.
fn example<T: Example>() -> T {
    T::example()
}

trait Example {
    fn example() -> Self;
}

macro_rules! examples {
    ($($ty:ty => $value:expr;)*) => { $(
        impl Example for $ty {
            fn example() -> $ty {
                $value
            }
        }
    )* };
}

examples! {
    Tensor => Tensor::from_slice(&[1f32, 2.0], [2]);
    Vec<Tensor> => vec![example()];
    DimVector => DimVector::from_slice(&[2]);
    i64 => 1;
    f64 => 0.5;
    bool => true;
    Scalar => Scalar::Long(1);
    ScalarType => ScalarType::Float;
    String => "N".to_owned();
    Vec<String> => vec!["N".to_owned()];
}

impl<T> Example for Option<T> {
    fn example() -> Option<T> {
        None
    }
}
