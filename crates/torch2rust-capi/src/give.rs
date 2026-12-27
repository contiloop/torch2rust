// SPDX-License-Identifier: BSD-3-Clause

//! Turns values of Rust into results for C.

use crate::tensor::t2r_tensor;
use crate::types::{t2r_device, t2r_scalar};
use std::ffi::{CString, c_char};
use std::ptr::null_mut;
use torch2rust::{Device, Result, Scalar, ScalarType, Tensor};
use torch2rust_c10::torch_check_type;

/// Where the results of a function go: a pointer, or several of them.
pub trait Outputs<V>: Copy {
    /// Writes NULL or 0 wherever a pointer is not NULL itself.
    ///
    /// # Safety
    ///
    /// Each pointer is NULL or points to memory for its type.
    unsafe fn clear(self);

    /// Fails if one of the pointers is NULL.
    fn check(self) -> Result<()>;

    /// # Safety
    ///
    /// Each pointer points to memory for its type.
    unsafe fn write(self, value: V) -> Result<()>;
}

/// A result in the form that C knows.
pub trait Output: Copy {
    /// What stands there if a function fails.
    const EMPTY: Self;
}

/// A value that becomes a result.
pub trait Give<T> {
    fn give(self) -> Result<T>;
}

impl<T: Output, V: Give<T>> Outputs<V> for *mut T {
    unsafe fn clear(self) {
        if !self.is_null() {
            // SAFETY: the promise of the caller.
            unsafe { self.write(T::EMPTY) };
        }
    }

    fn check(self) -> Result<()> {
        torch_check_type!(!self.is_null(), "the pointer for a result must not be NULL");
        Ok(())
    }

    unsafe fn write(self, value: V) -> Result<()> {
        let value = value.give()?;
        // SAFETY: the promise of the caller.
        unsafe { self.write(value) };
        Ok(())
    }
}

/// For functions without a result.
impl Outputs<()> for () {
    unsafe fn clear(self) {}

    fn check(self) -> Result<()> {
        Ok(())
    }

    unsafe fn write(self, _: ()) -> Result<()> {
        Ok(())
    }
}

macro_rules! tuples {
    ($(($($name:ident: $value:ident),*);)*) => { $(
        impl<$($name: Outputs<$value>, $value),*> Outputs<($($value,)*)> for ($($name,)*) {
            unsafe fn clear(self) {
                #[allow(non_snake_case)]
                let ($($name,)*) = self;
                // SAFETY: the promise of the caller.
                unsafe { $($name.clear();)* }
            }

            fn check(self) -> Result<()> {
                #[allow(non_snake_case)]
                let ($($name,)*) = self;
                $($name.check()?;)*
                Ok(())
            }

            unsafe fn write(self, values: ($($value,)*)) -> Result<()> {
                #[allow(non_snake_case)]
                let (($($name,)*), ($($value,)*)) = (self, values);
                // SAFETY: the promise of the caller.
                unsafe { $($name.write($value)?;)* }
                Ok(())
            }
        }
    )* };
}

tuples! {
    (A: V, B: W);
    (A: V, B: W, C: X);
    (A: V, B: W, C: X, D: Y);
    (A: V, B: W, C: X, D: Y, E: Z);
    (A: V, B: W, C: X, D: Y, E: Z, F: Q);
    (A: V, B: W, C: X, D: Y, E: Z, F: Q, G: R);
    (A: V, B: W, C: X, D: Y, E: Z, F: Q, G: R, H: S);
    (A: V, B: W, C: X, D: Y, E: Z, F: Q, G: R, H: S, I: T);
}

macro_rules! numbers {
    ($($number:ty)*) => { $(
        impl Output for $number {
            const EMPTY: $number = 0 as $number;
        }

        impl Give<$number> for $number {
            fn give(self) -> Result<$number> {
                Ok(self)
            }
        }
    )* };
}

numbers! { i32 i64 u64 f64 usize }

/// As `t2r_bool`.
impl Give<i32> for bool {
    fn give(self) -> Result<i32> {
        Ok(self.into())
    }
}

/// As `t2r_dtype`.
impl Give<i32> for ScalarType {
    fn give(self) -> Result<i32> {
        Ok(self as i32)
    }
}

impl Output for t2r_device {
    const EMPTY: t2r_device = t2r_device { r#type: 0, index: 0 };
}

impl Give<t2r_device> for Device {
    fn give(self) -> Result<t2r_device> {
        Ok(t2r_device { r#type: self.device_type() as i32, index: self.index().into() })
    }
}

impl Output for t2r_scalar {
    const EMPTY: t2r_scalar =
        t2r_scalar { dtype: ScalarType::Long as i32, as_int: 0, as_float: 0.0 };
}

impl Give<t2r_scalar> for Scalar {
    fn give(self) -> Result<t2r_scalar> {
        let (as_int, as_float) = match self {
            Scalar::Bool(value) => (value.into(), f64::from(u8::from(value))),
            Scalar::Long(value) => (value, value as f64),
            Scalar::Double(value) => (value as i64, value),
            Scalar::UInt64(value) => (value as i64, value as f64),
            Scalar::ComplexDouble(z) => (z.im.to_bits() as i64, z.re),
        };
        Ok(t2r_scalar { dtype: self.scalar_type() as i32, as_int, as_float })
    }
}

impl<T> Output for *mut T {
    const EMPTY: *mut T = null_mut();
}

/// An object that C gets as a pointer to it.
pub trait Handle: Sized {}

impl<T: Handle> Give<*mut T> for T {
    fn give(self) -> Result<*mut T> {
        Ok(Box::into_raw(Box::new(self)))
    }
}

impl Give<*mut t2r_tensor> for Tensor {
    fn give(self) -> Result<*mut t2r_tensor> {
        t2r_tensor::new(self).give()
    }
}

impl Give<*mut t2r_tensor> for Option<Tensor> {
    fn give(self) -> Result<*mut t2r_tensor> {
        self.map_or(Ok(null_mut()), Give::give)
    }
}

/// Frees an object that [`Give`] made. NULL is none.
///
/// # Safety
///
/// The pointer is NULL or comes from [`Give`], and nobody uses it any more.
pub unsafe fn free<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: `Give` made the pointer from a box, and the caller gives it back.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// A list and its length.
type ListOutput<T> = (*mut *mut T, *mut usize);

/// The names of the values of a list, the values and the length of both lists.
type NamedOutput<T> = (*mut *mut *const c_char, *mut *mut T, *mut usize);

impl<V: Give<*mut T>, T> Outputs<Vec<V>> for ListOutput<*mut T> {
    unsafe fn clear(self) {
        // SAFETY: the promise of the caller.
        unsafe {
            Outputs::<*mut *mut T>::clear(self.0);
            Outputs::<usize>::clear(self.1);
        }
    }

    fn check(self) -> Result<()> {
        Outputs::<*mut *mut T>::check(self.0)?;
        Outputs::<usize>::check(self.1)
    }

    unsafe fn write(self, values: Vec<V>) -> Result<()> {
        let len = values.len();
        let values = values.into_iter().map(Give::give).collect::<Result<Vec<_>>>()?;
        // SAFETY: the promise of the caller.
        unsafe {
            self.0.write(list::new(&values));
            self.1.write(len);
        }
        Ok(())
    }
}

impl<V: Give<*mut T>, T> Outputs<Vec<(String, V)>> for NamedOutput<*mut T> {
    unsafe fn clear(self) {
        // SAFETY: the promise of the caller.
        unsafe {
            Outputs::<*mut *const c_char>::clear(self.0);
            Outputs::<Vec<V>>::clear((self.1, self.2));
        }
    }

    fn check(self) -> Result<()> {
        Outputs::<*mut *const c_char>::check(self.0)?;
        Outputs::<Vec<V>>::check((self.1, self.2))
    }

    unsafe fn write(self, values: Vec<(String, V)>) -> Result<()> {
        let (names, values): (Vec<String>, Vec<V>) = values.into_iter().unzip();
        // SAFETY: the promise of the caller.
        unsafe {
            Outputs::<Vec<V>>::write((self.1, self.2), values)?;
            self.0.write(strings(names));
        }
        Ok(())
    }
}

impl<T> Give<*mut *mut T> for *mut *mut T {
    fn give(self) -> Result<*mut *mut T> {
        Ok(self)
    }
}

impl Give<*mut *const c_char> for *mut *const c_char {
    fn give(self) -> Result<*mut *const c_char> {
        Ok(self)
    }
}

/// A list of texts, for `t2r_string_list_free`.
fn strings(texts: Vec<String>) -> *mut *const c_char {
    // No name of a parameter or in a file that Rust has read has a zero in it, except by malice.
    let text = |text: String| CString::new(text.replace('\0', "")).unwrap_or_default();
    let texts: Vec<*mut c_char> = texts.into_iter().map(|t| text(t).into_raw()).collect();
    list::new(&texts).cast()
}

pub mod list {
    //! Lists whose memory begins with their length, so that a pointer to the first item is enough to free
    //! them.

    use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
    use std::ptr::without_provenance_mut;

    fn layout<T>(len: usize) -> Layout {
        Layout::array::<*mut T>(len + 1).expect("the items were in a list before")
    }

    /// Copies the pointers.
    pub fn new<T>(items: &[*mut T]) -> *mut *mut T {
        let layout = layout::<T>(items.len());
        // SAFETY: the layout has at least the place for the length. It has room for the items after it.
        unsafe {
            let start = alloc(layout).cast::<*mut T>();
            if start.is_null() {
                handle_alloc_error(layout);
            }
            start.write(without_provenance_mut(items.len()));
            let first = start.add(1);
            first.copy_from_nonoverlapping(items.as_ptr(), items.len());
            first
        }
    }

    /// Gives every item that is not NULL to the function and frees the list. NULL is no list.
    ///
    /// # Safety
    ///
    /// `first` is NULL or comes from [`new`] with the same `T`, and nobody uses the list any more.
    pub unsafe fn free<T>(first: *mut *mut T, mut free_item: impl FnMut(*mut T)) {
        if first.is_null() {
            return;
        }
        // SAFETY: the length stands before the first item, and as many items follow. The layout is that of
        // `new`.
        unsafe {
            let start = first.sub(1);
            let len = start.read().addr();
            for i in 0..len {
                let item = first.add(i).read();
                if !item.is_null() {
                    free_item(item);
                }
            }
            dealloc(start.cast(), layout::<T>(len));
        }
    }
}
