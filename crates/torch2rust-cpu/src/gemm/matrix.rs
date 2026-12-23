// SPDX-License-Identifier: BSD-3-Clause

//! Views of matrices in plain memory, with any distance between rows and columns.

use std::marker::PhantomData;
use torch2rust_c10::{Result, torch_check};

/// A matrix that can be read. Element `(i, j)` is `i * row_stride + j * column_stride` elements
/// after the first one, so a transpose or a slice of a tensor needs no copy.
#[derive(Debug)]
pub struct MatRef<'a, T> {
    data: *const T,
    rows: usize,
    columns: usize,
    row_stride: isize,
    column_stride: isize,
    lifetime: PhantomData<&'a [T]>,
}

impl<T> Clone for MatRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for MatRef<'_, T> {}

// SAFETY: it is a set of shared references to `T`.
unsafe impl<T: Sync> Send for MatRef<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for MatRef<'_, T> {}

/// Checks that every element lies in a slice of `len` elements.
fn check_range(
    len: usize,
    (rows, columns): (usize, usize),
    (row_stride, column_stride): (usize, usize),
) -> Result<()> {
    if rows == 0 || columns == 0 {
        return Ok(());
    }
    let last_row = (rows - 1).checked_mul(row_stride);
    let last_column = (columns - 1).checked_mul(column_stride);
    let last = last_row.zip(last_column).and_then(|(row, column)| row.checked_add(column));
    torch_check!(
        last.is_some_and(|last| last < len),
        "a {rows}x{columns} matrix with strides ({row_stride}, {column_stride}) does not fit into \
         {len} elements"
    );
    Ok(())
}

impl<'a, T> MatRef<'a, T> {
    /// A matrix whose first element is the first of `data`. All elements must lie in `data`.
    pub fn new(
        data: &'a [T],
        rows: usize,
        columns: usize,
        row_stride: usize,
        column_stride: usize,
    ) -> Result<MatRef<'a, T>> {
        check_range(data.len(), (rows, columns), (row_stride, column_stride))?;
        // SAFETY: just checked, and `data` stays borrowed. A slice has at most `isize::MAX` bytes,
        // so a stride that is used fits.
        Ok(unsafe {
            Self::from_raw(
                data.as_ptr(),
                rows,
                columns,
                row_stride as isize,
                column_stride as isize,
            )
        })
    }

    /// A matrix at any address, also with negative strides.
    ///
    /// # Safety
    /// Every element can be read and is not written during `'a`.
    pub const unsafe fn from_raw(
        data: *const T,
        rows: usize,
        columns: usize,
        row_stride: isize,
        column_stride: isize,
    ) -> MatRef<'a, T> {
        MatRef { data, rows, columns, row_stride, column_stride, lifetime: PhantomData }
    }

    /// The transposed matrix.
    pub const fn t(self) -> MatRef<'a, T> {
        MatRef {
            rows: self.columns,
            columns: self.rows,
            row_stride: self.column_stride,
            column_stride: self.row_stride,
            ..self
        }
    }

    pub const fn as_ptr(self) -> *const T {
        self.data
    }

    pub const fn rows(self) -> usize {
        self.rows
    }

    pub const fn columns(self) -> usize {
        self.columns
    }

    pub const fn row_stride(self) -> isize {
        self.row_stride
    }

    pub const fn column_stride(self) -> isize {
        self.column_stride
    }
}

/// A matrix that can be written. Its elements do not overlap.
#[derive(Debug)]
pub struct MatMut<'a, T> {
    view: MatRef<'a, T>,
    unique: PhantomData<&'a mut [T]>,
}

// SAFETY: it is a set of unique references to `T`.
unsafe impl<T: Send> Send for MatMut<'_, T> {}
// SAFETY: a shared `MatMut` gives no access to the elements.
unsafe impl<T: Sync> Sync for MatMut<'_, T> {}

impl<'a, T> MatMut<'a, T> {
    /// A matrix whose first element is the first of `data`. All elements must lie in `data`, and
    /// the strides must keep them apart: the larger one has to step over the whole extent of the
    /// other dimension.
    pub fn new(
        data: &'a mut [T],
        rows: usize,
        columns: usize,
        row_stride: usize,
        column_stride: usize,
    ) -> Result<MatMut<'a, T>> {
        check_range(data.len(), (rows, columns), (row_stride, column_stride))?;
        let mut dims = [(row_stride, rows), (column_stride, columns)];
        dims.sort_unstable();
        // The first stride has to skip one element and the second one the first dimension.
        let mut extent = 1;
        for (stride, size) in dims {
            torch_check!(
                size <= 1 || stride >= extent || rows == 0 || columns == 0,
                "the elements of a {rows}x{columns} matrix with strides ({row_stride}, \
                 {column_stride}) overlap, so it cannot be written"
            );
            if size > 1 {
                extent = stride * (size - 1) + 1;
            }
        }
        // SAFETY: just checked, and `data` stays borrowed.
        Ok(unsafe {
            Self::from_raw(
                data.as_mut_ptr(),
                rows,
                columns,
                row_stride as isize,
                column_stride as isize,
            )
        })
    }

    /// A matrix at any address, also with negative strides.
    ///
    /// # Safety
    /// Every element can be read and written, nothing else uses them during `'a`, and no two
    /// elements overlap.
    pub const unsafe fn from_raw(
        data: *mut T,
        rows: usize,
        columns: usize,
        row_stride: isize,
        column_stride: isize,
    ) -> MatMut<'a, T> {
        // SAFETY: the caller promises more than this needs.
        let view = unsafe { MatRef::from_raw(data, rows, columns, row_stride, column_stride) };
        MatMut { view, unique: PhantomData }
    }

    /// The transposed matrix.
    pub const fn t(self) -> MatMut<'a, T> {
        MatMut { view: self.view.t(), unique: PhantomData }
    }

    /// The same matrix for a shorter time.
    pub const fn reborrow(&mut self) -> MatMut<'_, T> {
        MatMut { view: self.view, unique: PhantomData }
    }

    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self.view.data.cast_mut()
    }

    pub const fn rows(&self) -> usize {
        self.view.rows
    }

    pub const fn columns(&self) -> usize {
        self.view.columns
    }

    pub const fn row_stride(&self) -> isize {
        self.view.row_stride
    }

    pub const fn column_stride(&self) -> isize {
        self.view.column_stride
    }
}
