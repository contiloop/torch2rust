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

    /// The first element of a column.
    pub(super) fn column(self, index: usize) -> *const T {
        assert!(index < self.columns);
        self.data.wrapping_offset(index as isize * self.column_stride)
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

    /// The first element of a column.
    pub(super) fn column(&mut self, index: usize) -> *mut T {
        self.view.column(index).cast_mut()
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

/// Matrices of one size and layout, a fixed distance apart, that can be read.
#[derive(Debug)]
pub struct BatchRef<'a, T> {
    first: MatRef<'a, T>,
    count: usize,
    stride: isize,
}

impl<T> Clone for BatchRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BatchRef<'_, T> {}

/// Checks that every element of every matrix lies in a slice of `len` elements.
fn check_batch_range(
    len: usize,
    (count, stride): (usize, usize),
    size: (usize, usize),
    strides: (usize, usize),
) -> Result<()> {
    if count == 0 || size.0 == 0 || size.1 == 0 {
        return Ok(());
    }
    let last = (count - 1).checked_mul(stride).filter(|last| *last < len);
    torch_check!(
        last.is_some(),
        "{count} matrices that are {stride} elements apart do not fit into {len} elements"
    );
    check_range(len - last.unwrap_or(0), size, strides)
}

impl<'a, T> BatchRef<'a, T> {
    /// `count` matrices that are `stride` elements apart. The other arguments describe the first
    /// one, as in [`MatRef::new`]. A stride of 0 repeats one matrix.
    pub fn new(
        data: &'a [T],
        (count, stride): (usize, usize),
        rows: usize,
        columns: usize,
        row_stride: usize,
        column_stride: usize,
    ) -> Result<BatchRef<'a, T>> {
        let strides = (row_stride, column_stride);
        check_batch_range(data.len(), (count, stride), (rows, columns), strides)?;
        // SAFETY: just checked, and `data` stays borrowed.
        unsafe {
            let first = MatRef::from_raw(
                data.as_ptr(),
                rows,
                columns,
                row_stride as isize,
                column_stride as isize,
            );
            Ok(Self::from_raw(first, count, stride as isize))
        }
    }

    /// # Safety
    /// The matrices at all `count` places can be read and are not written during `'a`. If there is
    /// none, the first one need not exist either.
    pub const unsafe fn from_raw(
        first: MatRef<'a, T>,
        count: usize,
        stride: isize,
    ) -> BatchRef<'a, T> {
        BatchRef { first, count, stride }
    }

    /// The first matrix, which exists only if the batch is not empty.
    pub(super) const fn first(self) -> MatRef<'a, T> {
        self.first
    }

    pub(super) fn get(self, index: usize) -> MatRef<'a, T> {
        assert!(index < self.count);
        MatRef { data: self.first.data.wrapping_offset(index as isize * self.stride), ..self.first }
    }

    pub const fn count(self) -> usize {
        self.count
    }

    pub const fn stride(self) -> isize {
        self.stride
    }
}

/// Matrices of one size and layout, a fixed distance apart, that can be written.
#[derive(Debug)]
pub struct BatchMut<'a, T> {
    view: BatchRef<'a, T>,
    unique: PhantomData<&'a mut [T]>,
}

impl<'a, T> BatchMut<'a, T> {
    /// `count` matrices that are `stride` elements apart. The other arguments describe the first
    /// one, as in [`MatMut::new`]. Each matrix has to end before the next one begins.
    pub fn new(
        data: &'a mut [T],
        (count, stride): (usize, usize),
        rows: usize,
        columns: usize,
        row_stride: usize,
        column_stride: usize,
    ) -> Result<BatchMut<'a, T>> {
        let strides = (row_stride, column_stride);
        check_batch_range(data.len(), (count, stride), (rows, columns), strides)?;
        if count > 1 {
            torch_check!(
                check_range(stride, (rows, columns), strides).is_ok(),
                "matrices of {rows}x{columns} with strides {strides:?} that are {stride} elements \
                 apart overlap, so they cannot be written"
            );
        }
        // Checks the strides.
        MatMut::new(data, if count == 0 { 0 } else { rows }, columns, row_stride, column_stride)?;
        // SAFETY: just checked, and `data` stays borrowed.
        unsafe {
            let first = MatMut::from_raw(
                data.as_mut_ptr(),
                rows,
                columns,
                row_stride as isize,
                column_stride as isize,
            );
            Ok(Self::from_raw(first, count, stride as isize))
        }
    }

    /// # Safety
    /// The matrices at all `count` places can be read and written, nothing else uses them during
    /// `'a`, and none of them overlap. If there is none, the first one need not exist either.
    pub const unsafe fn from_raw(
        first: MatMut<'a, T>,
        count: usize,
        stride: isize,
    ) -> BatchMut<'a, T> {
        // SAFETY: the caller promises more than this needs.
        let view = unsafe { BatchRef::from_raw(first.view, count, stride) };
        BatchMut { view, unique: PhantomData }
    }

    /// # Safety
    /// No other view of the same matrix is used at the same time.
    pub(super) unsafe fn get(&self, index: usize) -> MatMut<'a, T> {
        MatMut { view: self.view.get(index), unique: PhantomData }
    }

    /// The size and strides of the matrices, to look at but not to read the elements.
    pub(super) const fn first(&self) -> MatRef<'_, T> {
        self.view.first
    }

    pub const fn count(&self) -> usize {
        self.view.count
    }

    pub const fn stride(&self) -> isize {
        self.view.stride
    }
}

// SAFETY: it is a set of unique references to `T`.
unsafe impl<T: Send> Send for BatchMut<'_, T> {}
// SAFETY: a shared `BatchMut` gives access to the elements only through the unsafe `get`, whose
// callers must not use one matrix twice.
unsafe impl<T: Send + Sync> Sync for BatchMut<'_, T> {}
