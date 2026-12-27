// SPDX-License-Identifier: BSD-3-Clause

//! Views of matrices that can be divided into blocks.

use super::field::Field;
use crate::gemm::MatRef;
use std::marker::PhantomData;

/// A matrix that can be written, stored by columns that are `stride` elements apart. Blocks of it that do
/// not overlap can be used at the same time.
pub struct Mat<'a, T> {
    data: *mut T,
    rows: usize,
    columns: usize,
    stride: usize,
    lifetime: PhantomData<&'a mut [T]>,
}

// SAFETY: it is a set of unique references to `T`.
unsafe impl<T: Send> Send for Mat<'_, T> {}
// SAFETY: a shared `Mat` only reads.
unsafe impl<T: Sync> Sync for Mat<'_, T> {}

/// A matrix that can be read, with any distance between rows and columns. It can stand for the conjugate
/// of what is in memory.
pub struct View<'a, T> {
    data: *const T,
    rows: usize,
    columns: usize,
    row_stride: isize,
    column_stride: isize,
    is_conj: bool,
    lifetime: PhantomData<&'a [T]>,
}

impl<T> Clone for View<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for View<'_, T> {}

// SAFETY: it is a set of shared references to `T`.
unsafe impl<T: Sync> Send for View<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for View<'_, T> {}

impl<'a, T: Field> Mat<'a, T> {
    pub fn new(data: &'a mut [T], rows: usize, columns: usize, stride: usize) -> Mat<'a, T> {
        let is_empty = rows == 0 || columns == 0;
        assert!(is_empty || (stride >= rows && (columns - 1) * stride + rows <= data.len()));
        // SAFETY: just checked.
        unsafe { Mat::from_raw(data.as_mut_ptr(), rows, columns, stride) }
    }

    /// # Safety
    /// All elements can be read and written, nothing else uses them during `'a`, and `stride` is not less
    /// than `rows` if there are several columns.
    pub unsafe fn from_raw(data: *mut T, rows: usize, columns: usize, stride: usize) -> Mat<'a, T> {
        Mat { data, rows, columns, stride, lifetime: PhantomData }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data
    }

    /// The same matrix for a shorter time.
    pub fn rb(&mut self) -> Mat<'_, T> {
        Mat { lifetime: PhantomData, ..*self }
    }

    pub fn view(&self) -> View<'_, T> {
        View {
            data: self.data,
            rows: self.rows,
            columns: self.columns,
            row_stride: 1,
            column_stride: self.stride as isize,
            is_conj: false,
            lifetime: PhantomData,
        }
    }

    #[inline(always)]
    pub fn at(&self, row: usize, column: usize) -> T {
        assert!(row < self.rows && column < self.columns);
        // SAFETY: just checked.
        unsafe { *self.data.add(row + column * self.stride) }
    }

    #[inline(always)]
    pub fn set(&mut self, row: usize, column: usize, value: T) {
        assert!(row < self.rows && column < self.columns);
        // SAFETY: just checked.
        unsafe { *self.data.add(row + column * self.stride) = value };
    }

    #[inline(always)]
    pub fn column(&self, index: usize) -> &[T] {
        assert!(index < self.columns);
        // SAFETY: the rows of a column are neighbours.
        unsafe { std::slice::from_raw_parts(self.data.add(index * self.stride), self.rows) }
    }

    #[inline(always)]
    pub fn column_mut(&mut self, index: usize) -> &mut [T] {
        assert!(index < self.columns);
        // SAFETY: as above, and `self` is borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.data.add(index * self.stride), self.rows) }
    }

    /// Two different columns.
    #[inline(always)]
    pub fn two_columns(&mut self, a: usize, b: usize) -> (&mut [T], &mut [T]) {
        assert!(a != b && a < self.columns && b < self.columns);
        // SAFETY: different columns do not overlap.
        unsafe {
            (
                std::slice::from_raw_parts_mut(self.data.add(a * self.stride), self.rows),
                std::slice::from_raw_parts_mut(self.data.add(b * self.stride), self.rows),
            )
        }
    }

    /// The first `row` rows and the others.
    pub fn split_rows(self, row: usize) -> (Mat<'a, T>, Mat<'a, T>) {
        assert!(row <= self.rows);
        let first = Mat { rows: row, ..self };
        // An address behind the end is not used.
        let data = self.data.wrapping_add(row);
        (first, Mat { data, rows: self.rows - row, ..self })
    }

    pub fn split_columns(self, column: usize) -> (Mat<'a, T>, Mat<'a, T>) {
        assert!(column <= self.columns);
        let first = Mat { columns: column, ..self };
        let data = self.data.wrapping_add(column * self.stride);
        (first, Mat { data, columns: self.columns - column, ..self })
    }

    /// The blocks `[[a, b], [c, d]]`, of which `a` has this size.
    pub fn split(self, row: usize, column: usize) -> [Mat<'a, T>; 4] {
        let (left, right) = self.split_columns(column);
        let ((a, c), (b, d)) = (left.split_rows(row), right.split_rows(row));
        [a, b, c, d]
    }

    /// The block from these rows and columns on, with this size.
    pub fn block(self, (row, column): (usize, usize), rows: usize, columns: usize) -> Mat<'a, T> {
        let [_, _, _, rest] = self.split(row, column);
        rest.split(rows, columns).into_iter().next().expect("there are four")
    }

    pub fn fill(&mut self, value: T) {
        for column in 0..self.columns {
            self.column_mut(column).fill(value);
        }
    }

    pub fn copy_from(&mut self, from: View<'_, T>) {
        assert!(self.rows == from.rows && self.columns == from.columns);
        for j in 0..self.columns {
            if let Some(source) = from.column_slice(j) {
                self.column_mut(j).copy_from_slice(source);
                continue;
            }
            for (i, to) in self.column_mut(j).iter_mut().enumerate() {
                *to = from.at(i, j);
            }
        }
    }

    pub fn swap_rows(&mut self, a: usize, b: usize) {
        if a != b {
            for column in 0..self.columns {
                self.column_mut(column).swap(a, b);
            }
        }
    }

    pub fn swap_columns(&mut self, a: usize, b: usize) {
        if a != b {
            let (a, b) = self.two_columns(a, b);
            a.swap_with_slice(b);
        }
    }
}

impl<'a, T: Field> View<'a, T> {
    /// # Safety
    /// All elements can be read and are not written during `'a`.
    pub unsafe fn from_raw(
        data: *const T,
        rows: usize,
        columns: usize,
        row_stride: isize,
        column_stride: isize,
    ) -> View<'a, T> {
        View {
            data,
            rows,
            columns,
            row_stride,
            column_stride,
            is_conj: false,
            lifetime: PhantomData,
        }
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn columns(self) -> usize {
        self.columns
    }

    pub fn is_conj(self) -> bool {
        self.is_conj
    }

    #[inline(always)]
    pub fn at(self, row: usize, column: usize) -> T {
        assert!(row < self.rows && column < self.columns);
        let place = row as isize * self.row_stride + column as isize * self.column_stride;
        // SAFETY: just checked.
        let value = unsafe { *self.data.offset(place) };
        if self.is_conj { value.conj() } else { value }
    }

    /// The transposed matrix.
    pub fn t(self) -> View<'a, T> {
        View {
            rows: self.columns,
            columns: self.rows,
            row_stride: self.column_stride,
            column_stride: self.row_stride,
            ..self
        }
    }

    pub fn conj(self) -> View<'a, T> {
        View { is_conj: self.is_conj != T::IS_COMPLEX, ..self }
    }

    /// The conjugate transpose.
    pub fn h(self) -> View<'a, T> {
        self.t().conj()
    }

    pub fn block(self, (row, column): (usize, usize), rows: usize, columns: usize) -> View<'a, T> {
        assert!(row + rows <= self.rows && column + columns <= self.columns);
        let place = row as isize * self.row_stride + column as isize * self.column_stride;
        View { data: self.data.wrapping_offset(place), rows, columns, ..self }
    }

    /// A column whose elements are neighbours and need no conjugation.
    #[inline(always)]
    pub fn column_slice(self, index: usize) -> Option<&'a [T]> {
        assert!(index < self.columns);
        if self.is_conj || (self.row_stride != 1 && self.rows > 1) {
            return None;
        }
        // SAFETY: they are elements of the matrix.
        Some(unsafe {
            std::slice::from_raw_parts(
                self.data.offset(index as isize * self.column_stride),
                self.rows,
            )
        })
    }

    /// Address of the first element and distance of the columns, if the rows are neighbours.
    pub(super) fn by_columns(self) -> Option<(*const T, usize)> {
        let is_plain = !self.is_conj && (self.row_stride == 1 || self.rows <= 1);
        let stride = usize::try_from(self.column_stride).ok()?;
        is_plain.then_some((self.data, stride))
    }

    /// For a real matrix.
    pub(super) fn as_gemm(self) -> MatRef<'a, T> {
        // SAFETY: the same elements.
        unsafe {
            MatRef::from_raw(
                self.data,
                self.rows,
                self.columns,
                self.row_stride,
                self.column_stride,
            )
        }
    }

    /// The real and the imaginary parts in memory of a matrix of `Complex<R>`.
    pub(super) fn split_parts<R>(self) -> [MatRef<'a, R>; 2] {
        assert!(size_of::<T>() == 2 * size_of::<R>());
        [0, 1].map(|part| {
            // SAFETY: a complex number is two real ones, one after the other.
            unsafe {
                MatRef::from_raw(
                    self.data.cast::<R>().wrapping_add(part),
                    self.rows,
                    self.columns,
                    2 * self.row_stride,
                    2 * self.column_stride,
                )
            }
        })
    }
}

/// A matrix in memory of its own.
pub struct Owned<T> {
    data: Vec<T>,
    rows: usize,
    columns: usize,
}

impl<T: Field> Owned<T> {
    pub fn zeros(rows: usize, columns: usize) -> Owned<T> {
        Owned { data: vec![T::ZERO; rows * columns], rows, columns }
    }

    pub fn identity(n: usize) -> Owned<T> {
        let mut result = Owned::zeros(n, n);
        for i in 0..n {
            result.data[i * (n + 1)] = T::ONE;
        }
        result
    }

    pub fn copy_of(from: View<'_, T>) -> Owned<T> {
        let mut result = Owned::zeros(from.rows, from.columns);
        result.as_mut().copy_from(from);
        result
    }

    pub fn as_mut(&mut self) -> Mat<'_, T> {
        Mat::new(&mut self.data, self.rows, self.columns, self.rows)
    }

    pub fn view(&self) -> View<'_, T> {
        let stride = self.rows as isize;
        // SAFETY: the vector has all of them.
        unsafe { View::from_raw(self.data.as_ptr(), self.rows, self.columns, 1, stride) }
    }
}
