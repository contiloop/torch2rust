// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/cpu/SortingKernel.cpp
//   replaced aten/src/ATen/native/TopKImpl.h
//   replaced aten/src/ATen/native/CompositeRandomAccessor.h
//   replaced aten/src/ATen/native/CompositeRandomAccessorCommon.h
//   replaced aten/src/ATen/native/StridedRandomAccessor.h

//! `sort` and `topk`.
//!
//! The original sorts the values and their places together with the functions of the C++ library. Here
//! each element becomes an unsigned integer that orders like it, NaN after all others, and the place
//! goes into the lower bits. Integers can be sorted digit by digit, and equal elements keep their
//! order because of the places. For a short top-1 selection Linux instead follows
//! the partition order of the standard library used by PyTorch.

use super::lines::{Lines, Run, nonempty};
use super::loops::{Stored, grain};
use super::vec::Real;
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_stored_types};
use torch2rust_c10::{Access, Result, SharedPtr, bf16, f16};

/// An unsigned integer that holds a key above a place.
trait Packed: Copy + Ord + Default + Send {
    /// The bytes of the key, which are the upper half.
    const KEY_BYTES: usize;
    fn new(key: u64, place: usize) -> Self;
    fn place(self) -> usize;
    /// A byte of the key, the lowest first.
    fn digit(self, index: usize) -> usize;
}

impl Packed for u64 {
    const KEY_BYTES: usize = 4;

    #[inline(always)]
    fn new(key: u64, place: usize) -> u64 {
        key << 32 | place as u64
    }
    #[inline(always)]
    fn place(self) -> usize {
        self as u32 as usize
    }
    #[inline(always)]
    fn digit(self, index: usize) -> usize {
        (self >> (32 + 8 * index)) as u8 as usize
    }
}

impl Packed for u128 {
    const KEY_BYTES: usize = 8;

    #[inline(always)]
    fn new(key: u64, place: usize) -> u128 {
        u128::from(key) << 64 | place as u128
    }
    #[inline(always)]
    fn place(self) -> usize {
        self as u64 as usize
    }
    #[inline(always)]
    fn digit(self, index: usize) -> usize {
        (self >> (64 + 8 * index)) as u8 as usize
    }
}

/// An element that can be sorted.
trait Key: Stored {
    /// Whether the key fits into 32 bits.
    const IS_SHORT: bool;
    /// Orders like the elements. The bits above the size of the type are 0.
    fn key(self) -> u64;
}

macro_rules! integer_keys {
    ($($T:ty, $U:ty, $flip:expr;)*) => { $(
        impl Key for $T {
            const IS_SHORT: bool = size_of::<$T>() <= 4;

            #[inline(always)]
            fn key(self) -> u64 {
                u64::from(self as $U ^ $flip)
            }
        }
    )* };
}

integer_keys! {
    bool, u8, 0;
    u8, u8, 0;
    i8, u8, 1 << 7;
    i16, u16, 1 << 15;
    u16, u16, 0;
    u32, u32, 0;
    u64, u64, 0;
    i32, u32, 1 << 31;
    i64, u64, 1 << 63;
}

macro_rules! real_keys {
    ($($T:ty, $U:ty, $S:ty, $is_short:literal;)*) => { $(
        impl Key for $T {
            const IS_SHORT: bool = $is_short;

            #[inline(always)]
            fn key(self) -> u64 {
                if self.is_nan() {
                    return u64::from(<$U>::MAX);
                }
                // Both zeros are equal. A negative number orders the other way round.
                let bits = (self + 0.0).to_bits();
                let is_negative = (bits as $S >> (<$S>::BITS - 1)) as $U;
                u64::from(bits ^ (is_negative | 1 << (<$U>::BITS - 1)))
            }
        }
    )* };
}

real_keys! {
    f32, u32, i32, true;
    f64, u64, i64, false;
}

macro_rules! half_keys {
    ($($T:ty)*) => { $(
        impl Key for $T {
            const IS_SHORT: bool = true;

            #[inline(always)]
            fn key(self) -> u64 {
                self.to_f32().key()
            }
        }
    )* };
}

half_keys!(f16 bf16);

/// From this length on, sorting by digits is faster than by comparisons.
const MIN_RADIX: usize = 1024;

/// Sorts numbers whose places ascend.
fn sort_packed<P: Packed>(numbers: &mut Vec<P>, other: &mut Vec<P>) {
    if numbers.len() < MIN_RADIX * P::KEY_BYTES / 4 {
        return numbers.sort_unstable();
    }
    let mut counts = vec![[0usize; 256]; P::KEY_BYTES];
    for number in &*numbers {
        for (digit, counts) in counts.iter_mut().enumerate() {
            counts[number.digit(digit)] += 1;
        }
    }
    other.clear();
    other.resize(numbers.len(), P::default());
    for (digit, counts) in counts.iter().enumerate() {
        if counts.contains(&numbers.len()) {
            continue; // All numbers have the same digit here.
        }
        let mut next = [0; 256];
        let mut sum = 0;
        for (next, count) in next.iter_mut().zip(counts) {
            *next = sum;
            sum += count;
        }
        for number in &*numbers {
            let place = &mut next[number.digit(digit)];
            other[*place] = *number;
            *place += 1;
        }
        std::mem::swap(numbers, other);
    }
}

// TopKImpl.h calls nth_element at rank zero when k=1 and the line has
// fewer than 64 elements. libstdc++ partitions around the median of
// positions 1, n/2 and n-1. Equal keys have no index tiebreaker here.
// Only the left partition survives when selecting the first element.
#[cfg(target_os = "linux")]
fn first_index(len: usize, key: impl Fn(usize) -> u64) -> usize {
    debug_assert!((1..64).contains(&len));
    let mut places = std::array::from_fn::<_, 64, _>(|i| i);
    let mut line = &mut places[..len];
    while line.len() > 3 {
        let (a, b, c) = (1, line.len() / 2, line.len() - 1);
        let (x, y, z) = (key(line[a]), key(line[b]), key(line[c]));
        let median = if x < y {
            if y < z {
                b
            } else if x < z {
                c
            } else {
                a
            }
        } else if x < z {
            a
        } else if y < z {
            c
        } else {
            b
        };
        line.swap(0, median);
        let pivot = key(line[0]);
        let (mut left, mut right) = (1, c);
        loop {
            while key(line[left]) < pivot {
                left += 1;
            }
            while pivot < key(line[right]) {
                right -= 1;
            }
            if left >= right {
                break;
            }
            line.swap(left, right);
            left += 1;
            right -= 1;
        }
        line = &mut line[..left];
    }
    *line.iter().min_by_key(|&&p| key(p)).expect("nonempty topk line")
}

/// A line of the input and what it is sorted with, kept from line to line.
struct Line<T, P> {
    values: Vec<T>,
    numbers: Vec<P>,
    other: Vec<P>,
    /// Turns the order of the keys around.
    flip: u64,
}

impl<T: Key, P: Packed> Line<T, P> {
    fn new(is_descending: bool) -> Line<T, P> {
        let flip = if is_descending { u64::MAX >> (64 - 8 * P::KEY_BYTES) } else { 0 };
        Line { values: Vec::new(), numbers: Vec::new(), other: Vec::new(), flip }
    }

    /// # Safety
    /// `len` elements, `stride` elements apart, can be read.
    unsafe fn read(&mut self, from: *const T::Memory, stride: isize, len: usize) {
        self.values.clear();
        // SAFETY: the caller vouches for the elements.
        let at = |i: usize| T::read(unsafe { *from.wrapping_offset(i as isize * stride) });
        self.values.extend((0..len).map(at));
    }

    fn sort(&mut self) {
        let number = |(i, value): (usize, &T)| P::new(value.key() ^ self.flip, i);
        self.numbers.clear();
        self.numbers.extend(self.values.iter().enumerate().map(number));
        sort_packed(&mut self.numbers, &mut self.other);
    }

    /// Leaves the first `k` numbers of the order, in this order if `sorted`.
    fn select(&mut self, k: usize, sorted: bool) {
        // Keeps the best numbers so far and drops the others whenever twice as many have come
        // together. Most elements are then worse than the last one that counts and end here.
        let capacity = (2 * k).max(k + 64);
        self.numbers.clear();
        let mut limit: Option<P> = None;
        for (i, value) in self.values.iter().enumerate() {
            let number = P::new(value.key() ^ self.flip, i);
            if limit.is_some_and(|limit| number > limit) {
                continue;
            }
            self.numbers.push(number);
            if self.numbers.len() == capacity {
                limit = Some(*self.numbers.select_nth_unstable(k - 1).1);
                self.numbers.truncate(k);
            }
        }
        if self.numbers.len() > k {
            self.numbers.select_nth_unstable(k - 1);
            self.numbers.truncate(k);
        }
        if sorted {
            self.numbers.sort_unstable();
        }
    }

    /// Writes the elements in the order of the numbers, and their places.
    ///
    /// # Safety
    /// The places can be written, and nobody else uses them.
    unsafe fn write(&self, values: *mut T, indices: *mut i64, strides: [isize; 2]) {
        for (i, number) in self.numbers.iter().enumerate() {
            let (i, place) = (i as isize, number.place());
            // SAFETY: the caller vouches for the places.
            unsafe {
                values.wrapping_offset(i * strides[0]).write(self.values[place]);
                indices.wrapping_offset(i * strides[1]).write(place as i64);
            }
        }
    }
}

/// The locked operands of `sort` and `topk`.
struct Operands {
    /// The values, the indices and the input.
    ptrs: [SharedPtr; 3],
    lines: Lines<3>,
    independent: bool,
    steps: [isize; 3],
    /// The length of the input along the dimension.
    len: usize,
}

impl Operands {
    fn run<T: Key>(&self, is_descending: bool, top: Option<(usize, bool)>) {
        if T::IS_SHORT && self.len <= u32::MAX as usize {
            self.run_packed::<T, u64>(is_descending, top);
        } else {
            self.run_packed::<T, u128>(is_descending, top);
        }
    }

    /// Sorts every line, or finds the first elements of its order.
    fn run_packed<T: Key, P: Packed>(&self, is_descending: bool, top: Option<(usize, bool)>) {
        let grain_size = if self.independent { grain::FUNCTION / self.len } else { usize::MAX };
        self.lines.parallel_for_each(grain_size, |run: Run<3>| {
            let mut buffer = Line::<T, P>::new(is_descending);
            let [values, indices, from] = [0, 1, 2].map(|arg| self.ptrs[arg].get());
            for line in 0..run.count as isize {
                let start = |arg: usize| run.offsets[arg] + line * run.strides[arg];
                let from = from.cast_const().cast::<T::Memory>().wrapping_offset(start(2));
                // SAFETY: the operands are locked, the lines lie inside them, and each line has its
                // own results.
                unsafe {
                    buffer.read(from, self.steps[2], self.len);
                    match top {
                        #[cfg(target_os = "linux")]
                        Some((1, _)) if self.len < 64 => {
                            let place =
                                first_index(self.len, |i| buffer.values[i].key() ^ buffer.flip);
                            buffer.numbers.clear();
                            buffer.numbers.push(P::new(0, place));
                        }
                        Some((k, sorted)) => buffer.select(k, sorted),
                        None => buffer.sort(),
                    }
                    buffer.write(
                        values.cast::<T>().wrapping_offset(start(0)),
                        indices.cast::<i64>().wrapping_offset(start(1)),
                        [self.steps[0], self.steps[1]],
                    );
                }
            }
        });
    }
}

fn kernel(
    self_: &Tensor,
    dim: i64,
    is_descending: bool,
    top: Option<(usize, bool)>,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let operands = [(values, Access::Write), (indices, Access::Write), (self_, Access::Read)];
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let dim = dim as usize;
    let (sizes, _) = nonempty(operands.meta(2));
    let strides = [0, 1, 2].map(|arg| nonempty(operands.meta(arg)).1);
    let loops = Operands {
        independent: super::loops::independent(&operands, 2),
        ptrs: [0, 1, 2].map(|arg| locked.ptr(arg)),
        lines: Lines::new(&sizes, dim, strides.each_ref().map(|strides| &**strides)),
        steps: strides.each_ref().map(|strides| strides[dim] as isize),
        len: sizes[dim] as usize,
    };
    at_dispatch_stored_types!(operands.meta(2).dtype(), "sort_cpu", T => {
        loops.run::<T>(is_descending, top);
        Ok(())
    })
}

pub fn sort_kernel(
    self_: &Tensor,
    dim: i64,
    is_descending: bool,
    _is_stable: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    kernel(self_, dim, is_descending, None, values, indices)
}

/// `k` is not 0. The largest elements come first, or the smallest ones.
pub fn topk_kernel(
    self_: &Tensor,
    k: i64,
    dim: i64,
    largest: bool,
    sorted: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    if self_.dtype().is_barebones_unsigned_type() {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "topk_cpu",
            self_.dtype(),
        ));
    }
    kernel(self_, dim, largest, Some((k as usize, sorted)), values, indices)
}

/// The places of the `k` largest numbers, the largest first.
pub fn largest_places<T: Real>(values: &[T], k: usize) -> Vec<i64> {
    let mut line = Line::<f64, u128>::new(true);
    line.values.extend(values.iter().map(|value| value.to_f64()));
    line.select(k, true);
    line.numbers.iter().map(|number| number.place() as i64).collect()
}
