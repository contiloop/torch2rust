// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/AvgPoolKernel.cpp (missing: loops for channels last)
//   partial aten/src/ATen/native/cpu/AdaptiveAvgPoolKernel.cpp (missing: loops for channels last)

//! The mean of each window of an image. The poolings only differ in their windows, and those over two
//! dimensions have images of depth 1.

use super::loops::grain;
use super::opmath::{self, MathOperands};
use crate::engine::parallel_for;
use torch2rust_aten::dispatch_macros::dtype_not_implemented;
use torch2rust_aten::native::pool::{Averages, Window};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_floating_types};
use torch2rust_c10::{Access, Result, ScalarType, SharedPtr, TensorMeta, bf16, f16};

trait Average: Copy + Default {
    fn plus(self, other: Self) -> Self;
    /// Divides by the number of elements, or for `[a, b, c]` by one after the other.
    fn share(self, divisors: &[i64]) -> Self;
}

impl Average for i64 {
    fn plus(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn share(self, divisors: &[i64]) -> Self {
        divisors.iter().fold(self, |value, divisor| value.wrapping_div(*divisor))
    }
}

macro_rules! floating_average {
    ($t:ty, $divisor:expr) => {
        impl Average for $t {
            fn plus(self, other: Self) -> Self {
                self + other
            }
            fn share(self, divisors: &[i64]) -> Self {
                divisors.iter().fold(self, |value, divisor| value / $divisor(*divisor))
            }
        }
    };
}
floating_average!(f32, |divisor| divisor as f32);
floating_average!(f64, |divisor| divisor as f64);
// Every sum and quotient is rounded, as in the original for three dimensions.
floating_average!(f16, |divisor| f16::from_f32(divisor as f32));
floating_average!(bf16, |divisor| bf16::from_f32(divisor as f32));

/// The number of images, whatever dimensions they are in, and the last `N` dimensions of one.
fn images<const N: usize>(meta: &TensorMeta) -> (usize, [usize; N]) {
    let (outer, image) = meta.sizes().split_at(meta.sizes().len() - N);
    (outer.iter().product::<i64>() as usize, std::array::from_fn(|dim| image[dim] as usize))
}

/// The windows of all elements of an image of the output.
struct Windows {
    planes: Vec<Window>,
    rows: Vec<Window>,
    columns: Vec<Window>,
    divisor: Option<i64>,
    /// Whether the sums are divided by the counts of the three windows one after the other.
    divides_by_each: bool,
    count: usize,
    /// The elements of an image, of one of its rows and of one of its planes.
    area: usize,
    row: usize,
    plane: usize,
    out_area: usize,
}

impl Windows {
    fn new<const N: usize>(
        averages: &Averages<N>,
        input: &TensorMeta,
        output: &TensorMeta,
    ) -> Self {
        let (count, image) = images::<N>(input);
        let output = images::<N>(output).1;
        let mut windows = [const { Vec::new() }; 3];
        windows[..3 - N].fill(vec![Window { start: 0, end: 1, count: 1 }]);
        for dim in 0..N {
            windows[3 - N + dim] = averages.windows(dim, image[dim] as i64, output[dim] as i64);
        }
        let [planes, rows, columns] = windows;
        Windows {
            planes,
            rows,
            columns,
            divisor: averages.divisor(),
            divides_by_each: N == 3 && matches!(averages, Averages::Adaptive),
            count,
            area: image.iter().product(),
            row: image[N - 1],
            plane: image[N - 2] * image[N - 1],
            out_area: output.iter().product(),
        }
    }

    /// Elements that all windows together have.
    fn work(&self) -> usize {
        let sum = |windows: &[Window]| -> usize {
            windows.iter().map(|window| (window.end - window.start) as usize).sum()
        };
        (sum(&self.planes) * sum(&self.rows) * sum(&self.columns)).max(1)
    }

    /// Calls `f` with the place of each element of the output, its window and the divisors.
    #[inline(always)]
    fn for_each(&self, mut f: impl FnMut(usize, [&Window; 3], &[i64])) {
        let mut place = 0;
        for plane in &self.planes {
            for row in &self.rows {
                for column in &self.columns {
                    let window = [plane, row, column];
                    let counts = window.map(|window| window.count);
                    if self.divides_by_each {
                        f(place, window, &counts);
                    } else {
                        let count = self.divisor.unwrap_or(counts.iter().product());
                        f(place, window, &[count]);
                    }
                    place += 1;
                }
            }
        }
    }

    /// The first elements of the rows of a window. All have the length of the last dimension.
    #[inline(always)]
    fn starts<'a>(
        &'a self,
        [plane, row, column]: [&'a Window; 3],
    ) -> impl Iterator<Item = usize> + 'a {
        let start = column.start as usize;
        (plane.start as usize..plane.end as usize).flat_map(move |z| {
            (row.start as usize..row.end as usize)
                .map(move |y| z * self.plane + y * self.row + start)
        })
    }

    fn average<T: Average>(&self, [from, to]: [SharedPtr; 2]) {
        parallel_for(0..self.count, grain::SIMPLE.div_ceil(self.work()), |range| {
            for index in range {
                // SAFETY: the operands are locked and contiguous, and this image belongs to this thread.
                let (input, out) = unsafe {
                    let input = from.get().cast::<T>().add(index * self.area);
                    let out = to.get().cast::<T>().add(index * self.out_area);
                    (
                        std::slice::from_raw_parts(input, self.area),
                        std::slice::from_raw_parts_mut(out, self.out_area),
                    )
                };
                self.for_each(|place, window, divisors| {
                    let len = (window[2].end - window[2].start) as usize;
                    let mut sum = T::default();
                    for start in self.starts(window) {
                        for value in &input[start..start + len] {
                            sum = sum.plus(*value);
                        }
                    }
                    let is_empty = window.iter().any(|window| window.start == window.end);
                    out[place] = if is_empty { T::default() } else { sum.share(divisors) };
                });
            }
        });
    }

    /// Each element of the output shares its gradient among its window.
    fn gradient<T: Average>(&self, [from, to]: [SharedPtr; 2]) {
        parallel_for(0..self.count, grain::SIMPLE.div_ceil(self.work()), |range| {
            for index in range {
                // SAFETY: as in `average`.
                let (grad, out) = unsafe {
                    let grad = from.get().cast::<T>().add(index * self.out_area);
                    let out = to.get().cast::<T>().add(index * self.area);
                    (
                        std::slice::from_raw_parts(grad, self.out_area),
                        std::slice::from_raw_parts_mut(out, self.area),
                    )
                };
                out.fill(T::default());
                self.for_each(|place, window, divisors| {
                    let len = (window[2].end - window[2].start) as usize;
                    if window.iter().any(|window| window.start == window.end) {
                        return;
                    }
                    let share = grad[place].share(divisors);
                    for start in self.starts(window) {
                        for value in &mut out[start..start + len] {
                            *value = value.plus(share);
                        }
                    }
                });
            }
        });
    }
}

/// Runs both directions. `images` and `means` are operands of the pooling, and the second one of these
/// functions writes the images.
fn run<const N: usize>(
    averages: &Averages<N>,
    images: &Tensor,
    means: &Tensor,
    is_backward: bool,
) -> Result<()> {
    let (from, to) = if is_backward { (means, images) } else { (images, means) };
    let operands = KernelOperands::new([(from, Access::Read), (to, Access::Write)]);
    let dtype = from.dtype();
    let is_adaptive = matches!(averages, Averages::Adaptive);
    let name = match (is_adaptive, N) {
        (true, 2) => "adaptive_avg_pool2d",
        (true, _) => "adaptive_avg_pool3d",
        (_, 2) => "avg_pool2d",
        _ => "avg_pool3d",
    };
    let is_missing = if dtype.is_reduced_floating_type() {
        N == 3 && !is_adaptive
    } else {
        is_adaptive && dtype == ScalarType::Long
    };
    if is_missing {
        return Err(dtype_not_implemented(name, dtype));
    }
    let metas = [images, means].map(|own| operands.meta(usize::from(own.is_same(to))));
    let windows = Windows::new(averages, metas[0], metas[1]);
    macro_rules! compute {
        ($t:ty, $locked:expr) => {{
            let locked = &$locked;
            let ptrs = [0, 1].map(|arg| locked.ptr(arg));
            if is_backward {
                windows.gradient::<$t>(ptrs);
            } else {
                windows.average::<$t>(ptrs);
            }
            Ok(())
        }};
    }
    match dtype {
        ScalarType::Half if N == 3 => return compute!(f16, operands.lock()?),
        ScalarType::BFloat16 if N == 3 => return compute!(bf16, operands.lock()?),
        _ => {}
    }
    let locked = MathOperands::lock(&operands)?;
    at_dispatch_floating_types!(opmath::dtype(dtype), name, [Long: i64], T => compute!(T, locked))
}

pub fn avg_pool_kernel_impl<const N: usize>(
    averages: &Averages<N>,
    input: &Tensor,
    out: &Tensor,
) -> Result<()> {
    run(averages, input, out, false)
}

pub fn avg_pool_backward_kernel_impl<const N: usize>(
    averages: &Averages<N>,
    grad_output: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    run(averages, grad_input, grad_output, true)
}
