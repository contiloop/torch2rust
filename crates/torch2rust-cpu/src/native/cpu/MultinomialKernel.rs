// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported   aten/src/ATen/native/cpu/MultinomialKernel.cpp

//! Draws categories with given probabilities.

use super::sorting_kernel::largest_places;
use super::vec::Real;
use torch2rust_aten::distributions_helper::UniformRealDistribution;
use torch2rust_aten::{
    CPUGeneratorImpl, Generator, KernelOperands, Tensor, at_dispatch_opmath, with_cpu_generator,
};
use torch2rust_c10::{Access, Result, torch_check};

/// Rows of numbers with any strides.
#[derive(Clone, Copy)]
struct Table {
    rows: usize,
    columns: usize,
    strides: [isize; 2],
}

impl Table {
    fn offset(self, row: usize, column: usize) -> isize {
        row as isize * self.strides[0] + column as isize * self.strides[1]
    }
}

/// See [`torch2rust_aten::native::distributions::multinomial_out`].
pub fn multinomial_kernel(
    self_: &Tensor,
    num_samples: i64,
    replacement: bool,
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<()> {
    let operands = KernelOperands::new([(out, Access::Write), (self_, Access::Read)]);
    let locked = super::opmath::MathOperands::lock(&operands)?;
    let table = |arg: usize| {
        let (sizes, strides) = (operands.meta(arg).sizes(), operands.meta(arg).strides());
        match *sizes {
            [rows, columns] => Table {
                rows: rows as usize,
                columns: columns as usize,
                strides: [strides[0] as isize, strides[1] as isize],
            },
            _ => Table { rows: 1, columns: sizes[0] as usize, strides: [0, strides[0] as isize] },
        }
    };
    let (out_table, table) = (table(0), table(1));
    at_dispatch_opmath!(operands.meta(1).dtype(), "multinomial", T => {
        let from = locked.ptr(1).get().cast_const().cast::<T>();
        let mut weights = Vec::with_capacity(table.rows * table.columns);
        for row in 0..table.rows {
            for column in 0..table.columns {
                // SAFETY: the input is locked and has this element.
                weights.push(unsafe { *from.offset(table.offset(row, column)) });
            }
        }
        let count = num_samples as usize;
        let samples = with_cpu_generator(generator, |generator| {
            if replacement && count > 1 {
                with_replacement(&weights, table.columns, count, generator)
            } else {
                let is_by_column = operands.meta(1).is_non_overlapping_and_dense()
                    && table.strides[0] < table.strides[1]
                    && table.rows > 1;
                without_replacement(&weights, table.columns, count, is_by_column, operands.meta(1).dtype(), generator)
            }
        })??;
        for (i, sample) in samples.into_iter().enumerate() {
            let offset = out_table.offset(i / count, i % count);
            // SAFETY: the output is locked and has a row of `count` elements for each of the input.
            unsafe { locked.ptr(0).get().cast::<i64>().offset(offset).write(sample) };
        }
        Ok(())
    })
}

/// Finds the place of a uniform number in the running sum of the probabilities
/// (`multinomial_with_replacement_apply`).
fn with_replacement<T: Real>(
    weights: &[T],
    categories: usize,
    count: usize,
    generator: &mut CPUGeneratorImpl,
) -> Result<Vec<i64>> {
    let uniform = UniformRealDistribution::<f64>::new(0.0, 1.0)?;
    let mut samples = Vec::new();
    for row in weights.chunks(categories) {
        let mut sum = T::ZERO;
        let mut sums = Vec::with_capacity(categories);
        for weight in row {
            torch_check!(
                *weight >= T::ZERO,
                "invalid multinomial distribution (encountering probability entry < 0)"
            );
            torch_check!(
                *weight < T::INFINITY,
                "invalid multinomial distribution (encountering probability entry = infinity or NaN)"
            );
            sum = sum + *weight;
            sums.push(sum);
        }
        torch_check!(sum > T::ZERO, "invalid multinomial distribution (sum of probabilities <= 0)");
        sums.iter_mut().for_each(|x| *x = *x / sum);
        sums[categories - 1] = T::ONE;
        for _ in 0..count {
            let sample = uniform.sample(generator);
            samples.push(sums.partition_point(|x| x.to_f64() < sample) as i64);
        }
    }
    Ok(samples)
}

/// Divides each probability by a number from an exponential distribution and takes the largest
/// results. That gives the categories in the order in which they would be drawn one by one.
fn without_replacement<T: Real>(
    weights: &[T],
    categories: usize,
    count: usize,
    is_by_column: bool,
    dtype: torch2rust_c10::ScalarType,
    generator: &mut CPUGeneratorImpl,
) -> Result<Vec<i64>> {
    torch_check!(
        weights.iter().all(|weight| *weight >= T::ZERO && *weight < T::INFINITY),
        "probability tensor contains either `inf`, `nan` or element < 0"
    );
    torch_check!(
        weights.chunks(categories).all(|row| row.iter().any(|weight| *weight > T::ZERO)),
        "invalid multinomial distribution (sum of probabilities <= 0)"
    );
    let uniform = UniformRealDistribution::<f64>::new(0.0, 1.0)?;
    let rows = weights.len() / categories;
    let mut quotients = vec![T::ZERO; weights.len()];
    // The numbers are drawn in the order in which the elements lie in memory.
    for i in 0..weights.len() {
        let place = if is_by_column { i % rows * categories + i / rows } else { i };
        let number = T::from_f64(-(-uniform.sample(generator)).ln_1p());
        quotients[place] =
            super::opmath::round(weights[place] / super::opmath::round(number, dtype), dtype);
    }
    Ok(quotients.chunks(categories).flat_map(|row| largest_places(row, count)).collect())
}
