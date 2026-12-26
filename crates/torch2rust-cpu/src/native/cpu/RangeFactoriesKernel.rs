// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/cpu/RangeFactoriesKernel.cpp

//! Numbers at equal distances.

use super::loops::{for_each, grain};
use super::vec::Real;
use torch2rust_aten::{TensorIterator, at_dispatch, at_dispatch_all_types};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Element, Result, Scalar, ScalarType, bf16, f16};

/// Writes `f(i)` to element `i` of a contiguous output.
fn fill_with<T: Element>(iter: &TensorIterator, f: impl Fn(i64) -> T + Sync) -> Result<()> {
    let locked = iter.lock()?;
    let start = locked.data_ptr(0);
    for_each(&locked, grain::SIMPLE, &|ptrs, _, size0, size1| {
        let first = (ptrs[0].addr() - start.get().addr()) / size_of::<T>();
        for i in 0..(size0 * size1) as usize {
            // SAFETY: the output is contiguous and locked, and this part belongs to one thread.
            unsafe { ptrs[0].cast::<T>().add(i).write(f((first + i) as i64)) };
        }
    });
    Ok(())
}

/// `start + i * step`, in `int64` or `f64`.
pub fn arange_kernel(iter: &mut TensorIterator, start: Scalar, step: Scalar) -> Result<()> {
    let dtype = iter.dtype(0);
    if dtype.is_integral_type(false) {
        let (start, step): (i64, i64) = (start.to()?, step.to()?);
        return at_dispatch!(dtype, "arange_cpu", [Byte: u8, Char: i8, Short: i16, Int: i32, Long: i64], T => {
            fill_with(iter, move |i| start.wrapping_add(step.wrapping_mul(i)) as T)
        });
    }
    let (start, step): (f64, f64) = (start.to()?, step.to()?);
    at_dispatch!(
        dtype, "arange_cpu", [Float: f32, Double: f64, Half: f16, BFloat16: bf16],
        T => fill_with(iter, move |i| T::from_scalar(Scalar::Double(start + step * i as f64)))
    )
}

/// `steps` numbers from `start` to `end`. The second half counts from the end, so that this is
/// reached exactly.
pub fn linspace_kernel(
    iter: &mut TensorIterator,
    start: Scalar,
    end: Scalar,
    steps: i64,
) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        use torch2rust_c10::{Complex, convert};
        let (a, b): (Complex<f64>, Complex<f64>) = (start.to()?, end.to()?);
        let step = (b - a) / Complex::new((steps - 1) as f64, 0.);
        return torch2rust_aten::at_dispatch_complex_types!(iter.dtype(0),"linspace_cpu",T =>
        fill_with(iter,|i| convert::<T,_>(if i<steps/2 {a+step*Complex::new(i as f64,0.)}
            else {b-step*Complex::new((steps-i-1) as f64,0.)})));
    }
    let dtype = iter.dtype(0);
    if matches!(dtype, ScalarType::Float | ScalarType::Double) {
        return at_dispatch!(dtype, "linspace_cpu", [Float: f32, Double: f64], T => {
            let (start, end): (T, T) = (start.to()?, end.to()?);
            let step = (end - start) / <T as Real>::from_f64((steps - 1) as f64);
            fill_with(iter, move |i| {
                if i < steps / 2 {
                    start + step * i as T
                } else {
                    end - step * (steps - i - 1) as T
                }
            })
        });
    }
    // The step is a fraction, and the results are cut off.
    at_dispatch_all_types!(dtype, "linspace_cpu", [Half: f16, BFloat16: bf16], T => {
        let [start, end] = [start.to::<T>()?, end.to::<T>()?].map(|x| f64::from_scalar(x.into()));
        let step = (end - start) / (steps - 1) as f64;
        fill_with(iter, move |i| {
            T::from_scalar(Scalar::Double(if i < steps / 2 {
                start + step * i as f64
            } else {
                end - step * (steps - i - 1) as f64
            }))
        })
    })
}
