// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/RangeFactories.mm (missing: range)
//   partial aten/src/ATen/native/cuda/RangeFactories.cu (missing: logspace, range)

//! Tensors whose elements follow from their places.

use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, number};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::TensorIterator;
use torch2rust_c10::type_cast::Cast as _;
use torch2rust_c10::{Result, Scalar};

/// Element `i` is `start + i * step`, computed in the type. In the second half of `linspace` it is
/// counted from the end instead, so that both ends are exact.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Range {
    elem: Elem,
    /// The type of the numbers and of the computation: `f32` or `i64`.
    number: Elem,
    is_symmetric: bool,
}

#[cube(launch_unchecked)]
fn range<E: Numeric, S: Numeric>(
    out: &mut [E],
    start: InputScalar,
    end: InputScalar,
    step: InputScalar,
    count: u32,
    #[comptime] is_symmetric: bool,
    #[define(E)] _elem: ElemType,
    #[define(S)] _number: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let value = if is_symmetric && i >= count / 2 {
            end.get::<S>() - step.get::<S>() * S::cast_from(count - 1 - i)
        } else {
            start.get::<S>() + step.get::<S>() * S::cast_from(i)
        };
        out[i as usize] = E::cast_from(value);
    }
}

impl Kernel for Range {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let argument = number(self.number.ty());
        Box::new(range::Range::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            argument.clone(),
            argument.clone(),
            argument,
            (),
            self.is_symmetric,
            self.elem.ty(),
            self.number.ty(),
        ))
    }
}

fn push(iter: &TensorIterator, numbers: [Scalar; 3], is_symmetric: bool) -> Result<()> {
    let elem = Elem::computed(iter.dtype(0), "arange")?;
    let number = if is_symmetric && !elem.is_float() { Elem::F32 } else { elem.scalar() };
    let kernel = Range { elem, number, is_symmetric };
    let locked = iter.lock()?;
    let memory = locked.guard().data_ptr(iter.meta(0).storage()?)?;
    let count = iter.numel() as u32;
    let mut command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(memory, locked.data_ptr(0).get().addr(), count)
        .u32(count);
    for value in numbers {
        command = match number {
            Elem::F64 => command.f64(f64::from_scalar(value)),
            Elem::F32 => command.f32(f32::from_scalar(value)),
            _ => command.i64(i64::from_scalar(value)),
        };
    }
    queue(iter.common_device())?.push(command)
}

pub(crate) fn arange_kernel(iter: &TensorIterator, start: Scalar, step: Scalar) -> Result<()> {
    push(iter, [start, start, step], false)
}

pub(crate) fn linspace_kernel(
    iter: &TensorIterator,
    start: Scalar,
    end: Scalar,
    steps: i64,
) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        use torch2rust_aten::ops;
        use torch2rust_c10::{Complex, ScalarType, torch_check_not_implemented};
        let dtype = iter.dtype(0);
        let device = iter.device(0);
        torch_check_not_implemented!(
            !(device.is_cuda() && dtype == ScalarType::ComplexHalf),
            "linspace on {device} does not support {dtype}"
        );
        if device.is_mps() {
            start.to::<f64>()?;
            end.to::<f64>()?;
        }
        let a = start.to::<Complex<f64>>()?;
        let b = end.to::<Complex<f64>>()?;
        let line = |x: f64, y: f64| {
            ops::linspace::call(
                x.into(),
                y.into(),
                steps,
                Some(dtype.to_real_value_type()),
                None,
                Some(device),
                None,
            )
        };
        let out = ops::view::call(iter.tensor(0), &[steps])?;
        ops::copy_::call(&ops::real::call(&out)?, &line(a.re, b.re)?, false)?;
        ops::copy_::call(&ops::imag::call(&out)?, &line(a.im, b.im)?, false)?;
        return Ok(());
    }
    let [from, to] = [start, end].map(f64::from_scalar);
    let step = (to - from) / (steps - 1) as f64;
    push(iter, [start, end, Scalar::Double(step)], true)
}
