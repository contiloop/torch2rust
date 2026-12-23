// SPDX-License-Identifier: BSD-3-Clause

//! Kernels for the operators that the tests call, and their registration.

use super::registration::{
    CompositeExplicitAutogradKernels, CompositeImplicitAutogradKernels, CpuKernels, ShapeFunctions,
    register_backend_select,
};
use super::tensor::{StructuredOutputs, Tensor, TensorIterator};
use crate::aten::ops;
use std::sync::Once;
use torch2rust_c10::{
    Device, Layout, MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_error,
};

fn unary_shape(outputs: &mut StructuredOutputs, self_: &Tensor) -> Result<TensorIterator> {
    outputs.set_output(0, &self_.sizes())?;
    Ok(TensorIterator { numel: self_.numel() as usize })
}

fn binary_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
) -> Result<TensorIterator> {
    torch_check!(self_.sizes() == other.sizes(), "the fixture does not broadcast");
    unary_shape(outputs, self_)
}

fn binary(
    iterator: &TensorIterator,
    self_: &Tensor,
    other: &Tensor,
    out: &Tensor,
    f: impl Fn(f64, f64) -> f64,
) -> Result<()> {
    let (a, b) = (self_.to_vec(), other.to_vec());
    out.write(|out| {
        for i in 0..iterator.numel {
            out[i] = f(a[i], b[i]);
        }
    })
}

fn add_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
    _alpha: Scalar,
) -> Result<TensorIterator> {
    binary_shape(outputs, self_, other)
}

fn add_kernel(
    iterator: &mut TensorIterator,
    self_: &Tensor,
    other: &Tensor,
    alpha: Scalar,
    out: &Tensor,
) -> Result<()> {
    let alpha: f64 = alpha.to()?;
    binary(iterator, self_, other, out, |a, b| a + alpha * b)
}

fn mul_kernel(
    iterator: &mut TensorIterator,
    self_: &Tensor,
    other: &Tensor,
    out: &Tensor,
) -> Result<()> {
    binary(iterator, self_, other, out, |a, b| a * b)
}

fn exp_kernel(iterator: &mut TensorIterator, self_: &Tensor, out: &Tensor) -> Result<()> {
    binary(iterator, self_, self_, out, |a, _| a.exp())
}

fn clamp_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _min: Option<&Tensor>,
    _max: Option<&Tensor>,
) -> Result<TensorIterator> {
    unary_shape(outputs, self_)
}

fn clamp_kernel(
    iterator: &mut TensorIterator,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    binary(iterator, self_, min.unwrap_or(self_), out, f64::max)?;
    binary(iterator, &Clone::clone(out), max.unwrap_or(out), out, f64::min)
}

/// Finds the greatest element of a matrix along its last dimension.
fn max_dim_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    keepdim: bool,
) -> Result<ops::max_dim_max::Precomputed> {
    let mut sizes = self_.sizes();
    let last = sizes.len() - 1;
    let dim = torch2rust_c10::maybe_wrap_dim(dim, sizes.len() as i64, true)?;
    torch_check!(dim as usize == last, "the fixture reduces only the last dimension");
    sizes[last] = 1;
    if !keepdim {
        sizes.pop();
    }
    outputs.set_output(0, &sizes)?;
    outputs.set_output(1, &sizes)?;
    Ok(ops::max_dim_max::Precomputed { dim })
}

fn max_dim_kernel(
    self_: &Tensor,
    dim: i64,
    _keepdim: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let row = self_.try_size(dim)? as usize;
    let best: Vec<(usize, f64)> = self_.read(|data| {
        let best = |row: &[f64]| {
            row.iter().copied().enumerate().fold((0, f64::NEG_INFINITY), |best, item| {
                if item.1 > best.1 { item } else { best }
            })
        };
        data.chunks(row).map(best).collect()
    })?;
    values.write(|out| out.iter_mut().zip(&best).for_each(|(out, best)| *out = best.1))?;
    indices.write(|out| out.iter_mut().zip(&best).for_each(|(out, best)| *out = best.0 as f64))
}

fn empty(
    size: &[i64],
    dtype: Option<ScalarType>,
    _layout: Option<Layout>,
    _device: Option<Device>,
    _pin_memory: Option<bool>,
    _memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    if dtype.is_some_and(|dtype| dtype != ScalarType::Double) {
        return Err(torch_error!(NotImplemented, "the fixture has only float64"));
    }
    Tensor::new(size)
}

fn full(
    size: &[i64],
    fill_value: Scalar,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
) -> Result<Tensor> {
    let result = ops::empty::call(size, dtype, layout, device, pin_memory, None)?;
    ops::fill__scalar::call(&result, fill_value)
}

fn fill_(self_: &Tensor, value: Scalar) -> Result<Tensor> {
    let value: f64 = value.to()?;
    self_.write(|data| data.fill(value))?;
    Ok(Clone::clone(self_))
}

fn clone(self_: &Tensor, _memory_format: Option<MemoryFormat>) -> Result<Tensor> {
    let copy = Tensor::new(&self_.sizes())?;
    let data = self_.to_vec();
    copy.write(|out| out.copy_from_slice(&data))?;
    Ok(copy)
}

fn split(self_: &Tensor, split_size: i64, _dim: i64) -> Result<Vec<Tensor>> {
    // The parts do not share the memory, which is enough to see how a list is treated.
    let data = self_.to_vec();
    Ok(data.chunks(split_size as usize).map(Tensor::from_slice).collect())
}

/// Registers everything. Only the first call has an effect.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_backend_select();
        ShapeFunctions {
            add_out: add_shape,
            mul_out: binary_shape,
            exp_out: unary_shape,
            clamp_tensor_out: clamp_shape,
            max_dim_max: max_dim_shape,
            ..ShapeFunctions::incomplete()
        }
        .register();
        CompositeImplicitAutogradKernels {
            conj: |self_| Ok(Clone::clone(self_)),
            reshape: |self_, shape| ops::view::call(self_, shape),
            square: |self_| ops::mul::call(self_, self_),
            ..CompositeImplicitAutogradKernels::incomplete()
        }
        .register();
        CompositeExplicitAutogradKernels {
            clone,
            full,
            split,
            // Not random, which nobody has to know.
            bernoulli_p: |self_, p, _generator| {
                ops::full::call(&self_.sizes(), Scalar::Double(p), None, None, None, None)
            },
            mul_scalar: |self_, other| {
                ops::mul::call(
                    self_,
                    &ops::full::call(&self_.sizes(), other, None, None, None, None)?,
                )
            },
            ..CompositeExplicitAutogradKernels::incomplete()
        }
        .register();
        CpuKernels {
            add_out: add_kernel,
            mul_out: mul_kernel,
            exp_out: exp_kernel,
            clamp_tensor_out: clamp_kernel,
            max_dim_max: max_dim_kernel,
            empty,
            fill__scalar: fill_,
            view: Tensor::alias_with_sizes,
            ..CpuKernels::incomplete()
        }
        .register();
    });
}
