// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/TensorMeta.h
//   ported  aten/src/ATen/TensorMeta.cpp

//! The outputs of structured operators.
//!
//! A structured operator has a shape function that all of its variants and all backends share. It
//! says what the outputs look like, and [`StructuredOutputs`] does what the variant needs: creates
//! them, checks the tensor that is changed in place, or resizes the `out` arguments.

use crate::Tensor;
use crate::empty_tensor::{empty_strided_with_options, empty_with_options};
use crate::native::resize::{as_strided_, resize_output};
use smallvec::SmallVec;
use torch2rust_c10::strides::contiguous_strides;
use torch2rust_c10::{Result, TensorOptions, torch_check, torch_error, torch_internal_assert};

#[derive(Debug)]
pub struct StructuredOutputs {
    kind: Kind,
    outputs: SmallVec<[Output; 2]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Functional,
    Inplace,
    Out,
}

#[derive(Debug)]
struct Output {
    /// The tensor that the operator returns.
    tensor: Option<Tensor>,
    /// A tensor with the strides that the kernel needs. The kernel writes to it instead, and
    /// `finish` copies the result.
    proxy: Option<Tensor>,
}

impl StructuredOutputs {
    fn new(kind: Kind, tensors: impl Iterator<Item = Option<Tensor>>) -> StructuredOutputs {
        let outputs = tensors.map(|tensor| Output { tensor, proxy: None }).collect();
        StructuredOutputs { kind, outputs }
    }

    #[inline]
    pub fn functional(count: usize) -> StructuredOutputs {
        Self::new(Kind::Functional, std::iter::repeat_n(None, count))
    }

    #[inline]
    pub fn inplace(tensor: &Tensor) -> StructuredOutputs {
        Self::new(Kind::Inplace, std::iter::once(Some(tensor.shallow_clone())))
    }

    #[inline]
    pub fn out(tensors: &[&Tensor]) -> StructuredOutputs {
        Self::new(Kind::Out, tensors.iter().map(|tensor| Some(tensor.shallow_clone())))
    }

    /// The tensor that the user gave for an output, or that was created for it already.
    pub fn maybe_get_output(&self, index: usize) -> Option<&Tensor> {
        self.outputs[index].tensor.as_ref()
    }

    /// Says what an output looks like, for a kernel that can write to any strides. `strides` are a
    /// hint for a new output; without them, the memory format of the options decides.
    pub fn set_output_raw_strided(
        &mut self,
        index: usize,
        sizes: &[i64],
        strides: Option<&[i64]>,
        options: TensorOptions,
    ) -> Result<()> {
        let output = &mut self.outputs[index];
        match (&output.tensor, self.kind) {
            (None, _) => {
                output.tensor = Some(match strides {
                    Some(strides) => empty_strided_with_options(sizes, strides, options)?,
                    None => empty_with_options(sizes, options)?,
                });
            }
            (Some(_), Kind::Functional) => {
                return Err(torch_error!(Runtime, "output {index} is set twice"));
            }
            (Some(tensor), Kind::Inplace) => check_inplace(tensor, sizes, options)?,
            (Some(tensor), Kind::Out) => resize_out(tensor, sizes, strides, options)?,
        }
        Ok(())
    }

    /// Like [`StructuredOutputs::set_output_raw_strided`], for a kernel that needs exactly these
    /// strides.
    pub fn set_output_strided(
        &mut self,
        index: usize,
        sizes: &[i64],
        strides: &[i64],
        options: TensorOptions,
    ) -> Result<()> {
        self.set_output_raw_strided(index, sizes, Some(strides), options)?;
        let output = &mut self.outputs[index];
        if output.tensor.as_ref().is_some_and(|tensor| *tensor.strides() != *strides) {
            output.proxy = Some(empty_strided_with_options(sizes, strides, options)?);
        }
        Ok(())
    }

    /// Like [`StructuredOutputs::set_output_raw_strided`], for a kernel that needs a contiguous
    /// output.
    pub fn set_output_contiguous(
        &mut self,
        index: usize,
        sizes: &[i64],
        options: TensorOptions,
    ) -> Result<()> {
        self.set_output_strided(index, sizes, &contiguous_strides(sizes)?, options)
    }

    /// The tensor to which the kernel writes.
    #[inline]
    pub fn get(&self, index: usize) -> Result<&Tensor> {
        let output = &self.outputs[index];
        let tensor = output.proxy.as_ref().or(output.tensor.as_ref());
        tensor.ok_or_else(|| torch_error!(Runtime, "the shape function did not set output {index}"))
    }

    /// The tensors that the operator returns.
    #[inline]
    pub fn finish<const N: usize>(self) -> Result<[Tensor; N]> {
        let is_set = |output: &Output| output.tensor.is_some();
        torch_internal_assert!(
            self.outputs.len() == N && self.outputs.iter().all(is_set),
            "the shape function did not set every output"
        );
        for output in &self.outputs {
            if let (Some(tensor), Some(proxy)) = (&output.tensor, &output.proxy) {
                crate::ops::copy_::call(tensor, proxy, false)?;
            }
        }
        let mut tensors = self.outputs.into_iter().filter_map(|output| output.tensor);
        Ok(std::array::from_fn(|_| tensors.next().expect("there are N tensors")))
    }
}

fn check_inplace(tensor: &Tensor, sizes: &[i64], options: TensorOptions) -> Result<()> {
    torch_check!(
        options.dtype() == tensor.dtype(),
        "Bad in-place call: input tensor dtype {} and output tensor dtype {} should match",
        tensor.dtype(),
        options.dtype()
    );
    torch_check!(
        options.device() == tensor.device(),
        "Bad in-place call: input tensor device {} and output tensor device {} should match",
        tensor.device(),
        options.device()
    );
    torch_check!(
        *tensor.sizes() == *sizes,
        "Bad in-place call: input tensor size {:?} and output tensor size {sizes:?} should match",
        tensor.sizes()
    );
    Ok(())
}

fn resize_out(
    out: &Tensor,
    sizes: &[i64],
    strides: Option<&[i64]>,
    options: TensorOptions,
) -> Result<()> {
    torch_check!(
        options.dtype() == out.dtype(),
        "Expected out tensor to have dtype {}, but got {} instead",
        options.dtype(),
        out.dtype()
    );
    torch_check!(
        options.device() == out.device(),
        "Expected out tensor to have device {}, but got {} instead",
        options.device(),
        out.device()
    );
    if resize_output(out, sizes)? {
        // A new output would have these strides, too. An existing one keeps its own.
        if let Some(strides) = strides {
            torch_internal_assert!(options.memory_format_opt.is_none());
            as_strided_(out, sizes, strides, None)?;
        } else if let Some(format) = options.memory_format_opt {
            out.as_impl().update_meta(|meta| meta.empty_tensor_restride(format))?;
        }
    }
    Ok(())
}
