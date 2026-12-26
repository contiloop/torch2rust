// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/TensorIterator.h (missing: names, for_each with threads, build_unary_force_boolean_op, declare_static_shape with squash_dims)
//   partial aten/src/ATen/TensorIterator.cpp (missing: names, for_each with threads, build_unary_force_boolean_op, declare_static_shape with squash_dims)

//! What an elementwise kernel loops over.
//!
//! A [`TensorIteratorConfig`] lists the outputs and inputs and says what the operator allows. Building
//! it finds the common shape and type, creates or resizes the outputs, checks that the output shares
//! no memory in a harmful way, and orders and joins the dimensions so that the loops run through
//! memory in the best order. The result is a [`TensorIterator`].
//!
//! # For kernels
//!
//! [`TensorIterator::common_dtype`] is the type to compute in. On the CPU, and for every backend that
//! does not say otherwise ([`crate::backend::Backend::kernels_cast`]), all operands have it when the
//! operator promotes types. Only comparisons write `bool`.
//!
//! [`TensorIterator::lock`] locks the memory of all operands and returns the loops with their
//! addresses ([`LoopNest`]). Read or write only while that value lives, and call no operator. A
//! kernel that only needs the geometry, for example to choose a GPU program, can ask the iterator
//! itself, which has the methods of [`LoopNest`] as well.
//!
//! The kernel is also called when there are no elements; [`LoopNest::serial_for_each`] then does
//! nothing.

use crate::backend::get_backend;
use crate::empty_tensor::{empty_strided_with_options, empty_with_options};
use crate::expand_utils::infer_size;
use crate::loop_nest::{LoopNest, LoopOperand, StrideVector};
use crate::memory_overlap::{assert_no_internal_overlap, assert_no_partial_overlap};
use crate::native::resize::{as_strided_, resize_output};
use crate::native::scalar::local_scalar_dense_cpu;
use crate::native::type_properties::ResultTypeState;
use crate::operands::{LockedOperands, lock_metas};
use crate::scalar_ops::convert_number;
use crate::{StructuredOutputs, Tensor, ops};
use smallvec::SmallVec;
use std::ops::Deref;
use torch2rust_c10::{
    Access, Device, DeviceType, DimVector, MemoryFormat, Result, Scalar, ScalarType, SharedPtr,
    StorageGuard, TensorMeta, TensorOptions, can_cast, get_default_dtype, torch_check, torch_error,
    torch_internal_assert,
};

/// An output or input of the iterator.
#[derive(Debug)]
struct OperandInfo {
    tensor: Option<Tensor>,
    /// The output that the user gave, if `tensor` is a temporary one of the common type.
    original: Option<Tensor>,
    /// The metadata of `tensor`, read once so that all decisions agree.
    meta: Option<TensorMeta>,
    device: Option<Device>,
    /// The type that the kernel sees. `Undefined` until it is known.
    dtype: ScalarType,
    is_output: bool,
    is_const: bool,
    /// Whether an output has another shape than the result and gets a new one.
    will_resize: bool,
    /// Whether an output is also an input.
    is_read_write: bool,
}

impl OperandInfo {
    fn new(tensor: Option<Tensor>, is_output: bool, is_const: bool) -> OperandInfo {
        let meta = tensor.as_ref().map(Tensor::meta);
        OperandInfo {
            device: meta.as_ref().map(TensorMeta::device),
            dtype: meta.as_ref().map_or(ScalarType::Undefined, TensorMeta::dtype),
            tensor,
            original: None,
            meta,
            is_output,
            is_const,
            will_resize: false,
            is_read_write: false,
        }
    }

    fn set_tensor(&mut self, tensor: Tensor) {
        let meta = tensor.meta();
        self.dtype = meta.dtype();
        self.device = Some(meta.device());
        self.meta = Some(meta);
        self.tensor = Some(tensor);
    }

    /// The tensor that already has the right shape.
    fn fixed_meta(&self) -> Option<&TensorMeta> {
        self.meta.as_ref().filter(|_| !self.will_resize)
    }

    /// The options for the output that the user sees.
    fn output_options(&self) -> TensorOptions {
        match &self.original {
            Some(original) => original.options(),
            None => TensorOptions {
                dtype_opt: Some(self.dtype),
                device_opt: self.device,
                ..Default::default()
            },
        }
    }
}

/// Describes an iterator. See the [module](self).
///
/// Add all outputs before the inputs. An output that is `None` is created.
#[derive(Debug)]
pub struct TensorIteratorConfig {
    operands: Vec<OperandInfo>,
    num_outputs: usize,
    static_shape: Option<DimVector>,
    static_dtype: Option<ScalarType>,
    static_device: Option<Device>,
    check_mem_overlap: bool,
    allow_cpu_scalars: bool,
    is_reduction: bool,
    resize_outputs: bool,
    check_all_same_dtype: bool,
    check_all_same_device: bool,
    enforce_safe_casting_to_output: bool,
    enforce_linear_iteration: bool,
    promote_inputs_to_common_dtype: bool,
    promote_integer_inputs_to_float: bool,
    cast_common_dtype_to_outputs: bool,
}

impl Default for TensorIteratorConfig {
    fn default() -> Self {
        TensorIteratorConfig {
            operands: Vec::with_capacity(4),
            num_outputs: 0,
            static_shape: None,
            static_dtype: None,
            static_device: None,
            check_mem_overlap: true,
            allow_cpu_scalars: false,
            is_reduction: false,
            resize_outputs: true,
            check_all_same_dtype: true,
            check_all_same_device: true,
            enforce_safe_casting_to_output: false,
            enforce_linear_iteration: false,
            promote_inputs_to_common_dtype: false,
            promote_integer_inputs_to_float: false,
            cast_common_dtype_to_outputs: false,
        }
    }
}

macro_rules! flags {
    ($($(#[$doc:meta])* $name:ident;)*) => { $(
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: bool) -> Self {
            self.$name = value;
            self
        }
    )* };
}

impl TensorIteratorConfig {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn add_output<'t>(mut self, output: impl Into<Option<&'t Tensor>>) -> Self {
        debug_assert_eq!(self.operands.len(), self.num_outputs, "outputs come before inputs");
        let output = output.into().map(Tensor::shallow_clone);
        self.operands.push(OperandInfo::new(output, true, false));
        self.num_outputs += 1;
        self
    }

    /// Adds an input that the kernel also writes to.
    #[must_use]
    pub fn add_input(mut self, input: &Tensor) -> Self {
        self.operands.push(OperandInfo::new(Some(input.shallow_clone()), false, false));
        self
    }

    #[must_use]
    pub fn add_const_input(mut self, input: &Tensor) -> Self {
        self.operands.push(OperandInfo::new(Some(input.shallow_clone()), false, true));
        self
    }

    flags! {
        /// Fail when elements of an output share a place in memory with others or with an input. On
        /// by default.
        check_mem_overlap;
        /// Accept inputs without dimensions that are on the CPU for a kernel of another device.
        allow_cpu_scalars;
        /// The output has length one, and stride zero, in the dimensions that are reduced.
        is_reduction;
        /// Give outputs with a wrong shape the right one. On by default.
        resize_outputs;
        /// Fail unless all operands have the same type. On by default, and turned off by the options
        /// below that convert types.
        check_all_same_dtype;
        /// Fail unless all operands are on the same device. On by default.
        check_all_same_device;
        /// Fail when the common type may not be written to an output.
        enforce_safe_casting_to_output;
        /// Keep the order of the dimensions, for kernels such as `nonzero`.
        enforce_linear_iteration;
    }

    /// Compute in the type that the inputs promote to.
    #[must_use]
    pub fn promote_inputs_to_common_dtype(mut self, value: bool) -> Self {
        self.promote_inputs_to_common_dtype = value;
        self.check_all_same_dtype &= !value;
        self
    }

    /// Compute in the default floating point type when all inputs are integers. Needs
    /// `promote_inputs_to_common_dtype`.
    #[must_use]
    pub fn promote_integer_inputs_to_float(mut self, value: bool) -> Self {
        self.promote_integer_inputs_to_float = value;
        self
    }

    /// Convert the results to the types of the outputs.
    #[must_use]
    pub fn cast_common_dtype_to_outputs(mut self, value: bool) -> Self {
        self.cast_common_dtype_to_outputs = value;
        self.check_all_same_dtype &= !value;
        self
    }

    /// The type of new outputs.
    #[must_use]
    pub fn declare_static_dtype(mut self, dtype: ScalarType) -> Self {
        self.static_dtype = Some(dtype);
        self
    }

    #[must_use]
    pub fn declare_static_device(mut self, device: Device) -> Self {
        self.static_device = Some(device);
        self
    }

    /// The shape of the loops, without a look at the operands. The caller has checked them.
    #[must_use]
    pub fn declare_static_shape(mut self, shape: &[i64]) -> Self {
        self.static_shape = Some(DimVector::from_slice(shape));
        self.resize_outputs = false;
        self
    }

    pub fn build(self) -> Result<TensorIterator> {
        self.build_with(None)
    }

    /// Builds the iterator of a shape function. New outputs, and the checks of given ones, come from
    /// `outputs`, whose tensors must have been added with [`TensorIteratorConfig::add_output`].
    pub fn build_structured(self, outputs: &mut StructuredOutputs) -> Result<TensorIterator> {
        self.build_with(Some(outputs))
    }

    fn build_with(self, mut outputs: Option<&mut StructuredOutputs>) -> Result<TensorIterator> {
        let mut builder = Builder::new(self);
        builder.mark_outputs();
        builder.compute_mem_overlaps()?;
        builder.compute_shape()?;
        builder.mark_resize_outputs()?;
        builder.compute_types()?;
        if !builder.fast_set_up(outputs.as_deref_mut())? {
            builder.compute_strides();
            builder.reorder_dimensions();
            builder.allocate_or_resize_outputs(outputs)?;
            if !builder.is_meta {
                builder.nest.coalesce_dimensions();
            }
        }
        builder.finish()
    }
}

/// The memory layout that all operands share, so that the general algorithm is not needed.
enum FastSetup {
    Contiguous,
    ChannelsLast,
    /// Strides that all operands have.
    Strides(DimVector),
}

/// An iterator that is not complete yet.
struct Builder {
    config: TensorIteratorConfig,
    operands: Vec<OperandInfo>,
    nest: LoopNest,
    /// The place of each loop among the dimensions of the tensors.
    perm: SmallVec<[usize; 6]>,
    common_dtype: ScalarType,
    common_device: Device,
    is_meta: bool,
    all_ops_same_shape: bool,
    all_ops_are_scalars: bool,
}

impl Builder {
    fn new(mut config: TensorIteratorConfig) -> Builder {
        let operands = std::mem::take(&mut config.operands);
        // One operand without memory makes it a computation without memory.
        let is_meta = operands.iter().any(|op| op.device.is_some_and(Device::is_meta));
        let nest = LoopNest {
            shape: DimVector::new(),
            operands: SmallVec::new(),
            num_outputs: config.num_outputs,
            is_reduction: config.is_reduction,
            view_offsets: DimVector::new(),
            final_output: true,
            accumulate: false,
        };
        Builder {
            config,
            operands,
            nest,
            perm: SmallVec::new(),
            common_dtype: ScalarType::Undefined,
            common_device: DeviceType::CPU.into(),
            is_meta,
            all_ops_same_shape: false,
            all_ops_are_scalars: false,
        }
    }

    fn mark_outputs(&mut self) {
        let (outputs, inputs) = self.operands.split_at_mut(self.config.num_outputs);
        for output in outputs {
            let Some(tensor) = &output.tensor else { continue };
            let is_same =
                |input: &OperandInfo| input.tensor.as_ref().is_some_and(|t| t.is_same(tensor));
            output.is_read_write = inputs.iter().any(is_same);
        }
    }

    fn compute_mem_overlaps(&self) -> Result<()> {
        if !self.config.check_mem_overlap {
            return Ok(());
        }
        let (outputs, inputs) = self.operands.split_at(self.config.num_outputs);
        for output in outputs {
            let (Some(tensor), Some(meta)) = (&output.tensor, &output.meta) else { continue };
            assert_no_internal_overlap(meta)?;
            for input in inputs {
                let (Some(other), Some(other_meta)) = (&input.tensor, &input.meta) else {
                    continue;
                };
                if !other.is_same(tensor) {
                    assert_no_partial_overlap(meta, other_meta)?;
                }
            }
        }
        Ok(())
    }

    fn compute_shape(&mut self) -> Result<()> {
        if let Some(shape) = &self.config.static_shape {
            self.nest.shape = shape.clone();
            return Ok(());
        }
        self.all_ops_same_shape = true;
        let (mut has_scalars, mut has_tensors) = (false, false);
        let shape = &mut self.nest.shape;
        for op in &self.operands {
            // An output that is resized has no say in the shape, unless it is also an input.
            let Some(meta) =
                op.meta.as_ref().filter(|_| !(self.config.resize_outputs && op.is_output))
            else {
                continue;
            };
            let sizes = meta.sizes();
            if sizes.is_empty() {
                has_scalars = true;
            } else {
                has_tensors = true;
            }
            self.all_ops_same_shape &= !(has_scalars && has_tensors);
            if shape.is_empty() {
                *shape = DimVector::from_slice(sizes);
            } else if **shape != *sizes {
                self.all_ops_same_shape = false;
                *shape = infer_size(shape, sizes)?;
            }
        }
        self.all_ops_are_scalars = !has_tensors;
        Ok(())
    }

    fn mark_resize_outputs(&mut self) -> Result<()> {
        if self.config.static_shape.is_some() {
            return Ok(());
        }
        let shape = &self.nest.shape;
        for op in &mut self.operands[..self.config.num_outputs] {
            let Some(meta) = &op.meta else {
                op.will_resize = true;
                continue;
            };
            if *meta.sizes() == **shape {
                continue;
            }
            if self.config.resize_outputs && !op.is_read_write {
                op.will_resize = true;
                continue;
            }
            // The output of a reduction is smaller than the loops.
            torch_check!(
                self.config.is_reduction,
                "output with shape {:?} doesn't match the broadcast shape {shape:?}",
                meta.sizes()
            );
        }
        Ok(())
    }

    fn compute_common_dtype(&self) -> Result<ScalarType> {
        let mut state = ResultTypeState::default();
        for meta in
            self.operands[self.config.num_outputs..].iter().filter_map(|op| op.meta.as_ref())
        {
            state.update(meta)?;
        }
        state.result_type()
    }

    fn compute_types(&mut self) -> Result<()> {
        let config = &self.config;
        let mut common_device = Device::from(DeviceType::CPU);
        let mut common_dtype = ScalarType::Undefined;
        let mut output_dtype = ScalarType::Undefined;
        let (mut has_different_inputs, mut has_different_outputs) = (false, false);
        let mut has_undefined_outputs = false;
        for op in &mut self.operands {
            let Some(meta) = &op.meta else {
                torch_internal_assert!(op.is_output, "Found undefined input tensor!");
                op.dtype = config.static_dtype.unwrap_or(ScalarType::Undefined);
                op.device = config.static_device;
                has_undefined_outputs |= config.static_dtype.is_none();
                continue;
            };
            // The first device that is not the CPU decides.
            if common_device.is_cpu() && !meta.device().is_cpu() {
                common_device = meta.device();
            }
            let (first, has_different) = if op.is_output {
                (&mut output_dtype, &mut has_different_outputs)
            } else {
                (&mut common_dtype, &mut has_different_inputs)
            };
            if *first == ScalarType::Undefined {
                *first = op.dtype;
            }
            *has_different |= op.dtype != *first;
        }
        if config.check_all_same_dtype {
            let mut defined = self.operands.iter().filter(|op| op.tensor.is_some());
            let expected =
                if common_dtype == ScalarType::Undefined { output_dtype } else { common_dtype };
            if let Some(op) = defined.find(|op| op.dtype != expected) {
                return Err(torch_error!(
                    Runtime,
                    "Found dtype {} but expected {expected}",
                    op.dtype
                ));
            }
        }
        self.common_device = common_device;
        self.common_dtype = if has_different_inputs { ScalarType::Undefined } else { common_dtype };
        let is_done = !has_undefined_outputs
            && !config.check_all_same_device
            && !config.promote_inputs_to_common_dtype
            && !config.cast_common_dtype_to_outputs
            && !config.enforce_safe_casting_to_output;
        if is_done {
            self.set_missing_types();
            return Ok(());
        }
        // Without promotion, the type of the first input counts.
        self.common_dtype = common_dtype;
        if config.promote_inputs_to_common_dtype
            && (has_different_inputs || self.all_ops_are_scalars)
        {
            self.common_dtype = self.compute_common_dtype()?;
        }
        if config.promote_integer_inputs_to_float && self.common_dtype.is_integral_type(true) {
            self.common_dtype = get_default_dtype();
        }
        self.set_missing_types();
        self.check_devices()?;
        self.convert_operands()
    }

    fn set_missing_types(&mut self) {
        for op in &mut self.operands {
            if op.dtype == ScalarType::Undefined {
                op.dtype = self.common_dtype;
            }
            op.device.get_or_insert(self.common_device);
        }
    }

    fn check_devices(&self) -> Result<()> {
        if !self.config.check_all_same_device {
            return Ok(());
        }
        let mut cpu_scalars = 0;
        for op in &self.operands {
            let (Some(meta), Some(device)) = (&op.meta, op.device) else { continue };
            if device == self.common_device {
                continue;
            }
            let is_cpu_scalar = self.config.allow_cpu_scalars
                && !op.is_output
                && meta.dim() == 0
                && device.is_cpu();
            torch_check!(
                is_cpu_scalar,
                "Expected all tensors to be on the same device, but found at least two devices, {} \
                 and {device}!",
                self.common_device
            );
            cpu_scalars += 1;
            torch_check!(
                cpu_scalars <= 1,
                "Trying to pass too many CPU scalars to non-CPU kernel!"
            );
        }
        Ok(())
    }

    /// Checks the types of the outputs, and replaces operands by temporaries of the common type
    /// unless the kernels convert by themselves.
    fn convert_operands(&mut self) -> Result<()> {
        let common = self.common_dtype;
        let needs_temporaries = self.common_device.is_cpu()
            || (!self.is_meta && !get_backend(self.common_device.device_type())?.kernels_cast());
        for op in &mut self.operands {
            let Some(tensor) = op.tensor.as_ref().filter(|_| op.dtype != common) else { continue };
            if op.is_output {
                torch_check!(
                    !self.config.enforce_safe_casting_to_output || can_cast(common, op.dtype),
                    "result type {common} can't be cast to the desired output type {}",
                    op.dtype
                );
                // Without memory nothing is computed, so nothing has to be converted.
                if self.config.cast_common_dtype_to_outputs && needs_temporaries && !self.is_meta {
                    let format = Some(MemoryFormat::Contiguous);
                    let temporary =
                        ops::empty_like::call(tensor, Some(common), None, None, None, format)?;
                    op.original = op.tensor.take();
                    op.set_tensor(temporary);
                }
            } else if self.config.promote_inputs_to_common_dtype && needs_temporaries {
                let converted = if tensor.dim() == 0 && tensor.is_cpu() {
                    // One number, such as the 1 in `x + 1`, needs no loop.
                    let converted = convert_number(tensor, common)?;
                    if common.is_reduced_floating_type() {
                        op.original = op.tensor.take();
                    }
                    converted
                } else {
                    ops::to_dtype::call(tensor, common, false, false, None)?
                };
                op.set_tensor(converted);
            }
        }
        Ok(())
    }

    /// Creates an output or gives it the right shape.
    fn set_output(
        &mut self,
        index: usize,
        sizes: &[i64],
        strides: Option<&[i64]>,
        memory_format: Option<MemoryFormat>,
        outputs: Option<&mut StructuredOutputs>,
    ) -> Result<()> {
        let op = &mut self.operands[index];
        let options = TensorOptions { memory_format_opt: memory_format, ..op.output_options() };
        if let Some(outputs) = outputs {
            outputs.set_output_raw_strided(index, sizes, strides, options)?;
            if op.original.is_none() {
                // Its metadata may be new.
                if op.tensor.is_none() || op.will_resize {
                    let dtype = op.dtype;
                    op.set_tensor(outputs.get(index)?.shallow_clone());
                    torch_internal_assert!(op.dtype == dtype);
                }
                return Ok(());
            }
        } else if op.tensor.is_none() {
            op.set_tensor(match strides {
                Some(strides) => empty_strided_with_options(sizes, strides, options)?,
                None => empty_with_options(sizes, options)?,
            });
            return Ok(());
        }
        let Some(tensor) = op.tensor.clone().filter(|_| op.will_resize) else { return Ok(()) };
        // With a temporary, the original output needs the shape as well.
        for tensor in op.original.iter().chain([&tensor]) {
            if !resize_output(tensor, sizes)? {
                continue;
            }
            if let Some(strides) = strides {
                as_strided_(tensor, sizes, strides, None)?;
            } else if let Some(format) = memory_format {
                tensor.as_impl().update_meta(|meta| meta.empty_tensor_restride(format))?;
            }
        }
        op.set_tensor(tensor);
        Ok(())
    }

    fn fast_setup_type(&self) -> Option<FastSetup> {
        if self.config.is_reduction || !self.all_ops_same_shape {
            return None;
        }
        let mut metas = self.operands.iter().rev().filter_map(OperandInfo::fixed_meta);
        let all = |is: &dyn Fn(&TensorMeta) -> bool| {
            self.operands.iter().filter_map(OperandInfo::fixed_meta).all(is)
        };
        if all(&|meta| meta.is_contiguous(MemoryFormat::Contiguous)) {
            return Some(FastSetup::Contiguous);
        }
        if self.config.enforce_linear_iteration {
            return None;
        }
        if all(&|meta| meta.is_contiguous(MemoryFormat::ChannelsLast)) {
            return Some(FastSetup::ChannelsLast);
        }
        let strides = metas.next()?.strides();
        let is_shared =
            all(&|meta| meta.is_non_overlapping_and_dense() && meta.strides() == strides);
        is_shared.then(|| FastSetup::Strides(DimVector::from_slice(strides)))
    }

    /// Skips the general algorithm when one loop over the memory is enough. Returns whether it is.
    fn fast_set_up(&mut self, mut outputs: Option<&mut StructuredOutputs>) -> Result<bool> {
        let Some(setup) = self.fast_setup_type() else { return Ok(false) };
        let shape = self.nest.shape.clone();
        let (strides, format) = match &setup {
            FastSetup::Contiguous => (None, Some(MemoryFormat::Contiguous)),
            FastSetup::ChannelsLast => (None, Some(MemoryFormat::ChannelsLast)),
            FastSetup::Strides(strides) => (Some(&**strides), None),
        };
        for index in 0..self.config.num_outputs {
            self.set_output(index, &shape, strides, format, outputs.as_deref_mut())?;
        }
        if !shape.is_empty() {
            self.nest.shape = DimVector::from_elem(shape.iter().product(), 1);
        }
        let ndim = self.nest.shape.len();
        for op in &self.operands {
            let element_size = op.dtype.element_size() as i64;
            let strides = StrideVector::from_elem(element_size, ndim);
            self.nest.operands.push(LoopOperand { ptr: NO_PTR, strides, element_size });
        }
        Ok(true)
    }

    /// The strides of every operand that has its shape, in the order of the tensor dimensions. Those
    /// of an output that will be created stay empty.
    fn compute_strides(&mut self) {
        let shape = &self.nest.shape;
        for op in &self.operands {
            let element_size = op.dtype.element_size() as i64;
            let mut strides = StrideVector::new();
            if let Some(meta) = op.fixed_meta() {
                let sizes = if self.config.static_shape.is_some() { shape } else { meta.sizes() };
                let missing = shape.len() - sizes.len();
                strides.resize(shape.len(), 0);
                for (i, (size, stride)) in sizes.iter().zip(meta.strides()).enumerate() {
                    let is_broadcast = *size == 1 && shape[missing + i] != 1;
                    strides[missing + i] = if is_broadcast { 0 } else { stride * element_size };
                }
            }
            self.nest.operands.push(LoopOperand { ptr: NO_PTR, strides, element_size });
        }
    }

    /// Whether loop `a` should be outside loop `b`: `Some` when an operand says so clearly.
    fn compare_dimensions(&self, a: usize, b: usize) -> Option<bool> {
        for (op, info) in self.nest.operands.iter().zip(&self.operands) {
            if op.strides.is_empty() {
                continue;
            }
            let (stride_a, stride_b) = (op.strides[a], op.strides[b]);
            // Reduced dimensions go to the inside.
            if self.config.is_reduction && info.is_output && (stride_a == 0) != (stride_b == 0) {
                return Some(stride_b == 0);
            }
            if stride_a == 0 || stride_b == 0 {
                continue;
            }
            if stride_a != stride_b {
                return Some(stride_a > stride_b);
            }
            // Equal strides mean that a length is 1. Only a swap is clear then.
            if self.nest.shape[a] > self.nest.shape[b] {
                return Some(true);
            }
        }
        None
    }

    /// Sorts the dimensions by their strides, with ties decided by the later operands. See Note
    /// [Computing output strides] in the original.
    fn reorder_dimensions(&mut self) {
        let ndim = self.nest.ndim();
        self.perm = (0..ndim).rev().collect();
        if ndim > 1 && !self.config.enforce_linear_iteration {
            // An insertion sort, because the comparison is not transitive.
            for i in 1..ndim {
                let mut current = i;
                for candidate in (0..i).rev() {
                    match self.compare_dimensions(self.perm[candidate], self.perm[current]) {
                        Some(true) => {
                            self.perm.swap(candidate, current);
                            current = candidate;
                        }
                        Some(false) => break,
                        None => {}
                    }
                }
            }
        }
        let shape = &self.nest.shape;
        self.nest.shape = self.perm.iter().map(|dim| shape[*dim]).collect();
        for op in self.nest.operands.iter_mut().filter(|op| !op.strides.is_empty()) {
            op.strides = self.perm.iter().map(|dim| op.strides[*dim]).collect();
        }
    }

    fn invert_perm(&self, input: &[i64]) -> DimVector {
        let mut result = DimVector::from_elem(0, input.len());
        for (value, dim) in input.iter().zip(&self.perm) {
            result[*dim] = *value;
        }
        result
    }

    fn allocate_or_resize_outputs(
        &mut self,
        mut outputs: Option<&mut StructuredOutputs>,
    ) -> Result<()> {
        let is_row_major = self.perm.iter().rev().enumerate().all(|(i, dim)| i == *dim);
        for index in 0..self.config.num_outputs {
            let op = &self.operands[index];
            if let Some(meta) = op.fixed_meta() {
                // The structured variants still check it.
                let sizes = DimVector::from_slice(meta.sizes());
                self.set_output(index, &sizes, None, None, outputs.as_deref_mut())?;
                continue;
            }
            // Strides without gaps in the order of the loops.
            let mut step = 1i64;
            let mut strides = DimVector::new();
            for size in &self.nest.shape {
                strides.push(step);
                step = step.wrapping_mul(*size);
            }
            let element_size = self.nest.operands[index].element_size;
            self.nest.operands[index].strides = strides.iter().map(|s| s * element_size).collect();
            let sizes = self.invert_perm(&self.nest.shape);
            let strides = (!is_row_major).then(|| self.invert_perm(&strides));
            self.set_output(index, &sizes, strides.as_deref(), None, outputs.as_deref_mut())?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<TensorIterator> {
        for (op, info) in self.nest.operands.iter_mut().zip(&self.operands) {
            let meta = info.meta.as_ref();
            let meta = meta.ok_or_else(|| torch_error!(Runtime, "an operand has no tensor"))?;
            // The outputs may have come with another type than the one that was planned.
            op.element_size = meta.itemsize() as i64;
            op.ptr = NO_PTR.byte_offset(meta.storage_offset() * op.element_size);
        }
        // Without dimensions there is still one place, for the index of a reduction.
        self.nest.view_offsets = DimVector::from_elem(0, self.nest.ndim().max(1));
        Ok(TensorIterator {
            operands: self.operands,
            nest: self.nest,
            common_dtype: self.common_dtype,
            common_device: self.common_device,
            is_meta: self.is_meta,
        })
    }
}

const NO_PTR: SharedPtr = SharedPtr::new(std::ptr::null_mut());

/// The operands of an elementwise operator and the loops over their elements. See the
/// [module](self).
#[derive(Debug)]
pub struct TensorIterator {
    operands: Vec<OperandInfo>,
    nest: LoopNest,
    common_dtype: ScalarType,
    common_device: Device,
    is_meta: bool,
}

/// The loops, whose addresses count from the start of each storage.
impl Deref for TensorIterator {
    type Target = LoopNest;

    fn deref(&self) -> &LoopNest {
        &self.nest
    }
}

/// An iterator whose memory is locked. It has the methods of [`LoopNest`]; pass that to other
/// threads (`&*locked`), because the locks stay on this one.
#[derive(Debug)]
pub struct LockedIterator<'a> {
    operands: LockedOperands<'a>,
    nest: LoopNest,
}

impl<'a> LockedIterator<'a> {
    /// The locks, from which a GPU backend takes the buffers.
    pub fn guard(&self) -> &StorageGuard<'a> {
        self.operands.guard()
    }

    /// The loops, to change them for this kernel.
    pub fn nest_mut(&mut self) -> &mut LoopNest {
        &mut self.nest
    }
}

impl Deref for LockedIterator<'_> {
    type Target = LoopNest;

    fn deref(&self) -> &LoopNest {
        &self.nest
    }
}

impl TensorIterator {
    /// The loops, to change them before a kernel runs.
    pub fn nest_mut(&mut self) -> &mut LoopNest {
        &mut self.nest
    }

    /// The type to compute in, or `Undefined` when the inputs differ and are not promoted.
    pub fn common_dtype(&self) -> ScalarType {
        self.common_dtype
    }

    /// The type of the elements of an operand, as the kernel sees them.
    pub fn dtype(&self, arg: usize) -> ScalarType {
        self.operands[arg].dtype
    }

    pub fn input_dtype(&self, arg: usize) -> ScalarType {
        self.dtype(self.noutputs() + arg)
    }

    /// The device on which the kernel runs. An operand may be on the CPU nevertheless, if it is a
    /// number ([`TensorIterator::cpu_scalar`]) or the other side of a copy.
    pub fn common_device(&self) -> Device {
        self.common_device
    }

    pub fn device(&self, arg: usize) -> Device {
        self.operands[arg].device.unwrap_or(self.common_device)
    }

    /// Whether some operand has no memory, so that there is nothing to compute.
    pub fn is_meta(&self) -> bool {
        self.is_meta
    }

    pub fn tensor(&self, arg: usize) -> &Tensor {
        self.operands[arg].tensor.as_ref().expect("building the iterator set every tensor")
    }

    /// The metadata of an operand with which the loops were made.
    pub fn meta(&self, arg: usize) -> &TensorMeta {
        self.operands[arg].meta.as_ref().expect("building the iterator set every tensor")
    }

    /// The output that the operator returns, also when the kernel wrote to a temporary one.
    pub fn output(&self, index: usize) -> &Tensor {
        let original = self.operands[index].original.as_ref();
        original.unwrap_or_else(|| self.tensor(index))
    }

    pub fn input(&self, index: usize) -> &Tensor {
        self.tensor(self.noutputs() + index)
    }

    pub fn is_cpu_scalar(&self, arg: usize) -> bool {
        self.is_scalar(arg) && self.device(arg).is_cpu()
    }

    /// A scalar multiplier or divisor before promotion rounded it to the tensor type.
    pub fn original_cpu_scalar(&self, arg: usize) -> Result<Option<Scalar>> {
        self.operands[arg].original.as_ref().map(local_scalar_dense_cpu).transpose()
    }

    /// The value of an operand that is one number on the CPU, for the kernel of another device.
    pub fn cpu_scalar(&self, arg: usize) -> Result<Scalar> {
        torch_internal_assert!(self.is_cpu_scalar(arg));
        local_scalar_dense_cpu(self.tensor(arg))
    }

    /// Locks the memory of all operands for one kernel call and finds their addresses.
    ///
    /// The outputs are locked for writing. It works on the tensors as they were when the iterator was
    /// built, and fails if their storages have become too small since. Drop the result before you
    /// call an operator.
    pub fn lock(&self) -> Result<LockedIterator<'_>> {
        let access = |op: &OperandInfo| if op.is_const { Access::Read } else { Access::Write };
        let metas = (0..self.ntensors()).map(|arg| (self.meta(arg), access(&self.operands[arg])));
        let operands = lock_metas(metas)?.hold_arguments()?;
        let mut nest = self.nest.clone();
        for (arg, op) in nest.operands.iter_mut().enumerate() {
            let meta = self.meta(arg);
            // `op.ptr` may have moved since the iterator was built.
            let moved = op.ptr.get().addr() as i64 - meta.storage_offset() * meta.itemsize() as i64;
            op.ptr = operands.ptr(arg).byte_offset(moved);
        }
        Ok(LockedIterator { operands, nest })
    }

    /// Runs a kernel, unless there is no memory, and converts its results. Functions that take a
    /// kernel call this; the generated code does it for structured operators.
    pub fn run(&mut self, kernel: impl FnOnce(&mut TensorIterator) -> Result<()>) -> Result<()> {
        if !self.is_meta {
            kernel(self)?;
        }
        self.cast_outputs()
    }

    /// Forgets the temporary outputs, for an operator that writes to those of the user itself.
    pub(crate) fn abandon(&mut self) {
        for op in &mut self.operands[..self.nest.num_outputs] {
            if let Some(original) = op.original.take() {
                op.set_tensor(original);
            }
        }
    }

    /// Copies the results from temporary outputs to those of the user, which have another type.
    pub fn cast_outputs(&mut self) -> Result<()> {
        for op in &mut self.operands[..self.nest.num_outputs] {
            let Some(original) = op.original.take() else { continue };
            if let Some(temporary) = &op.tensor {
                ops::copy_::call(&original, temporary, false)?;
            }
            op.set_tensor(original);
        }
        Ok(())
    }
}

/// What most operators configure.
impl TensorIteratorConfig {
    fn with_operands<'t>(
        self,
        output: Option<&'t Tensor>,
        inputs: impl IntoIterator<Item = &'t Tensor>,
    ) -> Self {
        inputs.into_iter().fold(self.add_output(output), Self::add_const_input)
    }

    /// Arithmetic: computes in the common type and converts the result.
    pub fn binary_op(output: Option<&Tensor>, a: &Tensor, b: &Tensor) -> Self {
        Self::new()
            .allow_cpu_scalars(true)
            .promote_inputs_to_common_dtype(true)
            .cast_common_dtype_to_outputs(true)
            .enforce_safe_casting_to_output(true)
            .with_operands(output, [a, b])
    }

    /// Like [`TensorIteratorConfig::binary_op`], in floating point.
    pub fn binary_float_op(output: Option<&Tensor>, a: &Tensor, b: &Tensor) -> Self {
        Self::binary_op(output, a, b).promote_integer_inputs_to_float(true)
    }

    /// A new output is `bool`. A given one keeps its type, and only one that is not `bool` gets
    /// converted, so that kernels always write either `bool` or the common type.
    pub fn comparison_op(output: Option<&Tensor>, a: &Tensor, b: &Tensor) -> Self {
        let mut config = Self::new().allow_cpu_scalars(true).promote_inputs_to_common_dtype(true);
        match output {
            None => config = config.declare_static_dtype(ScalarType::Bool),
            Some(output) if output.dtype() != ScalarType::Bool => {
                config = config.cast_common_dtype_to_outputs(true);
            }
            Some(_) => {}
        }
        config.with_operands(output, [a, b])
    }

    /// Input and output have the same type.
    pub fn unary_op(output: Option<&Tensor>, a: &Tensor) -> Self {
        Self::new().with_operands(output, [a])
    }

    /// Computes in floating point.
    pub fn unary_float_op(output: Option<&Tensor>, a: &Tensor) -> Self {
        Self::new()
            .promote_inputs_to_common_dtype(true)
            .cast_common_dtype_to_outputs(true)
            .enforce_safe_casting_to_output(true)
            .promote_integer_inputs_to_float(true)
            .with_operands(output, [a])
    }

    /// Computes in the type of the input and converts the result.
    pub fn unary_op_with_cast(output: Option<&Tensor>, a: &Tensor) -> Self {
        Self::new()
            .cast_common_dtype_to_outputs(true)
            .enforce_safe_casting_to_output(true)
            .with_operands(output, [a])
    }

    pub fn ternary_op(output: Option<&Tensor>, a: &Tensor, b: &Tensor, c: &Tensor) -> Self {
        Self::new()
            .promote_inputs_to_common_dtype(true)
            .cast_common_dtype_to_outputs(true)
            .enforce_safe_casting_to_output(true)
            .with_operands(output, [a, b, c])
    }

    /// Changes a tensor without other inputs.
    pub fn nullary_op(output: &Tensor) -> Self {
        // The original does not resize because the shape would come from nowhere.
        Self::new().check_all_same_dtype(false).resize_outputs(false).add_output(output)
    }

    /// The outputs have the dimensions of the input, with length one where it is reduced.
    pub fn reduce_op(outputs: &[&Tensor], a: &Tensor) -> Self {
        let mut config = Self::new()
            .check_mem_overlap(false)
            .resize_outputs(false)
            .is_reduction(true)
            .promote_inputs_to_common_dtype(outputs.len() == 1)
            .check_all_same_dtype(false);
        for output in outputs {
            config = config.add_output(*output);
        }
        config.add_const_input(a)
    }
}
