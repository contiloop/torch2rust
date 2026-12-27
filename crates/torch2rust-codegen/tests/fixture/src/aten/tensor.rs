// SPDX-License-Identifier: BSD-3-Clause

//! Tensors of `float64` on the CPU, as far as the tests need them.

use smallvec::SmallVec;
use std::sync::Arc;
use torch2rust_c10::{
    Access, Device, DimVector, DispatchKey, DispatchKeySet, Layout, MemoryFormat, Result,
    ScalarType, Storage, TensorImpl, TensorMeta, TensorOptions, get_cpu_allocator, lock_storages,
    torch_check, torch_error,
};

/// A handle to a tensor. The trait `Clone` copies the handle, while the method `clone` is the
/// operator of that name and copies the data.
#[derive(Debug, Clone)]
pub struct Tensor(Arc<TensorImpl>);

impl Tensor {
    pub fn from_impl(tensor: Arc<TensorImpl>) -> Tensor {
        Tensor(tensor)
    }

    pub fn as_impl(&self) -> &Arc<TensorImpl> {
        &self.0
    }

    /// A tensor whose elements are zeros.
    pub fn new(sizes: &[i64]) -> Result<Tensor> {
        let nbytes = sizes.iter().product::<i64>() as usize * size_of::<f64>();
        let storage = Storage::allocate(nbytes, get_cpu_allocator(), true)?;
        let tensor = Tensor::of_storage(storage, sizes)?;
        tensor.write(|data| data.fill(0.0))?;
        Ok(tensor)
    }

    /// A tensor with one dimension.
    pub fn from_slice(values: &[f64]) -> Tensor {
        let tensor = Tensor::new(&[values.len() as i64]).expect("the CPU has memory");
        tensor.write(|data| data.copy_from_slice(values)).expect("the memory is not in use");
        tensor
    }

    fn of_storage(storage: Storage, sizes: &[i64]) -> Result<Tensor> {
        let keys = DispatchKeySet::from(DispatchKey::CPU);
        let mut tensor = TensorImpl::new(storage, keys, ScalarType::Double);
        tensor.get_mut().set_sizes_contiguous(sizes)?;
        Ok(Tensor(Arc::new(tensor)))
    }

    /// The same memory with other sizes.
    pub fn alias_with_sizes(&self, sizes: &[i64]) -> Result<Tensor> {
        torch_check!(
            sizes.iter().product::<i64>() == self.numel(),
            "shape {sizes:?} is invalid for input of size {}",
            self.numel()
        );
        let storage = self.0.with_meta(|meta| meta.storage().cloned())?;
        let view = Tensor::of_storage(storage, sizes)?;
        view.0.set_version_counter(self.0.version_counter())?;
        Ok(view)
    }

    pub fn read<R>(&self, read: impl FnOnce(&[f64]) -> R) -> Result<R> {
        let storage = self.0.with_meta(|meta| meta.storage().cloned())?;
        let guard = lock_storages([(&storage, Access::Read)])?;
        Ok(read(guard.slice(&storage, 0, self.numel() as usize)?))
    }

    pub fn write<R>(&self, write: impl FnOnce(&mut [f64]) -> R) -> Result<R> {
        let storage = self.0.with_meta(|meta| meta.storage().cloned())?;
        let mut guard = lock_storages([(&storage, Access::Write)])?;
        Ok(write(guard.slice_mut(&storage, 0, self.numel() as usize)?))
    }

    pub fn to_vec(&self) -> Vec<f64> {
        self.read(<[f64]>::to_vec).expect("the memory is not in use")
    }

    // What the generated code asks a tensor.

    pub fn key_set(&self) -> DispatchKeySet {
        self.0.key_set()
    }

    pub fn sizes(&self) -> DimVector {
        self.0.sizes()
    }

    pub fn try_size(&self, dim: i64) -> Result<i64> {
        self.0.with_meta(|meta| meta.size(dim))
    }

    pub fn dim(&self) -> i64 {
        self.0.dim() as i64
    }

    pub fn numel(&self) -> i64 {
        self.0.numel()
    }

    pub fn dtype(&self) -> ScalarType {
        self.0.dtype()
    }

    pub fn device(&self) -> Device {
        self.0.device()
    }

    pub fn layout(&self) -> Layout {
        self.0.with_meta(TensorMeta::layout).unwrap_or(Layout::Strided)
    }

    pub fn options(&self) -> TensorOptions {
        TensorOptions {
            dtype_opt: Some(self.dtype()),
            device_opt: Some(self.device()),
            layout_opt: Some(self.layout()),
            ..Default::default()
        }
    }

    pub fn is_contiguous(&self, _memory_format: MemoryFormat) -> bool {
        true
    }

    pub fn suggest_memory_format(&self) -> MemoryFormat {
        MemoryFormat::Contiguous
    }

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad()
    }
}

/// The sizes and strides of a tensor without its memory.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorGeometry {
    pub sizes: DimVector,
    pub strides: DimVector,
}

impl TensorGeometry {
    pub fn new(tensor: &Tensor) -> TensorGeometry {
        TensorGeometry { sizes: tensor.sizes(), strides: tensor.0.strides() }
    }
}

/// `sum_to`: sums a broadcast tensor back to a shape. Here only the equal shape is there.
pub fn sum_to(tensor: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    torch_check!(*tensor.sizes() == *sizes, "the fixture does not broadcast");
    Ok(Clone::clone(tensor))
}

/// Has no numbers here, because the operators that draw them have no kernel.
#[derive(Debug)]
pub struct Generator;

impl Generator {
    pub fn key_set(&self) -> DispatchKeySet {
        DispatchKeySet::EMPTY
    }
}

/// Walks over the elements of the operands. Here it only knows their number.
#[derive(Debug)]
pub struct TensorIterator {
    pub numel: usize,
}

impl TensorIterator {
    /// Converts results that were computed in another type. Here there is only one type.
    pub fn cast_outputs(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Creates or checks the outputs of a structured operator, depending on its variant
/// (`set_output_raw_strided` and the like).
pub struct StructuredOutputs {
    kind: Kind,
    outputs: SmallVec<[Option<Tensor>; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Functional,
    Inplace,
    Out,
}

impl StructuredOutputs {
    pub fn functional(count: usize) -> StructuredOutputs {
        let outputs = std::iter::repeat_n(None, count).collect();
        StructuredOutputs { kind: Kind::Functional, outputs }
    }

    pub fn inplace(tensor: &Tensor) -> StructuredOutputs {
        let outputs = [Some(Clone::clone(tensor))].into_iter().collect();
        StructuredOutputs { kind: Kind::Inplace, outputs }
    }

    pub fn out(tensors: &[&Tensor]) -> StructuredOutputs {
        let outputs = tensors.iter().map(|tensor| Some(Clone::clone(*tensor))).collect();
        StructuredOutputs { kind: Kind::Out, outputs }
    }

    /// The shape function calls this for every output.
    pub fn set_output(&mut self, index: usize, sizes: &[i64]) -> Result<()> {
        match (&self.outputs[index], self.kind) {
            (None, _) => self.outputs[index] = Some(Tensor::new(sizes)?),
            (Some(output), kind) => torch_check!(
                *output.sizes() == *sizes,
                "{kind:?}: the output has the shape {:?} instead of {sizes:?}",
                output.sizes()
            ),
        }
        Ok(())
    }

    pub fn get(&self, index: usize) -> Result<&Tensor> {
        self.outputs[index]
            .as_ref()
            .ok_or_else(|| torch_error!(Runtime, "output {index} is not set"))
    }

    pub fn finish<const N: usize>(self) -> Result<[Tensor; N]> {
        let outputs: Option<Vec<Tensor>> = self.outputs.into_iter().collect();
        outputs
            .and_then(|outputs| outputs.try_into().ok())
            .ok_or_else(|| torch_error!(Runtime, "not every output is set"))
    }
}
