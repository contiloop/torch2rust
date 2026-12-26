// SPDX-License-Identifier: BSD-3-Clause

//! Tensors that a node keeps (`torch/csrc/autograd/saved_variable.h`).

use super::function::Node;
use crate::aten::ops;
use crate::aten::tensor::Tensor;
use std::sync::Arc;
use torch2rust_c10::{DimVector, Result, TensorOptions, torch_check, torch_error};

/// A tensor with the version that it had when it was saved. The default stands for an undefined
/// tensor.
#[derive(Clone, Default)]
pub struct SavedVariable {
    saved: Option<(Tensor, u32)>,
    is_released: bool,
}

impl SavedVariable {
    /// Without a version, a tensor counts as changed at once.
    pub fn new(tensor: Option<&Tensor>, is_output: bool) -> Result<SavedVariable> {
        // An output would keep its own node alive, so only its data is saved.
        let save = |tensor: &Tensor| {
            let version = tensor.as_impl().current_version().unwrap_or(u32::MAX);
            let saved = if is_output {
                let counter = tensor.as_impl().version_counter();
                Tensor::from_impl(Arc::new(tensor.as_impl().shallow_copy_and_detach(counter)))
            } else {
                Clone::clone(tensor)
            };
            (saved, version)
        };
        Ok(SavedVariable { saved: tensor.map(save), is_released: false })
    }

    /// The result of an in-place operator, which can be a view.
    pub fn new_inplace_output(tensor: &Tensor) -> Result<SavedVariable> {
        SavedVariable::new(Some(tensor), true)
    }

    /// The tensor, unless it changed. `node` is this node if the tensor is one of its outputs.
    pub fn unpack(&self, node: Option<&Arc<dyn Node>>) -> Result<Option<Tensor>> {
        torch_check!(
            !self.is_released,
            "Trying to backward through the graph a second time (or directly access saved tensors \
             after they have already been freed)."
        );
        let Some((tensor, version)) = &self.saved else { return Ok(None) };
        let current = tensor.as_impl().current_version()?;
        if current != *version {
            let name = node.map_or("an operator", |node| node.name());
            return Err(torch_error!(
                Runtime,
                "one of the variables needed for gradient computation has been modified by an \
                 inplace operation: a tensor that {name} saved is at version {current}; expected \
                 version {version} instead."
            ));
        }
        Ok(Some(Clone::clone(tensor)))
    }

    pub fn reset_data(&mut self) {
        self.saved = None;
        self.is_released = true;
    }
}

/// A list of tensors, some of which may be missing.
#[derive(Clone, Default)]
pub struct SavedVariableList(Vec<SavedVariable>);

impl SavedVariableList {
    pub fn new<'a>(
        tensors: impl IntoIterator<Item = Option<&'a Tensor>>,
        is_output: bool,
    ) -> Result<SavedVariableList> {
        let save = |tensor| SavedVariable::new(tensor, is_output);
        tensors.into_iter().map(save).collect::<Result<_>>().map(SavedVariableList)
    }

    pub fn unpack(&self, node: Option<&Arc<dyn Node>>) -> Result<Vec<Option<Tensor>>> {
        self.0.iter().map(|saved| saved.unpack(node)).collect()
    }

    pub fn reset_data(&mut self) {
        self.0.iter_mut().for_each(SavedVariable::reset_data);
    }
}

/// What is needed to make zeros like a tensor.
pub struct TypeAndSize {
    sizes: DimVector,
    options: TensorOptions,
}

impl TypeAndSize {
    pub fn new(tensor: &Tensor) -> TypeAndSize {
        TypeAndSize { sizes: tensor.sizes(), options: tensor.options() }
    }

    pub fn zeros(&self) -> Result<Tensor> {
        let TensorOptions { dtype_opt, layout_opt, device_opt, pinned_memory_opt, .. } =
            self.options;
        ops::zeros::call(&self.sizes, dtype_opt, layout_opt, device_opt, pinned_memory_opt)
    }
}
