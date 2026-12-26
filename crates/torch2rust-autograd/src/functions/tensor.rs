// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/functions/tensor.h (missing: compiled autograd)
//   partial torch/csrc/autograd/functions/tensor.cpp (missing: compiled autograd)

//! The nodes of `copy_` and of views that are changed in place.

use crate::edge::EdgeList;
use crate::function::{IndexRange, Node, NodeBase, VariableList, release_node};
use crate::functions::utils::check_input_variables;
use crate::graph_task::{ExecInfo, NodeId, with_exec_info};
use crate::variable::{ViewFunc, gradient_edge};
use parking_lot::Mutex;
use std::sync::Arc;
use torch2rust_aten::{Tensor, TensorGeometry, ops};
use torch2rust_c10::{MemoryFormat, Result, TensorOptions, torch_error, torch_internal_assert};

fn only(index: usize) -> IndexRange {
    IndexRange { start: index, end: index + 1 }
}

/// `self.copy_(src)`.
pub struct CopyBackwards {
    pub(crate) base: NodeBase,
    pub(crate) src_options: TensorOptions,
}

impl Node for CopyBackwards {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "CopyBackwards"
    }

    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList> {
        check_input_variables("CopyBackwards", &grads, 1)?;
        let Some(grad) = &grads[0] else { return Ok(vec![None, None]) };
        let mut grad_inputs = vec![None, None];
        if self.base.task_should_compute_output(only(0)) {
            let format = Some(MemoryFormat::Contiguous);
            grad_inputs[0] = Some(ops::zeros_like::call(grad, None, None, None, None, format)?);
        }
        if self.base.task_should_compute_output(only(1)) {
            grad_inputs[1] = Some(to_options(grad, self.src_options)?);
        }
        Ok(grad_inputs)
    }
}

/// `grad.to(options)`.
pub(crate) fn to_options(tensor: &Tensor, options: TensorOptions) -> Result<Tensor> {
    let TensorOptions { dtype_opt, layout_opt, device_opt, pinned_memory_opt, .. } = options;
    let projected;
    let tensor = if tensor.is_complex() && dtype_opt.is_some_and(|t| !t.is_complex_type()) {
        projected = ops::real::call(tensor)?;
        &projected
    } else {
        tensor
    };
    ops::to::call(
        tensor,
        dtype_opt,
        layout_opt,
        device_opt,
        pinned_memory_opt,
        false,
        false,
        options.memory_format_opt,
    )
}

/// An operator that changed a view, seen from the base of the view.
///
/// The gradient of the base goes through the operator where the view lies, and past it elsewhere.
pub struct CopySlices {
    base: NodeBase,
    base_geometry: TensorGeometry,
    view: TensorGeometry,
    view_fn: Option<ViewFunc>,
    /// The node of the operator. Its first edge leads to the view as it was before, and that of this
    /// node to the base. The others are the same.
    function: Mutex<Option<Arc<dyn Node>>>,
}

impl CopySlices {
    pub(crate) fn new(
        base: &Tensor,
        view: TensorGeometry,
        view_fn: Option<ViewFunc>,
        function: Arc<dyn Node>,
    ) -> Result<CopySlices> {
        let mut edges: EdgeList = function.base().next_edges().iter().cloned().collect();
        edges[0] = gradient_edge(base)?;
        let node = NodeBase::new(edges);
        node.set_input_metadata([Some(base)]);
        Ok(CopySlices {
            base: node,
            base_geometry: TensorGeometry::new(base),
            view,
            view_fn,
            function: Mutex::new(Some(function)),
        })
    }

    /// The pass knows that the gradient for the base is needed, but nothing of the first edge of
    /// `function`, which this node replaces.
    fn update_exec_info(&self, function: &Arc<dyn Node>) -> Result<()> {
        let is_needed = self.base.task_should_compute_output(only(0));
        let (theirs, own) = (function.base().next_edges(), self.base.next_edges());
        torch_internal_assert!(theirs.len() == own.len());
        with_exec_info(|exec_info| {
            torch_internal_assert!(theirs[0].is_some() == own[0].is_some());
            if let Some(edge) = &theirs[0] {
                let info = exec_info.entry(NodeId::of(&edge.function));
                let info =
                    info.or_insert_with(|| ExecInfo { needed: is_needed, ..ExecInfo::default() });
                torch_internal_assert!(info.should_execute() == is_needed);
            }
            Ok(())
        })
        .unwrap_or(Ok(()))
    }
}

impl Node for CopySlices {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "CopySlices"
    }

    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList> {
        check_input_variables("CopySlices", &grads, 1)?;
        let mut grad_inputs = vec![None; self.base.num_outputs()];
        let Some(grad) = &grads[0] else { return Ok(grad_inputs) };
        let function = self.function.lock().clone();
        let function = function.ok_or_else(|| {
            torch_error!(
                Runtime,
                "Trying to backward through the graph a second time. Specify retain_graph=true if \
                 you need to backward through the graph a second time."
            )
        })?;

        let TensorGeometry { sizes, strides, storage_offset } = &self.base_geometry;
        let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
        let result =
            ops::empty_strided::call(sizes, strides, dtype_opt, layout_opt, device_opt, None)?;
        ops::copy_::call(&result, grad, false)?;
        let grad_slice = match &self.view_fn {
            Some(view_fn) => view_fn(&result)?,
            None => {
                let offset = self.view.storage_offset - storage_offset;
                let TensorGeometry { sizes, strides, .. } = &self.view;
                ops::as_strided::call(&result, sizes, strides, Some(offset))?
            }
        };

        self.update_exec_info(&function)?;
        // `grad_slice` changes below, and the operator may keep what it gets.
        let copy = ops::clone::call(&grad_slice, Some(MemoryFormat::Contiguous))?;
        let results = function.apply(vec![Some(copy)])?;
        for (i, slot) in results.into_iter().enumerate() {
            if !self.base.task_should_compute_output(only(i)) {
                continue;
            }
            let Some(grad) = slot else { continue };
            if i == 0 {
                ops::copy_::call(&grad_slice, &grad, false)?;
                grad_inputs[0] = Some(result.shallow_clone());
            } else {
                grad_inputs[i] = Some(grad);
            }
        }
        Ok(grad_inputs)
    }

    fn release_variables(&self) {
        let function = self.function.lock().take();
        function.into_iter().for_each(release_node);
    }
}

impl Drop for CopySlices {
    fn drop(&mut self) {
        self.release_variables();
    }
}
