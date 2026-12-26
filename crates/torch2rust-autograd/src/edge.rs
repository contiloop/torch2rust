// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/autograd/edge.h

//! The connections of the graph.

use crate::function::Node;
use smallvec::SmallVec;
use std::fmt;
use std::sync::Arc;

/// An input of a node, to which a gradient goes.
#[derive(Clone)]
pub struct Edge {
    pub function: Arc<dyn Node>,
    pub input_nr: u32,
}

impl Edge {
    /// A tensor representing this edge for the engine. Only shape, dtype and device
    /// are used when constructing the roots and captures of a backward pass.
    pub fn try_as_variable(&self) -> torch2rust_c10::Result<torch2rust_aten::Tensor> {
        let metadata = self
            .function
            .base()
            .input_metadata()
            .get(self.input_nr as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "invalid gradient edge"))?;
        let value = metadata.zeros_like()?;
        crate::variable::set_gradient_edge(&value, self.clone())?;
        Ok(value)
    }

    pub fn new(function: Arc<dyn Node>, input_nr: u32) -> Edge {
        Edge { function, input_nr }
    }
}

impl PartialEq for Edge {
    fn eq(&self, other: &Edge) -> bool {
        Arc::ptr_eq(&self.function, &other.function) && self.input_nr == other.input_nr
    }
}

impl Eq for Edge {}

impl fmt::Debug for Edge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "input {} of {}", self.input_nr, self.function.name())
    }
}

/// Where the gradients that a node computes go. `None` is an input that needs none.
pub type EdgeList = SmallVec<[Option<Edge>; 2]>;
