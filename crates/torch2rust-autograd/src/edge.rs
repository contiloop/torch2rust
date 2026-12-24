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
