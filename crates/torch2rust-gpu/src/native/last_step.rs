// SPDX-License-Identifier: BSD-3-Clause

//! A last step that special kernels can do for each element of their output before they write it: `relu`, or
//! the gradient of `relu` or `gelu` in the backward pass. (`gelu` itself never is one, because its gradient
//! needs the elements before it.)
//!
//! These follow products and convolutions in most networks, and on their own they read and write all of the
//! output once more. [`rule`] tells [`crate::joining`] that such an elementwise command can become the last
//! step of the kernel before it. That kernel takes the step in [`finish`], and says in a function for
//! [`KERNELS`] how its command changes.

use super::activation::{Activation, Threshold, gelu_backward, threshold_backward};
use super::elem::Elem;
use super::loops::{Format, Layout};
use super::tensor_compare_kernels::{Compare, at_least};
use super::{convolution_kernels, linear_algebra, pooling_kernels};
use crate::joining::{Half, Pair, PairRule, Side};
use cubecl::prelude::*;
use std::any::Any;
use torch2rust_c10::Access;

/// What happens to an element before it is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Last {
    Nothing,
    /// `relu`, or any other lower limit.
    ClampMin,
    /// The gradient of `relu`. The buffer `old` has the input of `relu` or its output.
    ThresholdBackward,
    /// The gradient of `gelu`. The buffer `old` has the input of `gelu`.
    GeluBackward,
}

impl Last {
    /// Whether the step needs the buffer `old`.
    pub fn has_old(self) -> bool {
        matches!(self, Last::ThresholdBackward | Last::GeluBackward)
    }
}

/// Takes the last step for an element. `place` is its place in `old`.
#[cube]
pub(super) fn finish<F: Float>(
    value: F,
    old: &[F],
    place: u32,
    limit: f32,
    #[comptime] last: Last,
) -> F {
    if comptime!(last == Last::ClampMin) {
        at_least::<F>(value, F::cast_from(limit))
    } else if comptime!(last == Last::ThresholdBackward) {
        threshold_backward::<F>(old[place as usize], value, F::cast_from(limit))
    } else if comptime!(last == Last::GeluBackward) {
        gelu_backward::<F>(value, old[place as usize])
    } else {
        value
    }
}

/// An elementwise command that can be a last step. It goes through the memory of its operands from the
/// start to the end.
#[derive(Debug, Clone, Copy)]
pub(super) struct LastStep {
    pub last: Last,
    /// For [`Last::GeluBackward`] this is 0.
    pub limit: f32,
    /// The number of its elements.
    pub count: u32,
    /// Which of its buffers `old` is, if the step needs one.
    old: u8,
}

impl LastStep {
    /// The buffer `old` for the command that takes the step. If the step needs none, the kernel does not look
    /// at the buffer, and `other` can be any of its own.
    pub fn old(&self, other: u8) -> (Side, u8, Access) {
        match self.last.has_old() {
            true => (Side::After, self.old, Access::Read),
            false => (Side::Before, other, Access::Read),
        }
    }
}

/// The kernels that can take a last step. Each function returns the command for both, or `None` if the
/// command before is of another kernel or writes other elements. The first buffer of the other command is
/// its output.
const KERNELS: [fn(Half, LastStep) -> Option<Pair>; 3] = [
    linear_algebra::add_last_step,
    convolution_kernels::add_last_step,
    pooling_kernels::add_last_step,
];

/// The step for an operation, which of the buffers of the operation has the result before it, and which one
/// has `old`.
fn last_of(operation: &dyn Any) -> Option<(Last, u8, u8)> {
    if operation.downcast_ref() == Some(&Compare::ClampMin) {
        Some((Last::ClampMin, 1, 0))
    } else if operation.downcast_ref() == Some(&Threshold::Backward) {
        Some((Last::ThresholdBackward, 2, 1))
    } else if operation.downcast_ref() == Some(&Activation::GeluBackward) {
        Some((Last::GeluBackward, 1, 2))
    } else {
        None
    }
}

/// For the elementwise kernels that can be a last step, the rule for that.
pub(super) fn rule(operation: &dyn Any, operands: &[Format]) -> Option<PairRule> {
    let (last, input, _) = last_of(operation)?;
    let is_simple = |operand: &Format| {
        operand.layout == Layout::Number
            || (operand.elem == Elem::F32 && operand.layout == Layout::Contiguous)
    };
    // The limit is a number, and everything else is in memory.
    let numbers = usize::from(last != Last::GeluBackward);
    let has_numbers =
        operands.iter().rev().take_while(|x| x.layout == Layout::Number).count() == numbers;
    (has_numbers && operands.iter().all(is_simple)).then_some(PairRule {
        input,
        writes_between: false,
        join,
    })
}

fn join(before: Half, after: Half) -> Option<Pair> {
    let (last, _, old) = last_of(after.kernel.loops()?.operation())?;
    let &[count] = after.words else { return None };
    let limit = match *after.floats {
        [limit] => limit,
        [] => 0.0,
        _ => return None,
    };
    KERNELS.iter().find_map(|add| add(before, LastStep { last, limit, count, old }))
}
