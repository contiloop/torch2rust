// SPDX-License-Identifier: BSD-3-Clause

//! A last step that special kernels can do for each element of their output before they write it: `relu`, or
//! the gradient of `relu` in the backward pass.
//!
//! These follow products and convolutions in most networks, and on their own they read and write all of the
//! output once more. [`rule`] tells [`crate::joining`] that such an elementwise command can become the last
//! step of the kernel before it. That kernel takes the step in [`finish`], and says in a function for
//! [`KERNELS`] how its command changes.

use super::activation::{Threshold, threshold_backward};
use super::elem::Elem;
use super::loops::{Format, Layout};
use super::tensor_compare_kernels::{Compare, at_least};
use super::{convolution_kernels, linear_algebra, pooling_kernels};
use crate::joining::{Half, Pair, PairRule};
use cubecl::prelude::*;
use std::any::Any;

/// What happens to an element before it is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Last {
    Nothing,
    /// `relu`, or any other lower limit.
    ClampMin,
    /// The gradient of `relu`. The buffer `old` has the input of `relu` or its output.
    ThresholdBackward,
}

/// Takes the last step for an element. `place` is its place in `old`.
#[cube]
pub(super) fn finish(
    value: f32,
    old: &[f32],
    place: u32,
    limit: f32,
    #[comptime] last: Last,
) -> f32 {
    if comptime!(last == Last::ClampMin) {
        at_least::<f32>(value, limit)
    } else if comptime!(last == Last::ThresholdBackward) {
        threshold_backward::<f32>(old[place as usize], value, limit)
    } else {
        value
    }
}

/// An elementwise command that can be a last step. It goes through the memory of its operands from the
/// start to the end.
#[derive(Debug, Clone, Copy)]
pub(super) struct LastStep {
    pub last: Last,
    pub limit: f32,
    /// The number of its elements.
    pub count: u32,
}

/// The kernels that can take a last step. Each function returns the command for both, or `None` if the
/// command before is of another kernel or writes other elements. The first buffer of the other command is
/// its output, and for [`Last::ThresholdBackward`] the second one is `old`.
const KERNELS: [fn(Half, LastStep) -> Option<Pair>; 3] = [
    linear_algebra::add_last_step,
    convolution_kernels::add_last_step,
    pooling_kernels::add_last_step,
];

/// The step for an operation, and which of the buffers of the operation has the result before it.
fn last_of(operation: &dyn Any) -> Option<(Last, u8)> {
    if operation.downcast_ref() == Some(&Compare::ClampMin) {
        Some((Last::ClampMin, 1))
    } else if operation.downcast_ref() == Some(&Threshold::Backward) {
        Some((Last::ThresholdBackward, 2))
    } else {
        None
    }
}

/// For the elementwise kernels that can be a last step, the rule for that.
pub(super) fn rule(operation: &dyn Any, operands: &[Format]) -> Option<PairRule> {
    let input = last_of(operation)?.1;
    let is_simple = |operand: &Format| {
        operand.layout == Layout::Number
            || (operand.elem == Elem::F32 && operand.layout == Layout::Contiguous)
    };
    let is_constant = operands.last()?.layout == Layout::Number;
    (is_constant && operands.iter().all(is_simple)).then_some(PairRule {
        input,
        writes_between: false,
        join,
    })
}

fn join(before: Half, after: Half) -> Option<Pair> {
    let (last, _) = last_of(after.kernel.loops()?.operation())?;
    let (&[limit], &[count]) = (after.floats, after.words) else { return None };
    KERNELS.iter().find_map(|add| add(before, LastStep { last, limit, count }))
}
