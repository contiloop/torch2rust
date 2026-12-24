// SPDX-License-Identifier: BSD-3-Clause

//! Two commands of special kernels for which there is another kernel that does both.
//!
//! A kernel names the command before it that it knows how to continue ([`PairRule`]). The kernel for
//! both either leaves out the result in between, for which the rules of the [module above](super) hold.
//! Or it writes that as well. This is only for commands that are one operator in the original, such as
//! `cross_entropy_loss` ([`torch2rust_aten::Backend::begin_composite`]).

use super::waiting::{Operand, Waiting, depend, overlap};
use crate::command::{AnyKernel, SharedKernel};
use smallvec::SmallVec;
use torch2rust_c10::Access;

/// Which command a kernel can continue.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PairRule {
    /// The buffer of the kernel that the other command must have written.
    pub input: u8,
    /// Whether the kernel for both writes the result in between.
    pub writes_between: bool,
    /// Returns `None` if there is no kernel for these two.
    pub join: fn(before: Half, after: Half) -> Option<Pair>,
}

/// One of the two commands, without its memory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Half<'a> {
    pub kernel: &'a dyn AnyKernel,
    pub groups: [u32; 3],
    pub floats: &'a [f32],
    pub longs: &'a [i64],
    pub words: &'a [u32],
}

/// The command for both.
#[derive(Debug)]
pub(crate) struct Pair {
    pub kernel: SharedKernel,
    pub groups: [u32; 3],
    /// Which buffers it takes from the first command, and which from the second.
    pub buffers: SmallVec<[(Side, u8, Access); 8]>,
    pub floats: SmallVec<[f32; 4]>,
    pub longs: SmallVec<[i64; 2]>,
    pub words: SmallVec<[u32; 24]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Before,
    After,
}

/// The command that a waiting one can be joined with, as their rules and the memory allow it.
pub(super) fn find_partner(commands: &[Waiting], after: usize) -> Option<usize> {
    let command = &commands[after];
    let rule = command.pair_rule?;
    let input = &command.operands[usize::from(rule.input)];
    let writes_input = |i: &usize| commands[*i].outputs().any(|(_, output)| overlap(output, input));
    let before = (0..after).rev().find(writes_input)?;
    let (_, between) = commands[before].outputs().find(|(_, output)| overlap(output, input))?;
    if !between.hold.is_same_owner(&input.hold) || between.bytes.start != input.bytes.start {
        return None;
    }
    if rule.writes_between {
        if command.composite == 0 || command.composite != commands[before].composite {
            return None;
        }
    } else {
        let is_read = |(i, other): (usize, &Waiting)| {
            i != before
                && i != after
                && other
                    .operands
                    .iter()
                    .any(|x| x.hold.is_same_owner(&between.hold) && overlap(x, between))
        };
        // An elementwise command can write its result to the place of its input.
        let is_replaced = command.loops.is_some()
            && command.outputs().any(|(_, output)| {
                output.hold.is_same_owner(&between.hold)
                    && output.bytes.start == between.bytes.start
            });
        let is_visible = between.hold.is_owned() && !is_replaced;
        if is_visible || commands.iter().enumerate().any(is_read) {
            return None;
        }
    }
    // The first command moves to the place of the second.
    let is_in_the_way = |other: &Waiting| depend(&commands[before], other);
    if commands[before + 1..after].iter().any(is_in_the_way) {
        return None;
    }
    // Their threads would work at the same time, so they must not write what the other one uses. How the
    // second one uses the result in between is up to the rule.
    let collide = |x: &Operand, y: &Operand| {
        let is_between = [x, y].iter().all(|x| x.hold.is_same_owner(&between.hold));
        (x.access == Access::Write || y.access == Access::Write) && overlap(x, y) && !is_between
    };
    let collides =
        commands[before].operands.iter().any(|x| command.operands.iter().any(|y| collide(x, y)));
    (!collides).then_some(before)
}
