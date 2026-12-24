// SPDX-License-Identifier: BSD-3-Clause

//! Two commands of special kernels for which there is another kernel that does both.
//!
//! A kernel names the command before it that it knows how to continue ([`PairRule`]). The kernel for
//! both either leaves out the result in between, for which the rules of the [module above](super) hold.
//! Or it writes that as well. This is only for commands that are one operator in the original, such as
//! `cross_entropy_loss` ([`torch2rust_aten::Backend::begin_composite`]).
//!
//! An operator can compute a large result with several commands, each of which writes a [`Part`]. Then the
//! second command is divided among them.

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
    /// What it computes of the result.
    pub part: Part,
}

/// A part of a result that has `all` pieces of any kind: those from `first` up to the one before `end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Part {
    pub first: u32,
    pub end: u32,
    pub all: u32,
}

impl Part {
    pub const ALL: Part = Part { first: 0, end: 1, all: 1 };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Before,
    After,
}

/// The commands that a waiting one can be joined with.
#[derive(Debug)]
pub(super) struct Partners {
    /// All that write its input, the last one first.
    pub before: SmallVec<[usize; 4]>,
    /// Whether the second command moves to the places of the first ones. Otherwise there is a single first
    /// one, which moves to the place of the second.
    pub moves_up: bool,
}

/// Finds the partners of a command as the rules and the memory allow it.
pub(super) fn find_partners(commands: &[Waiting], after: usize) -> Option<Partners> {
    let command = &commands[after];
    let rule = command.pair_rule?;
    let input = &command.operands[usize::from(rule.input)];
    let is_input = |(_, output): &(usize, &Operand)| overlap(output, input);
    let mut before: SmallVec<[usize; 4]> =
        (0..after).rev().filter(|i| commands[*i].outputs().any(|x| is_input(&x))).collect();
    if rule.writes_between {
        before.truncate(1);
    }
    for i in &before {
        let (_, between) = commands[*i].outputs().find(is_input)?;
        if !between.hold.is_same_owner(&input.hold) || between.bytes.start != input.bytes.start {
            return None;
        }
    }
    let last = &commands[*before.first()?];
    if rule.writes_between {
        if command.composite == 0 || command.composite != last.composite {
            return None;
        }
    } else {
        let is_read = |(i, other): (usize, &Waiting)| {
            i != after
                && !before.contains(&i)
                && other
                    .operands
                    .iter()
                    .any(|x| x.hold.is_same_owner(&input.hold) && overlap(x, input))
        };
        // An elementwise command can write its result to the place of its input.
        let is_replaced = command.loops.is_some()
            && command.outputs().any(|(_, output)| {
                output.hold.is_same_owner(&input.hold) && output.bytes.start == input.bytes.start
            });
        let is_visible = input.hold.is_owned() && !is_replaced;
        if is_visible || commands.iter().enumerate().any(is_read) {
            return None;
        }
    }
    // One of the two moves past the commands between them.
    let first = *before.last()?;
    let others = |from: usize| {
        let between = (from + 1..after).filter(|i| !before.contains(i));
        between.map(|i| &commands[i])
    };
    let moves_up = !others(first).any(|other| depend(command, other));
    if !moves_up && (before.len() > 1 || others(first).any(|other| depend(last, other))) {
        return None;
    }
    // Their threads would work at the same time, so they must not write what the other one uses. How the
    // second one uses the result in between is up to the rule.
    let collide = |x: &Operand, y: &Operand| {
        let is_between = [x, y].iter().all(|x| x.hold.is_same_owner(&input.hold));
        (x.access == Access::Write || y.access == Access::Write) && overlap(x, y) && !is_between
    };
    let collides = |i: &usize| {
        commands[*i].operands.iter().any(|x| command.operands.iter().any(|y| collide(x, y)))
    };
    (!before.iter().any(collides)).then_some(Partners { before, moves_up })
}
