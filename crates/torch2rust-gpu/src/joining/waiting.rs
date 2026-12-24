// SPDX-License-Identifier: BSD-3-Clause

//! A command that waits, and what it has in common with others.

use super::{Half, Pair, PairRule, Side};
use crate::command::{AnyKernel, Command, ProgramId, pack};
use crate::memory::Hold;
use crate::native::loops::{Format, Layout, LoopKernel};
use crate::stream::{Bound, Call};
use smallvec::SmallVec;
use std::ops::Range;
use torch2rust_c10::{Access, Result, torch_check};

/// Memory that a waiting command uses.
#[derive(Debug)]
pub(super) struct Operand {
    pub hold: Hold,
    /// From the lowest element to the highest, or to the end of the block if nobody knows.
    pub bytes: Range<usize>,
    pub access: Access,
    /// See [`crate::command::Binding`].
    count: u32,
    /// For an elementwise command the format and the first of the strides among the numbers.
    pub format: Option<(Format, u8)>,
}

/// What an elementwise command does.
#[derive(Debug, Clone, Copy)]
pub(super) struct Loops {
    /// The first operands are outputs.
    outputs: u8,
    reads_outputs: bool,
    rank: u8,
}

/// A command that waits, with everything that it needs to run on its own.
#[derive(Debug)]
pub(crate) struct Waiting {
    pub(super) program: ProgramId,
    pub(super) groups: [u32; 3],
    pub(super) operands: SmallVec<[Operand; 6]>,
    pub(super) floats: SmallVec<[f32; 4]>,
    pub(super) longs: SmallVec<[i64; 2]>,
    pub(super) words: SmallVec<[u32; 24]>,
    /// `None` for a command of another kind.
    pub(super) loops: Option<Loops>,
    pub(super) pair_rule: Option<PairRule>,
    /// Commands with the same number come from one operator of the original. 0 says that nobody knows.
    pub(super) composite: u32,
    /// How many commands of operators it stands for.
    pub(super) num_commands: u32,
}

impl Waiting {
    /// Counts what the command writes, so call it once.
    pub fn new(command: Command, program: ProgramId, composite: u32) -> Result<Waiting> {
        let mut operands: SmallVec<[Operand; 6]> = SmallVec::new();
        for binding in &command.buffers {
            let hold = Hold::new(binding.memory)?;
            let nbytes = hold.block.nbytes();
            torch_check!(binding.offset <= nbytes, "a tensor starts outside its memory");
            if binding.access == Access::Write {
                hold.block.owners().count_write();
            }
            operands.push(Operand {
                hold,
                bytes: binding.offset..nbytes,
                access: binding.access,
                count: binding.count,
                format: None,
            });
        }
        let mut waiting = Waiting {
            program,
            groups: command.groups,
            operands,
            floats: command.floats,
            longs: command.longs,
            words: command.words,
            loops: None,
            pair_rule: command.kernel.pair_rule(),
            composite,
            num_commands: 1,
        };
        if let Some(kernel) = command.kernel.loops() {
            waiting.describe_loops(kernel);
        }
        Ok(waiting)
    }

    /// What a [`PairRule`] looks at.
    pub(super) fn half<'a>(&'a self, kernel: &'a dyn AnyKernel) -> Half<'a> {
        let Waiting { groups, floats, longs, words, .. } = self;
        Half { kernel, groups: *groups, floats, longs, words }
    }

    /// One command for two, the second of which counts as so many.
    pub(super) fn pair(
        before: &Waiting,
        after: &Waiting,
        pair: Pair,
        program: ProgramId,
        count: u32,
    ) -> Waiting {
        let operand = |(side, number, access): &(Side, u8, Access)| {
            let command = if *side == Side::Before { before } else { after };
            let Operand { hold, bytes, count, .. } = &command.operands[usize::from(*number)];
            let (hold, bytes) = (hold.clone(), bytes.clone());
            Operand { hold, bytes, access: *access, count: *count, format: None }
        };
        Waiting {
            program,
            groups: pair.groups,
            operands: pair.buffers.iter().map(operand).collect(),
            floats: pair.floats,
            longs: pair.longs,
            words: pair.words,
            loops: None,
            pair_rule: None,
            composite: 0,
            num_commands: before.num_commands + count,
        }
    }

    fn describe_loops(&mut self, kernel: &dyn LoopKernel) {
        let (rank, outputs) = (kernel.rank(), kernel.outputs());
        let is_memory = |format: &&Format| format.layout != Layout::Number;
        let formats = || kernel.operands().iter().filter(is_memory);
        // Threads that write to the same place would depend on each other.
        if formats().take(outputs).any(|format| format.layout == Layout::Single) {
            return;
        }
        self.loops = Some(Loops {
            outputs: outputs as u8,
            reads_outputs: kernel.reads_outputs(),
            rank: rank as u8,
        });
        let mut strides = rank;
        for (arg, format) in formats().enumerate() {
            let next = strides + format.num_strides(rank);
            let last = match format.layout {
                Layout::Strided { .. } => self.last_element(&self.words[strides..strides + rank]),
                Layout::Single => 0,
                _ => self.words[0] as usize - 1,
            };
            let operand = &mut self.operands[arg];
            operand.format = Some((*format, strides as u8));
            let start = operand.bytes.start;
            operand.bytes = start..start + (last + 1) * format.elem.nbytes();
            strides = next;
        }
    }

    /// How far the highest element is from the lowest.
    fn last_element(&self, strides: &[u32]) -> usize {
        let sizes = &self.words[1..strides.len()];
        let outermost = self.words[0] / sizes.iter().product::<u32>();
        let sizes = sizes.iter().copied().chain([outermost]);
        let strides = strides.iter().map(|stride| (*stride as i32).unsigned_abs() as usize);
        sizes.zip(strides).map(|(size, stride)| (size as usize - 1) * stride).sum()
    }

    /// Whether the command reads what the other one writes, and one of them is elementwise. Then there may
    /// be a kernel for both.
    pub fn continues(&self, before: &Waiting) -> bool {
        let is_read = |output: &Operand| {
            self.operands[self.inputs()].iter().any(|input| input.hold.is_same_owner(&output.hold))
        };
        (self.loops.is_some() || before.loops.is_some())
            && before.outputs().any(|(_, output)| is_read(output))
    }

    /// Whether a [`PairRule`] could join the command with one that it continues.
    pub fn can_join(&self, before: &Waiting) -> bool {
        self.pair_rule.is_some() && self.continues(before)
    }

    /// The number of elements that an elementwise command computes, and the sizes of all dimensions but
    /// the outermost.
    pub(super) fn sizes(&self, loops: Loops) -> &[u32] {
        &self.words[..loops.rank.into()]
    }

    pub(super) fn strides(&self, (format, first): (Format, u8), loops: Loops) -> &[u32] {
        &self.words[first.into()..][..format.num_strides(loops.rank.into())]
    }

    /// The numbers of the operands that are read.
    pub(super) fn inputs(&self) -> Range<usize> {
        let first = match self.loops {
            Some(Loops { outputs, reads_outputs: false, .. }) => outputs.into(),
            _ => 0,
        };
        first..self.operands.len()
    }

    pub(super) fn outputs(&self) -> impl Iterator<Item = (usize, &Operand)> {
        self.operands.iter().enumerate().filter(|(_, operand)| operand.access == Access::Write)
    }

    pub fn call(&self) -> Call<'_> {
        let mut buffers = SmallVec::new();
        for Operand { hold, bytes, access, .. } in &self.operands {
            buffers.push(Bound { block: &*hold.block, offset: bytes.start, access: *access });
        }
        let counts = self.operands.iter().map(|operand| operand.count);
        Call {
            program: self.program,
            groups: self.groups,
            buffers,
            numbers: pack(&self.floats, &self.longs, &self.words, counts),
        }
    }
}

pub(super) fn overlap(a: &Operand, b: &Operand) -> bool {
    a.hold.is_same_block(&b.hold) && a.bytes.start < b.bytes.end && b.bytes.start < a.bytes.end
}

/// Whether two elementwise commands could be steps of one kernel if they shared no memory.
pub(super) fn are_alike(a: &Waiting, b: &Waiting) -> bool {
    let (Some(a_loops), Some(b_loops)) = (a.loops, b.loops) else { return false };
    let (a, b) = (a.sizes(a_loops), b.sizes(b_loops));
    let fit = |x: u32| ends(b).all(|y| x.is_multiple_of(y) || y.is_multiple_of(x));
    a[0] == b[0] && ends(a).all(fit)
}

/// The number of elements up to the end of each dimension but the outermost, the innermost first. If
/// those of two commands divide each other, there are dimensions that fit both.
fn ends(sizes: &[u32]) -> impl Iterator<Item = u32> + '_ {
    sizes[1..].iter().scan(1, |end, size| {
        *end *= size;
        Some(*end)
    })
}

/// The dimensions of a joined kernel, as the [`ends`] of all but the outermost.
pub(super) struct Dims {
    pub count: u32,
    ends: SmallVec<[u32; 6]>,
}

impl Dims {
    pub fn new(members: &[&Waiting]) -> Option<Dims> {
        let mut all: SmallVec<[u32; 6]> = SmallVec::new();
        for member in members {
            all.extend(ends(member.sizes(member.loops?)));
        }
        all.sort_unstable();
        all.dedup();
        Some(Dims { count: members[0].words[0], ends: all })
    }

    pub fn rank(&self) -> usize {
        self.ends.len() + 1
    }

    /// The count of the elements, and the sizes of all dimensions but the outermost.
    pub fn sizes(&self) -> impl Iterator<Item = u32> + '_ {
        let starts = [1].into_iter().chain(self.ends.iter().copied());
        [self.count].into_iter().chain(self.ends.iter().zip(starts).map(|(end, start)| end / start))
    }

    /// The strides of an operand, which has those of its command.
    pub fn strides(&self, sizes: &[u32], strides: &[u32]) -> SmallVec<[u32; 6]> {
        let starts = [1].into_iter().chain(self.ends.iter().copied());
        let mut result: SmallVec<[u32; 6]> = starts
            .map(|start| {
                // The dimension of the command in which this one begins, and how far inside.
                let before = ends(sizes).take_while(|end| *end <= start);
                let (dim, own_start) = before.fold((0, 1), |(dim, _), end| (dim + 1, end));
                strides[dim].wrapping_mul(start / own_start)
            })
            .collect();
        // A last number says where the operand starts.
        result.extend_from_slice(&strides[sizes.len()..]);
        result
    }
}

/// An operand and its command.
pub(super) type Use<'a> = (&'a Waiting, &'a Operand);

/// Whether both use the same memory in the same place for the same element.
pub(super) fn is_same_place((a_command, a): Use, (b_command, b): Use) -> bool {
    let (Some(a_loops), Some(b_loops)) = (a_command.loops, b_command.loops) else { return false };
    let (Some(a_format), Some(b_format)) = (a.format, b.format) else { return false };
    a.hold.is_same_block(&b.hold)
        && a.bytes == b.bytes
        && a_format.0 == b_format.0
        && a_command.words[0] == b_command.words[0]
        && (!matches!(a_format.0.layout, Layout::Strided { .. })
            || (a_command.sizes(a_loops) == b_command.sizes(b_loops)
                && a_command.strides(a_format, a_loops) == b_command.strides(b_format, b_loops)))
}

/// Whether the order of two commands matters.
pub(super) fn depend(a: &Waiting, b: &Waiting) -> bool {
    a.operands.iter().any(|x| {
        b.operands
            .iter()
            .any(|y| (x.access == Access::Write || y.access == Access::Write) && overlap(x, y))
    })
}
