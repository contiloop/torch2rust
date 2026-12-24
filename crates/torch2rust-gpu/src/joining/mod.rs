// SPDX-License-Identifier: BSD-3-Clause

//! Which waiting commands become one kernel.
//!
//! Commands wait in the [`crate::stream::Queue`] for a moment before they are encoded. By then the
//! program has often dropped the tensors in between, such as `x * 2` in `(x * 2 + 1).relu()`. [`plan`]
//! finds such chains of elementwise commands, and one kernel ([`JoinedLoops`]) computes them without
//! writing what nobody reads.
//!
//! # When commands are joined
//!
//! A *value* is what an elementwise command writes to one output. Two commands are joined only if one
//! reads a value of the other that nobody but waiting commands can see any more, for one of two reasons:
//!
//! - The owner of its memory is gone ([`Hold::is_owned`]). A tensor, a view, a saved variable of
//!   autograd, `grad` and whatever a hook kept all own the storage, so none of them exists then. The
//!   program cannot get to the memory again, except as the memory of a new tensor.
//! - A later waiting command overwrites all of it, as the second one in `x.add_(1).mul_(2)`. To read the
//!   memory in between, the program would have had to encode the waiting commands.
//!
//! This is looked at when the commands are encoded, under the lock of the queue. No command can come
//! between them meanwhile, and an owner that is gone never comes back. If it goes a moment later, the
//! value is written for nobody, which does no harm.
//!
//! If a value can be seen, its command and those that read it stay apart. That is always so for a tensor
//! with a hook or `retain_grad` ([`torch2rust_aten::Backend::observe`]).
//!
//! # Why the result is the same
//!
//! One thread computes one element in all steps. So the steps must use every memory that they share, and
//! that one of them writes, at the same place for the same element: the same start, strides and type.
//! Everything else keeps the commands apart, such as a shifted view. Then what a thread writes is read
//! by no other, and the order of the steps is that of the commands. Only a value that the kernel keeps in
//! registers may share a block with something else, because it never gets to the memory.
//!
//! Commands of different kernels keep their order wherever they share memory. A command moves to an
//! earlier kernel only past commands with which it shares none.
//!
//! # Other kernels
//!
//! Some special kernels can be joined in pairs as well ([`pairs`]).
//!
//! # When a kernel is compiled
//!
//! Compiling takes longer than thousands of joined commands save. So a combination runs as separate
//! kernels until it has come up [`MIN_SEEN`] times, and a thread compiles it meanwhile. There is a limit
//! for the number of combinations, beyond which new ones stay separate.

mod pairs;
mod plan;
mod waiting;

pub(crate) use pairs::{Half, Pair, PairRule, Part, Side};
pub(crate) use waiting::Waiting;

use crate::command::{AnyKernel as _, KeyHasher, PackedNumbers, ProgramId, SharedKernel, pack};
use crate::native::loops::{JoinedLoops, Layout, Place, Step, UNITS};
use crate::stream::{Bound, Call, CommandStream};
use pairs::{Partners, find_partners};
use plan::{Members, Places, Values, plan};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU8, Ordering};
use torch2rust_c10::{Access, Result};
use waiting::Dims;

/// How many commands wait at most.
pub(crate) const MAX_WAITING: usize = 16;

/// How many commands of one operator can wait together ([`crate::stream::Queue::expect`]). With the one after
/// them, there is a bit for each in [`plan`].
pub(crate) const MAX_EXPECTED: usize = 31;

/// How often a combination runs as separate kernels before it is compiled.
const MIN_SEEN: u32 = 4;
/// How many combinations are compiled at most.
const MAX_COMPILED: usize = 256;
/// How many combinations that are not compiled are remembered at most.
const MAX_COUNTED: usize = 4096;

/// Whether waiting commands are joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Joining {
    /// Every command is encoded on its own.
    Off,
    /// Commands are joined when their kernel is ready. It is compiled in the background.
    On,
    /// For tests: what is joined depends only on the program. Every new combination is compiled at once,
    /// without a limit, and a GPU that has nothing to do does not get commands earlier. If a kernel does
    /// not compile, this is a panic. With `On`, the commands stay separate then.
    AtOnce,
}

/// What happened to the commands since the start of the program.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommandCounts {
    /// The commands of all operators.
    pub commands: u64,
    /// Those that ran in a kernel together with others.
    pub joined: u64,
    /// What the GPU got: commands that ran on their own, and one for each joined kernel.
    pub encoded: u64,
    /// The combinations of commands for which a kernel was compiled.
    pub combinations: u64,
}

/// It holds for the whole process, because only tests and measurements change it.
static JOINING: AtomicU8 = AtomicU8::new(Joining::On as u8);

/// Decides whether the commands from now on are joined. Commands that wait already may still be.
pub fn set_joining(joining: Joining) {
    JOINING.store(joining as u8, Ordering::Relaxed);
}

/// Names a combination of commands: the number of dimensions, the program of each member with the places
/// of its operands, and what happens to each place. The rest follows from the programs.
type Key = SmallVec<[u32; 40]>;

/// Begins the key of a pair in place of the number of dimensions.
const PAIR: u32 = 0;

#[derive(Debug, Clone, Copy)]
enum Combination {
    /// It came up so many times.
    Seen(u32),
    Compiling,
    Ready(ProgramId),
    /// The commands stay separate.
    Failed,
}

/// Encodes waiting commands, joined where that is possible.
#[derive(Debug, Default)]
pub(crate) struct Joiner {
    combinations: HashMap<Key, Combination, BuildHasherDefault<KeyHasher>>,
    /// The combinations that are compiled at the moment.
    compiling: Vec<Key>,
    /// How many combinations are compiled or will be.
    num_compiled: usize,
    pub counts: CommandCounts,
}

impl Joiner {
    pub fn is_on() -> bool {
        JOINING.load(Ordering::Relaxed) != Joining::Off as u8
    }

    pub fn is_at_once() -> bool {
        JOINING.load(Ordering::Relaxed) == Joining::AtOnce as u8
    }

    /// Counts a command that goes to the stream directly.
    pub fn count_direct(&mut self) {
        self.counts.commands += 1;
        self.counts.encoded += 1;
    }

    /// Encodes all commands. Goes on after an error and returns the first.
    pub fn encode(
        &mut self,
        commands: &mut Vec<Waiting>,
        stream: &mut dyn CommandStream,
    ) -> Result<()> {
        self.take_compiled(stream);
        self.join_pairs(commands, stream);
        let commands = &commands[..];
        let mut result = Ok(());
        let mut keep = |next: Result<()>| {
            if result.is_ok() {
                result = next;
            }
        };
        let Some((kernels, values)) = plan(commands) else {
            for command in commands {
                keep(self.encode_one(&command.call(), command.num_commands, stream));
            }
            return result;
        };
        for members in &kernels {
            if let Some(call) = self.join(commands, members, &values, stream) {
                keep(self.encode_one(&call, members.len() as u32, stream));
                continue;
            }
            for member in members {
                let command = &commands[usize::from(*member)];
                keep(self.encode_one(&command.call(), command.num_commands, stream));
            }
        }
        result
    }

    fn encode_one(
        &mut self,
        call: &Call,
        num_commands: u32,
        stream: &mut dyn CommandStream,
    ) -> Result<()> {
        self.counts.commands += u64::from(num_commands);
        if num_commands > 1 {
            self.counts.joined += u64::from(num_commands);
        }
        self.counts.encoded += 1;
        stream.encode(call)
    }

    /// Replaces pairs by one command each, if its kernel is ready.
    fn join_pairs(&mut self, commands: &mut Vec<Waiting>, stream: &mut dyn CommandStream) {
        let mut after = 1;
        while after < commands.len() {
            let joined = find_partners(commands, after).and_then(|partners| {
                let joined = self.join_partners(commands, &partners.before, after, stream)?;
                Some((partners, joined))
            });
            let Some((Partners { before, moves_up }, mut joined)) = joined else {
                after += 1;
                continue;
            };
            if moves_up {
                for (command, place) in joined.into_iter().zip(before) {
                    commands[place] = command;
                }
                commands.remove(after);
            } else {
                commands[after] = joined.remove(0);
                commands.remove(before[0]);
            }
        }
    }

    /// The commands that take the places of those before a command, the last one first. Together they
    /// compute its whole result.
    fn join_partners(
        &mut self,
        commands: &[Waiting],
        before: &[usize],
        after: usize,
        stream: &mut dyn CommandStream,
    ) -> Option<SmallVec<[Waiting; 1]>> {
        let after = &commands[after];
        let mut joined = SmallVec::new();
        let mut rest = None;
        for before in before {
            let before = &commands[*before];
            let kernels = [stream.kernel(before.program), stream.kernel(after.program)];
            let join = after.pair_rule?.join;
            let pair = join(before.half(&*kernels[0]), after.half(&*kernels[1]))?;
            let Part { first, end, all } = pair.part;
            if rest.unwrap_or((all, all)) != (end, all) {
                return None;
            }
            let key = Key::from_slice(&[PAIR, before.program.0, after.program.0]);
            let program = self.program(key, |_| pair.kernel.clone(), stream)?;
            // The second command counts once.
            let count = if rest.is_none() { after.num_commands } else { 0 };
            joined.push(Waiting::pair(before, after, pair, program, count));
            rest = Some((first, all));
            if first == 0 {
                return Some(joined);
            }
        }
        None
    }

    /// The call of the kernel for several commands, if it is ready.
    fn join<'a>(
        &mut self,
        commands: &'a [Waiting],
        members: &Members,
        values: &Values,
        stream: &mut dyn CommandStream,
    ) -> Option<Call<'a>> {
        if members.len() < 2 {
            return None;
        }
        let places = Places::new(commands, members.iter().copied());
        let kinds = places.describe(commands, members, values);
        let members: SmallVec<[&Waiting; 8]> =
            members.iter().map(|i| &commands[usize::from(*i)]).collect();
        let dims = Dims::new(&members)?;
        let mut key = Key::from_slice(&[dims.rank() as u32]);
        for (command, places) in members.iter().zip(&places.of_operands) {
            key.push(command.program.0);
            key.extend(places.iter().map(|place| u32::from(*place)));
        }
        let bits = |place: &Place| u32::from(place.is_in_memory) | u32::from(place.is_stored) << 1;
        key.extend(kinds.iter().map(bits));
        let kernel = |stream: &dyn CommandStream| {
            let step = |(command, places): (&&Waiting, &SmallVec<[u8; 5]>)| Step {
                kernel: stream.kernel(command.program),
                places: places.clone(),
            };
            let steps = members.iter().zip(&places.of_operands).map(step).collect();
            JoinedLoops { steps, places: kinds.clone(), rank: dims.rank() as u8 }.to_shared()
        };
        let program = self.program(key, kernel, stream)?;

        let (mut floats, mut longs) = (SmallVec::<[f32; 8]>::new(), SmallVec::<[i64; 4]>::new());
        for command in &members {
            floats.extend_from_slice(&command.floats);
            longs.extend_from_slice(&command.longs);
        }
        let mut words: SmallVec<[u32; 24]> = dims.sizes().collect();
        let mut buffers = SmallVec::new();
        for ((command, arg), place) in places.first.iter().zip(&kinds) {
            if !place.is_in_memory {
                continue;
            }
            let command = &commands[usize::from(*command)];
            let operand = &command.operands[usize::from(*arg)];
            if let Layout::Strided { .. } = place.format.layout {
                let loops = command.loops?;
                let strides = command.strides(operand.format?, loops);
                words.extend(dims.strides(command.sizes(loops), strides));
            }
            let access = if place.is_stored { Access::Write } else { Access::Read };
            let offset = operand.bytes.start;
            buffers.push(Bound { block: &*operand.hold.block, offset, access });
        }
        let numbers: PackedNumbers =
            pack(&floats, &longs, &words, buffers.iter().map(|_| dims.count));
        Some(Call { program, groups: [dims.count.div_ceil(UNITS), 1, 1], buffers, numbers })
    }

    /// The program of a combination, if it is ready. If the combination has come up often enough, its
    /// kernel is compiled.
    fn program(
        &mut self,
        key: Key,
        kernel: impl FnOnce(&dyn CommandStream) -> SharedKernel,
        stream: &mut dyn CommandStream,
    ) -> Option<ProgramId> {
        let at_once = Joiner::is_at_once();
        let combination = match self.combinations.get_mut(&key) {
            Some(combination) => combination,
            None => {
                if self.combinations.len() - self.num_compiled >= MAX_COUNTED {
                    self.combinations.retain(|_, other| !matches!(other, Combination::Seen(_)));
                }
                self.combinations.entry(key.clone()).or_insert(Combination::Seen(0))
            }
        };
        let seen = match combination {
            Combination::Ready(program) => return Some(*program),
            Combination::Failed | Combination::Compiling => return None,
            Combination::Seen(seen) => seen,
        };
        *seen += 1;
        if !at_once && (*seen < MIN_SEEN || self.num_compiled >= MAX_COMPILED) {
            return None;
        }
        let kernel = kernel(stream);
        self.num_compiled += 1;
        self.counts.combinations += 1;
        if at_once {
            let program = stream.program(&*kernel).unwrap_or_else(|error| panic!("{error}"));
            *combination = Combination::Ready(program);
            return Some(program);
        }
        *combination = Combination::Compiling;
        self.compiling.push(key);
        stream.compile_ahead(kernel);
        None
    }

    /// Notes which kernels are ready. They come in the order in which they were ordered.
    fn take_compiled(&mut self, stream: &mut dyn CommandStream) {
        while !self.compiling.is_empty() {
            let Some(result) = stream.take_compiled() else { return };
            let key = self.compiling.remove(0);
            // Without the kernel, the commands go on as before.
            let combination = result.map_or(Combination::Failed, Combination::Ready);
            self.combinations.insert(key, combination);
        }
    }
}
