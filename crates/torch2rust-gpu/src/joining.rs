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
//! # When a kernel is compiled
//!
//! Compiling takes longer than thousands of joined commands save. So a combination runs as separate
//! kernels until it has come up [`MIN_SEEN`] times, and a thread compiles it meanwhile. There is a limit
//! for the number of combinations, beyond which new ones stay separate.

use crate::command::{Command, KeyHasher, PackedNumbers, ProgramId, pack};
use crate::memory::Hold;
use crate::native::loops::{Format, JoinedLoops, Layout, LoopKernel, Place, Step, UNITS};
use crate::stream::{Bound, Call, CommandStream};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};
use torch2rust_c10::{Access, Result, torch_check};

/// How many commands wait at most. The sets of commands below have a bit for each.
pub(crate) const MAX_WAITING: usize = 16;
type Set = u32;

/// Metal has 31 buffers for a kernel, of which one is for the numbers.
const MAX_PLACES: usize = 30;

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
    /// As `On`, but every new combination is compiled at once, without a limit, and the program waits for
    /// it. For tests, so a kernel that does not compile is a panic. With `On`, the commands stay separate
    /// then.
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

/// Memory that a waiting command uses.
#[derive(Debug)]
struct Operand {
    hold: Hold,
    /// From the lowest element to the highest, or to the end of the block if nobody knows.
    bytes: Range<usize>,
    access: Access,
    /// See [`crate::command::Binding`].
    count: u32,
    /// For an elementwise command the format and the first of the strides among the numbers.
    format: Option<(Format, u8)>,
}

/// What an elementwise command does.
#[derive(Debug, Clone, Copy)]
struct Loops {
    /// The first operands are outputs.
    outputs: u8,
    reads_outputs: bool,
    rank: u8,
}

/// A command that waits, with everything that it needs to run on its own.
#[derive(Debug)]
pub(crate) struct Waiting {
    program: ProgramId,
    groups: [u32; 3],
    operands: SmallVec<[Operand; 6]>,
    floats: SmallVec<[f32; 4]>,
    longs: SmallVec<[i64; 2]>,
    words: SmallVec<[u32; 24]>,
    /// `None` for a command of another kind, which is never joined.
    loops: Option<Loops>,
}

impl Waiting {
    pub fn new(command: Command, program: ProgramId) -> Result<Waiting> {
        let mut operands: SmallVec<[Operand; 6]> = SmallVec::new();
        for binding in &command.buffers {
            let hold = Hold::new(binding.memory)?;
            let nbytes = hold.block.nbytes();
            torch_check!(binding.offset <= nbytes, "a tensor starts outside its memory");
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
        };
        if let Some(kernel) = command.kernel.loops() {
            waiting.describe_loops(kernel);
        }
        Ok(waiting)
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

    /// Whether the command computes elements from those that another one computed.
    pub fn continues(&self, before: &Waiting) -> bool {
        let is_read = |output: &Operand| {
            self.operands[self.inputs()].iter().any(|input| input.hold.is_same_owner(&output.hold))
        };
        self.loops.is_some()
            && before.loops.is_some()
            && before.outputs().any(|(_, output)| is_read(output))
    }

    /// The number of elements that an elementwise command computes, and the sizes of all dimensions but
    /// the outermost.
    fn sizes(&self, loops: Loops) -> &[u32] {
        &self.words[..loops.rank.into()]
    }

    fn strides(&self, (format, first): (Format, u8), loops: Loops) -> &[u32] {
        &self.words[first.into()..][..format.num_strides(loops.rank.into())]
    }

    /// The numbers of the operands that are read.
    fn inputs(&self) -> Range<usize> {
        let first = match self.loops {
            Some(Loops { outputs, reads_outputs: false, .. }) => outputs.into(),
            _ => 0,
        };
        first..self.operands.len()
    }

    fn outputs(&self) -> impl Iterator<Item = (usize, &Operand)> {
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

fn overlap(a: &Operand, b: &Operand) -> bool {
    a.hold.is_same_block(&b.hold) && a.bytes.start < b.bytes.end && b.bytes.start < a.bytes.end
}

/// Whether two elementwise commands could be steps of one kernel if they shared no memory.
fn are_alike(a: &Waiting, b: &Waiting) -> bool {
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
struct Dims {
    count: u32,
    ends: SmallVec<[u32; 6]>,
}

impl Dims {
    fn new(members: &[&Waiting]) -> Option<Dims> {
        let mut all: SmallVec<[u32; 6]> = SmallVec::new();
        for member in members {
            all.extend(ends(member.sizes(member.loops?)));
        }
        all.sort_unstable();
        all.dedup();
        Some(Dims { count: members[0].words[0], ends: all })
    }

    fn rank(&self) -> usize {
        self.ends.len() + 1
    }

    /// The count of the elements, and the sizes of all dimensions but the outermost.
    fn sizes(&self) -> impl Iterator<Item = u32> + '_ {
        let starts = [1].into_iter().chain(self.ends.iter().copied());
        [self.count].into_iter().chain(self.ends.iter().zip(starts).map(|(end, start)| end / start))
    }

    /// The strides of an operand, which has those of its command.
    fn strides(&self, sizes: &[u32], strides: &[u32]) -> SmallVec<[u32; 6]> {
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
type Use<'a> = (&'a Waiting, &'a Operand);

/// Whether both use the same memory in the same place for the same element.
fn is_same_place((a_command, a): Use, (b_command, b): Use) -> bool {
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
fn depend(a: &Waiting, b: &Waiting) -> bool {
    a.operands.iter().any(|x| {
        b.operands
            .iter()
            .any(|y| (x.access == Access::Write || y.access == Access::Write) && overlap(x, y))
    })
}

/// A value: the number of the command that writes it, and of the output.
type Source = (usize, usize);

/// What is known of a value.
#[derive(Debug, Clone, Copy, Default)]
struct Value {
    /// Whether anybody besides the waiting commands may read it.
    is_visible: bool,
    /// The elementwise commands that read it where it was written.
    readers: Set,
    /// Whether another command reads it, or reads it in another way.
    is_needed_in_memory: bool,
}

/// The values of the waiting commands.
struct Values {
    /// For each command those of its outputs, if it is elementwise.
    values: SmallVec<[SmallVec<[Value; 2]>; MAX_WAITING]>,
    /// For each operand of each command the value that it reads where it was written.
    sources: SmallVec<[SmallVec<[Option<Source>; 5]>; MAX_WAITING]>,
}

impl Values {
    fn new(commands: &[Waiting]) -> Values {
        let mut all = Values { values: SmallVec::new(), sources: SmallVec::new() };
        for (i, command) in commands.iter().enumerate() {
            let is_visible = |output: &Operand| {
                let place = (command, output);
                let mut later = commands[i + 1..].iter();
                output.hold.is_owned()
                    && !later.any(|later| {
                        later.outputs().any(|(_, output)| is_same_place((later, output), place))
                    })
            };
            let value = |(_, output)| Value { is_visible: is_visible(output), ..Value::default() };
            let is_elementwise = command.loops.is_some();
            all.values.push(command.outputs().filter(|_| is_elementwise).map(value).collect());
        }
        for (j, command) in commands.iter().enumerate() {
            let mut sources: SmallVec<[Option<Source>; 5]> =
                SmallVec::from_elem(None, command.operands.len());
            for arg in command.inputs() {
                sources[arg] = all.find_source(&commands[..j], (command, &command.operands[arg]));
                if let Some((i, output)) = sources[arg] {
                    all.values[i][output].readers |= 1 << j;
                }
            }
            all.sources.push(sources);
        }
        all
    }

    /// The value at the place of an input, if an elementwise command wrote it exactly there. Everything
    /// else that the input may read has to be in memory.
    fn find_source(&mut self, before: &[Waiting], input: Use) -> Option<Source> {
        let mut is_partial = false;
        for (i, command) in before.iter().enumerate().rev() {
            for (output, operand) in command.outputs() {
                // What an earlier owner of the block wrote is no concern of this one.
                if !operand.hold.is_same_owner(&input.1.hold) || !overlap(operand, input.1) {
                    continue;
                }
                if !is_partial && is_same_place((command, operand), input) {
                    return Some((i, output));
                }
                is_partial = true;
                if let Some(value) = self.values[i].get_mut(output) {
                    value.is_needed_in_memory = true;
                }
            }
        }
        None
    }

    /// Which commands belong together, as a number for each, because one reads what the other wrote and
    /// nobody else sees it.
    fn components(&self, commands: &[Waiting]) -> SmallVec<[usize; MAX_WAITING]> {
        let mut components: SmallVec<[usize; MAX_WAITING]> = (0..commands.len()).collect();
        for (j, sources) in self.sources.iter().enumerate() {
            for (i, output) in sources.iter().flatten() {
                if !self.values[*i][*output].is_visible && are_alike(&commands[*i], &commands[j]) {
                    let (from, to) = (components[j], components[*i]);
                    components.iter_mut().filter(|x| **x == from).for_each(|x| *x = to);
                }
            }
        }
        components
    }

    /// Whether these commands belong together without the help of others.
    fn connect(&self, members: &Members) -> bool {
        let mut reached: Set = 1 << members[0];
        // Each round reaches at least one more command, or none that is new.
        for _ in 1..members.len() {
            for member in members {
                for (source, _) in self.sources[usize::from(*member)].iter().flatten() {
                    let both = 1 << member | 1 << source;
                    if members.contains(&(*source as u8)) && reached & both != 0 {
                        reached |= both;
                    }
                }
            }
        }
        reached.count_ones() as usize == members.len()
    }

    /// Whether the last elements for a place have to be written to memory by a kernel.
    fn is_stored(&self, (command, output): Source, kernel: Set) -> bool {
        let value = self.values[command][output];
        // A value that nobody reads is written nevertheless. Whoever measures an operator without using
        // its result expects that it runs.
        value.is_visible
            || value.is_needed_in_memory
            || value.readers & !kernel != 0
            || value.readers == 0
    }

    /// Whether the kernel keeps in registers what a command reads or writes. All that read the value have
    /// to come before the command for which this is asked.
    fn is_passed_on(&self, (command, arg): (usize, usize), is_output: bool, kernel: Set) -> bool {
        let source = if is_output { Some((command, arg)) } else { self.sources[command][arg] };
        source.is_some_and(|source| kernel & 1 << source.0 != 0 && !self.is_stored(source, kernel))
    }

    /// Whether a command can be the last step of a kernel.
    fn fits(&self, commands: &[Waiting], kernel: &Members, j: usize) -> bool {
        let command = &commands[j];
        let set = set_of(kernel);
        let sees_visible = self.sources[j]
            .iter()
            .flatten()
            .any(|(i, output)| set & 1 << i != 0 && self.values[*i][*output].is_visible);
        if sees_visible {
            return false;
        }
        kernel.iter().map(|i| usize::from(*i)).all(|i| {
            are_alike(&commands[i], command)
                && commands[i].operands.iter().enumerate().all(|(arg, x)| {
                    let is_output = x.access == Access::Write;
                    command.operands.iter().all(|y| {
                        let is_harmless = !is_output && y.access != Access::Write;
                        is_harmless
                            || !overlap(x, y)
                            || is_same_place((&commands[i], x), (command, y))
                            || self.is_passed_on((i, arg), is_output, set)
                    })
                })
        })
    }
}

fn set_of(members: &Members) -> Set {
    members.iter().fold(0, |set, member| set | 1 << member)
}

/// It holds for the whole process, because only tests and measurements change it.
static JOINING: AtomicU8 = AtomicU8::new(Joining::On as u8);

/// Decides whether the commands from now on are joined. Commands that wait already may still be.
pub fn set_joining(joining: Joining) {
    JOINING.store(joining as u8, Ordering::Relaxed);
}

/// The commands of one kernel in their order, as numbers.
type Members = SmallVec<[u8; 8]>;

/// Divides the commands among kernels, or returns `None` if each needs its own. The kernels are in an
/// order that keeps that of the commands wherever it matters.
fn plan(commands: &[Waiting]) -> Option<(Vec<Members>, Values)> {
    if commands.len() < 2 {
        return None;
    }
    let values = Values::new(commands);
    let components = values.components(commands);
    if components.iter().enumerate().all(|(i, component)| i == *component) {
        return None;
    }
    let mut kernels: Vec<Members> = Vec::new();
    for (j, command) in commands.iter().enumerate() {
        let mut home = None;
        for (number, kernel) in kernels.iter().enumerate().rev() {
            if components[usize::from(kernel[0])] == components[j]
                && values.fits(commands, kernel, j)
                && Places::new(commands, kernel.iter().copied().chain([j as u8])).has_room()
            {
                home = Some(number);
                break;
            }
            if kernel.iter().any(|i| depend(&commands[usize::from(*i)], command)) {
                break;
            }
        }
        match home {
            Some(number) => kernels[number].push(j as u8),
            None => kernels.push(SmallVec::from_slice(&[j as u8])),
        }
    }
    // Two commands can belong together through a third one that did not fit into their kernel.
    let mut connected = Vec::new();
    for members in kernels {
        if values.connect(&members) {
            connected.push(members);
        } else {
            connected.extend(members.iter().map(|member| SmallVec::from_slice(&[*member])));
        }
    }
    connected.iter().any(|members| members.len() > 1).then_some((connected, values))
}

/// The different places that the operands of some commands use.
#[derive(Debug)]
pub(crate) struct Places {
    /// The first operand for each place, as the command and the operand.
    first: SmallVec<[(u8, u8); 8]>,
    /// For each command the places of its operands.
    of_operands: SmallVec<[SmallVec<[u8; 5]>; 8]>,
}

impl Places {
    fn new(commands: &[Waiting], members: impl Iterator<Item = u8>) -> Places {
        let mut first: SmallVec<[(u8, u8); 8]> = SmallVec::new();
        let mut of_operands = SmallVec::new();
        for member in members {
            let command = &commands[usize::from(member)];
            let mut own = SmallVec::new();
            for (arg, operand) in command.operands.iter().enumerate() {
                let is_known = |(i, arg): &(u8, u8)| {
                    let other = &commands[usize::from(*i)];
                    is_same_place((other, &other.operands[usize::from(*arg)]), (command, operand))
                };
                let place = first.iter().position(is_known).unwrap_or_else(|| {
                    first.push((member, arg as u8));
                    first.len() - 1
                });
                own.push(place as u8);
            }
            of_operands.push(own);
        }
        Places { first, of_operands }
    }

    fn has_room(&self) -> bool {
        self.first.len() <= MAX_PLACES
    }

    /// What the kernel does with each place.
    fn describe(&self, commands: &[Waiting], members: &Members, values: &Values) -> Vec<Place> {
        let kernel = set_of(members);
        let place = |(number, (first, arg)): (usize, &(u8, u8))| {
            let command = &commands[usize::from(*first)];
            let (format, _) = command.operands[usize::from(*arg)].format.expect("it is a step");
            // The first command that uses the place may read what was there before.
            let index = members.iter().position(|member| member == first).expect("a member");
            let is_loaded = self.of_operands[index][command.inputs()].contains(&(number as u8));
            let mut last = None;
            for (member, places) in members.iter().zip(&self.of_operands) {
                let member = usize::from(*member);
                for (output, _) in commands[member].outputs() {
                    if usize::from(places[output]) == number {
                        last = Some((member, output));
                    }
                }
            }
            let is_stored = last.is_some_and(|value| values.is_stored(value, kernel));
            Place { format, is_in_memory: is_loaded || is_stored, is_stored }
        };
        self.first.iter().enumerate().map(place).collect()
    }
}

/// Names a combination of commands: the number of dimensions, the program of each member with the places
/// of its operands, and what happens to each place. The rest follows from the programs.
type Key = SmallVec<[u32; 40]>;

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

    pub fn encode_alone(&mut self, call: &Call, stream: &mut dyn CommandStream) -> Result<()> {
        self.counts.commands += 1;
        self.counts.encoded += 1;
        stream.encode(call)
    }

    /// Encodes all commands. Goes on after an error and returns the first.
    pub fn encode(&mut self, commands: &[Waiting], stream: &mut dyn CommandStream) -> Result<()> {
        let mut result = Ok(());
        let mut keep = |next: Result<()>| {
            if result.is_ok() {
                result = next;
            }
        };
        let Some((kernels, values)) = plan(commands) else {
            commands.iter().for_each(|command| keep(self.encode_alone(&command.call(), stream)));
            return result;
        };
        self.take_compiled(stream);
        for members in &kernels {
            if let Some(call) = self.join(commands, members, &values, stream) {
                self.counts.commands += members.len() as u64;
                self.counts.joined += members.len() as u64;
                self.counts.encoded += 1;
                keep(stream.encode(&call));
                continue;
            }
            for member in members {
                keep(self.encode_alone(&commands[usize::from(*member)].call(), stream));
            }
        }
        result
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
        let program = self.program(&members, &places, &kinds, dims.rank(), stream)?;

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

    fn program(
        &mut self,
        members: &[&Waiting],
        places: &Places,
        kinds: &[Place],
        rank: usize,
        stream: &mut dyn CommandStream,
    ) -> Option<ProgramId> {
        let mut key = Key::new();
        key.push(rank as u32);
        for (command, places) in members.iter().zip(&places.of_operands) {
            key.push(command.program.0);
            key.extend(places.iter().map(|place| u32::from(*place)));
        }
        let bits = |place: &Place| u32::from(place.is_in_memory) | u32::from(place.is_stored) << 1;
        key.extend(kinds.iter().map(bits));

        let at_once = JOINING.load(Ordering::Relaxed) == Joining::AtOnce as u8;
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
        let step = |(command, places): (&&Waiting, &SmallVec<[u8; 5]>)| Step {
            kernel: stream.kernel(command.program),
            places: places.clone(),
        };
        let kernel = JoinedLoops {
            steps: members.iter().zip(&places.of_operands).map(step).collect(),
            places: kinds.to_vec(),
            rank: rank as u8,
        };
        let kernel = crate::command::AnyKernel::to_shared(&kernel);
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
