// SPDX-License-Identifier: BSD-3-Clause

//! Finds the elementwise commands that become one kernel. The [module above](super) says when.

use super::MAX_WAITING;
use super::waiting::{Operand, Use, Waiting, are_alike, depend, is_same_place, overlap};
use crate::native::loops::Place;
use smallvec::SmallVec;
use torch2rust_c10::Access;

/// Some of the waiting commands, with a bit for each.
type Set = u32;

/// Metal has 31 buffers for a kernel, of which one is for the numbers.
const MAX_PLACES: usize = 30;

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
pub(super) struct Values {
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

/// The commands of one kernel in their order, as numbers.
pub(super) type Members = SmallVec<[u8; 8]>;

/// Divides the commands among kernels, or returns `None` if each needs its own. The kernels are in an
/// order that keeps that of the commands wherever it matters.
pub(super) fn plan(commands: &[Waiting]) -> Option<(Vec<Members>, Values)> {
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
pub(super) struct Places {
    /// The first operand for each place, as the command and the operand.
    pub first: SmallVec<[(u8, u8); 8]>,
    /// For each command the places of its operands.
    pub of_operands: SmallVec<[SmallVec<[u8; 5]>; 8]>,
}

impl Places {
    pub fn new(commands: &[Waiting], members: impl Iterator<Item = u8>) -> Places {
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
    pub fn describe(&self, commands: &[Waiting], members: &Members, values: &Values) -> Vec<Place> {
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
