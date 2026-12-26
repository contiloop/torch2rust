// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/graph_task.h (missing: capture hooks, final callbacks, streams, execution order, checkpoints)

//! What a backward pass knows while it runs.

use crate::edge::Edge;
use crate::function::{Node, VariableList};
use crate::input_buffer::InputBuffer;
use smallvec::SmallVec;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;
use std::sync::Arc;

/// Identifies a node by its address. The graph keeps its nodes alive while a pass runs over it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct NodeId(usize);

impl NodeId {
    pub fn of(node: &Arc<dyn Node>) -> NodeId {
        NodeId(Arc::as_ptr(node).addr())
    }
}

/// Spreads addresses, whose lowest bits are all zero, over a table.
#[derive(Default)]
pub(crate) struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("only addresses are hashed");
    }

    fn write_usize(&mut self, address: usize) {
        // The table takes its place from the lowest bits and a tag from the highest.
        self.0 = ((address as u64) >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26);
    }
}

pub(crate) type NodeMap<T> = HashMap<NodeId, T, BuildHasherDefault<AddressHasher>>;

/// A gradient that `grad` returns.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Capture {
    pub input_nr: usize,
    pub output_index: usize,
}

/// What a pass that is limited to some inputs does with a node.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExecInfo {
    pub needed: bool,
    pub captures: SmallVec<[Capture; 1]>,
}

impl ExecInfo {
    pub fn should_execute(&self) -> bool {
        self.needed || !self.captures.is_empty()
    }
}

/// The part that nodes ask for while they are applied.
pub(crate) struct CurrentTask {
    pub multi: RefCell<MultiState>,
    pub recomputed: RefCell<HashMap<usize, Vec<torch2rust_aten::Tensor>>>,
    /// The nodes on the way to the wanted inputs, or `None` when every node runs.
    pub exec_info: Option<RefCell<NodeMap<ExecInfo>>>,
}

thread_local! {
    /// The innermost pass of this thread.
    static CURRENT: RefCell<Option<Rc<CurrentTask>>> = const { RefCell::new(None) };
}

/// Makes a pass the current one until the guard is dropped (`GraphTaskGuard`).
pub(crate) struct GraphTaskGuard(Option<Rc<CurrentTask>>);

impl GraphTaskGuard {
    pub fn new(task: Rc<CurrentTask>) -> GraphTaskGuard {
        GraphTaskGuard(CURRENT.replace(Some(task)))
    }
}

impl Drop for GraphTaskGuard {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}

pub(crate) fn is_needed_by_current_task(node: &Arc<dyn Node>) -> bool {
    with_exec_info(|info| info.get(&NodeId::of(node)).is_some_and(ExecInfo::should_execute))
        .unwrap_or(true)
}

/// Gives access to what the current pass does with each node, if it is limited to some inputs.
pub(crate) fn with_exec_info<R>(f: impl FnOnce(&mut NodeMap<ExecInfo>) -> R) -> Option<R> {
    CURRENT.with_borrow(|task| {
        let info = task.as_ref()?.exec_info.as_ref()?;
        Some(f(&mut info.borrow_mut()))
    })
}

/// A node whose gradients are complete.
pub(crate) struct NodeTask {
    /// The latest node first, and of several with one number the first that became ready.
    priority: (u64, Reverse<u64>),
    pub function: Arc<dyn Node>,
    pub inputs: InputBuffer,
}

impl PartialEq for NodeTask {
    fn eq(&self, other: &NodeTask) -> bool {
        self.priority == other.priority
    }
}

impl Eq for NodeTask {}

impl PartialOrd for NodeTask {
    fn partial_cmp(&self, other: &NodeTask) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NodeTask {
    fn cmp(&self, other: &NodeTask) -> std::cmp::Ordering {
        self.priority.cmp(&other.priority)
    }
}

/// The nodes that can run, ordered as in the original (`CompareNodeTaskTime`).
#[derive(Default)]
pub(crate) struct ReadyQueue {
    heap: BinaryHeap<NodeTask>,
    num_pushed: u64,
}

impl ReadyQueue {
    pub fn push(&mut self, function: Arc<dyn Node>, inputs: InputBuffer) {
        let priority = (function.base().sequence_nr(), Reverse(self.num_pushed));
        self.num_pushed += 1;
        self.heap.push(NodeTask { priority, function, inputs });
    }

    pub fn pop(&mut self) -> Option<NodeTask> {
        self.heap.pop()
    }
}

/// A node that waits for gradients.
#[derive(Default)]
pub(crate) struct Waiting {
    /// How many edges lead to the node over which no gradient has come yet.
    pub dependencies: u32,
    pub inputs: Option<InputBuffer>,
}

pub(crate) struct GraphTask {
    pub keep_graph: bool,
    pub waiting: NodeMap<Waiting>,
    pub ready: ReadyQueue,
    /// The gradients that `grad` returns.
    pub captured: VariableList,
    pub current: Rc<CurrentTask>,
}

/// Finds the nodes on the way to the wanted inputs (`GraphTask::init_to_execute`).
///
/// Without `accumulate_grad` the gradients of the outputs are captured instead of accumulated.
pub(crate) fn init_to_execute(
    graph_root: &Arc<dyn Node>,
    outputs: &[Edge],
    accumulate_grad: bool,
    min_topological_nr: u64,
) -> NodeMap<ExecInfo> {
    let mut exec_info: NodeMap<ExecInfo> = NodeMap::default();
    for (output_index, output) in outputs.iter().enumerate() {
        let info = exec_info.entry(NodeId::of(&output.function)).or_default();
        if accumulate_grad {
            info.needed = true;
        } else {
            info.captures.push(Capture { input_nr: output.input_nr as usize, output_index });
        }
    }

    // A node is needed when one of the nodes behind it is executed. A recursive function would say so
    // in a few lines, but a graph can be too deep for it.
    struct Frame<'a> {
        node: &'a Arc<dyn Node>,
        next: usize,
    }
    let mut stack = vec![Frame { node: graph_root, next: 0 }];
    let mut seen: NodeMap<()> = NodeMap::default();
    exec_info.entry(NodeId::of(graph_root)).or_default();
    while let Some(frame) = stack.last_mut() {
        let id = NodeId::of(frame.node);
        if let Some(edge) = frame.node.base().next_edges().get(frame.next) {
            frame.next += 1;
            let Some(edge) = edge else { continue };
            let child = NodeId::of(&edge.function);
            if seen.insert(child, ()).is_some() {
                if exec_info.get(&child).is_some_and(ExecInfo::should_execute) {
                    exec_info.entry(id).or_default().needed = true;
                }
            } else if edge.function.base().topological_nr() >= min_topological_nr {
                stack.push(Frame { node: &edge.function, next: 0 });
            }
        } else {
            stack.pop();
            let is_executed = exec_info.get(&id).is_some_and(ExecInfo::should_execute);
            if let Some(parent) = stack.last().filter(|_| is_executed) {
                exec_info.entry(NodeId::of(parent.node)).or_default().needed = true;
            }
        }
    }
    exec_info
}

/// Buffers for multi-tensor hooks live for exactly one backward pass, including
/// error paths and nested calls. No callback runs while the buffers are borrowed.
#[derive(Default)]
pub(crate) struct MultiState {
    reachable: NodeMap<()>,
    buffers: HashMap<usize, (usize, VariableList)>,
}

use std::sync::atomic::{AtomicUsize, Ordering};
static WATCHERS: AtomicUsize = AtomicUsize::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);

impl MultiState {
    pub(crate) fn new(root: &Arc<dyn Node>, waiting: &NodeMap<Waiting>) -> Self {
        let mut state = Self::default();
        if WATCHERS.load(Ordering::Acquire) > 0 {
            state.reachable.extend(waiting.keys().map(|id| (*id, ())));
            state.reachable.insert(NodeId::of(root), ());
        }
        state
    }
}
pub struct MultiHook {
    id: usize,
    tensors: Vec<std::sync::Weak<torch2rust_c10::TensorImpl>>,
    any: bool,
}
impl Drop for MultiHook {
    fn drop(&mut self) {
        WATCHERS.fetch_sub(1, Ordering::AcqRel);
    }
}
impl MultiHook {
    pub fn new(tensors: &[torch2rust_aten::Tensor], any: bool) -> Self {
        WATCHERS.fetch_add(1, Ordering::AcqRel);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            tensors: tensors.iter().map(|t| Arc::downgrade(t.as_impl())).collect(),
            any,
        }
    }
    pub fn receive(
        &self,
        i: usize,
        g: &torch2rust_aten::Tensor,
    ) -> torch2rust_c10::Result<Option<VariableList>> {
        use torch2rust_aten::Tensor;
        let Some(task) = CURRENT.with_borrow(Clone::clone) else { return Ok(None) };
        if !task.multi.borrow().buffers.contains_key(&self.id) {
            let mut count = 0;
            for weak in &self.tensors {
                if let Some(t) = weak.upgrade()
                    && let Some(edge) = crate::gradient_edge(&Tensor::from_impl(t))?
                    && task.multi.borrow().reachable.contains_key(&NodeId::of(&edge.function))
                    && is_needed_by_current_task(&edge.function)
                {
                    count += 1;
                }
            }
            task.multi.borrow_mut().buffers.insert(
                self.id,
                (if self.any { 1 } else { count }, vec![None; self.tensors.len()]),
            );
        }
        let mut state = task.multi.borrow_mut();
        let (left, slots) = state.buffers.get_mut(&self.id).expect("initialized above");
        if *left == 0 {
            return Ok(None);
        }
        slots[i] = Some(g.shallow_clone());
        *left -= 1;
        Ok((*left == 0).then(|| std::mem::take(slots)))
    }
}

/// Recomputed tensors belong to one invocation of the engine. Nested and
/// concurrent backward passes receive independent caches.
pub fn recomputed(
    key: usize,
    index: usize,
    run: impl FnOnce() -> torch2rust_c10::Result<Vec<torch2rust_aten::Tensor>>,
) -> torch2rust_c10::Result<torch2rust_aten::Tensor> {
    let task = CURRENT.with_borrow(Clone::clone);
    let read = |values: &Vec<torch2rust_aten::Tensor>| {
        values.get(index).map(torch2rust_aten::Tensor::shallow_clone).ok_or_else(||torch2rust_c10::torch_error!(Runtime,"fewer tensors were saved during recomputation than during the original forward pass"))
    };
    if let Some(task) = &task
        && let Some(values) = task.recomputed.borrow().get(&key)
    {
        return read(values);
    }
    let values = run()?;
    let value = read(&values)?;
    if let Some(task) = task {
        task.recomputed.borrow_mut().insert(key, values);
    }
    Ok(value)
}
pub fn checkpoint_valid() -> bool {
    CURRENT.with_borrow(|task| task.as_ref().is_none_or(|t| t.exec_info.is_none()))
}
