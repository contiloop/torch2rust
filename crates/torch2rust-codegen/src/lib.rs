// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/native_functions.yaml
//   ported  aten/src/ATen/native/tags.yaml
//   ported  tools/autograd/derivatives.yaml

//! Generates operator methods, registrations and bindings from the PyTorch operator definitions.
//!
//! `upstream/` has the definitions as they are in the original. [`Model`] reads them,
//! [`Selection`] names the operators for which code is wanted (the list is in [`selection`]), and
//! [`Codegen`] writes the code. A crate calls it from its build script:
//!
//! ```no_run
//! use torch2rust_codegen::{Codegen, Model, Selection};
//!
//! let model = Model::load()?;
//! let codegen = Codegen::new(&model, &Selection::stage1())?;
//! let folder = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
//! std::fs::write(folder.join("aten.rs"), codegen.aten()?)?;
//! # Ok::<(), torch2rust_codegen::Error>(())
//! ```
//!
//! and includes the file in a module that has everything in scope that the code expects. The
//! crate in `tests/fixture` does all of this and is the example to follow; its `aten/dispatch.rs`
//! and `aten/arguments.rs` are complete implementations.
//!
//! [`torchgen`] and [`tools`] follow the files of the original. [`rust`] is what the original does
//! for C++, and [`c`] writes the interface for programs in C. To add another language, write a module that
//! takes the operators of [`Codegen`].
//!
//! # What the operator crate provides
//!
//! The code of [`Codegen::aten`] has these modules, which the crate makes public:
//!
//! - `ops` has a module per operator, with `call`, `redispatch`, the handle `OP`, the types
//!   `Kernel` and `KeyedKernel`, and `INFO`. `ops::OPERATORS` lists them all.
//! - `kernels` has a structure for each kind of kernel, with a function pointer per operator.
//!   Fill it and call `register`. Also call `kernels::register_backend_select` once.
//! - `functions` and the methods of `Tensor` are for users, `options` has their optional
//!   arguments.
//!
//! The code expects these names in the scope of the module that includes it:
//!
//! - `Tensor` with the trait `Clone`, which copies the handle, and `key_set(&self) ->
//!   DispatchKeySet`. The code adds the methods, `clone` among them, which copies the data. Where
//!   a handle is wanted, write `Clone::clone(&tensor)`. `Tensor` must be defined in the same
//!   crate, and must not have methods with the names of operators.
//! - `KernelFunction<K, KK>`, an enumeration of `Unkeyed(K)` and `Keyed(KK)`. A keyed kernel gets
//!   the key set of the call as its first argument.
//! - `OperatorHandle<K, KK>` with `const fn new(&'static OperatorInfo)`, `register(&self,
//!   DispatchKey, KernelFunction<K, KK>)`, `key_set(&self, DispatchKeySet) -> DispatchKeySet` and
//!   `lookup(&self, DispatchKeySet) -> Result<KernelFunction<K, KK>>`. `key_set` adds the keys of
//!   the thread to those of the tensors and leaves out the keys for which there is nothing to
//!   call. `register` also takes aliases, with the precedence of
//!   `OperatorEntry::computeDispatchTableEntryWithDebug`. The error for a missing kernel names the
//!   operator and the device.
//! - `StructuredHandle<M, I>` with `const fn new(&'static OperatorInfo)`, `register_meta(&self,
//!   M)`, `register(&self, DispatchKey, I)` and `lookup(&self, DispatchKeySet) -> Result<(M, I)>`,
//!   for the shape function and the kernel of a structured operator.
//! - `StructuredOutputs`, which creates or checks the outputs: `functional(usize)`,
//!   `inplace(&Tensor)`, `out(&[&Tensor])`, `get(&self, usize) -> Result<&Tensor>` and `finish<N>(
//!   self) -> Result<[Tensor; N]>`. A shape function gets it as `&mut` and says there what the
//!   outputs look like, in the way that the crate chooses.
//! - `TensorIterator`, which the shape functions of elementwise operators return and their kernels
//!   get as `&mut`. After the kernel, the code calls `cast_outputs(&mut self) -> Result<()>`.
//! - `with_arguments(note, operator)`, which runs the operator. `note` gives the tensors among the
//!   arguments to an object with `add(&Tensor)` and `extend(impl IntoIterator<Item = &Tensor>)`. It lets
//!   the crate notice when another thread changes one of them during the call, and start the operator again.
//! - `IntArrayRef<'a>` and `ExpandingArray<'a, N>`, lists of integers that dereference to `[i64]`,
//!   have an empty default and convert from slices, arrays and vectors. An `ExpandingArray` also
//!   converts from one integer, which stands for `N` equal ones.
//! - `OptionalIntArrayRef<'a>` and `OptionalExpandingArray<'a, N>`, which convert from the same
//!   and from an `Option` of them, and have `as_deref(&self) -> Option<&[i64]>`.
//!
//! `OperatorInfo` is part of the generated module `ops`.
//!
//! # What the autograd crate provides
//!
//! The code of [`Codegen::autograd`] has the module `functions` with the nodes, the function
//! `register`, and two structures with the kernels that are written by hand, which `register`
//! takes. The code expects these names:
//!
//! - From the operator crate: `ops`, `KernelFunction`, `TensorGeometry` with `new(&Tensor)`,
//!   `sum_to(&Tensor, &[i64]) -> Result<Tensor>`, and `Tensor` with `sizes() -> DimVector`,
//!   `size(i64) -> Result<i64>`, `dim() -> i64`, `numel() -> i64`, `dtype()`, `layout()`,
//!   `device()`, `options()`, `suggest_memory_format()` and `requires_grad()`.
//! - `VariableList`, which is `Vec<Option<Tensor>>`. An undefined gradient is `None`.
//! - `Node`, a trait with `base(&self) -> &NodeBase`, `name(&self) -> &'static str`,
//!   `apply(self: Arc<Self>, VariableList) -> Result<VariableList>`, and with default
//!   implementations `release_variables(&self)` and `will_release_variables(&self)`.
//! - `NodeBase` with `new(edges)`, `should_compute_output(&self, usize) -> bool` and
//!   `task_should_compute_output(&self, IndexRange) -> bool`.
//! - `NotImplemented`, a node with `new(NodeBase, &'static str)`, for operators without a formula.
//! - `SavedVariable`, whose default is an undefined tensor, with `new(Option<&Tensor>, is_output:
//!   bool) -> Result<SavedVariable>`, `new_inplace_output(&Tensor) -> Result<SavedVariable>`,
//!   `unpack(&self, Option<&Arc<dyn Node>>) -> Result<Option<Tensor>>` and `reset_data(&mut self)`.
//!   It checks the version. Unpacking an output gets the node, which becomes its `grad_fn`.
//! - `SavedVariableList`, the same for `Tensor?[]`.
//! - `TypeAndSize` with `new(&Tensor)` and `zeros(&self) -> Result<Tensor>`.
//! - `ViewFunc`, which is `Arc<dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync>`, and
//!   `CreationMeta`, an enumeration with `Default`, `MultiOutputNode`, `NoGradMode` and
//!   `InferenceMode`.
//! - The functions of `VariableTypeUtils.h`. Where one takes several tensors, it takes an `impl
//!   IntoIterator<Item = Option<&Tensor>>`: `compute_requires_grad(tensors) -> bool`,
//!   `collect_next_edges(tensors) -> Result<_>` for `NodeBase::new`, `check_inplace(&Tensor, bool)`,
//!   `check_no_requires_grad(tensors, argument, function)`, `set_history(tensors, &Arc<dyn
//!   Node>)`, `rebase_history(tensors, &Arc<dyn Node>)`, `only_differentiable(tensors)`, which
//!   replaces tensors of integers with `None`, `increment_version(&Tensor)`,
//!   `throw_error_out_requires_grad(name)`, `throw_error_for_complex_autograd(&Tensor, name)`,
//!   `to_args_sizes(&[Tensor])`, `to_args_scalartypes(&[Tensor])`, and `as_view(base, output,
//!   is_bw_differentiable, is_fw_differentiable, Option<ViewFunc>, CreationMeta) ->
//!   Result<Tensor>`. The checks and the others without a result return `Result<()>`.
//! - `needs_view_func(&Tensor, has_metadata_change: bool) -> bool`, whether the base of a view
//!   needs a function to repeat it, because strides do not describe the view.
//! - The module `functions_manual` with `IndexRangeGenerator`, whose `range(usize)` returns an
//!   `IndexRange` that is `Copy`, `copy_range(&mut VariableList, IndexRange, impl
//!   Into<Option<Tensor>>)`, `copy_range_list(&mut VariableList, IndexRange, Vec<Tensor>)`, and the
//!   functions of `FunctionsManual.h` that the formulas call. The generated code ends with a list
//!   of their signatures, and [`Codegen::manual_skeleton`] writes them as functions to start with.

pub mod c;
mod codegen;
mod error;
pub mod python;
pub mod rust;
pub mod selection;
pub mod tools;
pub mod torchgen;
pub mod yaml;

pub use codegen::{Codegen, Model, Selection};
pub use error::{Context, Error, Result};

pub const NATIVE_FUNCTIONS: &str = include_str!("../upstream/native_functions.yaml");
pub const TAGS: &str = include_str!("../upstream/tags.yaml");
pub const DEPRECATED: &str = include_str!("../upstream/deprecated.yaml");
pub const DERIVATIVES: &str = include_str!("../upstream/derivatives.yaml");
/// The header of the functions that the formulas call. Only their signatures are used.
pub const FUNCTIONS_MANUAL: &str = include_str!("../upstream/FunctionsManual.h");
