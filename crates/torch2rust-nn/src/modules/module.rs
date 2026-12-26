// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/module.py (missing: to_empty, share_memory, compile, type, and in Rust what only the Python package has: hooks with multiple inputs or outputs, extra state, get_submodule, set_submodule, get_parameter, get_buffer, assign of load_state_dict, the shortcuts of to)
//   merged  torch/csrc/api/include/torch/nn/module.h
//   merged  torch/csrc/api/include/torch/nn/cloneable.h
//   merged  torch/csrc/api/include/torch/nn/pimpl.h
//   merged  torch/csrc/api/include/torch/nn/pimpl-inl.h
//   merged  torch/csrc/api/src/nn/module.cpp

//! What all modules can do.

use crate::{Buffer, Parameter};
use std::any::{Any, TypeId};
use std::collections::HashSet;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_aten::to::ToOptions;
use torch2rust_aten::{Dict, IValue, Tensor, ToOpts, ops};
use torch2rust_autograd::{ZeroGradOpts, no_grad};
use torch2rust_c10::{Device, Error, Layout, MemoryFormat, Result, Scalar, ScalarType};
use torch2rust_c10::{torch_check_type, torch_error};

/// A part of a neural network: parameters, buffers and further modules.
///
/// `#[derive(Module)]` on a structure makes it a module. What it computes is defined by [`Forward`]:
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::{Tensor, functions::randn};
/// use torch2rust_c10::Result;
/// use torch2rust_nn::{Forward, Linear, Module, Parameter};
///
/// #[derive(Module)]
/// struct Net {
///     hidden: Linear,
///     scale: Parameter,
///     output: Option<Linear>,
///     repeats: usize,
/// }
///
/// impl Forward<&Tensor> for Net {
///     type Output = Tensor;
///
///     fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
///         let mut x = x.shallow_clone();
///         for _ in 0..self.repeats {
///             x = self.hidden.try_forward(&x)?.try_relu()?;
///         }
///         let x = x.try_mul(&self.scale)?;
///         self.output.as_ref().map_or(Ok(x.shallow_clone()), |output| output.try_forward(&x))
///     }
/// }
///
/// let net = Net {
///     hidden: Linear::new(4, 4),
///     scale: Parameter::new(randn([4])),
///     output: Some(Linear::new(4, 2)),
///     repeats: 2,
/// };
/// assert_eq!(net.forward(&randn([3, 4])).shape()[..], [3, 2]);
/// let names: Vec<String> = net.named_parameters().into_iter().map(|(name, _)| name).collect();
/// assert_eq!(names, ["scale", "hidden.weight", "hidden.bias", "output.weight", "output.bias"]);
/// ```
///
/// # Fields
///
/// The module registers its fields in the order of their declaration, by their names:
///
/// - [`Parameter`], and `Vec<Parameter>`, which is the `ParameterList` of PyTorch,
/// - [`Buffer`],
/// - every other module, and a `Vec` of modules of one type, which is a [`ModuleList`],
/// - [`Training`], for a module that needs to know whether it is trained,
/// - an `Option` of all of these. `None` means that there is no such member.
///
/// `Arc<M>` and `Box<M>` are the module `M`. Two fields with the same [`Arc`] or the same
/// [`Parameter`] share it, and it counts once in [`Module::parameters`].
///
/// Numbers, `bool`, strings and the like are settings, of which the module knows nothing. A field of
/// any other type does not compile, because a forgotten layer would silently never be trained:
///
/// ```compile_fail
/// # use torch2rust_nn::{Linear, Module};
/// #[derive(Module)]
/// struct Net {
///     layers: std::collections::HashMap<String, Linear>, // use a `ModuleDict`
/// }
/// ```
///
/// `#[module(skip)]` marks a field that is no part of the state:
///
/// ```
/// # use torch2rust_nn::{Linear, Module};
/// #[derive(Module)]
/// struct Net {
///     layer: Linear,
///     #[module(skip)]
///     names: std::collections::HashMap<String, usize>,
/// }
/// ```
///
/// # Attributes of the structure
///
/// - `#[module(version = 2)]` is the version that a `state_dict` notes for the module.
/// - `#[module(upgrade_state)]` says that the structure has a method `upgrade_state` with the signature of
///   [`Module::upgrade_state`], for files from an older version.
/// - `#[module(extra_repr)]` says that the structure has a method `extra_repr(&self) -> String`, which
///   [`Module::repr`] shows.
/// - `#[module(crate = "path")]` is the path of this module, if the crate has another name.
///
/// # Changing a model
///
/// All methods take `&self`. Parameters are handles, as in Python, and a model can be used by several
/// threads at once.
///
/// [`ModuleList`]: crate::ModuleList
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a module",
    note = "a structure becomes a module by `#[derive(Module)]`"
)]
pub trait Module: Any + Send + Sync {
    /// The name of the structure, which is the name of the class in Python (`_get_name`).
    fn module_name(&self) -> &str;

    /// The module without the pointers around it: `Arc<Linear>` returns the `Linear`.
    fn as_module(&self) -> &dyn Module;

    /// Calls the function with every member and its name, in the order of their registration, but not
    /// with the members of members.
    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>));

    /// The version of the layout of the `state_dict` (`_version`).
    fn version(&self) -> i64 {
        1
    }

    /// Changes the entries of a `state_dict` from an older version of the module, before
    /// [`Module::load_state_dict`] copies them. An override of `_load_from_state_dict` does that in Python.
    ///
    /// `state` has the entries of this module and the modules in it, by their names inside of this one, such
    /// as `weight` or `layer.bias`. `version` is what the file says, and `None` if it says nothing.
    fn upgrade_state(&self, _state: &mut Dict, _version: Option<i64>) -> Result<()> {
        Ok(())
    }

    /// The module that this one extends, where Python has a subclass.
    /// [`dyn Module::downcast_ref`](trait.Module.html#method.downcast_ref) finds it too, as `isinstance`
    /// does.
    fn base(&self) -> Option<&dyn Module> {
        None
    }

    /// The settings that [`Module::repr`] shows.
    fn extra_repr(&self) -> String {
        String::new()
    }

    /// The parameters of this module and all modules in it. One that occurs in several places is there
    /// once.
    fn parameters(&self) -> Vec<Parameter> {
        self.named_parameters().into_iter().map(|(_, parameter)| parameter).collect()
    }

    /// The parameters with their names, such as `encoder.0.weight`.
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        self.named_parameters_opts(NamedOpts::default())
    }

    /// [`Module::named_parameters`] with optional arguments.
    fn named_parameters_opts(&self, opts: NamedOpts) -> Vec<(String, Parameter)> {
        named_members(self.as_module(), opts, |member| match member {
            Member::Parameter(parameter) => Some((parameter.shallow_clone(), address(parameter))),
            _ => None,
        })
    }

    /// The buffers of this module and all modules in it.
    fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, buffer)| buffer).collect()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.named_buffers_opts(NamedOpts::default())
    }

    /// [`Module::named_buffers`] with optional arguments.
    fn named_buffers_opts(&self, opts: NamedOpts) -> Vec<(String, Tensor)> {
        named_members(self.as_module(), opts, |member| match member {
            Member::Buffer(buffer) => {
                let tensor = buffer.get();
                let address = address(&tensor);
                Some((tensor, address))
            }
            _ => None,
        })
    }

    /// The modules directly in this one.
    fn children(&self) -> Vec<&dyn Module> {
        self.named_children().into_iter().map(|(_, module)| module).collect()
    }

    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        let mut seen = Seen::default();
        let mut children = submodules(self.as_module());
        children.retain(|(_, child)| seen.is_new(*child));
        children
    }

    /// This module and all modules in it. [`dyn Module`](trait.Module.html#impl-dyn+Module) tells of
    /// which type each is.
    fn modules(&self) -> Vec<&dyn Module> {
        self.named_modules().into_iter().map(|(_, module)| module).collect()
    }

    /// This module, whose name is empty, and all modules in it with their names.
    fn named_modules(&self) -> Vec<(String, &dyn Module)> {
        self.named_modules_opts(NamedOpts::default())
    }

    /// [`Module::named_modules`] with optional arguments.
    fn named_modules_opts(&self, opts: NamedOpts) -> Vec<(String, &dyn Module)> {
        let mut seen = opts.remove_duplicate.then(Seen::default);
        let mut modules = Vec::new();
        let recurse = opts.recurse;
        collect_modules(self.as_module(), opts.prefix.to_owned(), recurse, &mut seen, &mut modules);
        modules
    }

    /// Calls the function with every module in this one and then with this one.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_nn::{Linear, Module, ReLU, Sequential, init};
    ///
    /// let net = Sequential::new((Linear::new(4, 8), ReLU::new(), Linear::new(8, 2)));
    /// net.apply(&mut |module| {
    ///     if let Some(linear) = module.downcast_ref::<Linear>() {
    ///         init::xavier_uniform_(&linear.weight);
    ///     }
    /// });
    /// ```
    fn apply(&self, f: &mut dyn FnMut(&dyn Module)) {
        for child in self.children() {
            child.apply(f);
        }
        f(self.as_module());
    }

    /// Turns training on or off, which changes what modules such as `Dropout` compute.
    fn train(&self, mode: bool) {
        self.visit_members(&mut |_, member| {
            if let Member::Training(training) = member {
                training.set(mode);
            }
        });
        for child in self.children() {
            child.train(mode);
        }
    }

    /// The same as `train(false)`.
    fn eval(&self) {
        self.train(false);
    }

    /// Whether the module is trained. `None` if it has no field of the type [`Training`], because then
    /// it does not depend on it.
    fn training(&self) -> Option<bool> {
        let mut mode = None;
        self.visit_members(&mut |_, member| {
            if let Member::Training(training) = member {
                mode = Some(training.get());
            }
        });
        mode
    }

    /// Whether gradients are computed for the parameters. `false` freezes the module.
    #[track_caller]
    fn requires_grad_(&self, requires_grad: bool) {
        self.try_requires_grad_(requires_grad).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Module::requires_grad_`], but returns the error.
    fn try_requires_grad_(&self, requires_grad: bool) -> Result<()> {
        self.parameters().iter().try_for_each(|parameter| {
            ops::requires_grad_::call(parameter, requires_grad).map(|_| ())
        })
    }

    /// Removes the gradients of all parameters.
    fn zero_grad(&self) {
        self.zero_grad_opts(ZeroGradOpts::default());
    }

    /// [`Module::zero_grad`] with optional arguments.
    #[track_caller]
    fn zero_grad_opts(&self, opts: ZeroGradOpts) {
        self.try_zero_grad_opts(opts).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Module::zero_grad_opts`], but returns the error.
    fn try_zero_grad_opts(&self, opts: ZeroGradOpts) -> Result<()> {
        self.parameters().iter().try_for_each(|parameter| opts.zero_grad(parameter))
    }

    /// Replaces the parameters, their gradients and the buffers of this module and all modules in it by
    /// what the function returns for them.
    ///
    /// Every [`Parameter`] stays the same object with other memory, so an optimizer that was made before
    /// stays valid.
    fn try_apply_to_tensors(&self, f: &mut dyn FnMut(&Tensor) -> Result<Tensor>) -> Result<()> {
        for child in self.children() {
            child.try_apply_to_tensors(f)?;
        }
        let _guard = no_grad();
        let mut result = Ok(());
        self.visit_members(&mut |_, member| {
            if result.is_ok() {
                result = match member {
                    Member::Parameter(parameter) => replace_parameter(parameter, f),
                    Member::Buffer(buffer) => f(&buffer.get()).map(|tensor| buffer.set(tensor)),
                    Member::Module(_) | Member::Training(_) => Ok(()),
                };
            }
        });
        result
    }

    /// Moves the module to a device, converts it to a type, or both, as [`Tensor::to`] does. Integers
    /// keep their type.
    ///
    /// Every [`Parameter`] stays the same object, so an optimizer that was made before stays valid.
    #[track_caller]
    fn to(&self, target: impl Into<ToOptions>)
    where
        Self: Sized,
    {
        self.to_opts(target, ToOpts::default());
    }

    /// Like [`Module::to`], but returns the error: `Type` for a type that is no floating point one.
    fn try_to(&self, target: impl Into<ToOptions>) -> Result<()>
    where
        Self: Sized,
    {
        self.try_to_opts(target, ToOpts::default())
    }

    #[track_caller]
    fn to_opts(&self, target: impl Into<ToOptions>, opts: ToOpts)
    where
        Self: Sized,
    {
        self.try_to_opts(target, opts).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Module::to_opts`], but returns the error. The memory format is that of parameters with
    /// four or five dimensions.
    fn try_to_opts(&self, target: impl Into<ToOptions>, opts: ToOpts) -> Result<()>
    where
        Self: Sized,
    {
        let conversion = Conversion::try_new(target, opts)?;
        self.try_apply_to_tensors(&mut |tensor| conversion.apply(tensor))
    }

    /// The parameters and persistent buffers of this module and all modules in it, by name.
    ///
    /// The tensors share their memory with the module. [`Dict::metadata`] has the version of each module,
    /// as `_metadata` in Python.
    #[track_caller]
    fn state_dict(&self) -> Dict {
        self.state_dict_opts(StateDictOpts::default())
    }

    /// [`Module::state_dict`] with optional arguments.
    #[track_caller]
    fn state_dict_opts(&self, opts: StateDictOpts) -> Dict {
        self.try_state_dict_opts(opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Module::state_dict_opts`], but returns the error.
    fn try_state_dict_opts(&self, opts: StateDictOpts) -> Result<Dict> {
        let (mut destination, mut metadata) = (Dict::new(), Dict::new());
        let keep_vars = opts.keep_vars;
        let module = self.as_module();
        save_to_state_dict(module, opts.prefix, keep_vars, &mut destination, &mut metadata)?;
        metadata.set_ordered(true);
        destination.set_metadata(Some(metadata));
        Ok(destination)
    }

    /// Copies the tensors of a [`Module::state_dict`] into the parameters and buffers.
    ///
    /// Panics if the keys or the sizes differ. The message names all of them, and the entries that fit
    /// have been copied nevertheless.
    #[track_caller]
    fn load_state_dict(&self, state_dict: &Dict) -> IncompatibleKeys {
        self.load_state_dict_opts(state_dict, LoadStateDictOpts::default())
    }

    /// Like [`Module::load_state_dict`], but returns the error.
    fn try_load_state_dict(&self, state_dict: &Dict) -> Result<IncompatibleKeys> {
        self.try_load_state_dict_opts(state_dict, LoadStateDictOpts::default())
    }

    #[track_caller]
    fn load_state_dict_opts(&self, state_dict: &Dict, opts: LoadStateDictOpts) -> IncompatibleKeys {
        self.try_load_state_dict_opts(state_dict, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Module::load_state_dict_opts`], but returns the error.
    fn try_load_state_dict_opts(
        &self,
        state_dict: &Dict,
        opts: LoadStateDictOpts,
    ) -> Result<IncompatibleKeys> {
        let mut report = Report::default();
        state_dict.keys().try_for_each(|key| key.try_to_str().map(|_| ()))?;
        let metadata = state_dict.metadata();
        load_from_state_dict(self.as_module(), state_dict.clone(), metadata, "", &mut report)?;
        report.finish(self.module_name(), opts.strict)
    }

    /// The module with the modules in it and their settings, as `print(module)` shows it in Python.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_nn::{Linear, Module, ReLU, Sequential};
    ///
    /// let net = Sequential::new((Linear::new(4, 2), ReLU::new()));
    /// let expected = "Sequential(
    ///   (0): Linear(in_features=4, out_features=2, bias=True)
    ///   (1): ReLU()
    /// )";
    /// assert_eq!(net.repr(), expected);
    /// ```
    fn repr(&self) -> String {
        repr(self.as_module())
    }
}

impl dyn Module {
    /// Whether the module has this type.
    pub fn is<M: Module>(&self) -> bool {
        self.downcast_ref::<M>().is_some()
    }

    /// The module as what it is or extends, or `None` if it has another type.
    pub fn downcast_ref<M: Module>(&self) -> Option<&M> {
        let module = self.as_module();
        let any: &dyn Any = module;
        any.downcast_ref().or_else(|| module.base()?.downcast_ref())
    }
}

impl fmt::Debug for dyn Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

/// What a module computes.
///
/// The input is usually a `&Tensor`. A module with several inputs takes a tuple, such as
/// `loss.forward((&output, &target))`.
pub trait Forward<Input> {
    type Output;

    /// Computes the output.
    fn try_forward(&self, input: Input) -> Result<Self::Output>;

    /// Computes the output, and panics with the message if it fails.
    #[track_caller]
    fn forward(&self, input: Input) -> Self::Output {
        self.try_forward(input).unwrap_or_else(|error| panic!("{error}"))
    }
}

/// What [`Module::to`] does with each tensor.
#[doc(hidden)]
pub struct Conversion {
    target: ToOptions,
    opts: ToOpts,
}

impl Conversion {
    /// Fails for a type that is no floating point one.
    pub fn try_new(target: impl Into<ToOptions>, opts: ToOpts) -> Result<Conversion> {
        let target = target.into();
        torch_check_type!(
            target.dtype.is_none_or(|dtype| dtype.is_floating_type() || dtype.is_complex_type()),
            "nn.Module.to only accepts floating point or complex dtypes, but got desired dtype={}",
            target.dtype.map_or("", ScalarType::name)
        );
        if target.dtype.is_some_and(ScalarType::is_complex_type) {
            torch2rust_c10::torch_warn!(
                "Complex modules are a new feature under active development whose design may change, \
                 and some modules might not work as expected when using complex tensors as parameters \
                 or buffers. Please file an issue at \
                 https://github.com/pytorch/pytorch/issues/new?template=bug-report.yml if a complex \
                 module does not work as expected."
            );
        }
        Ok(Conversion { target, opts })
    }

    pub fn apply(&self, tensor: &Tensor) -> Result<Tensor> {
        let ToOptions { device, dtype } = self.target;
        let is_real = tensor.is_floating_point() || tensor.is_complex();
        let target = ToOptions { device, dtype: dtype.filter(|_| is_real) };
        let memory_format = self.opts.memory_format.filter(|_| matches!(tensor.dim(), 4 | 5));
        tensor.try_to_opts(target, ToOpts { memory_format, ..self.opts })
    }
}

/// Something that a module has registered.
#[derive(Clone, Copy)]
pub enum Member<'a> {
    Parameter(&'a Parameter),
    Buffer(&'a Buffer),
    Module(&'a dyn Module),
    Training(&'a Training),
}

/// Whether a module is being trained. A module whose computation depends on it has a field of this
/// type, which [`Module::train`] and [`Module::eval`] set. Threads can share it.
///
/// It is on in a new module.
#[derive(Debug)]
pub struct Training(AtomicBool);

impl Training {
    pub const fn new(mode: bool) -> Training {
        Training(AtomicBool::new(mode))
    }

    pub fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub fn set(&self, mode: bool) {
        self.0.store(mode, Ordering::Relaxed);
    }
}

impl Default for Training {
    fn default() -> Training {
        Training::new(true)
    }
}

/// Optional arguments of [`Module::named_parameters`], [`Module::named_buffers`] and
/// [`Module::named_modules`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NamedOpts<'a> {
    /// Comes before every name, with a dot between them.
    pub prefix: &'a str,
    /// Whether to look into the modules in this one.
    pub recurse: bool,
    /// Whether what occurs in several places is listed once, with the first of its names.
    pub remove_duplicate: bool,
}

impl Default for NamedOpts<'_> {
    fn default() -> Self {
        NamedOpts { prefix: "", recurse: true, remove_duplicate: true }
    }
}

/// Optional arguments of [`Module::state_dict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StateDictOpts<'a> {
    /// Comes before every name. It ends with a dot, unlike [`NamedOpts::prefix`].
    pub prefix: &'a str,
    /// Returns the parameters themselves and not tensors without a history.
    pub keep_vars: bool,
}

/// Optional arguments of [`Module::load_state_dict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadStateDictOpts {
    /// Whether the keys must be exactly those of the module.
    pub strict: bool,
}

impl Default for LoadStateDictOpts {
    fn default() -> LoadStateDictOpts {
        LoadStateDictOpts { strict: true }
    }
}

/// How the keys of a `state_dict` differ from those of the module.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IncompatibleKeys {
    /// What the module has and the `state_dict` lacks.
    pub missing_keys: Vec<String>,
    /// What the `state_dict` has and the module lacks.
    pub unexpected_keys: Vec<String>,
}

/// What a field of a module can be. `#[derive(Module)]` calls it for every field.
///
/// A tensor has to say what it is:
///
/// ```
/// # use torch2rust_nn::{Buffer, Module};
/// #[derive(Module)]
/// struct Scale(Buffer);
/// ```
///
/// ```compile_fail
/// # use torch2rust_nn::Module;
/// #[derive(Module)]
/// struct Scale(torch2rust_aten::Tensor);
/// ```
///
/// Modules in a collection that has no order, or names that the module does not know, are refused:
///
/// ```
/// # use torch2rust_nn::{Linear, Module};
/// #[derive(Module)]
/// struct Net(Vec<Linear>);
/// ```
///
/// ```compile_fail
/// # use torch2rust_nn::{Linear, Module};
/// #[derive(Module)]
/// struct Net((Linear, Linear));
/// ```
///
/// So is a type that forgot to be a module:
///
/// ```compile_fail
/// # use torch2rust_nn::{Linear, Module};
/// struct Block(Linear);
///
/// #[derive(Module)]
/// struct Net(Block);
/// ```
#[diagnostic::on_unimplemented(
    message = "a module does not know what to do with a field of the type `{Self}`",
    label = "this is no parameter, buffer, module or setting",
    note = "a tensor that is learned is a `Parameter`, and other state is a `Buffer`",
    note = "modules can be in an `Option`, `Vec`, `Arc`, `Box` or `ModuleDict`",
    note = "mark a field that is no part of the state with `#[module(skip)]`"
)]
pub trait ModuleField {
    /// Calls the function with the member that the field is, if it is one.
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>));
}

impl ModuleField for Parameter {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        visit(name, Member::Parameter(self));
    }
}

impl ModuleField for Buffer {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        visit(name, Member::Buffer(self));
    }
}

impl ModuleField for Training {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        visit(name, Member::Training(self));
    }
}

impl<M: Module> ModuleField for M {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        visit(name, Member::Module(self.as_module()));
    }
}

impl<F: ModuleField> ModuleField for Option<F> {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        if let Some(field) = self {
            field.visit(name, visit);
        }
    }
}

/// Settings, alone and in arrays, pairs and lists.
macro_rules! settings {
    ($($ty:ty),* $(,)?) => { $(
        impl ModuleField for $ty {
            fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
        }

        impl<const N: usize> ModuleField for [$ty; N] {
            fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
        }

        impl ModuleField for ($ty, $ty) {
            fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
        }

        impl ModuleField for Vec<$ty> {
            fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
        }
    )* };
}

settings! {
    bool, char, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64,
    String, &'static str,
    Device, Layout, MemoryFormat, Scalar, ScalarType, torch2rust_aten::Reduction,
}

impl<T: ?Sized> ModuleField for PhantomData<T> {
    fn visit<'a>(&'a self, _: &str, _: &mut dyn FnMut(&str, Member<'a>)) {}
}

/// Pointers to a module are the module.
macro_rules! pointers {
    ($($pointer:ident)*) => { $(
        impl<M: Module + ?Sized> Module for $pointer<M> {
            fn module_name(&self) -> &str {
                (**self).module_name()
            }

            fn as_module(&self) -> &dyn Module {
                (**self).as_module()
            }

            fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
                (**self).visit_members(visit);
            }

            fn version(&self) -> i64 {
                (**self).version()
            }

            fn upgrade_state(&self, state: &mut Dict, version: Option<i64>) -> Result<()> {
                (**self).upgrade_state(state, version)
            }

            fn base(&self) -> Option<&dyn Module> {
                (**self).base()
            }

            fn extra_repr(&self) -> String {
                (**self).extra_repr()
            }

            fn repr(&self) -> String {
                (**self).repr()
            }
        }

        impl<Input, F: Forward<Input> + ?Sized> Forward<Input> for $pointer<F> {
            type Output = F::Output;

            fn try_forward(&self, input: Input) -> Result<F::Output> {
                (**self).try_forward(input)
            }
        }
    )* };
}

pointers! { Arc Box }

/// Tells whether two references are the same object, as `id` does in Python.
fn address(tensor: &Tensor) -> usize {
    Arc::as_ptr(tensor.as_impl()).addr()
}

/// The modules that a walk has met.
#[derive(Default)]
struct Seen(HashSet<(usize, TypeId)>);

impl Seen {
    /// Whether the module comes for the first time. The first field of a structure has the address of
    /// the structure, so the type matters as well. Values without a size have no address of their own,
    /// and count as different.
    fn is_new(&mut self, module: &dyn Module) -> bool {
        let any: &dyn Any = module;
        let address = std::ptr::from_ref(module).addr();
        size_of_val(module) == 0 || self.0.insert((address, any.type_id()))
    }
}

/// The modules directly in this one, also those that occur twice.
fn submodules(module: &dyn Module) -> Vec<(String, &dyn Module)> {
    let mut children = Vec::new();
    module.visit_members(&mut |name, member| {
        if let Member::Module(child) = member {
            children.push((name.to_owned(), child));
        }
    });
    children
}

fn collect_modules<'a>(
    module: &'a dyn Module,
    name: String,
    recurse: bool,
    seen: &mut Option<Seen>,
    modules: &mut Vec<(String, &'a dyn Module)>,
) {
    if seen.as_mut().is_some_and(|seen| !seen.is_new(module)) {
        return;
    }
    modules.push((name.clone(), module));
    if !recurse {
        return;
    }
    for (child_name, child) in submodules(module) {
        collect_modules(child, join(&name, &child_name), recurse, seen, modules);
    }
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() { name.to_owned() } else { format!("{prefix}.{name}") }
}

/// The members for which `select` returns a value and the address that identifies it.
fn named_members<T>(
    module: &dyn Module,
    opts: NamedOpts,
    select: impl Fn(Member) -> Option<(T, usize)>,
) -> Vec<(String, T)> {
    let mut seen = HashSet::new();
    let mut members = Vec::new();
    for (prefix, module) in module.named_modules_opts(opts) {
        module.visit_members(&mut |name, member| {
            if let Some((value, address)) = select(member)
                && (!opts.remove_duplicate || seen.insert(address))
            {
                members.push((join(&prefix, name), value));
            }
        });
    }
    members
}

/// Gives a parameter and its gradient what the function returns for them.
fn replace_parameter(
    parameter: &Parameter,
    f: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
) -> Result<()> {
    let grad = parameter.grad();
    parameter.try_set_data(&f(parameter)?)?;
    grad.map_or(Ok(()), |grad| grad.try_set_data(&f(&grad)?))
}

fn save_to_state_dict(
    module: &dyn Module,
    prefix: &str,
    keep_vars: bool,
    destination: &mut Dict,
    metadata: &mut Dict,
) -> Result<()> {
    let name = prefix.strip_suffix('.').unwrap_or(prefix);
    metadata.insert(name, Dict::from([("version", module.version())]));
    for (name, tensor) in local_state(module) {
        let tensor = if keep_vars { tensor } else { ops::detach::call(&tensor)? };
        destination.insert(format!("{prefix}{name}"), tensor);
    }
    for (name, child) in submodules(module) {
        let prefix = format!("{prefix}{name}.");
        save_to_state_dict(child, &prefix, keep_vars, destination, metadata)?;
    }
    Ok(())
}

/// What a module itself adds to a `state_dict`: its parameters and then its persistent buffers.
fn local_state(module: &dyn Module) -> Vec<(String, Tensor)> {
    let (mut state, mut buffers) = (Vec::new(), Vec::new());
    module.visit_members(&mut |name, member| match member {
        Member::Parameter(parameter) => state.push((name.to_owned(), Tensor::from(parameter))),
        Member::Buffer(buffer) if buffer.is_persistent() => {
            buffers.push((name.to_owned(), buffer.get()));
        }
        _ => {}
    });
    state.extend(buffers);
    state
}

/// What `load_state_dict` has found so far.
#[derive(Default)]
struct Report {
    keys: IncompatibleKeys,
    errors: Vec<String>,
}

impl Report {
    fn finish(self, module_name: &str, strict: bool) -> Result<IncompatibleKeys> {
        self.keys.check(self.errors, module_name, strict)
    }
}

impl IncompatibleKeys {
    /// Fails if something is wrong with the entries, or if `strict` asks for exactly the right keys. The
    /// message names everything.
    pub fn check(
        self,
        errors: Vec<String>,
        module_name: &str,
        strict: bool,
    ) -> Result<IncompatibleKeys> {
        let mut lines = Vec::new();
        for (what, names) in
            [("Missing", &self.missing_keys), ("Unexpected", &self.unexpected_keys)]
        {
            if strict && !names.is_empty() {
                let names: Vec<String> = names.iter().map(|name| format!("\"{name}\"")).collect();
                lines.push(format!("{what} key(s) in state_dict: {}. ", names.join(", ")));
            }
        }
        lines.extend(errors);
        if lines.is_empty() {
            return Ok(self);
        }
        let lines = lines.join("\n\t");
        Err(torch_error!(Runtime, "Error(s) in loading state_dict for {module_name}:\n\t{lines}"))
    }
}

/// The version that a `state_dict` notes for the module of this name.
fn noted_version(metadata: Option<&Dict>, name: &str) -> Option<i64> {
    match metadata?.get(name)? {
        IValue::Dict(module) => module.get("version")?.try_to_int().ok(),
        _ => None,
    }
}

/// Copies the entries into the module. Their keys begin with the names of its own members, and the prefix
/// says where the module is.
fn load_from_state_dict(
    module: &dyn Module,
    mut entries: Dict,
    metadata: Option<&Dict>,
    prefix: &str,
    report: &mut Report,
) -> Result<()> {
    let name = prefix.strip_suffix('.').unwrap_or(prefix);
    module.upgrade_state(&mut entries, noted_version(metadata, name))?;
    let state = local_state(module);
    let children = submodules(module);
    for (name, tensor) in &state {
        let key = format!("{prefix}{name}");
        match entries.get(&**name) {
            Some(value) => report.errors.extend(load_tensor(&key, tensor, value).err()),
            None => report.keys.missing_keys.push(key),
        }
    }
    // The original keeps other things than tensors under this name.
    let (extra, others): (Vec<&str>, Vec<&str>) =
        entries.keys().map(|key| key.to_str()).partition(|key| *key == "_extra_state");
    let is_unexpected = |key: &&str| match key.split_once('.') {
        Some((child, _)) => children.iter().all(|(name, _)| name != child),
        None => state.iter().all(|(name, _)| name != key),
    };
    let unexpected = extra.into_iter().chain(others.into_iter().filter(is_unexpected));
    report.keys.unexpected_keys.extend(unexpected.map(|key| format!("{prefix}{key}")));
    for (name, child) in children {
        let start = format!("{name}.");
        let mut own = Dict::new();
        for (key, value) in entries.iter() {
            if let Some(key) = key.to_str().strip_prefix(&start) {
                own.insert(key, value.clone());
            }
        }
        load_from_state_dict(child, own, metadata, &format!("{prefix}{start}"), report)?;
    }
    Ok(())
}

/// Copies an entry into a parameter or buffer, or returns what is wrong with it.
fn load_tensor(key: &str, tensor: &Tensor, value: &IValue) -> std::result::Result<(), String> {
    let IValue::Tensor(input) = value else { return Err(no_tensor(key, python_type(value))) };
    copy_entry(key, tensor, &fit_entry(key, tensor, input)?)
}

/// What is wrong with an entry that is no tensor, but of the Python type.
#[doc(hidden)]
pub fn no_tensor(key: &str, python_type: &str) -> String {
    format!(
        "While copying the parameter named \"{key}\", expected torch.Tensor or Tensor-like object from \
         checkpoint but received {python_type}"
    )
}

/// How Python prints the size.
fn size(tensor: &Tensor) -> String {
    format!("torch.Size({:?})", tensor.sizes())
}

/// The tensor of a `state_dict` for a parameter or buffer, or what is wrong with its size.
#[doc(hidden)]
pub fn fit_entry(
    key: &str,
    tensor: &Tensor,
    input: &Tensor,
) -> std::result::Result<Tensor, String> {
    // Before version 0.4, PyTorch had no tensors without dimensions.
    let is_old_number = tensor.dim() == 0 && input.sizes()[..] == [1];
    if !is_old_number && input.sizes() != tensor.sizes() {
        return Err(format!(
            "size mismatch for {key}: copying a param with shape {} from checkpoint, the shape in \
             current model is {}.",
            size(input),
            size(tensor)
        ));
    }
    if is_old_number {
        return ops::select::call(input, 0, 0).map_err(|error| error.message().to_owned());
    }
    Ok(input.shallow_clone())
}

/// Copies the tensor from [`fit_entry`], or returns why that is not possible.
#[doc(hidden)]
pub fn copy_entry(key: &str, tensor: &Tensor, input: &Tensor) -> std::result::Result<(), String> {
    if tensor.is_meta() && !input.is_meta() {
        torch2rust_c10::torch_warn!(
            "for {key}: copying from a non-meta parameter in the checkpoint to a meta parameter in \
             the current model, which is a no-op. (Did you mean to pass `assign=True` to assign items \
             in the state dictionary to their corresponding key in the module instead of copying them \
             in place?)"
        );
    }
    let _guard = no_grad();
    ops::copy_::call(tensor, input, false).map(|_| ()).map_err(|error: Error| {
        format!(
            "While copying the parameter named \"{key}\", whose dimensions in the model are {} and \
             whose dimensions in the checkpoint are {}, an exception occurred : ('{error}',).",
            size(tensor),
            size(input)
        )
    })
}

/// How Python prints the type of the value.
fn python_type(value: &IValue) -> &'static str {
    match value {
        IValue::None => "<class 'NoneType'>",
        IValue::Tensor(_) => "<class 'torch.Tensor'>",
        IValue::Parameter(_) => "<class 'torch.nn.parameter.Parameter'>",
        IValue::Double(_) => "<class 'float'>",
        IValue::Int(_) => "<class 'int'>",
        IValue::Bool(_) => "<class 'bool'>",
        IValue::String(_) => "<class 'str'>",
        IValue::Device(_) => "<class 'torch.device'>",
        IValue::ScalarType(_) => "<class 'torch.dtype'>",
        IValue::List(_) => "<class 'list'>",
        IValue::Tuple(_) => "<class 'tuple'>",
        IValue::Size(_) => "<class 'torch.Size'>",
        IValue::Dict(_) => "<class 'dict'>",
        _ => "another type",
    }
}

/// Moves all lines but the first to the right.
#[doc(hidden)]
pub fn add_indent(text: &str, spaces: usize) -> String {
    let mut lines = text.split('\n');
    let mut result = lines.next().unwrap_or_default().to_owned();
    for line in lines {
        result.push('\n');
        if !line.trim().is_empty() {
            result.push_str(&" ".repeat(spaces));
            result.push_str(line);
        }
    }
    result
}

fn repr(module: &dyn Module) -> String {
    let children = submodules(module).into_iter().map(|(name, child)| (name, child.repr()));
    repr_of_parts(module.module_name(), &module.extra_repr(), children)
}

/// The representation of a module with these settings and with modules in it, whose names and
/// representations are given.
#[doc(hidden)]
pub fn repr_of_parts(
    name: &str,
    extra: &str,
    children: impl IntoIterator<Item = (String, String)>,
) -> String {
    let mut lines: Vec<String> = match extra {
        "" => Vec::new(),
        extra => extra.split('\n').map(str::to_owned).collect(),
    };
    let num_extra = lines.len();
    let children = children.into_iter();
    lines.extend(children.map(|(name, text)| format!("({name}): {}", add_indent(&text, 2))));
    if num_extra == 1 && lines.len() == 1 {
        return format!("{name}({extra})");
    }
    repr_of_lines(name, &lines)
}

/// The representation of something with one member per line.
#[doc(hidden)]
pub fn repr_of_lines(name: &str, lines: &[String]) -> String {
    if lines.is_empty() {
        return format!("{name}()");
    }
    format!("{name}(\n  {}\n)", lines.join("\n  "))
}

/// A module with tensor input and output, with hooks around each application.
/// A field of this type in a derived module keeps the original state-dict path.
pub struct Hooked<M> {
    pub inner: M,
    forward: HookList,
    backward: HookList,
}

type Hooks = parking_lot::Mutex<Vec<Option<torch2rust_aten::TensorHook>>>;
type HookList = Arc<Hooks>;

/// Calling remove more than once has no effect. Hooks already captured by a
/// backward graph belong to that call, as with a module in Python.
pub struct HookHandle {
    list: std::sync::Weak<Hooks>,
    index: usize,
}
impl HookHandle {
    pub fn remove(&self) {
        if let Some(list) = self.list.upgrade() {
            let removed = list.lock()[self.index].take();
            drop(removed);
        }
    }
}

impl<M> Hooked<M> {
    pub fn new(inner: M) -> Self {
        Self { inner, forward: Default::default(), backward: Default::default() }
    }
    fn add(list: &HookList, hook: torch2rust_aten::TensorHook) -> HookHandle {
        let mut hooks = list.lock();
        let index = hooks.len();
        hooks.push(Some(hook));
        HookHandle { list: Arc::downgrade(list), index }
    }
    pub fn register_forward_hook(&self, hook: torch2rust_aten::TensorHook) -> HookHandle {
        Self::add(&self.forward, hook)
    }
    pub fn register_backward_hook(&self, hook: torch2rust_aten::TensorHook) -> HookHandle {
        Self::add(&self.backward, hook)
    }
}
impl<M: Module> Module for Hooked<M> {
    fn module_name(&self) -> &str {
        self.inner.module_name()
    }
    fn as_module(&self) -> &dyn Module {
        self.inner.as_module()
    }
    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        self.inner.visit_members(visit)
    }
    fn version(&self) -> i64 {
        self.inner.version()
    }
    fn upgrade_state(&self, state: &mut Dict, version: Option<i64>) -> Result<()> {
        self.inner.upgrade_state(state, version)
    }
}
impl<M> Forward<&Tensor> for Hooked<M>
where
    for<'a> M: Forward<&'a Tensor, Output = Tensor>,
{
    type Output = Tensor;
    fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
        let backward = self.backward.lock().clone();
        let input = if x.requires_grad()
            && torch2rust_autograd::is_grad_enabled()
            && backward.iter().any(Option::is_some)
        {
            let view = x.try_alias()?;
            for hook in backward.into_iter().flatten() {
                view.try_register_hook(hook)?;
            }
            view
        } else {
            x.shallow_clone()
        };
        let mut result = self.inner.try_forward(&input)?;
        let hooks = self.forward.lock().clone();
        for hook in hooks.into_iter().flatten() {
            if let Some(new) = hook(&result)? {
                result = new;
            }
        }
        Ok(result)
    }
}
