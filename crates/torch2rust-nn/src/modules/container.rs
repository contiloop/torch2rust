// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/container.py (missing: in Rust, addition and multiplication of Sequential)
//   merged  torch/csrc/api/include/torch/nn/modules/container/any.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/any_module_holder.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/any_value.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/moduledict.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/modulelist.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/named_any.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/parameterlist.h
//   merged  torch/csrc/api/include/torch/nn/modules/container/sequential.h

//! Modules that hold others.

use super::module::{Forward, Member, Module, add_indent, repr_of_lines};
use crate::Parameter;
use std::ops::Index;
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_c10::{Result, torch_error};

/// A module that turns one tensor into another, whatever its type. Every module with
/// `Forward<&Tensor, Output = Tensor>` is one.
///
/// `Arc<dyn Layer>` is a module as well. That is how modules of different types get into one list.
pub trait Layer: Module + for<'a> Forward<&'a Tensor, Output = Tensor> {}

impl<M: Module + for<'a> Forward<&'a Tensor, Output = Tensor>> Layer for M {}

impl dyn Layer {
    /// Whether the module has this type.
    pub fn is<M: Module>(&self) -> bool {
        self.as_module().is::<M>()
    }

    /// The module as what it is, or `None` if it has another type.
    pub fn downcast_ref<M: Module>(&self) -> Option<&M> {
        self.as_module().downcast_ref()
    }
}

/// The module as an `Arc<dyn Layer>`, for a [`ModuleList`] or a [`ModuleDict`].
pub fn layer(module: impl Layer) -> Arc<dyn Layer> {
    Arc::new(module)
}

/// Modules that run one after the other.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, Linear, Module, ReLU, Sequential};
///
/// let net = Sequential::new((Linear::new(784, 128), ReLU::new(), Linear::new(128, 10)));
/// assert_eq!(net.forward(&randn([64, 784])).shape()[..], [64, 10]);
/// assert!(net.state_dict().contains_key("2.weight"));
///
/// // Modules can have names instead of numbers.
/// let net = Sequential::new((("hidden", Linear::new(784, 128)), ("act", ReLU::new())));
/// assert!(net.state_dict().contains_key("hidden.weight"));
/// ```
///
/// A module of the list is reached by its position or its name:
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// # use torch2rust_nn::{Linear, ReLU, Sequential};
/// let net = Sequential::new((Linear::new(4, 2), ReLU::new()));
/// assert_eq!(net[0].downcast_ref::<Linear>().unwrap().out_features, 2);
/// assert!(net["1"].is::<ReLU>());
/// ```
#[derive(Default)]
pub struct Sequential(ModuleDict);

impl Sequential {
    /// `layers` is a tuple of up to 16 modules, a list of `Arc<dyn Layer>`, or an iterator over such
    /// modules with their names. Use [`Sequential::append`] for more modules.
    #[track_caller]
    pub fn new(layers: impl IntoLayers) -> Sequential {
        Sequential::try_new(layers).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Sequential::new`], but returns the error for a name that is empty or has a dot.
    pub fn try_new(layers: impl IntoLayers) -> Result<Sequential> {
        let mut sequential = Sequential::default();
        for (index, (name, layer)) in layers.into_layers().into_iter().enumerate() {
            sequential.0.try_insert(name.unwrap_or_else(|| index.to_string()), layer)?;
        }
        Ok(sequential)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Arc<dyn Layer>> {
        self.0.values()
    }

    /// The module at a position; a negative one counts from the last. An `Index` error if there is
    /// none.
    pub fn try_get(&self, index: i64) -> Result<&Arc<dyn Layer>> {
        let len = self.len() as i64;
        let place = if index < 0 { index + len } else { index };
        let layer = usize::try_from(place).ok().and_then(|place| self.iter().nth(place));
        layer.ok_or_else(|| torch_error!(Index, "index {index} is out of range"))
    }

    /// Adds a module at the end. Its name is its position.
    pub fn append(&mut self, module: impl Layer) -> &mut Sequential {
        self.0.insert(self.len().to_string(), layer(module));
        self
    }

    /// Adds the modules of another list at the end. Both then share them.
    pub fn extend(&mut self, other: &Sequential) -> &mut Sequential {
        for layer in other.iter() {
            self.append(layer.clone());
        }
        self
    }
}

impl Module for Sequential {
    fn module_name(&self) -> &str {
        "Sequential"
    }

    fn as_module(&self) -> &dyn Module {
        self
    }

    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        self.0.visit_members(visit);
    }
}

impl Forward<&Tensor> for Sequential {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut output = input.shallow_clone();
        for layer in self.iter() {
            output = layer.try_forward(&output)?;
        }
        Ok(output)
    }
}

impl Index<usize> for Sequential {
    type Output = dyn Layer;

    #[track_caller]
    fn index(&self, index: usize) -> &dyn Layer {
        &**self.try_get(index as i64).unwrap_or_else(|error| panic!("{error}"))
    }
}

impl Index<&str> for Sequential {
    type Output = dyn Layer;

    #[track_caller]
    fn index(&self, name: &str) -> &dyn Layer {
        &*self.0[name]
    }
}

/// The modules for a [`Sequential`] with their names. A module without a name gets its position.
pub trait IntoLayers {
    fn into_layers(self) -> Vec<(Option<String>, Arc<dyn Layer>)>;
}

impl IntoLayers for Vec<Arc<dyn Layer>> {
    fn into_layers(self) -> Vec<(Option<String>, Arc<dyn Layer>)> {
        self.into_iter().map(|layer| (None, layer)).collect()
    }
}

impl<N: Into<String>> IntoLayers for Vec<(N, Arc<dyn Layer>)> {
    fn into_layers(self) -> Vec<(Option<String>, Arc<dyn Layer>)> {
        self.into_iter().map(|(name, layer)| (Some(name.into()), layer)).collect()
    }
}

/// A module in the tuple for a [`Sequential`], alone or as a pair with its name.
pub trait IntoLayer {
    fn into_layer(self) -> (Option<String>, Arc<dyn Layer>);
}

impl<M: Layer> IntoLayer for M {
    fn into_layer(self) -> (Option<String>, Arc<dyn Layer>) {
        (None, layer(self))
    }
}

impl<M: Layer> IntoLayer for (&str, M) {
    fn into_layer(self) -> (Option<String>, Arc<dyn Layer>) {
        (Some(self.0.to_owned()), layer(self.1))
    }
}

macro_rules! tuples {
    ($($name:ident)*) => { tuples! { @from $($name)*; } };
    (@from $first:ident $($rest:ident)*; $($done:ident)*) => {
        tuples! { @one $($done)* $first }
        tuples! { @from $($rest)*; $($done)* $first }
    };
    (@from; $($done:ident)*) => {};
    (@one $($name:ident)*) => {
        impl<$($name: IntoLayer),*> IntoLayers for ($($name,)*) {
            #[allow(non_snake_case)]
            fn into_layers(self) -> Vec<(Option<String>, Arc<dyn Layer>)> {
                let ($($name,)*) = self;
                vec![$($name.into_layer()),*]
            }
        }
    };
}

tuples! { A B C D E F G H I J K L M N O P }

/// A list of modules, whose names are their positions.
///
/// Every `Vec` of modules is one, so this is only another name for it. In a structure, `Vec<Block>`
/// holds modules of one type, and `ModuleList` without a type holds different ones:
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_nn::{Linear, Module, ModuleList, ReLU, layer};
///
/// #[derive(Module)]
/// struct Net {
///     same: Vec<Linear>,
///     different: ModuleList,
/// }
///
/// let net = Net {
///     same: (0..3).map(|_| Linear::new(4, 4)).collect(),
///     different: vec![layer(Linear::new(4, 2)), layer(ReLU::new())],
/// };
/// assert!(net.state_dict().contains_key("same.2.weight"));
/// assert!(net.state_dict().contains_key("different.0.weight"));
/// ```
pub type ModuleList<M = Arc<dyn Layer>> = Vec<M>;

impl<M: Module> Module for Vec<M> {
    fn module_name(&self) -> &str {
        "ModuleList"
    }

    fn as_module(&self) -> &dyn Module {
        self
    }

    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        for (index, module) in self.iter().enumerate() {
            visit(&index.to_string(), Member::Module(module.as_module()));
        }
    }

    /// Neighbours that look the same are shown once.
    fn repr(&self) -> String {
        repr_of_list(self.module_name(), self.iter().map(|module| module.repr()))
    }
}

/// The representation of a list of modules, which joins those that look the same.
#[doc(hidden)]
pub fn repr_of_list(name: &str, modules: impl IntoIterator<Item = String>) -> String {
    let mut blocks: Vec<(usize, usize, String)> = Vec::new();
    for (index, text) in modules.into_iter().enumerate() {
        match blocks.last_mut() {
            Some((_, end, last)) if *last == text => *end = index,
            _ => blocks.push((index, index, text)),
        }
    }
    let lines = blocks.into_iter().map(|(start, end, text)| {
        let line = if start == end {
            format!("({start}): {text}")
        } else {
            format!("({start}-{end}): {} x {text}", end - start + 1)
        };
        add_indent(&line, 2)
    });
    repr_of_lines(name, &lines.collect::<Vec<_>>())
}

/// A list of parameters, which is the `ParameterList` of PyTorch. Their names are their positions.
impl Module for Vec<Parameter> {
    fn module_name(&self) -> &str {
        "ParameterList"
    }

    fn as_module(&self) -> &dyn Module {
        self
    }

    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        for (index, parameter) in self.iter().enumerate() {
            visit(&index.to_string(), Member::Parameter(parameter));
        }
    }

    fn extra_repr(&self) -> String {
        let lines = self.iter().enumerate();
        let lines = lines.map(|(index, parameter)| repr_of_entry(index, "Parameter", parameter));
        lines.collect::<Vec<_>>().join("\n")
    }
}

/// The line for a tensor in a `ParameterList`, whose class in Python is `Parameter` or `Tensor`.
#[doc(hidden)]
pub fn repr_of_entry(index: usize, class: &str, tensor: &Tensor) -> String {
    let sizes: Vec<String> = tensor.sizes().iter().map(i64::to_string).collect();
    // The original names no other device.
    let device = tensor.device();
    let device = if device.is_cuda() { format!(" ({device})") } else { String::new() };
    let (dtype, sizes) = (tensor.dtype().name(), sizes.join("x"));
    format!("  ({index}): {class} containing: [torch.{dtype} of size {sizes}{device}]")
}

/// Modules with names, in the order in which they were inserted.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_nn::{Linear, Module, ModuleDict};
///
/// let heads = ModuleDict::new([("digits", Linear::new(8, 10)), ("letters", Linear::new(8, 26))]);
/// assert_eq!(heads["letters"].out_features, 26);
/// assert!(heads.state_dict().contains_key("digits.bias"));
/// ```
pub struct ModuleDict<M = Arc<dyn Layer>> {
    entries: Vec<(String, M)>,
}

impl<M> Default for ModuleDict<M> {
    fn default() -> ModuleDict<M> {
        ModuleDict { entries: Vec::new() }
    }
}

impl<M> ModuleDict<M> {
    #[track_caller]
    pub fn new<N: Into<String>>(modules: impl IntoIterator<Item = (N, M)>) -> ModuleDict<M> {
        ModuleDict::try_new(modules).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`ModuleDict::new`], but returns the error for a name that is empty or has a dot.
    pub fn try_new<N: Into<String>>(
        modules: impl IntoIterator<Item = (N, M)>,
    ) -> Result<ModuleDict<M>> {
        let mut dict = ModuleDict::default();
        dict.try_update(modules)?;
        Ok(dict)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn place(&self, name: &str) -> Option<usize> {
        self.entries.iter().position(|(other, _)| other == name)
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.place(name).is_some()
    }

    pub fn get(&self, name: &str) -> Option<&M> {
        self.place(name).map(|place| &self.entries[place].1)
    }

    /// Like [`ModuleDict::get`], but returns a `Key` error if there is no such module.
    pub fn try_get(&self, name: &str) -> Result<&M> {
        self.get(name).ok_or_else(|| torch_error!(Key, "'{name}'"))
    }

    /// Sets the module for a name and returns the one it had, whose place it takes. A new name comes
    /// last.
    #[track_caller]
    pub fn insert(&mut self, name: impl Into<String>, module: M) -> Option<M> {
        self.try_insert(name, module).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`ModuleDict::insert`], but returns the error for a name that is empty or has a dot.
    pub fn try_insert(&mut self, name: impl Into<String>, module: M) -> Result<Option<M>> {
        let name = name.into();
        if name.contains('.') {
            return Err(torch_error!(Key, "module name can't contain \".\", got: {name}"));
        }
        if name.is_empty() {
            return Err(torch_error!(Key, "module name can't be empty string \"\""));
        }
        if let Some(place) = self.place(&name) {
            return Ok(Some(std::mem::replace(&mut self.entries[place].1, module)));
        }
        self.entries.push((name, module));
        Ok(None)
    }

    /// Inserts all modules.
    #[track_caller]
    pub fn update<N: Into<String>>(&mut self, modules: impl IntoIterator<Item = (N, M)>) {
        self.try_update(modules).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`ModuleDict::update`], but returns the error.
    pub fn try_update<N: Into<String>>(
        &mut self,
        modules: impl IntoIterator<Item = (N, M)>,
    ) -> Result<()> {
        modules.into_iter().try_for_each(|(name, module)| self.try_insert(name, module).map(|_| ()))
    }

    /// Takes a module out (`pop`).
    pub fn remove(&mut self, name: &str) -> Option<M> {
        self.place(name).map(|place| self.entries.remove(place).1)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.iter().map(|(name, _)| name.as_str())
    }

    pub fn values(&self) -> impl ExactSizeIterator<Item = &M> {
        self.entries.iter().map(|(_, module)| module)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &M)> {
        self.entries.iter().map(|(name, module)| (name.as_str(), module))
    }
}

impl<M> Index<&str> for ModuleDict<M> {
    type Output = M;

    #[track_caller]
    fn index(&self, name: &str) -> &M {
        self.try_get(name).unwrap_or_else(|error| panic!("{error}"))
    }
}

impl<M: Module> Module for ModuleDict<M> {
    fn module_name(&self) -> &str {
        "ModuleDict"
    }

    fn as_module(&self) -> &dyn Module {
        self
    }

    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        for (name, module) in &self.entries {
            visit(name, Member::Module(module.as_module()));
        }
    }
}

/// The original named container. New code can use [`ModuleDict`].
pub struct Container<M = Arc<dyn Layer>>(ModuleDict<M>);

impl<M: Module> Container<M> {
    #[track_caller]
    pub fn new<N: Into<String>>(modules: impl IntoIterator<Item = (N, M)>) -> Self {
        Self(ModuleDict::new(modules))
    }

    pub fn try_new<N: Into<String>>(modules: impl IntoIterator<Item = (N, M)>) -> Result<Self> {
        Ok(Self(ModuleDict::try_new(modules)?))
    }
}

impl<M: Module> Module for Container<M> {
    fn module_name(&self) -> &str {
        "Container"
    }
    fn as_module(&self) -> &dyn Module {
        self
    }
    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        self.0.visit_members(visit);
    }
}

/// A mapping of parameter names in insertion order.
#[derive(Default)]
pub struct ParameterDict(ModuleDict<Parameter>);

impl ParameterDict {
    #[track_caller]
    pub fn new<N: Into<String>>(entries: impl IntoIterator<Item = (N, Parameter)>) -> Self {
        Self(ModuleDict::new(entries))
    }

    pub fn try_new<N: Into<String>>(
        entries: impl IntoIterator<Item = (N, Parameter)>,
    ) -> Result<Self> {
        Ok(Self(ModuleDict::try_new(entries)?))
    }

    /// Copies the keys and shares the parameters.
    pub fn copy(&self) -> Self {
        Self::new(self.iter().map(|(name, value)| (name, value.shallow_clone())))
    }
}

impl std::ops::Deref for ParameterDict {
    type Target = ModuleDict<Parameter>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ParameterDict {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Module for ParameterDict {
    fn module_name(&self) -> &str {
        "ParameterDict"
    }
    fn as_module(&self) -> &dyn Module {
        self
    }
    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, Member<'a>)) {
        for (name, value) in self.iter() {
            visit(name, Member::Parameter(value));
        }
    }
    fn extra_repr(&self) -> String {
        self.iter()
            .map(|(name, value)| named_parameter_repr(name, "Parameter", value))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A named tensor in the Python or Rust parameter dictionary.
#[doc(hidden)]
pub fn named_parameter_repr(name: &str, class: &str, tensor: &Tensor) -> String {
    let sizes = tensor.sizes().iter().map(i64::to_string).collect::<Vec<_>>().join("x");
    let device = tensor.device();
    let prefix = if device.is_cpu() { String::new() } else { format!("{}.", device.device_type()) };
    let suffix = if device.is_cuda() { format!(" ({device})") } else { String::new() };
    format!(
        "  ({name}): {class} containing: [torch.{prefix}{}Tensor of size {sizes}{suffix}]",
        tensor.dtype()
    )
}
