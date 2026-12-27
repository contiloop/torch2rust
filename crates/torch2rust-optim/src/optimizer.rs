// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/optimizer.py (missing: capturable, differentiable, tensors as options, and in Rust what only the Python package has: hooks, __repr__, state that belongs to no parameter)
//   merged  torch/csrc/api/include/torch/optim/optimizer.h
//   merged  torch/csrc/api/include/torch/optim/serialize.h
//   merged  torch/csrc/api/src/optim/optimizer.cpp
//   merged  torch/csrc/api/src/optim/serialize.cpp

//! What all optimizers have in common.

use std::borrow::Borrow;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_autograd::{ZeroGradOpts, enable_grad, no_grad};
use torch2rust_c10::{Result, torch_check_value, torch_error};

/// The options of an optimizer, which decide how it updates parameters. [`Optimizer`] does the rest.
///
/// This is where a new optimizer starts: `type Lion = Optimizer<LionOpts>`.
pub trait Algorithm: Copy + Default + fmt::Debug + Send + Sync + 'static {
    /// The name in Python.
    const NAME: &'static str;

    /// Some algorithms validate the requested mode even when no gradient is present.
    const CHECK_EMPTY_GROUP: bool = false;

    /// What the optimizer remembers for each parameter.
    type State: ParamState;

    /// Fails for options that make no sense, as the constructor does in Python.
    fn check(&self) -> Result<()>;

    /// The options by their names in Python, in the order in which a `state_dict` has them.
    fn to_dict(&self) -> Dict;

    /// The options from a `state_dict`. Options that old versions of PyTorch did not have get their
    /// default.
    fn from_dict(options: &Dict) -> Result<Self>;

    /// Some optimizers allocate state even for parameters without gradients.
    fn initial_state(&self, _param: &Tensor, _defaults: &Self) -> Result<Option<Self::State>> {
        Ok(None)
    }

    /// Whether the update should be part of the autograd graph.
    fn differentiable(&self) -> bool {
        false
    }

    /// In-place ATen operators already count the parameter update.
    fn bumps_version(&self) -> bool {
        false
    }

    /// Restores a parameter with the options of its saved group.
    fn restore_state(&self, values: &Dict, param: &Tensor) -> Result<Self::State> {
        Self::State::from_dict(values, param)
    }

    /// Updates parameters that are on one device and have one type. Gradients are not recorded
    /// meanwhile.
    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()>;

    /// The learning rate of this group.
    fn lr(&self) -> f64;

    /// Sets the learning rate of this group.
    fn set_lr(&mut self, lr: f64);

    /// Whether this optimizer supports `momentum` or `betas` for momentum cycling.
    fn supports_momentum(&self) -> bool {
        false
    }

    /// Whether momentum cycling adjusts `betas.0` instead of `momentum`.
    fn uses_beta1(&self) -> bool {
        false
    }

    /// Sets the momentum (or `betas.0`) of this group.
    fn set_momentum(&mut self, _momentum: f64) {}
}

/// Access to an optimizer's learning rates, momentum, and extra group entries for schedulers.
pub trait OptimAccess {
    fn num_groups(&self) -> usize;
    fn lrs(&self) -> Vec<f64>;
    fn set_lrs(&mut self, lrs: &[f64]) -> Result<()>;
    fn group_extra(&self, group: usize, key: &str) -> Option<&IValue>;
    fn set_group_extra(&mut self, group: usize, key: &str, value: IValue);
    fn supports_momentum(&self) -> bool;
    fn uses_beta1(&self) -> bool;
    fn set_momentums(&mut self, momentums: &[f64]) -> Result<()>;
    fn opt_called(&self) -> bool;
    fn reset_opt_called(&mut self);
}

/// What an optimizer remembers for a parameter.
pub trait ParamState: Send + Sync + Sized + 'static {
    /// The values by their names in Python.
    fn to_dict(&self) -> Dict;

    /// The state for a parameter from the values. The tensors must be on its device and have its type,
    /// for which there is [`cast`].
    fn from_dict(values: &Dict, param: &Tensor) -> Result<Self>;

    /// The state with the tensors of [`ParamState::to_dict`] themselves, for a binding that keeps the
    /// values.
    fn from_own_dict(values: &Dict) -> Result<Self>;
}

/// A parameter that has a gradient, for [`Algorithm::update`].
pub struct Entry<'a, S> {
    pub param: &'a Tensor,
    pub grad: Tensor,
    /// `None` before the first update.
    pub state: &'a mut Option<S>,
}

/// Brings a tensor of a `state_dict` to the device and the type of its parameter
/// (`_process_value_according_to_param_policy`).
pub fn cast(value: &IValue, param: &Tensor) -> Result<Tensor> {
    let value = value.try_to_tensor()?;
    if param.is_floating_point() {
        value.try_to((param.device(), param.dtype()))
    } else {
        value.try_to(param.device())
    }
}

/// An option of a `state_dict`, or the default if an old file does not have it.
pub(crate) fn option<T>(
    options: &Dict,
    name: &str,
    default: T,
    convert: impl FnOnce(&IValue) -> Result<T>,
) -> Result<T> {
    options.get(name).map_or(Ok(default), convert)
}

/// An option that is a `bool` or not given.
pub(crate) fn optional_flag(value: &IValue) -> Result<Option<bool>> {
    if value.is_none() { Ok(None) } else { value.try_to_bool().map(Some) }
}

/// Refuses what torch2rust does not have yet.
pub(crate) fn check_supported(name: &str, capturable: bool, differentiable: bool) -> Result<()> {
    for (option, is_on) in [("capturable", capturable), ("differentiable", differentiable)] {
        if is_on {
            return Err(torch_error!(
                NotImplemented,
                "torch2rust does not support `{option}=True` of {name} yet"
            ));
        }
    }
    Ok(())
}

/// Refuses options that exclude each other. Otherwise they change nothing, because the fastest
/// implementation has the results of the default.
pub(crate) fn check_implementation(
    differentiable: bool,
    foreach: Option<bool>,
    fused: Option<bool>,
) -> Result<()> {
    if fused != Some(true) {
        return Ok(());
    }
    if differentiable {
        return Err(torch_error!(Runtime, "`fused` does not support `differentiable`"));
    }
    if foreach == Some(true) {
        return Err(torch_error!(Runtime, "`fused` and `foreach` cannot be `True` together."));
    }
    Ok(())
}

/// Parameters that are updated with the same options.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_nn::{Linear, Module};
/// use torch2rust_optim::{ParamGroup, SGD, SGDOpts};
///
/// let (base, classifier) = (Linear::new(4, 4), Linear::new(4, 2));
/// let opts = SGDOpts { lr: 1e-2, momentum: 0.9, ..Default::default() };
/// let mut optimizer = SGD::new(
///     [
///         ParamGroup::new(base.parameters(), opts),
///         ParamGroup::new(classifier.parameters(), SGDOpts { lr: 1e-3, ..opts }),
///     ],
///     opts,
/// );
/// for group in optimizer.param_groups_mut() {
///     group.opts.lr *= 0.1;
/// }
/// ```
pub struct ParamGroup<A: Algorithm> {
    params: Vec<Tensor>,
    param_names: Option<Vec<String>>,
    /// They can be changed between two steps.
    pub opts: A,
    /// One for each parameter.
    states: Vec<Option<A::State>>,
    /// Extra keys stored by schedulers (such as `initial_lr`, `max_lr`, `min_lr`, `swa_lr`).
    extra: Dict,
}

impl<A: Algorithm> ParamGroup<A> {
    pub fn new(params: impl IntoIterator<Item = impl Borrow<Tensor>>, opts: A) -> ParamGroup<A> {
        let params: Vec<Tensor> =
            params.into_iter().map(|param| param.borrow().shallow_clone()).collect();
        let states = params.iter().map(|_| None).collect();
        ParamGroup { params, param_names: None, opts, states, extra: Dict::new() }
    }

    /// A group from `named_parameters` of a module. The `state_dict` of the optimizer then has the names
    /// as well.
    pub fn named<N: Into<String>>(
        params: impl IntoIterator<Item = (N, impl Borrow<Tensor>)>,
        opts: A,
    ) -> ParamGroup<A> {
        let (names, params): (Vec<String>, Vec<_>) =
            params.into_iter().map(|(name, param)| (name.into(), param)).unzip();
        ParamGroup { param_names: Some(names), ..ParamGroup::new(params, opts) }
    }

    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    pub fn param_names(&self) -> Option<&[String]> {
        self.param_names.as_deref()
    }
}

/// What an optimizer can be made of: parameters, or groups of parameters.
pub trait IntoParamGroups<A: Algorithm> {
    /// Parameters without options of their own get the defaults.
    fn into_param_groups(self, defaults: A) -> Vec<ParamGroup<A>>;
}

impl<A: Algorithm> IntoParamGroups<A> for ParamGroup<A> {
    fn into_param_groups(self, _: A) -> Vec<ParamGroup<A>> {
        vec![self]
    }
}

impl<A: Algorithm> IntoParamGroups<A> for Vec<ParamGroup<A>> {
    fn into_param_groups(self, _: A) -> Vec<ParamGroup<A>> {
        self
    }
}

impl<A: Algorithm, const N: usize> IntoParamGroups<A> for [ParamGroup<A>; N] {
    fn into_param_groups(self, _: A) -> Vec<ParamGroup<A>> {
        self.into()
    }
}

impl<A: Algorithm, P: Borrow<Tensor>> IntoParamGroups<A> for &[P] {
    fn into_param_groups(self, defaults: A) -> Vec<ParamGroup<A>> {
        // No parameters are no group, which is an error.
        if self.is_empty() {
            return Vec::new();
        }
        vec![ParamGroup::new(self.iter().map(|param| param.borrow().shallow_clone()), defaults)]
    }
}

impl<A: Algorithm, P: Borrow<Tensor>> IntoParamGroups<A> for Vec<P> {
    fn into_param_groups(self, defaults: A) -> Vec<ParamGroup<A>> {
        self.as_slice().into_param_groups(defaults)
    }
}

impl<A: Algorithm, P: Borrow<Tensor>, const N: usize> IntoParamGroups<A> for [P; N] {
    fn into_param_groups(self, defaults: A) -> Vec<ParamGroup<A>> {
        self.as_slice().into_param_groups(defaults)
    }
}

/// Updates the parameters of a model with their gradients.
///
/// The optimizers are this type with their options: [`crate::SGD`], [`crate::Adam`] and
/// [`crate::AdamW`].
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, Linear, MSELoss, Module};
/// use torch2rust_optim::{Adam, AdamOpts};
///
/// let model = Linear::new(4, 1);
/// let mut optimizer = Adam::new(model.parameters(), AdamOpts { lr: 0.01, ..Default::default() });
/// for _ in 0..3 {
///     optimizer.zero_grad();
///     let output = model.forward(&randn([8, 4]));
///     MSELoss::new().forward((&output, &randn([8, 1]))).backward();
///     optimizer.step();
/// }
/// ```
///
/// # Saving
///
/// [`Optimizer::state_dict`] has the structure of PyTorch, so either side can continue what the other
/// has begun.
pub struct Optimizer<A: Algorithm> {
    defaults: A,
    param_groups: Vec<ParamGroup<A>>,
    opt_called: bool,
}

impl<A: Algorithm> Optimizer<A> {
    /// `params` has the parameters, such as `model.parameters()`, or a [`ParamGroup`] for each set of
    /// options.
    #[track_caller]
    pub fn new(params: impl IntoParamGroups<A>, opts: A) -> Optimizer<A> {
        Optimizer::try_new(params, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Optimizer::new`], but returns the error. It is a `Value` error for most mistakes, such as
    /// a list without parameters, and `NotImplemented` for options that torch2rust does not have.
    pub fn try_new(params: impl IntoParamGroups<A>, opts: A) -> Result<Optimizer<A>> {
        opts.check()?;
        let mut optimizer =
            Optimizer { defaults: opts, param_groups: Vec::new(), opt_called: false };
        let param_groups = params.into_param_groups(opts);
        torch_check_value!(!param_groups.is_empty(), "optimizer got an empty parameter list");
        for mut group in param_groups {
            for (param, state) in group.params.iter().zip(&mut group.states) {
                *state = group.opts.initial_state(param, &opts)?;
            }
            optimizer.try_add_param_group(group)?;
        }
        Ok(optimizer)
    }

    /// The options that the optimizer was made with.
    pub fn defaults(&self) -> &A {
        &self.defaults
    }

    pub fn param_groups(&self) -> &[ParamGroup<A>] {
        &self.param_groups
    }

    /// The groups, to change their options between two steps.
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup<A>] {
        &mut self.param_groups
    }

    /// Adds parameters, for example those of layers that are not frozen any more.
    #[track_caller]
    pub fn add_param_group(&mut self, group: ParamGroup<A>) {
        self.try_add_param_group(group).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Optimizer::add_param_group`], but returns the error.
    pub fn try_add_param_group(&mut self, group: ParamGroup<A>) -> Result<()> {
        for param in &group.params {
            torch_check_value!(
                self.defaults.differentiable() || param.is_leaf() || param.retains_grad(),
                "can't optimize a non-leaf Tensor"
            );
        }
        let address = |param: &Tensor| Arc::as_ptr(param.as_impl());
        let mut own = HashSet::new();
        for param in &group.params {
            let unique = own.insert(address(param));
            if !unique {
                warn_duplicate();
            }
            torch_check_value!(
                unique,
                "optimizer contains a parameter group with duplicate parameters"
            );
        }
        for other in &self.param_groups {
            torch_check_value!(
                group.param_names.is_some() == other.param_names.is_some(),
                "all optimizer param groups should be with/without names. cannot add param group {} \
                 to the optimizer",
                if group.param_names.is_some() { "with names" } else { "without names" }
            );
            torch_check_value!(
                other.params.iter().all(|param| !own.contains(&address(param))),
                "some parameters appear in more than one parameter group"
            );
        }
        self.param_groups.push(group);
        Ok(())
    }

    /// Updates every parameter that has a gradient.
    #[track_caller]
    pub fn step(&mut self) {
        self.try_step().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Optimizer::step`], but returns the error.
    pub fn try_step(&mut self) -> Result<()> {
        self.opt_called = true;
        for ParamGroup { params, opts, states, .. } in &mut self.param_groups {
            update_params_with_defaults(opts, &self.defaults, params, states)?;
        }
        Ok(())
    }

    /// Calls a function that computes the loss and its gradients, updates the parameters and returns
    /// the loss (`step(closure)`). The function gets the optimizer, for `zero_grad`.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// # use torch2rust_aten::functions::randn;
    /// # use torch2rust_nn::{Forward, Linear, Module};
    /// # use torch2rust_optim::{SGD, SGDOpts};
    /// # let model = Linear::new(4, 1);
    /// let mut optimizer = SGD::new(model.parameters(), SGDOpts::default());
    /// let loss = optimizer.step_closure(|optimizer| {
    ///     optimizer.zero_grad();
    ///     let loss = model.forward(&randn([8, 4])).square().mean();
    ///     loss.backward();
    ///     loss
    /// });
    /// ```
    #[track_caller]
    pub fn step_closure<T>(&mut self, closure: impl FnOnce(&Self) -> T) -> T {
        self.try_step_closure(|optimizer| Ok(closure(optimizer)))
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Optimizer::step_closure`], but returns the error of the function or of the update.
    pub fn try_step_closure<T>(&mut self, closure: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        let loss = {
            let _guard = enable_grad();
            closure(self)?
        };
        self.try_step()?;
        Ok(loss)
    }

    /// Removes the gradients of all parameters.
    #[track_caller]
    pub fn zero_grad(&self) {
        self.zero_grad_opts(ZeroGradOpts::default());
    }

    /// [`Optimizer::zero_grad`] with optional arguments.
    #[track_caller]
    pub fn zero_grad_opts(&self, opts: ZeroGradOpts) {
        self.try_zero_grad_opts(opts).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Optimizer::zero_grad_opts`], but returns the error.
    pub fn try_zero_grad_opts(&self, opts: ZeroGradOpts) -> Result<()> {
        let mut params = self.param_groups.iter().flat_map(|group| &group.params);
        params.try_for_each(|param| opts.zero_grad(param))
    }

    /// The state and the options as PyTorch arranges them:
    ///
    /// ```text
    /// {
    ///     "state": {0: {"momentum_buffer": tensor}, 1: …},
    ///     "param_groups": [{"lr": 0.01, "momentum": 0.9, …, "params": [0, 1]}],
    /// }
    /// ```
    ///
    /// The numbers count the parameters of all groups. The tensors are those of the optimizer, which the
    /// next step changes.
    pub fn state_dict(&self) -> Dict {
        let (mut state, mut param_groups) = (Dict::new(), Vec::new());
        let mut next = 0i64;
        for group in &self.param_groups {
            let mut packed = Dict::new();
            if let Some(names) = &group.param_names {
                packed.insert("param_names", names.iter().cloned().collect::<IValue>());
            }
            packed.extend(group.opts.to_dict());
            for (key, value) in group.extra.iter() {
                packed.insert(key.clone(), value.clone());
            }
            let count = group.params.len() as i64;
            packed.insert("params", (next..next + count).collect::<IValue>());
            param_groups.push(IValue::from(packed));
            for (index, values) in (next..).zip(&group.states) {
                if let Some(values) = values {
                    state.insert(index, values.to_dict());
                }
            }
            next += count;
        }
        Dict::from([("state", IValue::from(state)), ("param_groups", IValue::List(param_groups))])
    }

    /// Continues with the state and the options of a [`Optimizer::state_dict`]. The groups must have as
    /// many parameters as there. The state moves to the devices of the parameters.
    #[track_caller]
    pub fn load_state_dict(&mut self, state_dict: &Dict) {
        self.try_load_state_dict(state_dict).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Optimizer::load_state_dict`], but returns the error. The optimizer then stays as it was.
    pub fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        let saved_groups = state_dict.try_at("param_groups")?.try_to_list()?;
        torch_check_value!(
            saved_groups.len() == self.param_groups.len(),
            "loaded state dict has a different number of parameter groups"
        );
        let state = state_dict.try_at("state")?.try_to_dict()?;
        let mut loaded = Vec::new();
        for (group, saved) in self.param_groups.iter().zip(saved_groups) {
            let saved = saved.try_to_dict()?;
            let indices = saved.try_at("params")?.try_to_list()?;
            torch_check_value!(
                indices.len() == group.params.len(),
                "loaded state dict contains a parameter group that doesn't match the size of \
                 optimizer's group"
            );
            let opts = A::from_dict(saved)?;
            let states = indices.iter().zip(&group.params).map(|(index, param)| {
                let values = state.get(index.try_to_int()?);
                values.map(|values| opts.restore_state(values.try_to_dict()?, param)).transpose()
            });
            let states = states.collect::<Result<Vec<_>>>()?;
            let names = saved.get("param_names").map(|names| {
                let names = names.try_to_list()?.iter();
                names.map(|name| name.try_to_str().map(str::to_owned)).collect::<Result<Vec<_>>>()
            });
            let names = names.transpose()?.or_else(|| group.param_names.clone());
            let known = opts.to_dict();
            let mut extra = Dict::new();
            for (key, value) in saved.iter() {
                let k = key.to_str();
                if k != "params" && k != "param_names" && !known.contains_key(k) {
                    extra.insert(key.clone(), value.clone());
                }
            }
            loaded.push((opts, states, names, extra));
        }
        for (group, (opts, states, names, extra)) in self.param_groups.iter_mut().zip(loaded) {
            group.opts = opts;
            group.states = states;
            group.param_names = names;
            group.extra = extra;
        }
        Ok(())
    }
}

impl<A: Algorithm> OptimAccess for Optimizer<A> {
    fn num_groups(&self) -> usize {
        self.param_groups.len()
    }

    fn lrs(&self) -> Vec<f64> {
        self.param_groups.iter().map(|g| g.opts.lr()).collect()
    }

    fn set_lrs(&mut self, lrs: &[f64]) -> Result<()> {
        torch_check_value!(
            lrs.len() == self.param_groups.len(),
            "expected {} learning rates, got {}",
            self.param_groups.len(),
            lrs.len()
        );
        for (group, &lr) in self.param_groups.iter_mut().zip(lrs) {
            group.opts.set_lr(lr);
        }
        Ok(())
    }

    fn group_extra(&self, group: usize, key: &str) -> Option<&IValue> {
        self.param_groups.get(group).and_then(|g| g.extra.get(key))
    }

    fn set_group_extra(&mut self, group: usize, key: &str, value: IValue) {
        if let Some(g) = self.param_groups.get_mut(group) {
            g.extra.insert(key, value);
        }
    }

    fn supports_momentum(&self) -> bool {
        self.defaults.supports_momentum()
    }

    fn uses_beta1(&self) -> bool {
        self.defaults.uses_beta1()
    }

    fn set_momentums(&mut self, momentums: &[f64]) -> Result<()> {
        torch_check_value!(
            momentums.len() == self.param_groups.len(),
            "expected {} momentums, got {}",
            self.param_groups.len(),
            momentums.len()
        );
        for (group, &m) in self.param_groups.iter_mut().zip(momentums) {
            group.opts.set_momentum(m);
        }
        Ok(())
    }

    fn opt_called(&self) -> bool {
        self.opt_called
    }

    fn reset_opt_called(&mut self) {
        self.opt_called = false;
    }
}

impl<A: Algorithm> fmt::Debug for Optimizer<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(A::NAME)?;
        f.debug_list().entries(self.param_groups.iter().map(|group| &group.opts)).finish()
    }
}

/// Updates the parameters that have a gradient. There is a state for each parameter, which is `None` before
/// its first update.
pub fn update_params<A: Algorithm>(
    opts: &A,
    params: &[Tensor],
    states: &mut [Option<A::State>],
) -> Result<()> {
    update_params_with_defaults(opts, opts, params, states)
}

/// Newly added groups use the optimizer's original accumulator default on their first step.
pub fn update_params_with_defaults<A: Algorithm>(
    opts: &A,
    defaults: &A,
    params: &[Tensor],
    states: &mut [Option<A::State>],
) -> Result<()> {
    let _guard = if opts.differentiable() { enable_grad() } else { no_grad() };
    let entry = |(param, state)| {
        let param: &Tensor = param;
        param.grad().map(|grad| Entry { param, grad, state })
    };
    let entries: Vec<Entry<A::State>> = params.iter().zip(states).filter_map(entry).collect();
    if entries.is_empty() && A::CHECK_EMPTY_GROUP {
        return opts.update(&mut []);
    }
    for mut entries in by_device_and_type(entries) {
        for entry in &mut entries {
            if entry.state.is_none() {
                *entry.state = opts.initial_state(entry.param, defaults)?;
            }
        }
        opts.update(&mut entries)?;
        if opts.bumps_version() {
            continue;
        }
        for entry in &entries {
            // The fused operators do not count this as a change. The default of PyTorch uses others, which
            // do, so that `backward` notices when a graph needs the old values.
            entry.param.as_impl().bump_version()?;
        }
    }
    Ok(())
}

/// Divides the parameters of a group (`_group_tensors_by_device_and_dtype`). Mostly there is one part.
fn by_device_and_type<S>(entries: Vec<Entry<S>>) -> Vec<Vec<Entry<S>>> {
    let key = |entry: &Entry<S>| (entry.param.device(), entry.param.dtype());
    let Some(first) = entries.first().map(key) else { return Vec::new() };
    if entries.iter().all(|entry| key(entry) == first) {
        return vec![entries];
    }
    let mut parts: Vec<Vec<Entry<S>>> = Vec::new();
    for entry in entries {
        match parts.iter_mut().find(|part| key(&part[0]) == key(&entry)) {
            Some(part) => part.push(entry),
            None => parts.push(vec![entry]),
        }
    }
    parts
}

#[doc(hidden)]
pub fn warn_duplicate() {
    torch2rust_c10::torch_warn!(
        "optimizer contains a parameter group with duplicate parameters; in future, this will cause \
         an error; see github.com/pytorch/pytorch/issues/40967 for more information"
    );
}
