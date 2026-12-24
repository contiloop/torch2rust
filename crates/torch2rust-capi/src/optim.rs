// SPDX-License-Identifier: BSD-3-Clause

//! # Optimizers
//!
//! An optimizer updates parameters with their gradients. Its options are in a structure, and NULL for it means
//! the defaults of PyTorch. Always begin with the function whose name ends with `_init`, which writes them into
//! a structure:
//!
//! ```c
//! t2r_adamw_options options;
//! t2r_adamw_options_init(&options);
//! options.lr = 3e-4;
//! t2r_adamw_new(parameters, parameters_len, &options, &optimizer);
//! ```
//!
//! An optimizer has groups of parameters with options of their own. The parameters of the function whose name
//! ends with `_new` are group 0, and each `_add_param_group` adds one. To change the learning rate during
//! training, read the options of a group, change them, and set them again.

use crate::error::{freeing, returning, t2r_status};
use crate::get;
use crate::give::{Handle, free};
use crate::layers::initialize;
use crate::tensor::t2r_tensor;
use crate::types::t2r_bool;
use parking_lot::Mutex;
use std::ptr::null;
use torch2rust::Result;
use torch2rust::optim::{
    Adam, AdamOpts, AdamW, AdamWOpts, Algorithm, Optimizer, ParamGroup, SGD, SGDOpts, ZeroGradOpts,
};
use torch2rust_c10::{torch_check_type, torch_error};

/// Updates the parameters of a model (torch.optim.Optimizer).
///
/// Only one thread at a time can use it. The others wait.
pub struct t2r_optimizer(Mutex<AnyOptimizer>);

pub enum AnyOptimizer {
    Sgd(SGD),
    Adam(Adam),
    AdamW(AdamW),
}

impl Handle for t2r_optimizer {}

/// Runs the same code for every kind of optimizer.
macro_rules! with_optimizer {
    ($optimizer:expr, $name:ident => $body:expr) => {
        match $optimizer {
            AnyOptimizer::Sgd($name) => $body,
            AnyOptimizer::Adam($name) => $body,
            AnyOptimizer::AdamW($name) => $body,
        }
    };
}

/// The options of an optimizer, which C sees as the structure `Options`.
trait Kind: Algorithm {
    type Options;

    fn wrap(optimizer: Optimizer<Self>) -> AnyOptimizer;

    /// The optimizer, if it is of this kind.
    fn of(optimizer: &mut AnyOptimizer) -> Option<&mut Optimizer<Self>>;

    fn to_c(&self) -> Self::Options;

    /// # Safety
    ///
    /// As in [`crate::get`].
    unsafe fn from_c(options: &Self::Options) -> Result<Self>;
}

/// The options that a program passes, or the defaults for NULL.
///
/// # Safety
///
/// As in [`crate::get`].
unsafe fn options<K: Kind>(options: *const K::Options) -> Result<K> {
    // SAFETY: the promise is the same.
    let options = unsafe { options.as_ref().map(|options| K::from_c(options)) }.transpose()?;
    let options = options.unwrap_or_default();
    options.check()?;
    Ok(options)
}

/// # Safety
///
/// As in [`crate::get`].
unsafe fn new<K: Kind>(
    params: *const *mut t2r_tensor,
    len: usize,
    given: *const K::Options,
) -> Result<t2r_optimizer> {
    // SAFETY: the promise is the same.
    let (options, params) = unsafe { (options::<K>(given)?, get::tensors(params, len, "params")?) };
    Ok(t2r_optimizer(Mutex::new(K::wrap(Optimizer::try_new(params, options)?))))
}

/// Calls the function with the optimizer, or fails if it is of another kind.
///
/// # Safety
///
/// As in [`crate::get`].
unsafe fn with<K: Kind, T>(
    optimizer: *const t2r_optimizer,
    f: impl FnOnce(&mut Optimizer<K>) -> Result<T>,
) -> Result<T> {
    // SAFETY: the promise is the same.
    let mut optimizer = unsafe { get::required(optimizer, "optimizer") }?.0.lock();
    let optimizer = K::of(&mut optimizer);
    torch_check_type!(optimizer.is_some(), "the optimizer is no {}", K::NAME);
    optimizer.map_or_else(|| unreachable!("it was checked"), f)
}

/// The group with this number.
fn group<K: Kind>(optimizer: &mut Optimizer<K>, index: usize) -> Result<&mut ParamGroup<K>> {
    let len = optimizer.param_groups().len();
    let group = optimizer.param_groups_mut().get_mut(index);
    group.ok_or_else(|| {
        torch_error!(Index, "the optimizer has {len} groups, and none with the number {index}")
    })
}

/// # Safety
///
/// As in [`crate::get`].
unsafe fn add_param_group<K: Kind>(
    optimizer: *mut t2r_optimizer,
    params: *const *mut t2r_tensor,
    len: usize,
    given: *const K::Options,
) -> Result<()> {
    // SAFETY: the promise is the same.
    unsafe {
        let params = get::tensors(params, len, "params")?;
        with::<K, _>(optimizer, |optimizer| {
            let options =
                if given.is_null() { *optimizer.defaults() } else { options::<K>(given)? };
            optimizer.try_add_param_group(ParamGroup::new(params, options))
        })
    }
}

/// # Safety
///
/// As in [`crate::get`], and `result` is NULL or points to a place for the structure.
unsafe fn get_options<K: Kind>(
    optimizer: *const t2r_optimizer,
    index: usize,
    result: *mut K::Options,
) -> Result<()> {
    // SAFETY: the promise is the same.
    unsafe {
        // The place has no value yet, so there must be no reference to one.
        get::required(result.cast::<std::mem::MaybeUninit<K::Options>>(), "options")?;
        let options = with::<K, _>(optimizer, |o| Ok(group(o, index)?.opts.to_c()))?;
        result.write(options);
        Ok(())
    }
}

/// # Safety
///
/// As in [`crate::get`].
unsafe fn set_options<K: Kind>(
    optimizer: *mut t2r_optimizer,
    index: usize,
    given: *const K::Options,
) -> Result<()> {
    // SAFETY: the promise is the same.
    unsafe {
        get::required(given, "options")?;
        let options = options::<K>(given)?;
        with::<K, _>(optimizer, |optimizer| {
            group(optimizer, index)?.opts = options;
            Ok(())
        })
    }
}

/// A pointer to a truth value, for a structure that a program gets.
fn flag(value: Option<bool>) -> *const t2r_bool {
    static VALUES: [t2r_bool; 2] = [0, 1];
    value.map_or(null(), |value| &raw const VALUES[usize::from(value)])
}

/// Frees the optimizer. The parameters stay.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_optimizer_free(optimizer: *mut t2r_optimizer) {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    freeing(|| unsafe { free(optimizer) });
}

/// Updates every parameter that has a gradient.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_optimizer_step(optimizer: *mut t2r_optimizer) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let mut optimizer = get::required(optimizer, "optimizer")?.0.lock();
            with_optimizer!(&mut *optimizer, optimizer => optimizer.try_step())
        })
    }
}

/// Removes the gradients of all parameters, or fills them with zeros if `set_to_none` is false.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_optimizer_zero_grad(
    optimizer: *mut t2r_optimizer,
    set_to_none: t2r_bool,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let opts = ZeroGradOpts { set_to_none: set_to_none != 0 };
            let optimizer = get::required(optimizer, "optimizer")?.0.lock();
            with_optimizer!(&*optimizer, optimizer => optimizer.try_zero_grad_opts(opts))
        })
    }
}

/// Options of t2r_sgd_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_sgd_options {
    /// How far a step goes, relative to the gradient.
    pub lr: f64,
    /// How much of the direction of the steps before is kept.
    pub momentum: f64,
    /// How much less the gradient counts in the direction that is kept.
    pub dampening: f64,
    /// Adds this multiple of the parameter to its gradient.
    pub weight_decay: f64,
    /// Nesterov's momentum, which needs `momentum` and no `dampening`.
    pub nesterov: t2r_bool,
    /// Goes uphill.
    pub maximize: t2r_bool,
    /// Can be NULL. It is accepted, but the fastest implementation is used in any case.
    pub foreach: *const t2r_bool,
    /// Can be NULL. It is accepted, but the fastest implementation is used in any case.
    pub fused: *const t2r_bool,
    /// Not supported.
    pub differentiable: t2r_bool,
}

impl Kind for SGDOpts {
    type Options = t2r_sgd_options;

    fn wrap(optimizer: Optimizer<Self>) -> AnyOptimizer {
        AnyOptimizer::Sgd(optimizer)
    }

    fn of(optimizer: &mut AnyOptimizer) -> Option<&mut Optimizer<Self>> {
        match optimizer {
            AnyOptimizer::Sgd(optimizer) => Some(optimizer),
            _ => None,
        }
    }

    fn to_c(&self) -> t2r_sgd_options {
        let SGDOpts {
            lr,
            momentum,
            dampening,
            weight_decay,
            nesterov,
            maximize,
            foreach,
            fused,
            differentiable,
        } = *self;
        t2r_sgd_options {
            lr,
            momentum,
            dampening,
            weight_decay,
            nesterov: nesterov.into(),
            maximize: maximize.into(),
            foreach: flag(foreach),
            fused: flag(fused),
            differentiable: differentiable.into(),
        }
    }

    unsafe fn from_c(options: &t2r_sgd_options) -> Result<SGDOpts> {
        Ok(SGDOpts {
            lr: options.lr,
            momentum: options.momentum,
            dampening: options.dampening,
            weight_decay: options.weight_decay,
            nesterov: options.nesterov != 0,
            maximize: options.maximize != 0,
            // SAFETY: the promise is the same.
            foreach: unsafe { get::optional_flag(options.foreach, "foreach") }?,
            // SAFETY: the promise is the same.
            fused: unsafe { get::optional_flag(options.fused, "fused") }?,
            differentiable: options.differentiable != 0,
        })
    }
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sgd_options_init(options: *mut t2r_sgd_options) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { initialize(options, || SGDOpts::default().to_c()) }
}

/// Stochastic gradient descent, with momentum if wanted.
///
/// Free `result` with t2r_optimizer_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sgd_new(
    params: *const *mut t2r_tensor,
    params_len: usize,
    options: *const t2r_sgd_options,
    result: *mut *mut t2r_optimizer,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || new::<SGDOpts>(params, params_len, options)) }
}

/// Adds parameters. NULL for `options` means those of t2r_sgd_new().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sgd_add_param_group(
    optimizer: *mut t2r_optimizer,
    params: *const *mut t2r_tensor,
    params_len: usize,
    options: *const t2r_sgd_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || add_param_group::<SGDOpts>(optimizer, params, params_len, options)) }
}

/// The options of a group.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sgd_get_options(
    optimizer: *const t2r_optimizer,
    group: usize,
    options: *mut t2r_sgd_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || get_options::<SGDOpts>(optimizer, group, options)) }
}

/// Changes the options of a group. They hold from the next step on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sgd_set_options(
    optimizer: *mut t2r_optimizer,
    group: usize,
    options: *const t2r_sgd_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || set_options::<SGDOpts>(optimizer, group, options)) }
}

/// Options of t2r_adam_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_adam_options {
    /// About how far an element moves in a step.
    pub lr: f64,
    /// How much the averages of the gradient and of its square keep of their old values.
    pub betas: [f64; 2],
    /// Added to the divisor, so that it is not zero.
    pub eps: f64,
    /// Adds this multiple of the parameter to its gradient.
    pub weight_decay: f64,
    /// Divides by the largest average so far.
    pub amsgrad: t2r_bool,
    /// Goes uphill.
    pub maximize: t2r_bool,
    /// Can be NULL. It is accepted, but the fastest implementation is used in any case.
    pub foreach: *const t2r_bool,
    /// Can be NULL. It is accepted, but the fastest implementation is used in any case.
    pub fused: *const t2r_bool,
    /// Not supported.
    pub capturable: t2r_bool,
    /// Not supported.
    pub differentiable: t2r_bool,
    /// Shrinks the parameter itself instead of changing the gradient, as t2r_adamw_new() does.
    pub decoupled_weight_decay: t2r_bool,
}

impl Kind for AdamOpts {
    type Options = t2r_adam_options;

    fn wrap(optimizer: Optimizer<Self>) -> AnyOptimizer {
        AnyOptimizer::Adam(optimizer)
    }

    fn of(optimizer: &mut AnyOptimizer) -> Option<&mut Optimizer<Self>> {
        match optimizer {
            AnyOptimizer::Adam(optimizer) => Some(optimizer),
            _ => None,
        }
    }

    fn to_c(&self) -> t2r_adam_options {
        let AdamOpts {
            lr,
            betas,
            eps,
            weight_decay,
            amsgrad,
            maximize,
            foreach,
            fused,
            capturable,
            differentiable,
            decoupled_weight_decay,
        } = *self;
        t2r_adam_options {
            lr,
            betas: betas.into(),
            eps,
            weight_decay,
            amsgrad: amsgrad.into(),
            maximize: maximize.into(),
            foreach: flag(foreach),
            fused: flag(fused),
            capturable: capturable.into(),
            differentiable: differentiable.into(),
            decoupled_weight_decay: decoupled_weight_decay.into(),
        }
    }

    unsafe fn from_c(options: &t2r_adam_options) -> Result<AdamOpts> {
        Ok(AdamOpts {
            lr: options.lr,
            betas: options.betas.into(),
            eps: options.eps,
            weight_decay: options.weight_decay,
            amsgrad: options.amsgrad != 0,
            maximize: options.maximize != 0,
            // SAFETY: the promise is the same.
            foreach: unsafe { get::optional_flag(options.foreach, "foreach") }?,
            // SAFETY: the promise is the same.
            fused: unsafe { get::optional_flag(options.fused, "fused") }?,
            capturable: options.capturable != 0,
            differentiable: options.differentiable != 0,
            decoupled_weight_decay: options.decoupled_weight_decay != 0,
        })
    }
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adam_options_init(options: *mut t2r_adam_options) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { initialize(options, || AdamOpts::default().to_c()) }
}

/// Adam, which scales the step of every element by the size of its gradients so far.
///
/// Free `result` with t2r_optimizer_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adam_new(
    params: *const *mut t2r_tensor,
    params_len: usize,
    options: *const t2r_adam_options,
    result: *mut *mut t2r_optimizer,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || new::<AdamOpts>(params, params_len, options)) }
}

/// Adds parameters. NULL for `options` means those of t2r_adam_new().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adam_add_param_group(
    optimizer: *mut t2r_optimizer,
    params: *const *mut t2r_tensor,
    params_len: usize,
    options: *const t2r_adam_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || add_param_group::<AdamOpts>(optimizer, params, params_len, options)) }
}

/// The options of a group.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adam_get_options(
    optimizer: *const t2r_optimizer,
    group: usize,
    options: *mut t2r_adam_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || get_options::<AdamOpts>(optimizer, group, options)) }
}

/// Changes the options of a group. They hold from the next step on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adam_set_options(
    optimizer: *mut t2r_optimizer,
    group: usize,
    options: *const t2r_adam_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || set_options::<AdamOpts>(optimizer, group, options)) }
}

/// Options of t2r_adamw_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_adamw_options {
    /// About how far an element moves in a step.
    pub lr: f64,
    /// How much the averages of the gradient and of its square keep of their old values.
    pub betas: [f64; 2],
    /// Added to the divisor, so that it is not zero.
    pub eps: f64,
    /// By which part a parameter shrinks in every step, times `lr`.
    pub weight_decay: f64,
    /// Divides by the largest average so far.
    pub amsgrad: t2r_bool,
    /// Goes uphill.
    pub maximize: t2r_bool,
    /// Can be NULL. It is accepted, but the fastest implementation is used in any case.
    pub foreach: *const t2r_bool,
    /// Can be NULL. It is accepted, but the fastest implementation is used in any case.
    pub fused: *const t2r_bool,
    /// Not supported.
    pub capturable: t2r_bool,
    /// Not supported.
    pub differentiable: t2r_bool,
}

impl Kind for AdamWOpts {
    type Options = t2r_adamw_options;

    fn wrap(optimizer: Optimizer<Self>) -> AnyOptimizer {
        AnyOptimizer::AdamW(optimizer)
    }

    fn of(optimizer: &mut AnyOptimizer) -> Option<&mut Optimizer<Self>> {
        match optimizer {
            AnyOptimizer::AdamW(optimizer) => Some(optimizer),
            _ => None,
        }
    }

    fn to_c(&self) -> t2r_adamw_options {
        let AdamWOpts {
            lr,
            betas,
            eps,
            weight_decay,
            amsgrad,
            maximize,
            foreach,
            fused,
            capturable,
            differentiable,
        } = *self;
        t2r_adamw_options {
            lr,
            betas: betas.into(),
            eps,
            weight_decay,
            amsgrad: amsgrad.into(),
            maximize: maximize.into(),
            foreach: flag(foreach),
            fused: flag(fused),
            capturable: capturable.into(),
            differentiable: differentiable.into(),
        }
    }

    unsafe fn from_c(options: &t2r_adamw_options) -> Result<AdamWOpts> {
        Ok(AdamWOpts {
            lr: options.lr,
            betas: options.betas.into(),
            eps: options.eps,
            weight_decay: options.weight_decay,
            amsgrad: options.amsgrad != 0,
            maximize: options.maximize != 0,
            // SAFETY: the promise is the same.
            foreach: unsafe { get::optional_flag(options.foreach, "foreach") }?,
            // SAFETY: the promise is the same.
            fused: unsafe { get::optional_flag(options.fused, "fused") }?,
            capturable: options.capturable != 0,
            differentiable: options.differentiable != 0,
        })
    }
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adamw_options_init(options: *mut t2r_adamw_options) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { initialize(options, || AdamWOpts::default().to_c()) }
}

/// Adam whose weight decay shrinks the parameters themselves.
///
/// Free `result` with t2r_optimizer_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adamw_new(
    params: *const *mut t2r_tensor,
    params_len: usize,
    options: *const t2r_adamw_options,
    result: *mut *mut t2r_optimizer,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || new::<AdamWOpts>(params, params_len, options)) }
}

/// Adds parameters. NULL for `options` means those of t2r_adamw_new().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adamw_add_param_group(
    optimizer: *mut t2r_optimizer,
    params: *const *mut t2r_tensor,
    params_len: usize,
    options: *const t2r_adamw_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || add_param_group::<AdamWOpts>(optimizer, params, params_len, options))
    }
}

/// The options of a group.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adamw_get_options(
    optimizer: *const t2r_optimizer,
    group: usize,
    options: *mut t2r_adamw_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || get_options::<AdamWOpts>(optimizer, group, options)) }
}

/// Changes the options of a group. They hold from the next step on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adamw_set_options(
    optimizer: *mut t2r_optimizer,
    group: usize,
    options: *const t2r_adamw_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || set_options::<AdamWOpts>(optimizer, group, options)) }
}
