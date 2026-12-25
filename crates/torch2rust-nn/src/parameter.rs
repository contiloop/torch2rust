// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/parameter.py (missing: UninitializedParameter, UninitializedBuffer, is_lazy, and in Rust __deepcopy__ and __repr__)
//   merged  torch/nn/parameter.pyi

//! The tensors that belong to a module.

use parking_lot::RwLock;
use std::borrow::Borrow;
use std::fmt;
use std::ops::Deref;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Result;

/// A tensor that is learned.
///
/// It can be used wherever a [`Tensor`] can. What makes it special is that a module with a field of this
/// type lists it among its parameters, so that an optimizer finds it.
///
/// Like a tensor, it is a handle: [`Parameter::shallow_clone`] is the same parameter, which two modules
/// can share, and `parameter.clone()` copies the data.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::Parameter;
///
/// let weight = Parameter::new(randn([2, 3]));
/// assert!(weight.requires_grad());
/// ```
#[derive(Clone)]
pub struct Parameter(Tensor);

/// Optional arguments of [`Parameter::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterOpts {
    pub requires_grad: bool,
}

impl Default for ParameterOpts {
    fn default() -> ParameterOpts {
        ParameterOpts { requires_grad: true }
    }
}

impl Parameter {
    /// A parameter with the memory of a tensor, but without its history.
    #[track_caller]
    pub fn new(data: impl Borrow<Tensor>) -> Parameter {
        Parameter::new_opts(data, ParameterOpts::default())
    }

    /// Like [`Parameter::new`], but returns the error, such as that for integers.
    pub fn try_new(data: impl Borrow<Tensor>) -> Result<Parameter> {
        Parameter::try_new_opts(data, ParameterOpts::default())
    }

    #[track_caller]
    pub fn new_opts(data: impl Borrow<Tensor>, opts: ParameterOpts) -> Parameter {
        Parameter::try_new_opts(data, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Parameter::new_opts`], but returns the error.
    pub fn try_new_opts(data: impl Borrow<Tensor>, opts: ParameterOpts) -> Result<Parameter> {
        let data = ops::detach::call(data.borrow())?;
        ops::requires_grad_::call(&data, opts.requires_grad).map(Parameter)
    }

    /// The tensor itself as a parameter, for a binding that keeps parameters as tensors. A tensor that is
    /// no parameter yet needs [`Parameter::new`].
    pub fn from_tensor(tensor: Tensor) -> Parameter {
        Parameter(tensor)
    }

    /// The same parameter under another handle.
    #[must_use]
    pub fn shallow_clone(&self) -> Parameter {
        Parameter(self.0.shallow_clone())
    }

    /// The operator of PyTorch with this name, which copies the data. It hides [`Clone::clone`], as it
    /// does for [`Tensor`].
    #[allow(clippy::should_implement_trait, reason = "it is the name of the operator")]
    #[must_use]
    #[track_caller]
    pub fn clone(&self) -> Tensor {
        self.0.clone()
    }
}

impl Deref for Parameter {
    type Target = Tensor;

    fn deref(&self) -> &Tensor {
        &self.0
    }
}

impl Borrow<Tensor> for Parameter {
    fn borrow(&self) -> &Tensor {
        &self.0
    }
}

/// So that `&parameters` is a list of tensors as well.
impl Borrow<Tensor> for &Parameter {
    fn borrow(&self) -> &Tensor {
        &self.0
    }
}

impl From<Parameter> for Tensor {
    fn from(parameter: Parameter) -> Tensor {
        parameter.0
    }
}

impl From<&Parameter> for Tensor {
    fn from(parameter: &Parameter) -> Tensor {
        parameter.0.shallow_clone()
    }
}

impl fmt::Debug for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Parameter").field(&self.0).finish()
    }
}

/// A tensor that belongs to the state of a module but is not learned, such as a running average.
///
/// It is a place for a tensor. [`Buffer::get`] returns the tensor that is there now, and
/// [`Buffer::set`] puts another one there, which `self.buffer = tensor` does in Python. An operator that
/// works in place, such as `buffer.get().add_(&x)`, changes the tensor and needs no `set`.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::zeros;
/// use torch2rust_nn::Buffer;
///
/// let running_mean = Buffer::new(zeros([3]));
/// running_mean.get().add__scalar(1.0);
/// assert_eq!(running_mean.get().to_vec::<f32>(), [1.0; 3]);
/// ```
#[derive(Debug)]
pub struct Buffer {
    tensor: RwLock<Tensor>,
    persistent: bool,
}

/// Optional arguments of [`Buffer::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferOpts {
    /// Whether the `state_dict` of the module has the buffer.
    pub persistent: bool,
}

impl Default for BufferOpts {
    fn default() -> BufferOpts {
        BufferOpts { persistent: true }
    }
}

impl Buffer {
    pub fn new(tensor: impl Borrow<Tensor>) -> Buffer {
        Buffer::new_opts(tensor, BufferOpts::default())
    }

    pub fn new_opts(tensor: impl Borrow<Tensor>, opts: BufferOpts) -> Buffer {
        let tensor = tensor.borrow().shallow_clone();
        Buffer { tensor: RwLock::new(tensor), persistent: opts.persistent }
    }

    /// The tensor that is there now.
    #[must_use]
    pub fn get(&self) -> Tensor {
        self.tensor.read().shallow_clone()
    }

    /// Puts another tensor there. Who has the old one keeps it.
    pub fn set(&self, tensor: impl Borrow<Tensor>) {
        *self.tensor.write() = tensor.borrow().shallow_clone();
    }

    /// Whether the `state_dict` of the module has the buffer.
    pub fn is_persistent(&self) -> bool {
        self.persistent
    }
}
